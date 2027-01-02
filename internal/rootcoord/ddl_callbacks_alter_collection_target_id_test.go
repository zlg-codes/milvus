// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package rootcoord

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func TestAlterCollectionRejectsMismatchedRequestCollectionID(t *testing.T) {
	core := initStreamingSystemAndCore(t)
	ctx := context.Background()
	dbName := "testDB" + funcutil.RandomString(10)
	collAName := "testCollA" + funcutil.RandomString(10)
	collBName := "testCollB" + funcutil.RandomString(10)
	aliasName := "testAlias" + funcutil.RandomString(10)

	createCollectionForTest(t, ctx, core, dbName, collAName)
	schemaBytes, err := proto.Marshal(&schemapb.CollectionSchema{
		Name:        collBName,
		Description: "collB-initial",
		Fields: []*schemapb.FieldSchema{
			{Name: "field1", DataType: schemapb.DataType_Int64},
		},
	})
	require.NoError(t, err)
	resp, err := core.CreateCollection(ctx, &milvuspb.CreateCollectionRequest{
		DbName:           dbName,
		CollectionName:   collBName,
		Properties:       []*commonpb.KeyValuePair{{Key: common.CollectionReplicaNumber, Value: "1"}},
		Schema:           schemaBytes,
		ConsistencyLevel: commonpb.ConsistencyLevel_Bounded,
	})
	require.NoError(t, merr.CheckRPCCall(resp, err))

	collA, err := core.meta.GetCollectionByName(ctx, dbName, collAName, typeutil.MaxTimestamp, false)
	require.NoError(t, err)
	collB, err := core.meta.GetCollectionByName(ctx, dbName, collBName, typeutil.MaxTimestamp, false)
	require.NoError(t, err)

	// Point alias to collB, simulating an AlterAlias redirect after Proxy
	// validated the request against collA and recorded CollectionID = collA.CollectionID.
	resp, err = core.CreateAlias(ctx, &milvuspb.CreateAliasRequest{
		DbName:         dbName,
		CollectionName: collBName,
		Alias:          aliasName,
	})
	require.NoError(t, merr.CheckRPCCall(resp, err))

	t.Run("property alter rejects mismatched nonzero CollectionID", func(t *testing.T) {
		resp, err := core.AlterCollection(ctx, &milvuspb.AlterCollectionRequest{
			DbName:         dbName,
			CollectionName: aliasName,
			CollectionID:   collA.CollectionID,
			Properties:     []*commonpb.KeyValuePair{{Key: common.CollectionTTLConfigKey, Value: "60"}},
		})
		rpcErr := merr.CheckRPCCall(resp, err)
		require.ErrorIs(t, rpcErr, merr.ErrServiceUnavailable)
		require.ErrorContains(t, rpcErr, "collection target changed")

		collBAfter, err := core.meta.GetCollectionByName(ctx, dbName, collBName, typeutil.MaxTimestamp, false)
		require.NoError(t, err)
		_, hasTTL := common.GetStringValue(collBAfter.Properties, common.CollectionTTLConfigKey)
		require.False(t, hasTTL)
	})

	t.Run("property alter succeeds with matching CollectionID", func(t *testing.T) {
		resp, err := core.AlterCollection(ctx, &milvuspb.AlterCollectionRequest{
			DbName:         dbName,
			CollectionName: aliasName,
			CollectionID:   collB.CollectionID,
			Properties:     []*commonpb.KeyValuePair{{Key: common.CollectionDescription, Value: "collB-matched-id"}},
		})
		require.NoError(t, merr.CheckRPCCall(resp, err))
		assertDescription(t, ctx, core, dbName, collBName, "collB-matched-id")
	})

	t.Run("property alter keeps name-based behavior when CollectionID is omitted", func(t *testing.T) {
		resp, err := core.AlterCollection(ctx, &milvuspb.AlterCollectionRequest{
			DbName:         dbName,
			CollectionName: aliasName,
			Properties:     []*commonpb.KeyValuePair{{Key: common.CollectionDescription, Value: "collB-omitted-id"}},
		})
		require.NoError(t, merr.CheckRPCCall(resp, err))
		assertDescription(t, ctx, core, dbName, collBName, "collB-omitted-id")
	})

	t.Run("dynamic field alter rejects mismatched nonzero CollectionID before lock", func(t *testing.T) {
		resp, err := core.AlterCollection(ctx, &milvuspb.AlterCollectionRequest{
			DbName:         dbName,
			CollectionName: aliasName,
			CollectionID:   collA.CollectionID,
			Properties:     []*commonpb.KeyValuePair{{Key: common.EnableDynamicSchemaKey, Value: "true"}},
		})
		rpcErr := merr.CheckRPCCall(resp, err)
		require.ErrorIs(t, rpcErr, merr.ErrServiceUnavailable)
		require.ErrorContains(t, rpcErr, "collection target changed")
		assertDynamicSchema(t, ctx, core, dbName, collBName, false)
	})

	t.Run("dynamic field alter rejects mismatched nonzero CollectionID after redirect under lock", func(t *testing.T) {
		origMeta := core.meta
		t.Cleanup(func() { core.meta = origMeta })

		aliasLookups := 0
		core.meta = &aliasLockTestMeta{
			IMetaTable: origMeta,
			getByName: func(ctx context.Context, db, name string, ts typeutil.Timestamp, allowUnavailable bool) (*model.Collection, error) {
				if name == aliasName {
					aliasLookups++
					// First pre-lock lookup sees collA (matching req.CollectionID),
					// subsequent lookups under lock see collB after AlterAlias.
					if aliasLookups == 1 {
						return collA, nil
					}
				}
				return origMeta.GetCollectionByName(ctx, db, name, ts, allowUnavailable)
			},
		}

		resp, err := core.AlterCollection(ctx, &milvuspb.AlterCollectionRequest{
			DbName:         dbName,
			CollectionName: aliasName,
			CollectionID:   collA.CollectionID,
			Properties:     []*commonpb.KeyValuePair{{Key: common.EnableDynamicSchemaKey, Value: "true"}},
		})
		rpcErr := merr.CheckRPCCall(resp, err)
		require.ErrorIs(t, rpcErr, merr.ErrServiceUnavailable)
		require.ErrorContains(t, rpcErr, "collection target changed")
		assertDynamicSchema(t, ctx, core, dbName, collBName, false)
	})

	t.Run("dynamic field alter succeeds with matching CollectionID", func(t *testing.T) {
		resp, err := core.AlterCollection(ctx, &milvuspb.AlterCollectionRequest{
			DbName:         dbName,
			CollectionName: aliasName,
			CollectionID:   collB.CollectionID,
			Properties:     []*commonpb.KeyValuePair{{Key: common.EnableDynamicSchemaKey, Value: "true"}},
		})
		require.NoError(t, merr.CheckRPCCall(resp, err))
		assertDynamicSchema(t, ctx, core, dbName, collBName, true)
	})
}
