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

package util

import (
	"context"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/storagev2/packed"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexcgopb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func structTextIndexSchema() *schemapb.CollectionSchema {
	return &schemapb.CollectionSchema{StructArrayFields: []*schemapb.StructArrayFieldSchema{{
		FieldID: 200, Name: "s", Fields: []*schemapb.FieldSchema{{
			FieldID: 201, Name: "s[text]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_VarChar,
			ElementNullable: true,
			TypeParams: []*commonpb.KeyValuePair{
				{Key: common.EnableMatchKey, Value: "true"},
				{Key: common.EnableAnalyzerKey, Value: "true"},
				{Key: common.StructSubFieldTextMatchKey, Value: "true"},
				{Key: common.StructSubFieldAddedKey, Value: "true"},
			},
		}, {
			FieldID: 202, Name: "s[id]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64,
		}},
	}}}
}

func TestStructTextIndexSources(t *testing.T) {
	ctx := context.Background()
	schema := structTextIndexSchema()
	t.Run("known present field avoids manifest IO", func(t *testing.T) {
		read := mockey.Mock(packed.GetManifestFieldIDs).Return(nil, merr.ErrIoTooManyRequests).Build()
		defer read.UnPatch()
		missing, err := StructTextIndexSources(ctx, schema, TextIndexSource{
			StorageVersion: storage.StorageV3, Manifest: "manifest",
			InsertLogs: []*datapb.FieldBinlog{{ChildFields: []int64{201}}},
		})
		require.NoError(t, err)
		require.Empty(t, missing)
		require.Zero(t, read.Times())
	})
	t.Run("missing child gets a real sibling for normal build", func(t *testing.T) {
		read := mockey.Mock(packed.GetManifestFieldIDs).Return(map[int64]struct{}{202: {}}, nil).Build()
		defer read.UnPatch()
		missing, err := StructTextIndexSources(ctx, schema, TextIndexSource{
			StorageVersion: storage.StorageV3, Manifest: "manifest",
			// The cached group list alone cannot prove absence on a V3 segment.
			InsertLogs: []*datapb.FieldBinlog{{ChildFields: []int64{202}}},
		})
		require.NoError(t, err)
		require.Contains(t, missing, int64(201))
		require.Equal(t, int64(202), missing[201].GetSiblingFieldSchema().GetFieldID())
		require.NotSame(t, schema.GetStructArrayFields()[0].GetFields()[1], missing[201].GetSiblingFieldSchema())
		require.EqualValues(t, 1, read.Times())
	})
	t.Run("incomplete metadata does not hide a stored column", func(t *testing.T) {
		read := mockey.Mock(packed.GetManifestFieldIDs).Return(map[int64]struct{}{201: {}, 202: {}}, nil).Build()
		defer read.UnPatch()
		missing, err := StructTextIndexSources(ctx, schema, TextIndexSource{
			StorageVersion: storage.StorageV3, Manifest: "manifest",
			InsertLogs: []*datapb.FieldBinlog{{FieldID: 0}},
		})
		require.NoError(t, err)
		require.Empty(t, missing)
	})
	t.Run("IO failure is never an empty-struct input", func(t *testing.T) {
		read := mockey.Mock(packed.GetManifestFieldIDs).Return(nil, merr.ErrIoTooManyRequests).Build()
		defer read.UnPatch()
		missing, err := StructTextIndexSources(ctx, schema, TextIndexSource{Manifest: "manifest"})
		require.ErrorIs(t, err, merr.ErrIoTooManyRequests)
		require.Nil(t, missing)
	})
	t.Run("mixed packed files still contain a physical column", func(t *testing.T) {
		plugin := &indexcgopb.StoragePluginContext{CollectionId: 1}
		read := mockey.Mock(packed.GetPackedFileFieldIDs).To(func(paths []string, _ *indexpb.StorageConfig, got *indexcgopb.StoragePluginContext) ([][]int64, error) {
			require.Equal(t, []string{"old.parquet", "new.parquet"}, paths)
			require.Equal(t, plugin, got)
			return [][]int64{{202}, {201, 202}}, nil
		}).Build()
		defer read.UnPatch()
		missing, err := StructTextIndexSources(ctx, schema, TextIndexSource{
			StorageVersion: storage.StorageV2, PluginContext: plugin,
			InsertLogs: []*datapb.FieldBinlog{{FieldID: 0, Binlogs: []*datapb.Binlog{{LogPath: "old.parquet"}, {LogPath: "new.parquet"}}}},
		})
		require.NoError(t, err)
		require.Empty(t, missing, "partial coverage remains on the normal build path and its alignment guard")
	})
	t.Run("no physical inventory is an error", func(t *testing.T) {
		missing, err := StructTextIndexSources(ctx, schema, TextIndexSource{StorageVersion: storage.StorageV2})
		require.ErrorIs(t, err, merr.ErrDataIntegrity)
		require.Nil(t, missing)
	})
	t.Run("ordinary varchar does not inspect physical inventory", func(t *testing.T) {
		missing, err := StructTextIndexSources(ctx, &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{{
			FieldID: 201, DataType: schemapb.DataType_VarChar,
			TypeParams: []*commonpb.KeyValuePair{{Key: common.EnableMatchKey, Value: "true"}},
		}}}, TextIndexSource{})
		require.NoError(t, err)
		require.Empty(t, missing)
	})
	t.Run("absent whole struct still gets a normal build input", func(t *testing.T) {
		read := mockey.Mock(packed.GetManifestFieldIDs).Return(map[int64]struct{}{300: {}}, nil).Build()
		defer read.UnPatch()
		inputs, err := StructTextIndexSources(ctx, schema, TextIndexSource{Manifest: "manifest"})
		require.NoError(t, err)
		require.Contains(t, inputs, int64(201))
		require.NotNil(t, inputs[201])
		require.Nil(t, inputs[201].GetSiblingFieldSchema())
	})
	t.Run("legacy sibling files retain the source paths", func(t *testing.T) {
		inputs, err := StructTextIndexSources(ctx, schema, TextIndexSource{
			StorageVersion: storage.StorageV1,
			InsertLogs:     []*datapb.FieldBinlog{{FieldID: 202, Binlogs: []*datapb.Binlog{{LogPath: "source/sibling.parquet"}}}},
		})
		require.NoError(t, err)
		require.Equal(t, int64(202), inputs[201].GetSiblingFieldSchema().GetFieldID())
		require.Equal(t, []string{"source/sibling.parquet"}, inputs[201].GetSiblingInsertFiles())
	})
	t.Run("a stored sibling without files cannot become an empty struct", func(t *testing.T) {
		inputs, err := StructTextIndexSources(ctx, schema, TextIndexSource{
			StorageVersion: storage.StorageV1, InsertLogs: []*datapb.FieldBinlog{{FieldID: 202}},
		})
		require.ErrorIs(t, err, merr.ErrDataIntegrity)
		require.Nil(t, inputs)
	})
	t.Run("prefer scalar shape input even when a vector sibling is first", func(t *testing.T) {
		schema := structTextIndexSchema()
		st := schema.StructArrayFields[0]
		st.Fields = []*schemapb.FieldSchema{st.Fields[0], {
			FieldID: 203, Name: "s[vec]", DataType: schemapb.DataType_ArrayOfVector, ElementType: schemapb.DataType_FloatVector,
			TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "128"}},
		}, st.Fields[1]}
		inputs, err := StructTextIndexSources(ctx, schema, TextIndexSource{
			StorageVersion: storage.StorageV2,
			InsertLogs:     []*datapb.FieldBinlog{{ChildFields: []int64{202, 203}, Binlogs: []*datapb.Binlog{{LogPath: "physical.parquet"}}}},
		})
		require.NoError(t, err)
		require.Equal(t, int64(202), inputs[201].GetSiblingFieldSchema().GetFieldID())
	})
}
