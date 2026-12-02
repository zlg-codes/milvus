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

package meta

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

func TestStructTextStatsReadinessRequiresDurableCompletion(t *testing.T) {
	paramtable.Init()
	schema := &schemapb.CollectionSchema{StructArrayFields: []*schemapb.StructArrayFieldSchema{{
		FieldID: 200, Name: "s", Fields: []*schemapb.FieldSchema{{
			FieldID: 201, Name: "s[text]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_VarChar,
			TypeParams: []*commonpb.KeyValuePair{
				{Key: common.EnableMatchKey, Value: "true"},
				{Key: common.EnableAnalyzerKey, Value: "true"},
				{Key: common.StructSubFieldTextMatchKey, Value: "true"},
				{Key: common.StructSubFieldAddedKey, Value: "true"},
			},
		}},
	}}}
	readiness := (&Meta{}).PrepareReadiness(&CollectionInfo{ID: 1, Schema: schema})
	require.True(t, readiness.RequireTextStats)
	segment := NewSegmentInfo(&datapb.SegmentInfo{
		ID: 1, State: commonpb.SegmentState_Flushed, IsSorted: true,
		// Missing cached child metadata is not an all-null proof.
		Binlogs: []*datapb.FieldBinlog{{FieldID: 0, ChildFields: []int64{202}}},
	})
	require.False(t, readiness.StatsReady(segment))
	require.True(t, NeedDoTextIndex(segment, []int64{201}, false))
	segment.TextStatsLogs = map[int64]*datapb.TextIndexStats{201: {FieldID: 201, BuildID: 10, AllRowsNull: true}}
	require.True(t, readiness.StatsReady(segment))
	require.False(t, NeedDoTextIndex(segment, []int64{201}, false), "file-free completion must not be retried")
	segment.TextStatsLogs[201] = &datapb.TextIndexStats{FieldID: 201, BuildID: 11, Files: []string{"text-index"}}
	require.True(t, readiness.StatsReady(segment), "a later persistent build completes the same requirement")
}
