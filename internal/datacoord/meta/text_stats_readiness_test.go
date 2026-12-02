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
	"context"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/storagev2/packed"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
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

func TestAddedPhysicalColumnRetiresAllNullTextCompletion(t *testing.T) {
	segment := NewSegmentInfo(&datapb.SegmentInfo{TextStatsLogs: map[int64]*datapb.TextIndexStats{
		201: {FieldID: 201, AllRowsNull: true},
		202: {FieldID: 202, Files: []string{"text-index"}},
	}})
	commit := SegmentManifestCommit{Mutation: ManifestMutation{
		Type:    ManifestMutationCommitUpdates,
		Updates: &packed.ManifestUpdates{ColumnGroups: []packed.ColumnGroupEntry{{Columns: []string{"201", "202"}}}},
	}}
	stats, invalidated := clearedAllNullTextStatsForAddedColumns(segment, commit, nil)
	require.Contains(t, stats, int64(201))
	require.Nil(t, stats[201])
	require.NotContains(t, stats, int64(202), "a present field's existing persistent stats are unchanged")
	require.Equal(t, []packed.StatEntry{packed.InvalidatedTextIndexStatEntry(201)}, invalidated)
	fresh := map[int64]*datapb.TextIndexStats{201: {FieldID: 201, Files: []string{"new-index"}}}
	stats, invalidated = clearedAllNullTextStatsForAddedColumns(segment, commit, fresh)
	require.Equal(t, fresh, stats)
	require.Empty(t, invalidated)
}

func TestMaterializedAllNullTextStatsManifest(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	base := filepath.Join(root, "insert_log/1/2/7")
	cfg := &indexpb.StorageConfig{RootPath: root, StorageType: "local"}
	manifest, err := packed.CreateManifestForSegment(base, []string{"202"}, "parquet",
		[]packed.Fragment{{FilePath: filepath.Join(base, "input.parquet"), EndRow: 2, RowCount: 2}}, cfg)
	require.NoError(t, err)
	allNull := map[int64]*datapb.TextIndexStats{201: {FieldID: 201, BuildID: 10, AllRowsNull: true}}
	manifest, err = packed.AddStatsToManifest(manifest, cfg, packed.TextIndexStatEntries(allNull, 3))
	require.NoError(t, err)
	m, err := NewMemoryMeta(t)
	require.NoError(t, err)
	require.NoError(t, m.AddSegment(ctx, NewSegmentInfo(&datapb.SegmentInfo{
		ID: 7, CollectionID: 1, PartitionID: 2, State: commonpb.SegmentState_Flushed,
		StorageVersion: storage.StorageV3, NumOfRows: 2, IsSorted: true,
		ManifestPath: manifest, TextStatsLogs: allNull,
	})))
	require.NoError(t, m.CommitSegmentManifest(ctx, SegmentManifestCommit{
		SegmentID: 7, StorageConfig: cfg,
		Mutation: ManifestMutation{Type: ManifestMutationCommitUpdates, Updates: &packed.ManifestUpdates{
			ColumnGroups: []packed.ColumnGroupEntry{{
				Columns: []string{"201"}, Format: "parquet",
				Files: []packed.ColumnGroupFileEntry{{Path: filepath.Join(base, "materialized.parquet"), EndIndex: 2}},
			}},
		}},
	}))
	segment := m.GetSegment(ctx, 7)
	require.NotContains(t, segment.GetTextStatsLogs(), int64(201))
	require.True(t, NeedDoTextIndex(segment, []int64{201}, false))
	stats, _, err := packed.NewStatsResolver(segment.GetManifestPath(), cfg).TextAndJSONIndexStats()
	require.NoError(t, err)
	require.NotContains(t, stats, int64(201), "manifest-only reads must not resurrect the old completion")
	persisted, err := m.Catalog.ListSegments(ctx, 1)
	require.NoError(t, err)
	require.Len(t, persisted, 1)
	require.NotContains(t, persisted[0].GetTextStatsLogs(), int64(201), "catalog restart must require a new build")
}
