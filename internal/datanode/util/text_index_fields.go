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

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/storagev2/packed"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexcgopb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// TextIndexSource describes the immutable source (or freshly compacted output)
// from which a worker builds text indexes.
type TextIndexSource struct {
	StorageVersion                       int64
	Manifest                             string
	InsertLogs                           []*datapb.FieldBinlog
	StorageConfig                        *indexpb.StorageConfig
	CollectionID, PartitionID, SegmentID int64
	PluginContext                        *indexcgopb.StoragePluginContext
}

// MissingStructTextIndexFields proves complete column absence once per worker
// task. A partially stored field is present: its build must retain schema-diff
// row alignment rather than treating its missing rows as an all-null column.
// DataCoord never needs to inspect storage while polling readiness.
func MissingStructTextIndexFields(ctx context.Context, schema *schemapb.CollectionSchema, source TextIndexSource) (map[int64]struct{}, error) {
	missing := make(map[int64]struct{})
	for _, structField := range schema.GetStructArrayFields() {
		for _, field := range structField.GetFields() {
			if typeutil.IsTextMatchEnabled(field) {
				missing[field.GetFieldID()] = struct{}{}
			}
		}
	}
	if len(missing) == 0 {
		return missing, nil
	}
	removePresent := func(fields map[int64]struct{}) {
		for fieldID := range fields {
			delete(missing, fieldID)
		}
	}

	// A recorded group can prove presence without another manifest/footer read.
	// An incomplete or cached group list cannot prove absence on a V3 segment.
	present := make(map[int64]struct{})
	for _, group := range source.InsertLogs {
		for _, fieldID := range group.GetChildFields() {
			present[fieldID] = struct{}{}
		}
		if source.StorageVersion == storage.StorageV1 {
			present[group.GetFieldID()] = struct{}{}
		}
	}
	removePresent(present)
	if len(missing) == 0 {
		return missing, nil
	}
	if source.Manifest != "" {
		fields, err := packed.GetManifestFieldIDs(source.Manifest, source.StorageConfig)
		if err != nil {
			return nil, merr.Wrap(err, "inspect struct text-index source manifest")
		}
		if len(fields) == 0 {
			return nil, merr.WrapErrDataIntegrityMsg("struct text-index source manifest contains no physical fields")
		}
		removePresent(fields)
		return missing, nil
	}

	// Old packed metadata keys FieldID by group and omits ChildFields. Read each
	// unknown group's file footers, preserving the union across old/new files.
	// A failed or incomplete footer response is not evidence of column absence.
	if source.StorageVersion != storage.StorageV1 {
		for _, group := range source.InsertLogs {
			if len(group.GetBinlogs()) == 0 {
				return nil, merr.WrapErrDataIntegrityMsg("packed text-index source group %d contains no physical files", group.GetFieldID())
			}
			if len(group.GetChildFields()) > 0 {
				continue
			}
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			paths := make([]string, 0, len(group.GetBinlogs()))
			for _, binlog := range group.GetBinlogs() {
				paths = append(paths, getInsertLogPath(binlog, source.StorageConfig,
					source.CollectionID, source.PartitionID, source.SegmentID, group.GetFieldID()))
			}
			if len(paths) == 0 {
				return nil, merr.WrapErrDataIntegrityMsg("packed text-index source group %d has no physical files or field inventory", group.GetFieldID())
			}
			perFile, err := packed.GetPackedFileFieldIDs(paths, source.StorageConfig, source.PluginContext)
			if err != nil {
				return nil, merr.Wrap(err, "inspect struct text-index source packed footers")
			}
			if len(perFile) != len(paths) {
				return nil, merr.WrapErrDataIntegrityMsg("packed text-index source returned %d field inventories for %d files", len(perFile), len(paths))
			}
			for _, fields := range perFile {
				if len(fields) == 0 {
					return nil, merr.WrapErrDataIntegrityMsg("packed text-index source file contains no physical fields")
				}
				for _, fieldID := range fields {
					present[fieldID] = struct{}{}
				}
			}
		}
	}
	if len(present) == 0 {
		return nil, merr.WrapErrDataIntegrityMsg("struct text-index source contains no physical field inventory")
	}
	removePresent(present)
	return missing, nil
}
