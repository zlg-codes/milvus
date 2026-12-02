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
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// StructShapeProvider picks the stored sibling that gives a partially stored
// struct its element counts and row validity: a selected sub-field that is
// stored needs no other sibling; otherwise a scalar Array (a native list
// before a legacy one) before an ArrayOfVector, whose payload is the most
// expensive to read, then the lowest field ID, as the sealed loader prefers.
// It returns nil when the segment stores no sub-field of the struct.
func StructShapeProvider(st *schemapb.StructArrayFieldSchema, existingFields map[int64]struct{}, selected map[int64]struct{}) *schemapb.FieldSchema {
	rank := func(child *schemapb.FieldSchema) int {
		switch {
		case child.GetDataType() == schemapb.DataType_Array && typeutil.IsNativeListArrayField(child):
			return 0
		case child.GetDataType() == schemapb.DataType_Array:
			return 1
		default:
			return 2
		}
	}
	var provider *schemapb.FieldSchema
	for _, child := range st.GetFields() {
		if _, stored := existingFields[child.GetFieldID()]; !stored {
			continue
		}
		if _, isSelected := selected[child.GetFieldID()]; isSelected {
			return child
		}
		if provider == nil || rank(child) < rank(provider) ||
			(rank(child) == rank(provider) && child.GetFieldID() < provider.GetFieldID()) {
			provider = child
		}
	}
	return provider
}
