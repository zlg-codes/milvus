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

package schemautil

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func TestValidateStructSubFieldsTextMatch(t *testing.T) {
	newStruct := func(field *schemapb.FieldSchema) []*schemapb.StructArrayFieldSchema {
		return []*schemapb.StructArrayFieldSchema{{Name: "s", Fields: []*schemapb.FieldSchema{field}}}
	}
	varcharArray := func(params ...*commonpb.KeyValuePair) *schemapb.FieldSchema {
		return &schemapb.FieldSchema{
			Name: "s[tag]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_VarChar,
			TypeParams: append([]*commonpb.KeyValuePair{
				{Key: common.MaxCapacityKey, Value: "4"},
				{Key: common.MaxLengthKey, Value: "16"},
			}, params...),
		}
	}

	match := &commonpb.KeyValuePair{Key: common.EnableMatchKey, Value: "true"}
	analyzer := &commonpb.KeyValuePair{Key: common.EnableAnalyzerKey, Value: "true"}
	tags := varcharArray(match, analyzer)
	tags.Name = "tags"
	require.NoError(t, ValidateVarCharArrayTextMatch(tags))
	require.True(t, BuildTextStats(tags))
	tags.TypeParams = []*commonpb.KeyValuePair{match}
	require.ErrorContains(t, ValidateVarCharArrayTextMatch(tags), "requires enable_analyzer")
	require.False(t, BuildTextStats(tags)) // Old schemas may contain only enable_match.
	enabled := varcharArray(match, analyzer)
	require.NoError(t, ValidateStructSubFieldsTextMatch(newStruct(enabled)))
	require.False(t, BuildTextStats(enabled), "legacy flags are inactive without DDL admission")
	MarkStructSubFieldTextMatch(enabled)
	MarkStructSubFieldTextMatch(enabled)
	require.True(t, BuildTextStats(enabled))
	MarkAddedStructSubField(enabled)
	require.True(t, BuildTextStats(enabled), "added children also need per-segment text statistics")
	require.NoError(t, ValidateStructSubFieldsTextMatch(newStruct(varcharArray(analyzer))))
	err := ValidateStructSubFieldsTextMatch(newStruct(varcharArray(match)))
	require.ErrorIs(t, err, merr.ErrParameterInvalid)
	require.ErrorContains(t, err, "requires enable_analyzer")

	nested := &schemapb.FieldSchema{
		Name: "s[tags]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Array,
		TypeSchema: &schemapb.TypeSchema{
			TypeParams: []*commonpb.KeyValuePair{{Key: common.MaxCapacityKey, Value: "4"}},
			Kind: &schemapb.TypeSchema_ArrayElement{ArrayElement: &schemapb.TypeSchema{
				TypeParams: []*commonpb.KeyValuePair{{Key: common.MaxCapacityKey, Value: "8"}},
				Kind: &schemapb.TypeSchema_ArrayElement{ArrayElement: &schemapb.TypeSchema{
					TypeParams: []*commonpb.KeyValuePair{
						{Key: common.MaxLengthKey, Value: "16"},
						{Key: common.EnableAnalyzerKey, Value: "true"},
					},
					Kind: &schemapb.TypeSchema_LeafType{LeafType: schemapb.DataType_VarChar},
				}},
			}},
		},
	}
	require.ErrorContains(t, ValidateStructSubFieldsTextMatch(newStruct(nested)), "enable_analyzer is not supported on struct sub-field s[tags]")
}

func TestStructTextMatchMarkerBoundary(t *testing.T) {
	for _, dataType := range []schemapb.DataType{schemapb.DataType_VarChar, schemapb.DataType_Int64} {
		for _, value := range []string{"true", "false", "invalid"} {
			field := &schemapb.FieldSchema{
				Name: "body", DataType: schemapb.DataType_Array, ElementType: dataType,
				TypeParams: []*commonpb.KeyValuePair{{Key: common.StructSubFieldTextMatchKey, Value: value}},
			}
			require.ErrorIs(t, RejectInternalFieldTypeParams(field), merr.ErrParameterInvalid)
			require.ErrorIs(t, RejectInternalFieldTypeParamKeys(field.GetName(), common.StructSubFieldTextMatchKey), merr.ErrParameterInvalid)
			require.Empty(t, StripInternalStructSubFieldParams(field.GetTypeParams()))
			parents := []*schemapb.StructArrayFieldSchema{{Name: "reviews", Fields: []*schemapb.FieldSchema{field}}}
			err := ValidateRestoredStructSubFieldTextMatch(parents)
			if dataType == schemapb.DataType_VarChar && value == "true" {
				require.NoError(t, err)
			} else {
				require.ErrorIs(t, err, merr.ErrParameterInvalid)
			}
		}
	}
	legacy := &schemapb.FieldSchema{
		Name: "body", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_VarChar,
		TypeParams: []*commonpb.KeyValuePair{{Key: common.EnableMatchKey, Value: "invalid"}, {Key: common.EnableAnalyzerKey, Value: "invalid"}, {Key: common.AnalyzerParamKey, Value: "invalid"}},
	}
	require.NoError(t, ValidateRestoredStructSubFieldTextMatch([]*schemapb.StructArrayFieldSchema{{Fields: []*schemapb.FieldSchema{legacy}}}))
	require.False(t, BuildTextStats(legacy))
	nested := &schemapb.FieldSchema{Name: "nested", TypeSchema: &schemapb.TypeSchema{TypeParams: []*commonpb.KeyValuePair{{Key: common.StructSubFieldTextMatchKey, Value: "true"}}}}
	require.ErrorIs(t, RejectInternalFieldTypeParams(nested), merr.ErrParameterInvalid)
}
