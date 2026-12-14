// SPDX-License-Identifier: Apache-2.0

#include "../op_kernel/sparse_kv_plan_tiling.h"
#include "register/op_impl_registry.h"

#include <array>

namespace
{

constexpr size_t kOutputCount = 11;

ge::graphStatus PlanInferShape(gert::InferShapeContext* context)
{
    const auto* requests = context->GetInputShape(0);
    const auto* topk = context->GetInputShape(1);
    const auto* attrs = context->GetAttrs();
    const auto* capacity = attrs ? attrs->GetAttrPointer<int64_t>(0) : nullptr;
    const auto* maxToken = attrs ? attrs->GetAttrPointer<int64_t>(1) : nullptr;
    const auto* blockSize = attrs ? attrs->GetAttrPointer<int64_t>(2) : nullptr;
    if (!requests || requests->GetDimNum() != 1 || !topk || topk->GetDimNum() != 2 || !capacity || !maxToken ||
        !blockSize) {
        return ge::GRAPH_FAILED;
    }
    const auto rows = topk->GetDim(0);
    if (!sparse_kv_plan_config::IsSupportedShape(requests->GetDim(0), rows, topk->GetDim(1), *capacity, *maxToken,
                                                 *blockSize)) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape rowShape{rows};
    const gert::Shape cacheShape{rows, *capacity};
    const gert::Shape workspaceShape{rows < 0 ? -1 : rows * sparse_kv_plan_config::kWorkspaceWordsPerRow};
    const gert::Shape blockShape{rows, *capacity / *blockSize};
    const std::array<gert::Shape, kOutputCount> shapes{rowShape, cacheShape,     cacheShape, *topk,    rowShape,  *topk,
                                                       *topk,    workspaceShape, rowShape,   rowShape, blockShape};
    for (size_t i = 0; i < shapes.size(); ++i) {
        auto* output = context->GetOutputShape(i);
        if (!output) {
            return ge::GRAPH_FAILED;
        }
        *output = shapes[i];
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PlanInferDataType(gert::InferDataTypeContext* context)
{
    for (size_t i = 0; i < kOutputCount; ++i) {
        context->SetOutputDataType(i, i == 0 ? ge::DT_INT64 : ge::DT_INT32);
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace

IMPL_OP_INFERSHAPE(SparseKvPlan).InferShape(PlanInferShape).InferDataType(PlanInferDataType);
