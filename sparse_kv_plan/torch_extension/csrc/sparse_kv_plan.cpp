// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

#include "aclnn_common.h"

namespace
{
using namespace at_npu::native;

void SparseKvPlan(const at::Tensor& reqIds, const at::Tensor& topkIndices, const at::Tensor& stablePrefixLens,
                  const at::Tensor& visibleSeqLens, const at::Tensor& tokenToReq, const at::Tensor& activeRows,
                  const at::Tensor& lastReqIds, const at::Tensor& slotToToken, const at::Tensor& lruSlots,
                  const at::Tensor& currentSlots, const at::Tensor& missCount, const at::Tensor& missTokens,
                  const at::Tensor& missSlots, const at::Tensor& planWorkspace, const at::Tensor& rowModes,
                  const at::Tensor& residentRows, const at::Tensor& residentBlockTable, int64_t capacity,
                  int64_t maxToken, int64_t blockSize)
{
    TORCH_CHECK(reqIds.device().type() == c10::DeviceType::PrivateUse1, "SparseKvPlan requires NPU tensors");
    for (const auto* tensor : {&reqIds, &topkIndices, &stablePrefixLens, &visibleSeqLens, &tokenToReq, &activeRows,
                               &lastReqIds, &slotToToken, &lruSlots, &currentSlots, &missCount, &missTokens, &missSlots,
                               &planWorkspace, &rowModes, &residentRows, &residentBlockTable}) {
        const auto dtype = (tensor == &reqIds || tensor == &lastReqIds) ? at::kLong : at::kInt;
        TORCH_CHECK(tensor->device() == reqIds.device() && tensor->is_contiguous() && tensor->scalar_type() == dtype,
                    "SparseKvPlan expects contiguous tensors on ", reqIds.device(), " with dtype ", dtype);
    }
    ACLNN_CMD(aclnnSparseKvPlan, reqIds, topkIndices, stablePrefixLens, visibleSeqLens, tokenToReq, activeRows,
              capacity, maxToken, blockSize, lastReqIds, slotToToken, lruSlots, currentSlots, missCount, missTokens,
              missSlots, planWorkspace, rowModes, residentRows, residentBlockTable);
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("sparse_kv_plan", &SparseKvPlan);
}
