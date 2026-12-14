/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef SPARSE_KV_PLAN_TILING_H
#define SPARSE_KV_PLAN_TILING_H

#include <climits>
#include <cstdint>

namespace sparse_kv_plan_config
{

constexpr uint32_t kPlanThreads = 512U;
constexpr uint32_t kPlanTopK = 2048U;
constexpr uint32_t kWorkspaceWordsPerRow = kPlanTopK / 2U;
constexpr uint32_t kWarpSize = 32U;
constexpr uint32_t kScanBankWords = 32U;
// Keep the established aligned offset of the group control and merge buffers.
constexpr uint32_t kScanStorageWords = 2U * kScanBankWords + 8U;
constexpr uint32_t kGroupControlWords = 128U;
constexpr uint32_t kTwoWayMergeWorkspaceWords = 24576U;
constexpr uint32_t kFourWayMergeWorkspaceWords = 32768U;
constexpr int32_t kBaselineBitmapTokens = 358400;
constexpr int32_t kResidentBitmapLimit = 512 * 1024;
constexpr int32_t kLongContextLimit = 1024 * 1024;
constexpr uint32_t kTokensPerBitmapWord = 32U;

static_assert(kPlanThreads % kWarpSize == 0U);
static_assert(kScanStorageWords * sizeof(int32_t) % 32U == 0U);

} // namespace sparse_kv_plan_config

// Shared byte layout for CANN runtime tiling and the device kernel.
struct SparseKvPlanTiling {
    int64_t maxRows;
    int64_t topk;
    int64_t capacity;
    int64_t maxToken;
    int64_t maxRequests;
    int32_t blockSize;
    uint32_t localMemoryBytes;
};
static_assert(sizeof(SparseKvPlanTiling) == 48, "Sparse KV Plan tiling layout");

namespace sparse_kv_plan_config
{

// Shape inference may see unknown dimensions. Execution always requires concrete sizes.
inline bool IsSupportedShape(int64_t requests, int64_t rows, int64_t columns, int64_t capacity, int64_t maxToken,
                             int64_t blockSize)
{
    if ((requests != -1 && requests <= 0) || (rows != -1 && rows <= 0) || (columns != -1 && columns != kPlanTopK) ||
        maxToken <= 0 || maxToken > kLongContextLimit || (capacity != 4096 && capacity != 8192 && capacity != 16384) ||
        blockSize <= 0 || capacity % blockSize != 0) {
        return false;
    }
    // Page numbers and active_rows are int32. This bound also protects shape products.
    const int64_t maxRows = INT32_MAX / (capacity / blockSize);
    if (rows > maxRows || requests > maxRows) {
        return false;
    }
    if (requests == -1 || rows == -1) {
        return true;
    }
    const int64_t width = rows / requests;
    const int64_t required = width <= 2 ? 4096 : (width <= 4 ? 8192 : 16384);
    return rows % requests == 0 && width >= 1 && width <= 8 && capacity == required;
}

inline bool MakeJointTiling(int64_t maxRequests, int64_t maxRows, int64_t capacity, int64_t maxToken, int32_t blockSize,
                            uint32_t aivCount, SparseKvPlanTiling& tiling, uint64_t& workspaceInt32, uint32_t& blockDim)
{
    if (aivCount == 0 || maxRequests <= 0 || maxRows <= 0 ||
        !IsSupportedShape(maxRequests, maxRows, kPlanTopK, capacity, maxToken, blockSize)) {
        return false;
    }
    const int64_t rowsPerRequest = maxRows / maxRequests;
    const bool wide = rowsPerRequest > 4;

    // All cooperating blocks must reach SyncAll in the same launch wave.
    uint32_t blocksPerRequest = 1U;
    if (rowsPerRequest > 1 && maxRequests <= aivCount / 4U) {
        blocksPerRequest = 4U;
    } else if (maxRequests <= aivCount / 2U) {
        blocksPerRequest = 2U;
    }
    // When requests outnumber the AIVs, each block advances by the launch grid.
    blockDim = maxRequests > aivCount ? aivCount : static_cast<uint32_t>(maxRequests) * blocksPerRequest;

    const uint64_t residentCapacity = static_cast<uint64_t>(capacity);
    uint64_t reusableWords = rowsPerRequest >= 3 ? kFourWayMergeWorkspaceWords : kTwoWayMergeWorkspaceWords;
    if (maxToken > kBaselineBitmapTokens && maxToken <= kResidentBitmapLimit) {
        // Use the shared workspace for the bitmap, first UID per word, and
        // packed resident lookup. Grow only when that layout needs more space.
        const uint64_t bitmapWords = (maxToken + kTokensPerBitmapWord - 1U) / kTokensPerBitmapWord;
        const uint64_t lookupWords = 2U * bitmapWords + residentCapacity / 2U;
        if (lookupWords > reusableWords) {
            reusableWords = lookupWords;
        }
    }
    // Wide groups reuse the owner and partition buffers across merge and allocation.
    if (wide) {
        reusableWords = residentCapacity + residentCapacity / 2U;
    }
    uint64_t scratchWords = kScanStorageWords + kGroupControlWords + residentCapacity / 2U + residentCapacity +
                            reusableWords;
    // The four ranges share the same UB layout as the wide Plan. It also covers
    // the full 8192-record, single-level merge when all tokens land on one AIV.
    if (!wide && blocksPerRequest == 4U) {
        scratchWords = kScanStorageWords + kGroupControlWords + 3U * 16384U;
    }
    constexpr uint64_t ubAlignment = 32U;
    const uint32_t dynamicUb = static_cast<uint32_t>((scratchWords * sizeof(int32_t) + ubAlignment - 1U) &
                                                     ~(ubAlignment - 1U));
    tiling = {maxRows, kPlanTopK, capacity, maxToken, maxRequests, blockSize, dynamicUb};
    // The public workspace tensor retains its shape and per-row error flags.
    workspaceInt32 = static_cast<uint64_t>(maxRows) * kWorkspaceWordsPerRow;
    return true;
}

} // namespace sparse_kv_plan_config

#endif
