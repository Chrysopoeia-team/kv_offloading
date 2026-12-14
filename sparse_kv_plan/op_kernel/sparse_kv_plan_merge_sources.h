/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef SPARSE_KV_PLAN_MERGE_SOURCES_H
#define SPARSE_KV_PLAN_MERGE_SOURCES_H

#include <cstdint>

namespace sparse_plan
{

template <typename P>
__simt_callee__ __aicore__ inline uint32_t LowerBoundToken(P p, uint32_t n, int32_t token)
{
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1U);
        if (p[mid] < token) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Each sorted row may have trailing -1 padding, or leading padding for legacy callers.
// The common case needs only the endpoints. Intersect with [0, visible) before splitting.
template <typename P>
__simt_callee__ __aicore__ inline void VisibleTokenRange(P tokens, uint32_t count, int32_t visible, int32_t maxToken,
                                                         uint32_t& begin, uint32_t& end)
{
    const int32_t upper = visible < 0 ? 0 : (visible < maxToken ? visible : maxToken);
    begin = 0;
    end = count;
    if (count == 0U) {
        return;
    }
    if (tokens[count - 1U] < 0) {
        uint32_t left = 0, right = count;
        while (left < right) {
            const uint32_t mid = left + (right - left) / 2U;
            if (tokens[mid] >= 0) {
                left = mid + 1U;
            } else {
                right = mid;
            }
        }
        end = LowerBoundToken(tokens, left, upper);
    } else if (tokens[0] < 0 || tokens[count - 1U] >= upper) {
        begin = LowerBoundToken(tokens, count, 0);
        end = LowerBoundToken(tokens, count, upper);
    }
}

} // namespace sparse_plan

namespace sparse_plan::wide_pair
{

constexpr uint32_t kMaxHardwareMergeSource = 4095U;
constexpr uint32_t kMergeRecordWords = 2U;
constexpr uint32_t kAlignedMergeSegment = kMaxHardwareMergeSource & ~3U;
constexpr uint32_t kMaxRecordsInTwoSegments = kAlignedMergeSegment + kMaxHardwareMergeSource;
static_assert(kAlignedMergeSegment * kMergeRecordWords * sizeof(uint32_t) % 32U == 0U);

__aicore__ inline uint32_t AppendMergeSegments(uint32_t offset, uint32_t length, uint32_t count, uint32_t (&offsets)[4],
                                               uint16_t (&lengths)[4])
{
    while (length > kMaxHardwareMergeSource) {
        offsets[count] = offset;
        lengths[count++] = kAlignedMergeSegment;
        offset += kAlignedMergeSegment * kMergeRecordWords;
        length -= kAlignedMergeSegment;
    }
    offsets[count] = offset;
    lengths[count] = static_cast<uint16_t>(length);
    return count + 1U;
}

// Called for two nonempty, disjoint intermediate lists in the same merge bank.
// The caller's packet limit ensures that at most four segments are needed.
__aicore__ inline uint32_t PrepareFinalMergeSources(uint32_t (&offsets)[4], uint16_t (&lengths)[4])
{
    // 4095 is a 12-bit mask, so one comparison detects an oversize source.
    if ((lengths[0] | lengths[1]) <= kMaxHardwareMergeSource) {
        offsets[2] = offsets[3] = offsets[0];
        return 2U;
    }
    // Save the right list before the left list expands into its array entry.
    const uint32_t rightOffset = offsets[1];
    const uint32_t rightLength = lengths[1];
    const uint32_t leftCount = AppendMergeSegments(offsets[0], lengths[0], 0U, offsets, lengths);
    const uint32_t count = AppendMergeSegments(rightOffset, rightLength, leftCount, offsets, lengths);
    if (count == 3U) {
        offsets[3] = offsets[0];
        lengths[3] = 0U;
    }
    return count;
}

} // namespace sparse_plan::wide_pair
#endif
