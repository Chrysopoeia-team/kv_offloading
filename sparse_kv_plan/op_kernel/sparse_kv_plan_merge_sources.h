/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef SPARSE_KV_PLAN_MERGE_SOURCES_H
#define SPARSE_KV_PLAN_MERGE_SOURCES_H

#include <cstdint>

namespace sparse_plan::wide_pair {

constexpr uint32_t kMaxHardwareMergeSource = 4095U;
constexpr uint32_t kMergeRecordWords = 2U;
constexpr uint32_t kAlignedMergeSegment = kMaxHardwareMergeSource & ~3U;
constexpr uint32_t kMaxRecordsInTwoSegments = kAlignedMergeSegment + kMaxHardwareMergeSource;
static_assert(kAlignedMergeSegment * kMergeRecordWords * sizeof(uint32_t) % 32U == 0U);

__aicore__ inline uint32_t AppendMergeSegments(uint32_t offset, uint32_t length, uint32_t count,
                                               uint32_t (&offsets)[4], uint16_t (&lengths)[4])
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
