/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef SPARSE_KV_PLAN_COMMON_H
#define SPARSE_KV_PLAN_COMMON_H
#include <climits>
#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/device_functions.h"
#include "sparse_kv_plan_tiling.h"
#include "sparse_kv_plan_merge_sources.h"

namespace sparse_plan
{
// Request buffers and unified-buffer layout.
using sparse_kv_plan_config::kPlanThreads;
using sparse_kv_plan_config::kBaselineBitmapTokens;
using sparse_kv_plan_config::kGroupControlWords;
using sparse_kv_plan_config::kLongContextLimit;
using sparse_kv_plan_config::kResidentBitmapLimit;
using sparse_kv_plan_config::kScanBankWords;
using sparse_kv_plan_config::kScanStorageWords;
using sparse_kv_plan_config::kTokensPerBitmapWord;
using sparse_kv_plan_config::kWarpSize;
constexpr uint32_t kWarpsPerBlock = kPlanThreads / kWarpSize;
static_assert(kWarpsPerBlock <= kWarpSize && (kWarpsPerBlock & (kWarpsPerBlock - 1U)) == 0U);
static_assert(kWarpsPerBlock <= kScanBankWords);

struct PlanBuffers {
    __gm__ int64_t *reqIds, *lastReqIds;
    __gm__ int32_t *topkIndices, *stablePrefixLens, *visibleSeqLens, *tokenToReq;
    __gm__ int32_t *slotToToken, *lruSlots, *currentSlots, *missCount, *missTokens, *missSlots;
    __gm__ int32_t *rowModes, *residentRows, *residentBlockTable;
    uint32_t topk, capacity;
    int32_t maxToken, blockSize;
    int64_t maxRequests;
};
enum RowMode : int32_t {
    kSingleRow = 0,
    kSharedLeader = 1,
    kSharedFollower = 2,
};
__simt_callee__ __aicore__ inline uint32_t ResidentPageCount(const PlanBuffers& buffers)
{
    const uint32_t blockSize = static_cast<uint32_t>(buffers.blockSize);
    if ((blockSize & (blockSize - 1U)) != 0U) {
        return buffers.capacity / blockSize;
    }
    uint32_t shift = 0U;
    for (uint32_t remaining = blockSize; remaining > 1U; remaining >>= 1U) {
        ++shift;
    }
    return buffers.capacity >> shift;
}

// Return the exclusive prefix of a per-lane count and broadcast the block total.
__simt_callee__ __aicore__ inline int32_t ExclusiveCountScan(__ubuf__ int32_t* warpTotals, int32_t value,
                                                             uint32_t thread, int32_t& total)
{
    uint32_t lane = thread % kWarpSize, warp = thread / kWarpSize;
    int32_t inclusive = value;
#pragma unroll
    for (uint32_t step = 1; step < kWarpSize; step <<= 1U) {
        int32_t prior = asc_shfl_up(inclusive, step, kWarpSize);
        if (lane >= step)
            inclusive += prior;
    }
    if (lane == kWarpSize - 1U)
        warpTotals[warp] = inclusive;
    asc_syncthreads();
    const int32_t base = lane < kWarpsPerBlock ? warpTotals[lane] : 0;
    int32_t sum = base;
#pragma unroll
    for (uint32_t step = 1; step < kWarpsPerBlock; step <<= 1U) {
        int32_t prior = asc_shfl_up(sum, step, kWarpSize);
        if (lane >= step)
            sum += prior;
    }
    total = asc_shfl(sum, kWarpsPerBlock - 1U, kWarpSize);
    return asc_shfl(sum - base, warp, kWarpSize) + inclusive - value;
}

// Word offsets in the UB control region shared by Scalar, SIMT, and SIMD.
enum GroupWord : uint32_t {
    kGroupStatus = 0,
    kUniqueCount = 1,
    kRecordsPerSource = 3,
    kMergeRecordCount = 4,
    kNeedsQueryPacking = 6,
    kRowSplit = 8,
    kPivotToken = 12,
    kActiveSourceCount = 28,
    kMergeOutputOffset = 30,
    kVictimScanEnd = 31,
    kEvictableSlots = 43,
    kHitSlots = 44,
    kMissingTokens = 45,
    kDescriptorTailCount = 46,
    kDescriptorCount = 47,
    kValidBegin = 48,
    kValidEnd = 56,
    kSourceRow = 64,
    kSourceLength = 72,
    kRowPacketOffset = 96,
};

constexpr int32_t kGroupRejected = 0;
constexpr int32_t kGroupReady = 1;
constexpr int32_t kGroupCommitted = 2;
constexpr uint32_t kInvalidUid = 65535U;
constexpr uint32_t kLruFlagsWordOffset = 12288U;
constexpr uint32_t kReclaimedSlotsWordOffset = 16384U;
constexpr uint32_t kSlotOwnerMask = UINT16_MAX;
constexpr uint32_t kOwnerRankShift = 16U;
constexpr uint32_t kPackedSlotIndexMask = 0x3FFFU;
constexpr uint32_t kResidentHitFlag = 0x4000U;
constexpr uint32_t kResidentInvalidFlag = 0x8000U;
constexpr uint32_t kPartitionInvalidFlag = 0x4000U;
constexpr uint32_t kMissOwnerFlag = 0x40000000U;

constexpr int32_t kNeedsReclaim = -2;
constexpr uint32_t kDefaultBitmapWords = kBaselineBitmapTokens / kTokensPerBitmapWord;
static_assert(2U * kDefaultBitmapWords + 4096U / 2U <= sparse_kv_plan_config::kTwoWayMergeWorkspaceWords);
static_assert(2U * kDefaultBitmapWords + 8192U / 2U <= sparse_kv_plan_config::kFourWayMergeWorkspaceWords);
// For the largest cache, the partition ends where the two reclaim buffers begin.
// The reclaim buffers are disjoint from the slot lookup that remains live.
static_assert(8192U + 8192U / 2U <= kLruFlagsWordOffset);
static_assert(kLruFlagsWordOffset + 8192U / 2U <= kReclaimedSlotsWordOffset);
static_assert(kReclaimedSlotsWordOffset + 8192U / 2U <= 2U * kDefaultBitmapWords);

} // namespace sparse_plan

// Two-AIV collaboration helpers and exchange protocol.
namespace sparse_plan::dual_aiv
{
// Both ranges must finish classifying the old cache before either commits writes.
// Each summary contains counts and one hit bit per position in the shared LRU order.
constexpr uint32_t kTopK = 2048U;
constexpr uint32_t kHeaderWords = 8U;
constexpr uint32_t kQueryMapOffset = kScanStorageWords + kGroupControlWords;

template <uint32_t Rows>
struct RangeLayout {
    static_assert(Rows >= 1U && Rows <= 4U);
    static constexpr uint32_t kSlots = Rows <= 2U ? 4096U : 8192U;
    static constexpr uint32_t kWordCount = kSlots / 32U;
    static constexpr uint32_t kSummaryWords = kHeaderWords + kWordCount;
    static constexpr uint32_t kUniqueOffset = kQueryMapOffset + kSlots / 2U;
    static constexpr uint32_t kMergeOffset = kUniqueOffset + kSlots;
    static constexpr uint32_t kLru = kMergeOffset + kSlots;
    static constexpr uint32_t kLocalSummary = kLru + kSlots / 2U;
    static constexpr uint32_t kPeerSummary = kLocalSummary + kSummaryWords;
    // The index dies after classification. Its region then holds the incoming
    // summary, partition, and prefix arrays.
    static constexpr uint32_t kLookupOffset = kPeerSummary;
    static constexpr uint32_t kPartition = kPeerSummary + kSummaryWords;
    static constexpr uint32_t kHitPrefix = kPartition + kSlots / 2U;
    static constexpr uint32_t kMissBits = kHitPrefix + kWordCount;
    static constexpr uint32_t kMissPrefix = kMissBits + kWordCount;
    static constexpr uint32_t kLruOutput = kMissPrefix + kWordCount;
    static constexpr uint32_t kWorkEnd = kMergeOffset + (Rows <= 2U
                                                             ? sparse_kv_plan_config::kTwoWayMergeWorkspaceWords
                                                             : sparse_kv_plan_config::kFourWayMergeWorkspaceWords);
    static_assert(kWordCount <= kPlanThreads);
    static_assert(kLruOutput + kSlots <= kWorkEnd);
    static_assert(2U * kSummaryWords + kHeaderWords <= kSlots / 2U);
    static constexpr uint32_t kStagedResidents = kWorkEnd - kSlots;
    static_assert(kLookupOffset < kStagedResidents);
};
// Every pair reserves the same aligned stride in the public workspace.
constexpr uint32_t kSummaryWords = RangeLayout<4U>::kSummaryWords;
static_assert(8U + 2U * kSummaryWords <= kTopK / 2U);
enum Header : uint32_t {
    UniqueCount,
    MissCount,
    BadLru
};

// On reset the visible token rank is also its assigned slot. Each AIV owns
// disjoint halves of all four outputs and of the new cache state.
__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void CommitColdSingleRow(const PlanBuffers buffers,
                                                                                  int64_t first, int64_t requestId,
                                                                                  uint32_t begin, uint32_t end,
                                                                                  bool upperRange)
{
    constexpr uint32_t slots = RangeLayout<1U>::kSlots;
    const uint32_t thread = threadIdx.x;
    const uint32_t count = end - begin;
    const uint32_t unused = slots - count;
    const int64_t queryBase = first * kTopK;
    const int64_t cacheBase = first * slots;
    const uint32_t queryOffset = upperRange ? kTopK / 2U : 0U;
    for (uint32_t i = queryOffset + thread; i < queryOffset + kTopK / 2U; i += kPlanThreads) {
        const int32_t token = i < count ? buffers.topkIndices[queryBase + begin + i] : -1;
        const int32_t slot = i < count ? static_cast<int32_t>(i) : -1;
        const int32_t current = i >= begin && i < end ? static_cast<int32_t>(i - begin) : -1;
        asc_stcg(buffers.missTokens + queryBase + i, token);
        asc_stcg(buffers.missSlots + queryBase + i, slot);
        asc_stcg(buffers.currentSlots + queryBase + i, current);
        asc_stcg(buffers.slotToToken + cacheBase + i, token);
        asc_stcg(buffers.slotToToken + cacheBase + kTopK + i, int32_t{-1});
    }
    const uint32_t orderOffset = upperRange ? slots / 2U : 0U;
    for (uint32_t i = orderOffset + thread; i < orderOffset + slots / 2U; i += kPlanThreads) {
        asc_stcg(buffers.lruSlots + cacheBase + i, static_cast<int32_t>(i < unused ? count + i : i - unused));
    }
    if (upperRange) {
        return;
    }
    const uint32_t pages = slots / static_cast<uint32_t>(buffers.blockSize);
    for (uint32_t page = thread; page < pages; page += kPlanThreads) {
        buffers.residentBlockTable[first * pages + page] = static_cast<int32_t>(first * pages + page);
    }
    if (thread == 0U) {
        buffers.missCount[first] = static_cast<int32_t>(count);
        buffers.residentRows[first] = first;
        buffers.lastReqIds[first] = requestId;
    }
    if (thread == 1U) {
        buffers.rowModes[first] = kSingleRow;
    }
}

// A single sorted row is already unique. Each AIV can take half by position.
__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void SliceSingleRow(__ubuf__ int32_t* scan,
                                                                             const __gm__ int32_t* query,
                                                                             bool upperRange)
{
    using Layout = RangeLayout<1U>;
    auto* control = scan + kScanStorageWords;
    const uint32_t lo = control[kValidBegin], hi = control[kValidEnd], mid = lo + (hi - lo) / 2U;
    const uint32_t begin = upperRange ? mid : lo, end = upperRange ? hi : mid;
    if (threadIdx.x == 0U) {
        control[kRowSplit] = mid;
        control[kUniqueCount] = end - begin;
    }
    auto* map = reinterpret_cast<__ubuf__ uint16_t*>(scan + kQueryMapOffset);
    auto* tokens = scan + Layout::kUniqueOffset;
    for (uint32_t i = threadIdx.x; i < end - begin; i += kPlanThreads) {
        map[begin + i] = static_cast<uint16_t>(i);
        tokens[i] = query[begin + i];
    }
}

template <uint32_t Rows>
__simt_callee__ __aicore__ inline void PackTokenRange(__ubuf__ int32_t* scan, const __gm__ int32_t* topk,
                                                      bool upperRange)
{
    using Layout = RangeLayout<Rows>;
    auto* control = scan + kScanStorageWords;
    auto* packet = scan + Layout::kMergeOffset;
    const uint32_t thread = threadIdx.x;
    if (thread == 0U) {
        int32_t midpoints[Rows];
        uint32_t count = 0U;
        for (uint32_t row = 0; row < Rows; ++row) {
            const uint32_t begin = control[kValidBegin + row], end = control[kValidEnd + row];
            if (begin < end) {
                const int32_t key = topk[row * kTopK + begin + (end - begin) / 2U];
                uint32_t pos = count++;
                while (pos > 0U && midpoints[pos - 1U] > key) {
                    midpoints[pos] = midpoints[pos - 1U];
                    --pos;
                }
                midpoints[pos] = key;
            }
        }
        control[kPivotToken] = count == 0U ? 0 : (midpoints[(count - 1U) / 2U] + midpoints[count / 2U]) / 2;
    }
    asc_syncthreads();
    if (thread < Rows) {
        const uint32_t begin = control[kValidBegin + thread], end = control[kValidEnd + thread];
        uint32_t lo = begin, hi = end;
        control[kRowSplit + thread] = lo + LowerBoundToken(topk + thread * kTopK + lo, hi - lo, control[kPivotToken]);
    }
    asc_syncthreads();
    if (thread == 0U) {
        uint32_t active = 0U, offset = 0U, total = 0U;
        for (uint32_t row = 0; row < Rows; ++row) {
            const uint32_t begin = control[upperRange ? kRowSplit + row : kValidBegin + row];
            const uint32_t end = control[upperRange ? kValidEnd + row : kRowSplit + row];
            const uint32_t length = end - begin;
            control[kRowPacketOffset + row] = offset;
            if (length != 0U) {
                control[kSourceRow + active] = offset;
                control[kSourceLength + active] = length;
                ++active;
            }
            total += length;
            offset += 2U * ((length + 3U) & ~3U);
        }
        control[kActiveSourceCount] = active;
        control[kMergeRecordCount] = total;
        control[kMergeOutputOffset] = offset;
    }
    asc_syncthreads();
    constexpr uint32_t lanes = kPlanThreads / (Rows == 3U ? 4U : Rows);
    const uint32_t row = thread / lanes;
    if (row >= Rows) {
        return;
    }
    const uint32_t begin = control[upperRange ? kRowSplit + row : kValidBegin + row];
    const uint32_t end = control[upperRange ? kValidEnd + row : kRowSplit + row];
    auto* dst = packet + control[kRowPacketOffset + row];
    auto* scores = reinterpret_cast<__ubuf__ float*>(dst);
    for (uint32_t pos = begin + thread % lanes; pos < end; pos += lanes) {
        const uint32_t qid = row * kTopK + pos, index = 2U * (pos - begin);
        scores[index] = -static_cast<float>(topk[qid]);
        dst[index + 1U] = static_cast<int32_t>(qid);
    }
}
// The same bucket footprint governs index construction and the optional DMA destination.
struct RangeIndexLayout {
    int32_t firstToken, lastToken;
    uint32_t firstBucket, buckets;
    bool fits;
};

template <uint32_t Rows>
__simt_callee__ __aicore__ inline RangeIndexLayout GetRangeIndexLayout(const __ubuf__ int32_t* tokens, uint32_t count)
{
    using Layout = RangeLayout<Rows>;
    const int32_t first = count == 0U ? 0 : tokens[0];
    const int32_t last = count == 0U ? -1 : tokens[count - 1U];
    const uint32_t firstBucket = static_cast<uint32_t>(first) >> 6U;
    const uint32_t buckets = count == 0U ? 0U : (static_cast<uint32_t>(last) >> 6U) - firstBucket + 1U;
    return {first, last, firstBucket, buckets, buckets + count <= Layout::kWorkEnd - Layout::kLookupOffset};
}

__simt_callee__ __aicore__ inline void InitializeRangeSummary(__ubuf__ int32_t* summary, uint32_t count, bool reset)
{
    const uint32_t field = threadIdx.x;
    if (field < kHeaderWords) {
        summary[field] = field == UniqueCount || (reset && field == MissCount) ? count : 0;
    }
}

// One packed pair of word heads per 64-token bucket. Each mask lives at its first UID.
template <uint32_t Rows>
__simt_callee__ __aicore__ inline void BuildRangeIndex(__ubuf__ int32_t* scan, uint32_t uniqueCount,
                                                       const RangeIndexLayout& index)
{
    using Layout = RangeLayout<Rows>;
    const uint32_t thread = threadIdx.x;
    const auto* uniqueTokens = scan + Layout::kUniqueOffset;
    auto* owners = scan + Layout::kMergeOffset;
    auto* heads = reinterpret_cast<__ubuf__ uint32_t*>(scan + Layout::kLookupOffset);
    auto* masks = heads + index.buckets;
    for (uint32_t uid = thread; uid < uniqueCount; uid += kPlanThreads)
        owners[uid] = -1;
    if (index.fits) {
        for (uint32_t b = thread; b < index.buckets; b += kPlanThreads)
            heads[b] = 0U;
        asc_syncthreads();
        for (uint32_t uid = thread; uid < uniqueCount; uid += kPlanThreads) {
            const uint32_t token = static_cast<uint32_t>(uniqueTokens[uid]);
            const uint32_t bucket = token >> 6U;
            if (uid != 0U && (static_cast<uint32_t>(uniqueTokens[uid - 1U]) >> 6U) == bucket)
                continue;
            uint32_t lower = 0U, upper = 0U, head0 = 0U, head1 = 0U;
            for (uint32_t i = uid; i < uniqueCount; ++i) {
                const uint32_t key = static_cast<uint32_t>(uniqueTokens[i]);
                if ((key >> 6U) != bucket)
                    break;
                const uint32_t bit = 1U << (key & 31U);
                if (key & 32U) {
                    if (upper == 0U)
                        head1 = i + 1U;
                    upper |= bit;
                } else {
                    if (lower == 0U)
                        head0 = i + 1U;
                    lower |= bit;
                }
            }
            if (head0 != 0U)
                masks[head0 - 1U] = lower;
            if (head1 != 0U)
                masks[head1 - 1U] = upper;
            heads[bucket - index.firstBucket] = head0 | (head1 << 16U);
        }
    }
    asc_syncthreads();
}

template <uint32_t Rows, typename ResidentPtr>
__simt_callee__ __aicore__ inline void ScanRangeResidents(__ubuf__ int32_t* scan, ResidentPtr resident,
                                                          const __gm__ int32_t* lru, int32_t stable,
                                                          uint32_t uniqueCount, const RangeIndexLayout& index)
{
    using Layout = RangeLayout<Rows>;
    const uint32_t thread = threadIdx.x;
    const auto* uniqueTokens = scan + Layout::kUniqueOffset;
    auto* owners = scan + Layout::kMergeOffset;
    auto* lruEntries = reinterpret_cast<__ubuf__ uint16_t*>(scan + Layout::kLru);
    auto* summary = scan + Layout::kLocalSummary;
    auto* hits = reinterpret_cast<__ubuf__ uint32_t*>(summary + kHeaderWords);
    const auto* heads = reinterpret_cast<const __ubuf__ uint32_t*>(scan + Layout::kLookupOffset);
    const auto* masks = heads + index.buckets;
    for (uint32_t base = 0; base < Layout::kSlots; base += kPlanThreads) {
        const uint32_t order = base + thread;
        const int32_t slot = lru[order];
        uint32_t uid = uniqueCount;
        uint16_t entry = 0U;
        if (slot < 0 || static_cast<uint32_t>(slot) >= Layout::kSlots) {
            asc_atomic_max(summary + BadLru, 1);
        } else {
            const int32_t token = resident[slot];
            entry = static_cast<uint16_t>(slot | (token >= stable ? 0x4000U : 0U));
            if (token >= index.firstToken && token <= index.lastToken && token < stable) {
                if (index.fits) {
                    const uint32_t key = static_cast<uint32_t>(token);
                    const uint32_t pair = heads[(key >> 6U) - index.firstBucket];
                    const uint32_t head = (pair >> (key & 32U ? 16U : 0U)) & 65535U;
                    if (head != 0U) {
                        const uint32_t mask = masks[head - 1U], bit = 1U << (key & 31U);
                        if (mask & bit)
                            uid = head - 1U + __popc(mask & (bit - 1U));
                    }
                } else {
                    const uint32_t pos = LowerBoundToken(uniqueTokens, uniqueCount, token);
                    if (pos < uniqueCount && uniqueTokens[pos] == token)
                        uid = pos;
                }
            }
            if (uid < uniqueCount)
                asc_atomic_max(owners + uid, static_cast<int32_t>((order << 16U) | slot));
        }
        lruEntries[order] = entry;
        const uint32_t votes = asc_ballot(uid < uniqueCount);
        if ((thread & 31U) == 0U)
            hits[order >> 5U] = votes;
    }
    asc_syncthreads(); // no more index reads before reusing its region
    auto* missBits = reinterpret_cast<__ubuf__ uint32_t*>(scan + Layout::kMissBits);
    auto* missPrefix = scan + Layout::kMissPrefix;
    for (uint32_t base = 0; base < uniqueCount; base += kPlanThreads) {
        const uint32_t uid = base + thread;
        const uint32_t votes = asc_ballot(uid < uniqueCount && owners[uid] < 0);
        if ((thread & 31U) == 0U && uid < uniqueCount)
            missBits[uid >> 5U] = votes;
    }
    asc_syncthreads();
    const uint32_t words = (uniqueCount + 31U) / 32U;

    int32_t total = 0;
    const int32_t rank = ExclusiveCountScan(scan, thread < words ? __popc(missBits[thread]) : 0, thread, total);
    if (thread < words)
        missPrefix[thread] = rank;
    if (thread == 0U)
        summary[MissCount] = total;
}

template <uint32_t Rows>
__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void PrepareStagedRangeIndex(__ubuf__ int32_t* scan)
{
    using Layout = RangeLayout<Rows>;
    const uint32_t count = scan[kScanStorageWords + kUniqueCount];
    InitializeRangeSummary(scan + Layout::kLocalSummary, count, false);
    BuildRangeIndex<Rows>(scan, count, GetRangeIndexLayout<Rows>(scan + Layout::kUniqueOffset, count));
}

template <uint32_t Rows>
__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void ClassifyStagedResidents(__ubuf__ int32_t* scan,
                                                                                      const __gm__ int32_t* lru,
                                                                                      int32_t stable)
{
    using Layout = RangeLayout<Rows>;
    const uint32_t count = scan[kScanStorageWords + kUniqueCount];
    ScanRangeResidents<Rows>(scan, scan + Layout::kStagedResidents, lru, stable, count,
                             GetRangeIndexLayout<Rows>(scan + Layout::kUniqueOffset, count));
}

template <uint32_t Rows>
__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void ClassifyResidentsFromGm(__ubuf__ int32_t* scan,
                                                                                      const __gm__ int32_t* resident,
                                                                                      const __gm__ int32_t* lru,
                                                                                      int32_t stable, bool reset)
{
    using Layout = RangeLayout<Rows>;
    const uint32_t count = scan[kScanStorageWords + kUniqueCount];
    InitializeRangeSummary(scan + Layout::kLocalSummary, count, reset);
    if (reset) {
        return;
    }
    const auto index = GetRangeIndexLayout<Rows>(scan + Layout::kUniqueOffset, count);
    BuildRangeIndex<Rows>(scan, count, index);
    ScanRangeResidents<Rows>(scan, resident, lru, stable, count, index);
}

template <uint32_t Rows>
__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void CommitRange(__ubuf__ int32_t* scan, int64_t first,
                                                                          bool upperRange, bool reset, int64_t reqId,
                                                                          PlanBuffers buffers)
{
    using Layout = RangeLayout<Rows>;
    const uint32_t thread = threadIdx.x;
    auto* control = scan + kScanStorageWords;
    const auto* local = scan + Layout::kLocalSummary;
    const auto* peer = scan + Layout::kPeerSummary;
    const uint32_t uniqueCount = local[UniqueCount], allUnique = uniqueCount + peer[UniqueCount];
    const uint32_t misses = local[MissCount] + peer[MissCount];
    if (local[BadLru] || peer[BadLru] || allUnique > Layout::kSlots) {
        if (thread == 0U)
            control[kGroupStatus] = kGroupRejected;
        return;
    }
    const uint32_t offset = upperRange ? peer[MissCount] : 0U;
    auto* uniqueTokens = scan + Layout::kUniqueOffset;
    auto* owners = scan + Layout::kMergeOffset;
    auto* victimSlots = reinterpret_cast<__ubuf__ uint16_t*>(scan + Layout::kPartition);
    auto* lruOutput = scan + Layout::kLruOutput;
    const int64_t cacheBase = first * Layout::kSlots;
    const int64_t queryBase = first * kTopK;
    uint32_t evicts = Layout::kSlots;
    if (!reset) {
        const auto* localBits = reinterpret_cast<const __ubuf__ uint32_t*>(local + kHeaderWords);
        const auto* peerBits = reinterpret_cast<const __ubuf__ uint32_t*>(peer + kHeaderWords);
        auto* hitPrefix = scan + Layout::kHitPrefix;

        int32_t hits = 0;
        const int32_t prefix = ExclusiveCountScan(
            scan, thread < Layout::kWordCount ? __popc(localBits[thread] | peerBits[thread]) : 0, thread, hits);
        evicts -= static_cast<uint32_t>(hits);
        if (misses > evicts) {
            if (thread == 0U)
                control[kGroupStatus] = kNeedsReclaim;
            return;
        }
        const uint32_t end = offset + local[MissCount];
        if (thread < Layout::kWordCount) {
            hitPrefix[thread] = prefix;
            if (!upperRange && end != 0U) {
                // Prefix is exclusive. Exactly one word contains victim rank end - 1.
                const uint32_t before = 32U * thread - static_cast<uint32_t>(prefix);
                const uint32_t after = before + 32U - __popc(localBits[thread] | peerBits[thread]);
                if (before < end && end <= after)
                    control[kVictimScanEnd] = 32U * (thread + 1U);
            }
        }
        asc_syncthreads();
        const auto* lruEntries = reinterpret_cast<const __ubuf__ uint16_t*>(scan + Layout::kLru);
        const uint32_t unused = evicts - misses;
        const uint32_t orderLimit = upperRange ? Layout::kSlots
                                               : (end == 0U ? 0U : static_cast<uint32_t>(control[kVictimScanEnd]));
        for (uint32_t order = thread; order < orderLimit; order += kPlanThreads) {
            const uint32_t word = order >> 5U, bit = 1U << (order & 31U);
            const uint32_t mask = localBits[word] | peerBits[word];
            const uint32_t before = hitPrefix[word] + __popc(mask & (bit - 1U));
            const uint32_t entry = lruEntries[order], slot = entry & 0x3FFFU;

            if (mask & bit) {
                if (upperRange)
                    lruOutput[evicts + before] = static_cast<int32_t>(slot);
                continue;
            }
            const uint32_t rank = order - before;
            if (rank >= offset && rank < end)
                victimSlots[rank] = static_cast<uint16_t>(slot);
            if (upperRange) {
                // Retain stable LRU order within unused slots, allocated slots and hits.
                const uint32_t finalOrder = rank < misses ? unused + rank : rank - misses;
                lruOutput[finalOrder] = static_cast<int32_t>(slot);
                if (rank >= misses && (entry & 0x4000U))
                    asc_stcg(buffers.slotToToken + cacheBase + slot, int32_t{-1});
            }
        }
        asc_syncthreads();
    }
    const auto* missBits = reinterpret_cast<const __ubuf__ uint32_t*>(scan + Layout::kMissBits);
    const auto* missPrefix = scan + Layout::kMissPrefix;
    for (uint32_t uid = thread; uid < uniqueCount; uid += kPlanThreads) {
        if (!reset && owners[uid] >= 0)
            continue;
        uint32_t rank = offset + uid;
        if (!reset) {
            const uint32_t word = uid >> 5U, before = (1U << (uid & 31U)) - 1U;
            rank = offset + missPrefix[word] + __popc(missBits[word] & before);
        }
        const uint32_t slot = reset ? rank : victimSlots[rank];
        if (!reset)
            owners[uid] = static_cast<int32_t>(slot);
        // Each rank and its assigned physical slot belongs to exactly one shard.
        asc_stcg(buffers.slotToToken + cacheBase + slot, uniqueTokens[uid]);
        asc_stcg(buffers.missTokens + queryBase + rank, uniqueTokens[uid]);
        asc_stcg(buffers.missSlots + queryBase + rank, static_cast<int32_t>(slot));
    }
    if (!upperRange && reset) {
        for (uint32_t slot = allUnique + thread; slot < Layout::kSlots; slot += kPlanThreads)
            asc_stcg(buffers.slotToToken + cacheBase + slot, int32_t{-1});
    }
    asc_syncthreads();
    const auto* map = reinterpret_cast<const __ubuf__ uint16_t*>(scan + kQueryMapOffset);
    constexpr uint32_t lanes = kPlanThreads / (Rows == 3U ? 4U : Rows);
    const uint32_t row = thread / lanes, lane = thread % lanes;
    if (row < Rows) {
        const uint32_t lo = control[kValidBegin + row], hi = control[kValidEnd + row], cut = control[kRowSplit + row];
        auto* rowCurrent = buffers.currentSlots + queryBase + row * kTopK;
        auto* rowMap = map + row * kTopK;
        for (uint32_t pos = (upperRange ? cut : lo) + lane; pos < (upperRange ? hi : cut); pos += lanes) {
            const uint32_t uid = rowMap[pos];
            const int32_t slot = reset ? static_cast<int32_t>(offset + uid) : owners[uid] & 0xFFFF;
            asc_stcg(rowCurrent + pos, slot);
        }
        if (!upperRange) {
            for (uint32_t pos = lane; pos < lo; pos += lanes)
                asc_stcg(rowCurrent + pos, int32_t{-1});
            for (uint32_t pos = hi + lane; pos < kTopK; pos += lanes)
                asc_stcg(rowCurrent + pos, int32_t{-1});
        }
    }
    if (upperRange && reset) {
        const uint32_t unused = Layout::kSlots - misses;
        for (uint32_t order = Layout::kSlots / 2U + thread; order < Layout::kSlots; order += kPlanThreads)
            lruOutput[order] = static_cast<int32_t>(order < unused ? misses + order : order - unused);
    }
    if (upperRange) {
        if (thread == 0U)
            control[kGroupStatus] = kGroupCommitted;
        return;
    }
    if (reset) {
        const uint32_t unused = Layout::kSlots - misses;
        const uint32_t endOrder = Layout::kSlots / 2U;
        for (uint32_t order = thread; order < endOrder; order += kPlanThreads)
            lruOutput[order] = static_cast<int32_t>(order < unused ? misses + order : order - unused);
    }
    for (uint32_t i = thread; i < Rows * kTopK - misses; i += kPlanThreads)
        uniqueTokens[i] = -1;
    const uint32_t pages = Layout::kSlots / static_cast<uint32_t>(buffers.blockSize);
    for (uint32_t r = 0; r < Rows; ++r) {
        const int64_t rowIndex = first + r;
        for (uint32_t p = thread; p < pages; p += kPlanThreads)
            buffers.residentBlockTable[rowIndex * pages + p] = static_cast<int32_t>(first * pages + p);
        if (thread == 0U) {
            const int32_t left = static_cast<int32_t>(misses) - static_cast<int32_t>(r * kTopK);
            buffers.missCount[rowIndex] = left <= 0 ? 0 : left < kTopK ? left : kTopK;
            buffers.residentRows[rowIndex] = first;
        }
        if (thread == 1U)
            buffers.rowModes[rowIndex] = Rows == 1U ? kSingleRow : (r == 0U ? kSharedLeader : kSharedFollower);
    }
    if (thread == 0U) {
        buffers.lastReqIds[first] = reqId;
        control[kDescriptorTailCount] = Rows * kTopK - misses;
        control[kDescriptorCount] = misses;
        control[kGroupStatus] = kGroupCommitted;
    }
    asc_syncthreads();
}
template <AscendC::HardEvent Event>
__aicore__ inline void Fence(AscendC::TPipe& pipe)
{
    auto id = pipe.AllocEventID<Event>();
    AscendC::SetFlag<Event>(id);
    AscendC::WaitFlag<Event>(id);
    pipe.ReleaseEventID<Event>(id);
}

__aicore__ inline void WriteWords(AscendC::TPipe& pipe, __gm__ int32_t* dst, AscendC::LocalTensor<int32_t> src,
                                  uint32_t count)
{
    AscendC::GlobalTensor<int32_t> global;
    global.SetGlobalBuffer(dst, count);
    Fence<AscendC::HardEvent::V_MTE3>(pipe);
    AscendC::DataCopy(global, src, count);
    Fence<AscendC::HardEvent::MTE3_S>(pipe);
}

__aicore__ inline void ReadWords(AscendC::TPipe& pipe, AscendC::LocalTensor<int32_t> dst, __gm__ int32_t* src,
                                 uint32_t count)
{
    AscendC::GlobalTensor<int32_t> global;
    global.SetGlobalBuffer(src, count);
    AscendC::DataCopy(dst, global, count);
    Fence<AscendC::HardEvent::MTE2_V>(pipe);
    Fence<AscendC::HardEvent::MTE2_S>(pipe);
}

} // namespace sparse_plan::dual_aiv

#endif // SPARSE_KV_PLAN_COMMON_H
