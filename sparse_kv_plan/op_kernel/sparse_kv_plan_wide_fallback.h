// SPDX-License-Identifier: Apache-2.0
#ifndef SPARSE_KV_PLAN_WIDE_FALLBACK_H
#define SPARSE_KV_PLAN_WIDE_FALLBACK_H

namespace sparse_plan {
// During lookup the adjacent unique-token and owner arrays form a 128 KiB bitmap.
// The partition stores one 16-bit starting UID per 64 tokens (32 KiB at 1M).
// Allocation reuses all three arrays after the last bitmap reader finishes.
constexpr uint32_t kWideCapacity = 16384U;
constexpr uint32_t kWideTopK = 2048U;
constexpr uint32_t kPublishToken = 1U << 15U;
constexpr uint32_t kDecisionsPerLane = kWideCapacity / kPlanThreads;
static_assert(2U * kWideCapacity * kTokensPerBitmapWord == kLongContextLimit);
static_assert(kWideCapacity < kPublishToken && kDecisionsPerLane == 32U);

__simt_callee__ __aicore__ inline uint32_t WideTokenUid(const __ubuf__ uint32_t *bitmap,
                                                        const __ubuf__ uint16_t *pairBase, uint32_t token)
{
    const uint32_t word = token / kTokensPerBitmapWord;
    const uint32_t bit = 1U << (token % kTokensPerBitmapWord);
    const uint32_t mask = bitmap[word];
    if ((mask & bit) == 0U) {
        return kInvalidUid;
    }
    const uint32_t preceding = (word & 1U) ? __popc(bitmap[word - 1U]) : 0U;
    return pairBase[word / 2U] + preceding + __popc(mask & (bit - 1U));
}

__simt_callee__ __aicore__ inline uint32_t RankWideBitmap(__ubuf__ int32_t *scan, const __ubuf__ uint32_t *bitmap,
                                                          __ubuf__ uint16_t *pairBase, uint32_t pairs)
{
    const uint32_t stride = ((pairs + kPlanThreads - 1U) / kPlanThreads) | 1U;
    const uint32_t begin = stride * threadIdx.x;
    const uint32_t end = begin + stride < pairs ? begin + stride : pairs;
    int32_t count = 0, total = 0;
    for (uint32_t i = begin; i < end; ++i) {
        count += __popc(bitmap[2U * i]) + __popc(bitmap[2U * i + 1U]);
    }
    uint32_t uid = ExclusiveCountScan(scan, count, threadIdx.x, total);
    for (uint32_t i = begin; i < end; ++i) {
        pairBase[i] = uid;
        uid += __popc(bitmap[2U * i]) + __popc(bitmap[2U * i + 1U]);
    }
    asc_syncthreads();
    return total;
}

__simt_callee__ __aicore__ inline void ClassifyWideResidents(const __gm__ int32_t *resident, int32_t stable,
                                                             const __ubuf__ uint32_t *bitmap, __ubuf__ uint16_t *lookup)
{
    // Keep this lane's answers private until every lane has finished reading
    // the UID directory. The same UB then holds flags indexed by physical slot.
    uint16_t flags[kDecisionsPerLane];
#pragma unroll
    for (uint32_t i = 0; i < kDecisionsPerLane; ++i) {
        const int32_t token = resident[i * kPlanThreads + threadIdx.x];
        uint32_t flag = token >= stable ? kResidentInvalidFlag : 0U;
        if (token >= 0 && token < stable) {
            const uint32_t uid = WideTokenUid(bitmap, lookup, static_cast<uint32_t>(token));
            if (uid != kInvalidUid) {
                flag = kResidentHitFlag | uid;
            }
        }
        flags[i] = flag;
    }
    asc_syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < kDecisionsPerLane; ++i) {
        lookup[i * kPlanThreads + threadIdx.x] = flags[i];
    }
}

__simt_callee__ __aicore__ inline uint32_t BuildWideIndex(const PlanBuffers &b, int64_t first, uint32_t rows,
                                                          __ubuf__ int32_t *scan, const __ubuf__ int32_t *ctrl,
                                                          __ubuf__ int32_t *unique, __ubuf__ uint16_t *queryToUid,
                                                          __ubuf__ uint16_t *partition, bool reset)
{
    const auto *query = b.topkIndices + first * kWideTopK;
    auto *bitmap = reinterpret_cast<__ubuf__ uint32_t *>(unique);
    const uint32_t pairs = (static_cast<uint32_t>(b.maxToken) + 63U) / 64U;
    for (uint32_t word = threadIdx.x; word < 2U * pairs; word += kPlanThreads) {
        bitmap[word] = 0U;
    }
    asc_syncthreads();
    for (uint32_t i = threadIdx.x; i < rows * kWideTopK; i += kPlanThreads) {
        const uint32_t row = i / kWideTopK, col = i % kWideTopK;
        if (col >= static_cast<uint32_t>(ctrl[kValidBegin + row]) &&
            col < static_cast<uint32_t>(ctrl[kValidEnd + row])) {
            const uint32_t token = query[i];
            const uint32_t bit = 1U << (token % kTokensPerBitmapWord);
            const uint32_t old = asc_atomic_or(bitmap + token / kTokensPerBitmapWord, bit);
            queryToUid[i] = (old & bit) == 0U ? kPublishToken : 0U;
        }
    }
    asc_syncthreads();
    const uint32_t used = RankWideBitmap(scan, bitmap, partition, pairs);
    for (uint32_t i = threadIdx.x; i < rows * kWideTopK; i += kPlanThreads) {
        if (queryToUid[i] != kInvalidUid) {
            queryToUid[i] |= WideTokenUid(bitmap, partition, static_cast<uint32_t>(query[i]));
        }
    }
    if (!reset) {
        int32_t stable = b.maxToken;
        for (uint32_t row = 0; row < rows; ++row) {
            const int32_t limit = b.stablePrefixLens[first + row];
            if (limit < stable) {
                stable = limit;
            }
        }
        ClassifyWideResidents(b.slotToToken + first * kWideCapacity, stable < 0 ? 0 : stable, bitmap, partition);
    }
    asc_syncthreads(); // All bitmap reads finish before materializing unique tokens in its storage.
    for (uint32_t i = threadIdx.x; i < rows * kWideTopK; i += kPlanThreads) {
        const uint32_t entry = queryToUid[i];
        if (entry != kInvalidUid && (entry & kPublishToken) != 0U) {
            const uint32_t uid = entry ^ kPublishToken;
            unique[uid] = query[i];
            queryToUid[i] = uid;
        }
    }
    asc_syncthreads();
    return used;
}

// Each warp owns consecutive LRU positions. Each lane records 32 decisions in
// a register, allowing the lookup array to become the partition without a GM spill.
__simt_callee__ __aicore__ inline uint32_t WideWarpBase(__ubuf__ int32_t *scan, uint32_t bits, int32_t &total)
{
    const int32_t prefix = ExclusiveCountScan(scan, __popc(bits), threadIdx.x, total);
    const uint32_t warpBase = asc_shfl(prefix, 0, kWarpSize);
    asc_syncthreads(); // A subsequent block scan may reuse the same warp totals.
    return warpBase;
}

__simt_callee__ __aicore__ inline uint32_t WideLaneRank(bool selected, uint32_t lane, uint32_t &next)
{
    const uint32_t votes = asc_ballot(selected);
    const uint32_t rank = next + __popc(votes & ((1U << lane) - 1U));
    next += __popc(votes);
    return rank;
}

__simt_callee__ __aicore__ inline void AllocateWideSlots(const PlanBuffers &b, int64_t first, uint32_t used,
                                                         __ubuf__ int32_t *scan, __ubuf__ int32_t *ctrl,
                                                         __ubuf__ int32_t *owner, __ubuf__ uint16_t *partition)
{
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint32_t begin = (threadIdx.x / kWarpSize) * (kWideCapacity / kWarpsPerBlock) + lane;
    const auto *lru = b.lruSlots + first * b.capacity;
    for (uint32_t uid = threadIdx.x; uid < used; uid += kPlanThreads) {
        owner[uid] = -1;
    }
    asc_syncthreads();
    // Preserve old-LRU decisions before the physical lookup becomes the new partition.
    uint32_t evictBits = 0, invalidBits = 0;
    for (uint32_t step = 0; step < kDecisionsPerLane; ++step) {
        const uint32_t order = begin + step * kWarpSize;
        const uint32_t slot = static_cast<uint32_t>(lru[order]);
        if (slot >= kWideCapacity) {
            asc_atomic_min(ctrl + kGroupStatus, kGroupRejected);
            continue;
        }
        const uint32_t flag = partition[slot];
        if (flag & kResidentHitFlag) {
            asc_atomic_max(owner + (flag & kPackedSlotIndexMask),
                           static_cast<int32_t>((order << kOwnerRankShift) | slot));
        } else {
            evictBits |= 1U << step;
            if (flag & kResidentInvalidFlag) {
                invalidBits |= 1U << step;
            }
        }
    }
    asc_syncthreads();
    if (ctrl[kGroupStatus] != kGroupReady) {
        return;
    }
    uint32_t missBits = 0;
    for (uint32_t step = 0; step < kDecisionsPerLane; ++step) {
        const uint32_t uid = begin + step * kWarpSize;
        if (uid < used && owner[uid] < 0) {
            missBits |= 1U << step;
        }
    }
    int32_t evicts = 0, misses = 0;
    uint32_t nextEvict = WideWarpBase(scan, evictBits, evicts);
    uint32_t nextMiss = WideWarpBase(scan, missBits, misses);
    const uint32_t shortage = misses > evicts ? misses - evicts : 0;
    uint32_t duplicateBits = 0, nextDuplicate = 0;
    if (shortage != 0U) {
        for (uint32_t step = 0; step < kDecisionsPerLane; ++step) {
            const uint32_t slot = lru[begin + step * kWarpSize];
            const uint32_t flag = partition[slot];
            if ((flag & kResidentHitFlag) && (owner[flag & kPackedSlotIndexMask] & kSlotOwnerMask) != slot) {
                duplicateBits |= 1U << step;
            }
        }
        int32_t duplicates = 0;
        nextDuplicate = WideWarpBase(scan, duplicateBits, duplicates);
    }
    for (uint32_t step = 0; step < kDecisionsPerLane; ++step) {
        const uint32_t order = begin + step * kWarpSize, slot = lru[order];
        const uint32_t bit = 1U << step;
        const uint32_t evictRank = WideLaneRank(evictBits & bit, lane, nextEvict);
        uint32_t duplicateRank = 0;
        if (shortage != 0U) {
            duplicateRank = WideLaneRank(duplicateBits & bit, lane, nextDuplicate);
        }
        if (evictBits & bit) {
            partition[evictRank] = slot | ((invalidBits & bit) ? kPartitionInvalidFlag : 0U);
        } else if ((duplicateBits & bit) && duplicateRank < shortage) {
            partition[evicts + duplicateRank] = slot;
        } else {
            const uint32_t reclaimed = duplicateRank < shortage ? duplicateRank : shortage;
            partition[kWideCapacity - 1U - (order - evictRank - reclaimed)] = slot;
        }
    }
    asc_syncthreads();
    for (uint32_t step = 0; step < kDecisionsPerLane; ++step) {
        const uint32_t uid = begin + step * kWarpSize;
        const bool missing = (missBits & (1U << step)) != 0U;
        const uint32_t rank = WideLaneRank(missing, lane, nextMiss);
        if (missing) {
            owner[uid] = kMissOwnerFlag | (rank << kOwnerRankShift) | (partition[rank] & kPackedSlotIndexMask);
        }
    }
    if (threadIdx.x == 0U) {
        ctrl[kEvictableSlots] = evicts + shortage;
        ctrl[kMissingTokens] = misses;
    }
    asc_syncthreads();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void PlanWideGroupVf(PlanBuffers b, int64_t first, int64_t end,
                                                                              __ubuf__ int32_t *scan,
                                                                              __ubuf__ int32_t *ctrl,
                                                                              __ubuf__ int32_t *data)
{
    auto *map = reinterpret_cast<__ubuf__ uint16_t *>(data);
    auto *unique = data + b.capacity / 2U;
    auto *owner = unique + b.capacity;
    auto *partition = reinterpret_cast<__ubuf__ uint16_t *>(owner + b.capacity);
    const bool reset = b.rowModes[first] != kSharedLeader || b.lastReqIds[first] != b.reqIds[b.tokenToReq[first]];
    const uint32_t used = BuildWideIndex(b, first, end - first, scan, ctrl, unique, map, partition, reset);
    if (threadIdx.x == 0U) {
        ctrl[kUniqueCount] = used;
    }
    asc_syncthreads();
    if (reset) {
        InitializeColdGroup(b, first, end, map, unique, owner, ctrl, threadIdx.x);
    } else {
        AllocateWideSlots(b, first, used, scan, ctrl, owner, partition);
    }
}
} // namespace sparse_plan
#endif // SPARSE_KV_PLAN_WIDE_FALLBACK_H
