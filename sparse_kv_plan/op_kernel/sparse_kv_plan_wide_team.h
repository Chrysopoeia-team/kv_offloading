/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef SPARSE_KV_PLAN_WIDE_TEAM_H
#define SPARSE_KV_PLAN_WIDE_TEAM_H

#include "sparse_kv_plan_merge_sources.h"

#ifndef SPARSE_PLAN_WIDE_HOT_OPT
#define SPARSE_PLAN_WIDE_HOT_OPT 7
#endif

namespace sparse_plan::wide_pair {
constexpr bool kPrefetchResidents = (SPARSE_PLAN_WIDE_HOT_OPT & 1) != 0;
constexpr bool kPrepareInUb = (SPARSE_PLAN_WIDE_HOT_OPT & 2) != 0;
constexpr bool kParallelWordMask = (SPARSE_PLAN_WIDE_HOT_OPT & 4) != 0;
// Each AIV owns a disjoint token interval. Only the LRU hit bits and summary
// counts cross core boundaries. All shards snapshot the old LRU before it is updated.
constexpr uint32_t kWords = kWideCapacity / kWarpSize;
constexpr uint32_t kHeader = 8U;
constexpr uint32_t kSummary = kHeader + kWords;
constexpr uint32_t kMaxShards = 4U;
constexpr uint32_t kLanesPerRow = kPlanThreads / 8U;
constexpr uint32_t kMap = kScanStorageWords + kGroupControlWords;
constexpr uint32_t kBitmap = kMap + kWideCapacity / 2U;
constexpr uint32_t kOwner = kBitmap + kWideCapacity;
constexpr uint32_t kPhysical = kOwner + kWideCapacity;
// Once the half-context bitmap is dead, its bytes hold a packed LRU plus small rank tables.
constexpr uint32_t kLocal = kBitmap + kWideCapacity / 2U;
constexpr uint32_t kPeer = kLocal + kSummary;
constexpr uint32_t kMissMask = kPeer + kMaxShards * kSummary;
constexpr uint32_t kMissPrefix = kMissMask + kWords;
constexpr uint32_t kHitPrefix = kMissPrefix + kWords;
static_assert(kWords == kPlanThreads && kHitPrefix + kWords <= kOwner);
static_assert(kWideCapacity * kTokensPerBitmapWord >= kLongContextLimit / 2U);
// Public exchange contains only the hit bits for the actual slot capacity.
constexpr uint32_t SummaryWords(uint32_t capacity)
{
    return kHeader + capacity / kWarpSize;
}
static_assert(8U + 4U * SummaryWords(4096U) <= 2U * kWideTopK / 2U);
static_assert(8U + 4U * SummaryWords(8192U) <= 3U * kWideTopK / 2U);
enum SummaryWord : uint32_t {
    Unique,
    Miss,
    Bad
};

constexpr uint32_t kResidentTile = kWideCapacity / 2U;
constexpr uint32_t kResidentTileStorage = kBitmap + kLongContextLimit / 128U * 3U / 2U;
static_assert(kResidentTileStorage + 2U * kResidentTile <= kPhysical);
static_assert(kResidentTileStorage % 8U == 0U);

__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void ClassifyResidentTile(
    __ubuf__ int32_t *scan, const __ubuf__ int32_t *resident, uint32_t begin, uint32_t count,
    uint32_t low, uint32_t high, int32_t stable)
{
    const auto *bits = reinterpret_cast<const __ubuf__ uint32_t *>(scan + kBitmap);
    const auto *firstUid = reinterpret_cast<const __ubuf__ uint16_t *>(bits + kLongContextLimit / 128U);
    auto *flags = reinterpret_cast<__ubuf__ uint16_t *>(scan + kPhysical);
    for (uint32_t i = threadIdx.x; i < count; i += kPlanThreads) {
        const int32_t token = resident[i];
        uint32_t flag = token >= stable ? kResidentInvalidFlag : 0U;
        if (token < stable && static_cast<uint32_t>(token) >= low && static_cast<uint32_t>(token) < high) {
            const uint32_t key = static_cast<uint32_t>(token) - low;
            const uint32_t mask = bits[key / 32U], bit = 1U << (key & 31U);
            if (mask & bit) {
                flag = kResidentHitFlag | (firstUid[key / 32U] + __popc(mask & (bit - 1U)));
            }
        }
        flags[begin + i] = flag;
    }
}

__aicore__ inline void PrefetchResidentTiles(AscendC::TPipe &pipe, AscendC::LocalTensor<int32_t> local,
                                           const PlanBuffers &b, int64_t first, uint32_t low, uint32_t high,
                                           int32_t stable)
{
    auto *scan = reinterpret_cast<__ubuf__ int32_t *>(local.GetPhyAddr());
    AscendC::GlobalTensor<int32_t> resident;
    resident.SetGlobalBuffer(b.slotToToken + first * b.capacity, b.capacity);
    // The merge packets are dead. Neither tile overlaps the live bitmap, directory or flags.
    dual_aiv::Fence<AscendC::HardEvent::V_MTE2>(pipe);
    AscendC::DataCopy(local[kResidentTileStorage], resident, kResidentTile);
    dual_aiv::Fence<AscendC::HardEvent::MTE2_V>(pipe);
    AscendC::DataCopy(local[kResidentTileStorage + kResidentTile], resident[kResidentTile], kResidentTile);
    asc_vf_call<ClassifyResidentTile>(dim3(kPlanThreads), scan, scan + kResidentTileStorage, 0U,
                                      kResidentTile, low, high, stable);
    dual_aiv::Fence<AscendC::HardEvent::MTE2_V>(pipe);
    asc_vf_call<ClassifyResidentTile>(dim3(kPlanThreads), scan, scan + kResidentTileStorage + kResidentTile,
                                      kResidentTile, kResidentTile, low, high, stable);
    // Owner and LRU storage below aliases the tiles and flags.
    AscendC::PipeBarrier<PIPE_V>();
}

template <bool merged = false, bool staged = false, bool residentPrepared = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void IndexRange(__ubuf__ int32_t *scan, PlanBuffers b,
                                                                         int64_t first, uint32_t rows, uint32_t low,
                                                                         uint32_t high, bool reset, int32_t stable)
{
    const uint32_t thread = threadIdx.x;
    const auto *query = b.topkIndices + first * kWideTopK;
    auto *ctrl = scan + kScanStorageWords;
    auto *map = reinterpret_cast<__ubuf__ uint16_t *>(scan + kMap);
    auto *bits = reinterpret_cast<__ubuf__ uint32_t *>(scan + kBitmap);
    auto *directory = reinterpret_cast<__ubuf__ uint16_t *>(scan + kOwner);
    auto *flags = reinterpret_cast<__ubuf__ uint16_t *>(scan + kPhysical);
    uint32_t used;
    if constexpr (merged) {
        used = ctrl[kUniqueCount];
    } else {
        const uint32_t pairs = (high - low + 63U) / 64U;
        for (uint32_t i = thread; i < pairs * 2U; i += kPlanThreads) {
            bits[i] = 0;
        }
        if (thread < rows) {
            const uint32_t lo = ctrl[kValidBegin + thread], hi = ctrl[kValidEnd + thread];
            const auto *tokens = query + thread * kWideTopK + lo;
            ctrl[kSourceRow + thread] = low == 0 ? lo : lo + LowerBoundToken(tokens, hi - lo, low);
            ctrl[kSourceLength + thread] =
                high == static_cast<uint32_t>(b.maxToken) ? hi : lo + LowerBoundToken(tokens, hi - lo, high);
        }
        asc_syncthreads();
        const uint32_t row = thread / kLanesPerRow, lane = thread % kLanesPerRow;
        const uint32_t begin = row < rows ? ctrl[kSourceRow + row] : 0U;
        const uint32_t end = row < rows ? ctrl[kSourceLength + row] : 0U;
        for (uint32_t col = begin + lane; col < end; col += kLanesPerRow) {
            const uint32_t i = row * kWideTopK + col;
            const uint32_t key = static_cast<uint32_t>(query[i]) - low, bit = 1U << (key & 31U);
            const uint32_t previous = asc_atomic_or(bits + key / 32U, bit);
            map[i] = (previous & bit) ? 0U : kPublishToken;
        }
        asc_syncthreads();
        used = RankWideBitmap(scan, bits, directory, pairs);
        for (uint32_t col = begin + lane; col < end; col += kLanesPerRow) {
            const uint32_t i = row * kWideTopK + col;
            map[i] |= WideTokenUid(bits, directory, static_cast<uint32_t>(query[i]) - low);
        }
    }
    if (!reset && !staged && !residentPrepared) {
        const auto *resident = b.slotToToken + first * b.capacity;
        for (uint32_t slot = thread; slot < b.capacity; slot += kPlanThreads) {
            const int32_t token = resident[slot];
            uint32_t flag = token >= stable ? kResidentInvalidFlag : 0U;
            if (token < stable && static_cast<uint32_t>(token) >= low && static_cast<uint32_t>(token) < high) {
                const uint32_t key = static_cast<uint32_t>(token) - low;
                uint32_t uid;
                if constexpr (merged) {
                    const uint32_t mask = bits[key / 32U], bit = 1U << (key & 31U);
                    const auto *firstUid = reinterpret_cast<__ubuf__ uint16_t *>(bits + kLongContextLimit / 128U);
                    uid = mask & bit ? firstUid[key / 32U] + __popc(mask & (bit - 1U)) : kInvalidUid;
                } else {
                    uid = WideTokenUid(bits, directory, key);
                }
                if (uid != kInvalidUid) {
                    flag = kResidentHitFlag | uid;
                }
            }
            flags[slot] = flag;
        }
    }
    asc_syncthreads(); // The bitmap and directory now become LRU scratch and owners.
    // The membership directory is still live when LRU entries arrive in order.
    // Keep this short summary outside both directory and LRU snapshot until all lanes finish.
    auto *summary = scan + (staged ? kPhysical + 8192U / 2U : kLocal);
    if (thread < kHeader) {
        summary[thread] = (thread == Unique || (thread == Miss && reset)) ? static_cast<int32_t>(used) : 0;
    }
    if (thread == 0U) {
        ctrl[kUniqueCount] = used;
    }
    if (reset) {
        return;
    }
    auto *owners = scan + kOwner + (staged ? 8192U : 0U);
    for (uint32_t uid = thread; uid < used; uid += kPlanThreads) {
        owners[uid] = -1;
    }
    asc_syncthreads();
    auto *snapshot = reinterpret_cast<__ubuf__ uint16_t *>(scan + (staged ? kPhysical : kBitmap));
    const auto *lru = b.lruSlots + first * b.capacity;
    auto *hits = reinterpret_cast<__ubuf__ uint32_t *>(summary + kHeader);
    for (uint32_t order = thread; order < b.capacity; order += kPlanThreads) {
        const uint32_t slot = static_cast<uint32_t>(lru[order]);
        const bool valid = slot < b.capacity;
        uint32_t flag = 0U;
        if constexpr (staged) {
            if (valid) {
                const int32_t token = scan[kOwner + slot];
                const uint32_t id = static_cast<uint32_t>(token);
                if (token >= stable) {
                    flag = kResidentInvalidFlag;
                } else if (id >= low && id < high) {
                    const uint32_t key = id - low, mask = bits[key / 32U], bit = 1U << (key % 32U);
                    if (mask & bit) {
                        const auto *firstUid =
                            reinterpret_cast<const __ubuf__ uint16_t *>(bits + kLongContextLimit / 128U);
                        flag = kResidentHitFlag | (firstUid[key / 32U] + __popc(mask & (bit - 1U)));
                    }
                }
            }
        } else {
            flag = valid ? flags[slot] : 0U;
        }
        const bool hit = (flag & kResidentHitFlag) != 0U;
        if (!valid) {
            asc_atomic_or(summary + Bad, 1);
        } else if (hit) {
            asc_atomic_max(owners + (flag & kPackedSlotIndexMask),
                           static_cast<int32_t>((order << kOwnerRankShift) | slot));
        }
        snapshot[order] = slot | (flag & kResidentInvalidFlag);
        const uint32_t mask = asc_ballot(hit);
        if ((thread & 31U) == 0U) {
            hits[order / 32U] = mask;
        }
    }
    asc_syncthreads();
    if constexpr (staged) {
        if (thread < kHeader + b.capacity / 32U)
            scan[kLocal + thread] = summary[thread];
        asc_syncthreads();
    }
    auto *missMask = reinterpret_cast<__ubuf__ uint32_t *>(scan + kMissMask);
    for (uint32_t base = 0; base < used; base += kPlanThreads) {
        const uint32_t uid = base + thread;
        const uint32_t mask = asc_ballot(uid < used && owners[uid] < 0);
        if ((thread & 31U) == 0 && uid < used) {
            missMask[uid / 32U] = mask;
        }
    }
    asc_syncthreads();
    int32_t total = 0;
    const uint32_t count = thread * 32U < used ? __popc(missMask[thread]) : 0U;
    scan[kMissPrefix + thread] = ExclusiveCountScan(scan, count, thread, total);
    if (thread == 0U) {
        scan[kLocal + Miss] = total;
    }
}

__simt_callee__ __aicore__ inline uint32_t FindEvictionWord(const __ubuf__ int32_t *hitPrefix, uint32_t rank,
                                                            uint32_t words)
{
    uint32_t lo = 0U, hi = words;
    while (lo + 1U < hi) {
        const uint32_t mid = (lo + hi) / 2U;
        if (mid * 32U - hitPrefix[mid] <= rank) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void CommitRange(__ubuf__ int32_t *scan, PlanBuffers b,
                                                                          int64_t first, uint32_t rows, uint32_t shard,
                                                                          uint32_t shards, bool reset,
                                                                          int64_t requestId)
{
    const uint32_t thread = threadIdx.x;
    auto *ctrl = scan + kScanStorageWords;
    const uint32_t used = scan[kLocal + Unique];
    const uint32_t stride = reset ? kHeader : (kHeader + b.capacity / kWarpSize);
    uint32_t missBegin = 0, misses = 0, bad = 0;
    for (uint32_t i = 0; i < shards; ++i) {
        const auto *summary = scan + kPeer + i * stride;
        misses += summary[Miss];
        if (i < shard) {
            missBegin += summary[Miss];
        }
        bad |= summary[Bad];
    }
    const uint32_t missEnd = missBegin + scan[kLocal + Miss];
    const int64_t slotBase = first * b.capacity, queryBase = first * kWideTopK;
    auto *lru = b.lruSlots + slotBase;
    auto *resident = b.slotToToken + slotBase;
    auto *owner = scan + kOwner + (rows <= 4U ? 8192U : 0U);
    if (bad) {
        if (thread == 0U) {
            ctrl[kGroupStatus] = kGroupRejected;
        }
        return;
    }
    if (!reset) {
        auto *combined = reinterpret_cast<__ubuf__ uint32_t *>(scan + kLocal + kHeader);
        uint32_t wordHits = 0;
        for (uint32_t i = 0; i < shards; ++i) {
            if (thread < b.capacity / kWarpSize) {
                wordHits |= static_cast<uint32_t>(scan[kPeer + i * stride + kHeader + thread]);
            }
        }
        combined[thread] = wordHits;
        int32_t hits = 0;
        const uint32_t prefix = ExclusiveCountScan(scan, __popc(wordHits), thread, hits);
        const uint32_t evictable = b.capacity - hits;
        if (misses > evictable) {
            if (thread == 0U) {
                ctrl[kGroupStatus] = kNeedsReclaim;
            }
            return;
        }
        scan[kHitPrefix + thread] = prefix;
        asc_syncthreads();
        const auto *snapshot = reinterpret_cast<const __ubuf__ uint16_t *>(scan + (rows <= 4U ? kPhysical : kBitmap));
        auto *victims = reinterpret_cast<__ubuf__ uint16_t *>(scan + (rows <= 4U ? kOwner : kPhysical));
        const uint32_t slotCapacity = b.capacity;
        // Select just the words containing this shard's evictions. Prefixes
        // are in old LRU order, so the same rank always chooses the same slot.
        uint32_t firstWord = 0, endWord = 0;
        if (missEnd > missBegin) {
            firstWord = FindEvictionWord(scan + kHitPrefix, missBegin, slotCapacity / 32U);
            endWord = FindEvictionWord(scan + kHitPrefix, missEnd - 1U, slotCapacity / 32U) + 1U;
        }
        for (uint32_t order = firstWord * 32U + thread; order < endWord * 32U; order += kPlanThreads) {
            const uint32_t word = order / 32U, bit = 1U << (order % 32U);
            const uint32_t mask = combined[word];
            if ((mask & bit) == 0U) {
                const uint32_t rank = order - scan[kHitPrefix + word] - __popc(mask & (bit - 1U));
                if (rank >= missBegin && rank < missEnd) {
                    victims[rank] = snapshot[order] & kPackedSlotIndexMask;
                }
            }
        }
        const uint32_t length = slotCapacity / shards;
        const uint32_t begin = shard * length;
        for (uint32_t order = begin + thread; order < begin + length; order += kPlanThreads) {
            const uint32_t word = order / 32U, bit = 1U << (order % 32U);
            const uint32_t mask = combined[word];
            const uint32_t precedingHits = scan[kHitPrefix + word] + __popc(mask & (bit - 1U));
            const uint32_t entry = snapshot[order], slot = entry & kPackedSlotIndexMask;
            uint32_t destination = evictable + precedingHits;
            if ((mask & bit) == 0U) {
                const uint32_t rank = order - precedingHits;
                destination = rank < misses ? evictable - misses + rank : rank - misses;
                if (rank >= misses && (entry & kResidentInvalidFlag)) {
                    asc_stcg(resident + slot, int32_t{-1});
                }
            }
            asc_stcg(lru + destination, static_cast<int32_t>(slot));
        }
        asc_syncthreads();
        const auto *missMask = reinterpret_cast<const __ubuf__ uint32_t *>(scan + kMissMask);
        for (uint32_t uid = thread; uid < used; uid += kPlanThreads) {
            if (owner[uid] < 0) {
                const uint32_t word = uid / 32U, before = (1U << (uid & 31U)) - 1U;
                const uint32_t rank = missBegin + scan[kMissPrefix + word] + __popc(missMask[word] & before);
                owner[uid] = kMissOwnerFlag | (rank << kOwnerRankShift) | victims[rank];
            }
        }
        asc_syncthreads();
    } else {
        const uint32_t start = shard * (b.capacity / shards);
        for (uint32_t slot = start + thread; slot < start + b.capacity / shards; slot += kPlanThreads) {
            if (slot >= misses) {
                asc_stcg(resident + slot, int32_t{-1});
            }
            asc_stcg(lru + slot, static_cast<int32_t>((slot + misses) % b.capacity));
        }
    }
    const auto *map = reinterpret_cast<const __ubuf__ uint16_t *>(scan + kMap);
    const uint32_t lanesPerRow = rows > 4U ? kLanesPerRow : (rows == 2U ? kPlanThreads / 2U : kPlanThreads / 4U);
    const uint32_t row = thread / lanesPerRow, lane = thread % lanesPerRow;
    if (row < rows) {
        const uint32_t lo = ctrl[kValidBegin + row], hi = ctrl[kValidEnd + row];
        const uint32_t rowBase = row * kWideTopK;
        for (uint32_t col = ctrl[kSourceRow + row] + lane; col < ctrl[kSourceLength + row]; col += lanesPerRow) {
            const uint32_t i = rowBase + col, entry = map[i], uid = entry & ~kPublishToken;
            const uint32_t assignment = reset ? uid + missBegin : static_cast<uint32_t>(owner[uid]);
            const int32_t slot = assignment & kSlotOwnerMask;
            asc_stcg(b.currentSlots + queryBase + i, slot);
            if ((entry & kPublishToken) && (reset || (assignment & kMissOwnerFlag))) {
                const uint32_t rank = reset ? assignment : (assignment >> kOwnerRankShift) & kPackedSlotIndexMask;
                const int32_t token = b.topkIndices[queryBase + i];
                asc_stcg(resident + slot, token);
                asc_stcg(b.missTokens + queryBase + rank, token);
                asc_stcg(b.missSlots + queryBase + rank, slot);
            }
        }
        if (shard == 0U) {
            for (uint32_t col = lane; col < lo; col += lanesPerRow) {
                asc_stcg(b.currentSlots + queryBase + rowBase + col, int32_t{-1});
            }
            for (uint32_t col = hi + lane; col < kWideTopK; col += lanesPerRow) {
                asc_stcg(b.currentSlots + queryBase + rowBase + col, int32_t{-1});
            }
        }
    }
    asc_syncthreads(); // Every lane has consumed the summaries before the tail fill reuses their storage.
    // Clear disjoint parts of the public descriptor suffix on all four AIVs.
    // Tile lengths are multiples of 32 elements. DataCopyPad accepts the unaligned suffix start.
    const uint32_t tail = rows * kWideTopK - misses;
    const uint32_t tile = ((tail + shards - 1U) / shards + 31U) & ~31U;
    const uint32_t localStart = shard * tile < tail ? shard * tile : tail;
    const uint32_t localEnd = localStart + tile < tail ? localStart + tile : tail;
    for (uint32_t i = thread; i < localEnd - localStart; i += kPlanThreads)
        scan[kBitmap + i] = -1;
    if (thread == 0U) {
        ctrl[kDescriptorTailCount] = localEnd - localStart;
        ctrl[kDescriptorCount] = misses + localStart;
    }
    if (shard == 0U) {
        const uint32_t pages = ResidentPageCount(b);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t page = thread; page < pages; page += kPlanThreads) {
                b.residentBlockTable[(first + r) * pages + page] = static_cast<int32_t>(first * pages + page);
            }
            if (thread == 0U) {
                const uint32_t published = r * kWideTopK;
                b.missCount[first + r] =
                    misses <= published ? 0U : (misses - published < kWideTopK ? misses - published : kWideTopK);
                b.residentRows[first + r] = first;
            }
            if (thread == 1U) {
                b.rowModes[first + r] = r == 0U ? kSharedLeader : kSharedFollower;
            }
        }
        if (thread == 0U) {
            b.lastReqIds[first] = requestId;
        }
    }
    if (thread == 0U) {
        ctrl[kGroupStatus] = kGroupCommitted;
    }
}

} // namespace sparse_plan::wide_pair

// Cold-path merge helpers.
namespace sparse_plan::wide_pair::cold_merge {
// Merge at most 10K records per pass. The two ping-pong buffers reuse the space
// that subsequently holds the bitmap, owners and physical-slot lookup.
constexpr uint32_t kPacketRecords = 10240U;
// A list needs at most three segments. If it needs three, its peer fits in one.
static_assert(4U * kWideTopK <= kMaxRecordsInTwoSegments + kAlignedMergeSegment);
static_assert(kPacketRecords <= kMaxRecordsInTwoSegments + 1U + kMaxHardwareMergeSource);
constexpr uint32_t kPacketA = kBitmap, kPacketB = kPacketA + 2U * kPacketRecords;
static_assert(kPacketB + 2U * kPacketRecords == kPhysical + kWideCapacity / 2U);
static_assert(kPacketRecords / kPlanThreads <= 32U);
constexpr uint32_t kCursor = 80U, kStop = 88U, kSourceOffset = 96U, kCount = 104U;
constexpr uint32_t kResult = 112U, kPacketUsed = 113U, kUidBase = 114U;
static_assert(kUidBase < kGroupControlWords);

__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void PrepareMerge(__ubuf__ int32_t *ctrl,
                                                                           const __gm__ int32_t *query, uint32_t rows,
                                                                           uint32_t low, uint32_t high)
{
    const uint32_t row = threadIdx.x;
    if (row == 0U) {
        ctrl[kUidBase] = 0;
    }
    if (row >= rows) {
        return;
    }
    const uint32_t lo = ctrl[kValidBegin + row], hi = ctrl[kValidEnd + row];
    const auto *rowQuery = query + row * kWideTopK;
    const uint32_t start = lo + LowerBoundToken(rowQuery + lo, hi - lo, low);
    const uint32_t stop = start + LowerBoundToken(rowQuery + start, hi - start, high);
    ctrl[kSourceRow + row] = start;
    ctrl[kSourceLength + row] = stop;
    ctrl[kCursor + row] = start;
    ctrl[kStop + row] = stop;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void PackMerge(__ubuf__ int32_t *scan,
                                                                        const __gm__ int32_t *query, uint32_t rows,
                                                                        uint32_t high)
{
    auto *ctrl = scan + kScanStorageWords;
    const uint32_t thread = threadIdx.x;
    if (thread == 0U) {
        uint32_t padded = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            padded += (static_cast<uint32_t>(ctrl[kStop + r] - ctrl[kCursor + r]) + 3U) & ~3U;
        }
        uint32_t limit = high;
        if (padded > kPacketRecords) {
            // Cut all rows at the same token, so equal keys stay together across packets.
            // At most rows * fair records are consumed by this pass.
            const uint32_t fair = (kPacketRecords / rows) & ~3U;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t pos = ctrl[kCursor + r] + fair;
                if (pos < static_cast<uint32_t>(ctrl[kStop + r])) {
                    const uint32_t token = query[r * kWideTopK + pos];
                    limit = token < limit ? token : limit;
                }
            }
        }
        uint32_t offset = 0U, used = 0U;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t cursor = ctrl[kCursor + r], remaining = ctrl[kStop + r] - cursor;
            const uint32_t len =
                limit == high ? remaining : LowerBoundToken(query + r * kWideTopK + cursor, remaining, limit);
            ctrl[kCount + r] = len;
            ctrl[kSourceOffset + r] = offset;
            offset += (len + 3U) & ~3U;
            used += len;
        }
        ctrl[kPacketUsed] = used;
        ctrl[kResult] = limit < high;
    }
    asc_syncthreads();
    const uint32_t row = thread / kLanesPerRow;
    if (row < rows) {
        const uint32_t cursor = ctrl[kCursor + row];
        auto *dst = scan + kPacketA + 2U * ctrl[kSourceOffset + row];
        for (uint32_t j = thread % kLanesPerRow; j < static_cast<uint32_t>(ctrl[kCount + row]); j += kLanesPerRow) {
            const uint32_t index = row * kWideTopK + cursor + j;
            reinterpret_cast<__ubuf__ float *>(dst)[2U * j] = -static_cast<float>(query[index]);
            dst[2U * j + 1U] = index;
        }
    }
    asc_syncthreads();
    if (thread < rows) {
        ctrl[kCursor + thread] += ctrl[kCount + thread];
    }
}

// Each lane deduplicates a contiguous piece of the sorted packet. The single
// block scan converts lane-local counts into ascending UIDs over the whole shard.
__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void MarkSorted(__ubuf__ int32_t *scan,
                                                                         __ubuf__ int32_t *records, uint32_t size)
{
    auto *ctrl = scan + kScanStorageWords;
    auto *map = reinterpret_cast<__ubuf__ uint16_t *>(scan + kMap);
    const uint32_t stride = (size + kPlanThreads - 1U) / kPlanThreads;
    const uint32_t lo = stride * threadIdx.x, hi = lo + stride < size ? lo + stride : size;
    uint32_t heads = 0U;
    for (uint32_t i = lo; i < hi; ++i) {
        if (i == 0U || records[2U * i] != records[2U * i - 2U]) {
            heads |= 1U << (i - lo);
        }
    }
    const uint32_t base = ctrl[kUidBase];
    int32_t total = 0;
    uint32_t next = base + ExclusiveCountScan(scan, __popc(heads), threadIdx.x, total);
    for (uint32_t i = lo; i < hi; ++i) {
        const bool head = (heads & (1U << (i - lo))) != 0U;
        next += head;
        map[records[2U * i + 1U]] = static_cast<uint16_t>((next - 1U) | (head ? kPublishToken : 0U));
    }
    asc_syncthreads();
    if (threadIdx.x == 0U) {
        ctrl[kUidBase] = base + total;
    }
}

__aicore__ inline void MergeLists(AscendC::TPipe &pipe, AscendC::LocalTensor<float> data, uint32_t dst,
                                  const uint32_t *offsets, uint16_t *lengths, uint32_t n)
{
    AscendC::MrgSortSrcList<float> lists{data[offsets[0]], data[offsets[1]], data[offsets[2]], data[offsets[3]]};
    uint32_t consumed[4] = {};
    AscendC::MrgSort<float, false>(data[dst], lists, lengths, consumed, static_cast<uint16_t>((1U << n) - 1U), 1);
    WaitForVector(pipe);
    PublishScalarToVector(pipe);
}

__aicore__ inline void MergeRange(AscendC::TPipe &pipe, AscendC::LocalTensor<int32_t> local, const PlanBuffers &b,
                                  int64_t first, uint32_t rows, uint32_t low, uint32_t high)
{
    auto *scan = reinterpret_cast<__ubuf__ int32_t *>(local.GetPhyAddr());
    auto *ctrl = scan + kScanStorageWords;
    const auto *query = b.topkIndices + first * kWideTopK;
    const auto data = local.ReinterpretCast<float>();
    asc_vf_call<PrepareMerge>(dim3(kPlanThreads), ctrl, query, rows, low, high);
    WaitForVector(pipe);
    bool more;
    do {
        asc_vf_call<PackMerge>(dim3(kPlanThreads), scan, query, rows, high);
        WaitForVector(pipe);
        more = ctrl[kResult] != 0;
        const uint32_t used = ctrl[kPacketUsed];
        if (used == 0U) {
            break;
        }
        uint32_t finalInputs[4] = {}, finalCount = 0, packed = 0;
        uint16_t finalLengths[4] = {};
        for (uint32_t group = 0; group < rows; group += 4U) {
            uint32_t offsets[4] = {}, n = 0, sum = 0;
            uint16_t lengths[4] = {};
            for (uint32_t r = group; r < rows && r < group + 4U; ++r) {
                const uint32_t len = ctrl[kCount + r];
                if (len != 0U) {
                    offsets[n] = kPacketA + 2U * ctrl[kSourceOffset + r];
                    lengths[n++] = len;
                    sum += len;
                }
            }
            if (n == 0U) {
                continue;
            }
            // Materialize each intermediate list in bank B, including singletons.
            for (uint32_t i = n; i < 4U; ++i) {
                offsets[i] = offsets[0];
            }
            const uint32_t dst = kPacketB + 2U * packed;
            if (n > 1U) {
                MergeLists(pipe, data, dst, offsets, lengths, n);
            } else {
                AscendC::DataCopy(local[dst], local[offsets[0]], ((static_cast<uint32_t>(lengths[0]) + 3U) & ~3U) * 2U);
                WaitForVector(pipe);
                PublishScalarToVector(pipe);
            }
            finalInputs[finalCount] = dst;
            finalLengths[finalCount++] = sum;
            packed += (sum + 3U) & ~3U;
        }
        uint32_t result = finalInputs[0];
        if (finalCount == 2U) {
            const uint32_t sources = PrepareFinalMergeSources(finalInputs, finalLengths);
            MergeLists(pipe, data, kPacketA, finalInputs, finalLengths, sources);
            result = kPacketA;
        }
        asc_vf_call<MarkSorted>(dim3(kPlanThreads), scan, scan + result, used);
        WaitForVector(pipe);
    } while (more);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void PublishColdSummary(__ubuf__ int32_t *scan)
{
    auto *ctrl = scan + kScanStorageWords;
    const uint32_t lane = threadIdx.x;
    const uint32_t count = ctrl[kUidBase];
    if (lane < kHeader) {
        scan[kLocal + lane] = (lane == Unique || lane == Miss) ? count : 0U;
    }
    if (lane == 0U) {
        ctrl[kUniqueCount] = count;
    }
}
} // namespace sparse_plan::wide_pair::cold_merge

// Hot-path merge helpers, including the A/B/C stages.
namespace sparse_plan::wide_pair::hot_merge {
// One word mask and one first UID per 32 token IDs, up to 1/4 of 1M.
constexpr uint32_t kWordCount = kLongContextLimit / (4U * 32U);
constexpr uint32_t kBaseUid = kBitmap + kWordCount;
constexpr uint32_t kPacketRecords = 7168U;
// At most one list can exceed the hardware limit, and it fits in two segments.
static_assert(kPacketRecords <= 2U * kMaxHardwareMergeSource + 1U);
static_assert(kPacketRecords <= kMaxRecordsInTwoSegments);
constexpr uint32_t kPacketA = kBaseUid + kWordCount / 2U;
constexpr uint32_t kPacketB = kPacketA + 2U * kPacketRecords;
static_assert(kPacketB + 2U * kPacketRecords == kPhysical + kWideCapacity / 2U);
static_assert(kPacketRecords / kPlanThreads <= 32U);
constexpr uint32_t kCursor = 80U, kStop = 88U, kSourceOffset = 96U, kCount = 104U;
constexpr uint32_t kResult = 112U, kPacketUsed = 113U, kUidBase = 114U;
constexpr uint32_t kLastWord = 115U;
static_assert(kLastWord < kGroupControlWords);

template <bool firstPacket, bool prepareInUb, typename Query>
__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void PackRange(__ubuf__ int32_t *scan, Query query,
                                                                        uint32_t rows, uint32_t low, uint32_t high, const __gm__ int32_t *visible, int32_t maxToken)
{
    auto *ctrl = scan + kScanStorageWords;
    if constexpr (firstPacket) {
        const uint32_t row = threadIdx.x;
        if (row == 0U) {
            ctrl[kUidBase] = 0;
            ctrl[kLastWord] = -1;
        }
        if (row < rows) {
            uint32_t lo, hi;
            const auto *rowQuery = query + row * kWideTopK;
            if constexpr (prepareInUb) {
                const int32_t limit = visible[row];
                const int32_t upper = limit < 0 ? 0 : (limit < maxToken ? limit : maxToken);
                lo = 0;
                hi = kWideTopK;
                if (rowQuery[kWideTopK - 1U] < 0) {
                    uint32_t left = 0, right = hi;
                    while (left < right) {
                        const uint32_t mid = (left + right) / 2U;
                        if (rowQuery[mid] >= 0) {
                            left = mid + 1U;
                        } else {
                            right = mid;
                        }
                    }
                    hi = LowerBoundToken(rowQuery, left, upper);
                } else if (rowQuery[0] < 0 || rowQuery[kWideTopK - 1U] >= upper) {
                    lo = LowerBoundToken(rowQuery, hi, 0);
                    hi = LowerBoundToken(rowQuery, hi, upper);
                }
                ctrl[kValidBegin + row] = lo;
                ctrl[kValidEnd + row] = hi;
            } else {
                lo = ctrl[kValidBegin + row];
                hi = ctrl[kValidEnd + row];
            }
            const uint32_t start = lo + LowerBoundToken(rowQuery + lo, hi - lo, low);
            const uint32_t stop = start + LowerBoundToken(rowQuery + start, hi - start, high);
            ctrl[kSourceRow + row] = start;
            ctrl[kSourceLength + row] = stop;
            ctrl[kCursor + row] = start;
            ctrl[kStop + row] = stop;
        }
    }
    asc_syncthreads();

    const uint32_t thread = threadIdx.x;
    if (thread == 0U) {
        uint32_t padded = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            padded += (static_cast<uint32_t>(ctrl[kStop + r] - ctrl[kCursor + r]) + 3U) & ~3U;
        }
        uint32_t limit = high;
        if (padded > kPacketRecords) {
            // Cut all rows at the same token, so equal keys stay together across packets.
            // At most rows * fair records are consumed by this pass.
            const uint32_t fair = (kPacketRecords / rows) & ~3U;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t pos = ctrl[kCursor + r] + fair;
                if (pos < static_cast<uint32_t>(ctrl[kStop + r])) {
                    const uint32_t token = query[r * kWideTopK + pos];
                    limit = token < limit ? token : limit;
                }
            }
        }
        uint32_t offset = 0U, used = 0U;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t cursor = ctrl[kCursor + r], remaining = ctrl[kStop + r] - cursor;
            const uint32_t len =
                limit == high ? remaining : LowerBoundToken(query + r * kWideTopK + cursor, remaining, limit);
            ctrl[kCount + r] = len;
            ctrl[kSourceOffset + r] = offset;
            offset += (len + 3U) & ~3U;
            used += len;
        }
        ctrl[kPacketUsed] = used;
        ctrl[kResult] = limit < high;
    }
    asc_syncthreads();
    const uint32_t row = thread / kLanesPerRow;
    if (row < rows) {
        const uint32_t cursor = ctrl[kCursor + row];
        auto *dst = scan + kPacketA + 2U * ctrl[kSourceOffset + row];
        for (uint32_t j = thread % kLanesPerRow; j < static_cast<uint32_t>(ctrl[kCount + row]); j += kLanesPerRow) {
            const uint32_t index = row * kWideTopK + cursor + j;
            reinterpret_cast<__ubuf__ float *>(dst)[2U * j] = -static_cast<float>(query[index]);
            dst[2U * j + 1U] = index;
        }
    }
    asc_syncthreads();
    if (thread < rows) {
        ctrl[kCursor + thread] += ctrl[kCount + thread];
    }

    if constexpr (firstPacket) {
        // All readers have finished before reusing the staged query as map and index.
        for (uint32_t word = thread; word < (high - low + 31U) / 32U; word += kPlanThreads) {
            scan[kBitmap + word] = 0;
        }
    }
}

__simt_callee__ __aicore__ inline void WriteWordMask(__ubuf__ uint32_t *bits, uint32_t word, uint32_t mask,
                                                       uint32_t previousWord, uint32_t followingWord)
{
    // Only a word shared across lane or packet boundaries needs an atomic OR.
    if (word == previousWord || word == followingWord) {
        asc_atomic_or(bits + word, mask);
    } else {
        bits[word] = mask;
    }
}

// Each lane deduplicates a contiguous piece of the sorted packet. The single
// block scan converts lane-local counts into ascending UIDs over the whole shard.
template <bool parallelWordMask = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void MarkSorted(__ubuf__ int32_t *scan,
                                                                         __ubuf__ int32_t *records, uint32_t size,
                                                                         uint32_t low)
{
    auto *ctrl = scan + kScanStorageWords;
    auto *map = reinterpret_cast<__ubuf__ uint16_t *>(scan + kMap);
    const uint32_t stride = (size + kPlanThreads - 1U) / kPlanThreads;
    const uint32_t lo = stride * threadIdx.x, hi = lo + stride < size ? lo + stride : size;
    uint32_t heads = 0U;
    for (uint32_t i = lo; i < hi; ++i) {
        if (i == 0U || records[2U * i] != records[2U * i - 2U]) {
            heads |= 1U << (i - lo);
        }
    }
    const uint32_t base = ctrl[kUidBase];
    int32_t total = 0;
    uint32_t next = base + ExclusiveCountScan(scan, __popc(heads), threadIdx.x, total);
    auto *bits = reinterpret_cast<__ubuf__ uint32_t *>(scan + kBitmap);
    auto *firstUid = reinterpret_cast<__ubuf__ uint16_t *>(scan + kBaseUid);
    const auto *keys = reinterpret_cast<__ubuf__ float *>(records);
    uint32_t precedingWord = static_cast<uint32_t>(ctrl[kLastWord]);
    if (lo && lo < size) {
        precedingWord = (static_cast<uint32_t>(-keys[2U * lo - 2U]) - low) >> 5U;
    }
    const uint32_t previousWord = precedingWord;
    const uint32_t followingWord = hi < size ? (static_cast<uint32_t>(-keys[2U * hi]) - low) >> 5U : ~0U;
    uint32_t localWord = ~0U, localMask = 0U;
    for (uint32_t i = lo; i < hi; ++i) {
        const bool head = (heads & (1U << (i - lo))) != 0U;
        if (head) {
            const uint32_t key = static_cast<uint32_t>(-keys[2U * i]) - low;
            const uint32_t word = key / 32U;
            if constexpr (parallelWordMask) {
                if (word != localWord) {
                    if (localMask != 0U) {
                        WriteWordMask(bits, localWord, localMask, previousWord, followingWord);
                    }
                    localWord = word;
                    localMask = 0U;
                    if (word != precedingWord) {
                        firstUid[word] = static_cast<uint16_t>(next);
                    }
                }
                localMask |= 1U << (key & 31U);
            } else if (i == 0U || precedingWord != word) {
                // Sorted records from one bitmap word are adjacent. Only its
                // first position writes the mask, including at packet boundaries.
                uint32_t mask = 1U << (key % 32U);
                for (uint32_t j = i + 1U; j < size; ++j) {
                    const uint32_t neighbor = static_cast<uint32_t>(-keys[2U * j]) - low;
                    if (neighbor / 32U != word)
                        break;
                    mask |= 1U << (neighbor % 32U);
                }
                if (i == 0U && precedingWord == word)
                    mask |= bits[word];
                else
                    firstUid[word] = static_cast<uint16_t>(next);
                bits[word] = mask;
            }
            precedingWord = word;
        }
        next += head;
        map[records[2U * i + 1U]] = static_cast<uint16_t>((next - 1U) | (head ? kPublishToken : 0U));
    }
    if constexpr (parallelWordMask) {
        if (localMask != 0U) {
            WriteWordMask(bits, localWord, localMask, previousWord, followingWord);
        }
    }
    asc_syncthreads();
    if (threadIdx.x == 0U) {
        ctrl[kUidBase] = base + total;
        ctrl[kLastWord] = (static_cast<uint32_t>(-keys[2U * (size - 1U)]) - low) >> 5U;
    }
}

__aicore__ inline void MergeLists(AscendC::TPipe &pipe, AscendC::LocalTensor<float> data, uint32_t dst,
                                  const uint32_t *offsets, uint16_t *lengths, uint32_t n)
{
    AscendC::MrgSortSrcList<float> lists{data[offsets[0]], data[offsets[1]], data[offsets[2]], data[offsets[3]]};
    uint32_t consumed[4] = {};
    AscendC::MrgSort<float, false>(data[dst], lists, lengths, consumed, static_cast<uint16_t>((1U << n) - 1U), 1);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void MergeRange(AscendC::TPipe &pipe, AscendC::LocalTensor<int32_t> local, const PlanBuffers &b,
                                  int64_t first, uint32_t rows, uint32_t low, uint32_t high)
{
    auto *scan = reinterpret_cast<__ubuf__ int32_t *>(local.GetPhyAddr());
    auto *ctrl = scan + kScanStorageWords;
    const auto *query = b.topkIndices + first * kWideTopK;
    const auto data = local.ReinterpretCast<float>();
    static_assert(kMap + 8U * kWideTopK <= kPacketA);
    dual_aiv::ReadWords(pipe, local[kMap], b.topkIndices + first * kWideTopK, rows * kWideTopK);
    bool firstPacket = true;
    bool more;
    do {
        if (firstPacket) {
            asc_vf_call<PackRange<true, kPrepareInUb, __ubuf__ int32_t *>>(
                dim3(kPlanThreads), scan, scan + kMap, rows, low, high, b.visibleSeqLens + first, b.maxToken);
            firstPacket = false;
        } else {
            asc_vf_call<PackRange<false, false, const __gm__ int32_t *>>(
                dim3(kPlanThreads), scan, query, rows, low, high, b.visibleSeqLens + first, b.maxToken);
        }
        WaitForVector(pipe);
        more = ctrl[kResult] != 0;
        const uint32_t used = ctrl[kPacketUsed];
        if (used == 0U) {
            break;
        }
        uint32_t finalInputs[4] = {}, finalCount = 0, packed = 0;
        uint16_t finalLengths[4] = {};
        for (uint32_t group = 0; group < rows; group += 4U) {
            uint32_t offsets[4] = {}, n = 0, sum = 0;
            uint16_t lengths[4] = {};
            for (uint32_t r = group; r < rows && r < group + 4U; ++r) {
                const uint32_t len = ctrl[kCount + r];
                if (len != 0U) {
                    offsets[n] = kPacketA + 2U * ctrl[kSourceOffset + r];
                    lengths[n++] = len;
                    sum += len;
                }
            }
            if (n == 0U) {
                continue;
            }
            // Materialize each intermediate list in bank B, including singletons.
            for (uint32_t i = n; i < 4U; ++i) {
                offsets[i] = offsets[0];
            }
            const uint32_t dst = kPacketB + 2U * packed;
            if (n > 1U) {
                MergeLists(pipe, data, dst, offsets, lengths, n);
            } else {
                AscendC::DataCopy(local[dst], local[offsets[0]], ((static_cast<uint32_t>(lengths[0]) + 3U) & ~3U) * 2U);
                WaitForVector(pipe);
                PublishScalarToVector(pipe);
            }
            finalInputs[finalCount] = dst;
            finalLengths[finalCount++] = sum;
            packed += (sum + 3U) & ~3U;
        }
        uint32_t result = finalInputs[0];
        if (finalCount == 2U) {
            const uint32_t sources = PrepareFinalMergeSources(finalInputs, finalLengths);
            MergeLists(pipe, data, kPacketA, finalInputs, finalLengths, sources);
            result = kPacketA;
        }
        WaitForVector(pipe);
        PublishScalarToVector(pipe);
        asc_vf_call<MarkSorted<kParallelWordMask>>(dim3(kPlanThreads), scan, scan + result, used, low);
        WaitForVector(pipe);
    } while (more);
}

} // namespace sparse_plan::wide_pair::hot_merge

// Narrow-group merge helpers.
namespace sparse_plan::wide_pair::narrow_merge {
// The input row staging area becomes the merged output. The packed inputs
// become the per-word membership index once MrgSort has finished reading them.
constexpr uint32_t kInput = kBitmap + hot_merge::kWordCount;
constexpr uint32_t kOutput = kInput + 2U * 4U * kWideTopK;
static_assert(hot_merge::kBaseUid + hot_merge::kWordCount / 2U <= kOutput);
static_assert(kOutput + 2U * 4U * kWideTopK <= kPhysical + kWideCapacity / 2U);
static_assert(hot_merge::kUidBase == cold_merge::kUidBase);

__simt_vf__ __aicore__ LAUNCH_BOUND(kPlanThreads) inline void Pack(__ubuf__ int32_t *scan, uint32_t rows, uint32_t low,
                                                                   uint32_t high, bool reset,
                                                                   const __gm__ int32_t *visible, int32_t maxToken)
{
    const uint32_t thread = threadIdx.x;
    auto *ctrl = scan + kScanStorageWords;
    const auto *query = scan + kOutput;
    // The bitmap does not overlap either merge bank. Clear it while packing the rows.
    if (!reset) {
        const uint32_t words = (high - low + 31U) / 32U;
        for (uint32_t word = thread; word < words; word += kPlanThreads)
            scan[kBitmap + word] = 0;
    }
    if (thread < rows) {
        const auto *tokens = query + thread * kWideTopK;
        const int32_t limit = visible[thread];
        const int32_t upper = limit < 0 ? 0 : (limit < maxToken ? limit : maxToken);
        uint32_t begin = 0, end = kWideTopK;
        if (tokens[kWideTopK - 1] < 0) {
            // Ordered valid tokens precede the trailing padding.
            uint32_t left = 0, right = end;
            while (left < right) {
                const uint32_t mid = left + (right - left) / 2U;
                if (tokens[mid] >= 0)
                    left = mid + 1U;
                else
                    right = mid;
            }
            end = LowerBoundToken(tokens, left, upper);
        } else if (tokens[0] < 0 || tokens[kWideTopK - 1] >= upper) {
            begin = LowerBoundToken(tokens, end, 0);
            end = LowerBoundToken(tokens, end, upper);
        }
        ctrl[kValidBegin + thread] = begin;
        ctrl[kValidEnd + thread] = end;
        const uint32_t first = begin + LowerBoundToken(tokens + begin, end - begin, low);
        const uint32_t stop = first + LowerBoundToken(tokens + first, end - first, high);
        ctrl[kSourceRow + thread] = first;
        ctrl[kSourceLength + thread] = stop;
    }
    if (thread == 0U) {
        ctrl[kGroupStatus] = kGroupReady;
        ctrl[hot_merge::kUidBase] = 0;
        ctrl[hot_merge::kLastWord] = -1;
    }
    asc_syncthreads();
    const uint32_t lanes = rows == 2U ? kPlanThreads / 2U : kPlanThreads / 4U;
    const uint32_t row = thread / lanes;
    if (row < rows) {
        const uint32_t begin = ctrl[kSourceRow + row], end = ctrl[kSourceLength + row];
        auto *dst = scan + kInput + 2U * row * kWideTopK;
        for (uint32_t col = begin + thread % lanes; col < end; col += lanes) {
            const uint32_t index = row * kWideTopK + col, off = 2U * (col - begin);
            reinterpret_cast<__ubuf__ float *>(dst)[off] = -static_cast<float>(query[index]);
            dst[off + 1U] = index;
        }
    }
}

__aicore__ inline void MergeRange(AscendC::TPipe &pipe, AscendC::LocalTensor<int32_t> local, const PlanBuffers &b,
                                  int64_t first, uint32_t rows, uint32_t low, uint32_t high, bool reset)
{
    auto *scan = reinterpret_cast<__ubuf__ int32_t *>(local.GetPhyAddr());
    auto *ctrl = scan + kScanStorageWords;
    const auto data = local.ReinterpretCast<float>();
    dual_aiv::ReadWords(pipe, local[kOutput], b.topkIndices + first * kWideTopK, rows * kWideTopK);
    asc_vf_call<Pack>(dim3(kPlanThreads), scan, rows, low, high, reset, b.visibleSeqLens + first, b.maxToken);
    WaitForVector(pipe);
    uint32_t n = 0U, count = 0U, offsets[4] = {};
    uint16_t lengths[4] = {};
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t length = ctrl[kSourceLength + row] - ctrl[kSourceRow + row];
        if (length != 0U) {
            offsets[n] = kInput + 2U * row * kWideTopK;
            lengths[n++] = length;
            count += length;
        }
    }
    if (n > 1U) {
        for (uint32_t i = n; i < 4U; ++i)
            offsets[i] = offsets[0];
        cold_merge::MergeLists(pipe, data, kOutput, offsets, lengths, n);
    } else if (n == 1U) {
        AscendC::DataCopy(local[kOutput], local[offsets[0]], 2U * ((count + 3U) & ~3U));
        WaitForVector(pipe);
        PublishScalarToVector(pipe);
    }
    // The packed merge inputs are dead. Transfer the resident table into their UB
    // while the vector lanes label sorted tokens in the other bank.
    int32_t residentReady = 0;
    if (!reset) {
        dual_aiv::Fence<AscendC::HardEvent::V_MTE2>(pipe);
        AscendC::GlobalTensor<int32_t> resident;
        resident.SetGlobalBuffer(b.slotToToken + first * b.capacity, b.capacity);
        AscendC::DataCopy(local[kOwner], resident, b.capacity);
        residentReady = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(residentReady);
    }
    if (count != 0U) {
        if (reset) {
            asc_vf_call<cold_merge::MarkSorted>(dim3(kPlanThreads), scan, scan + kOutput, count);
        } else {
            asc_vf_call<hot_merge::MarkSorted<>>(dim3(kPlanThreads), scan, scan + kOutput, count, low);
        }
        WaitForVector(pipe);
    }
    if (!reset) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(residentReady);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(residentReady);
    }
    ctrl[kUniqueCount] = ctrl[hot_merge::kUidBase];
    PublishScalarToVector(pipe);
}
} // namespace sparse_plan::wide_pair::narrow_merge

namespace sparse_plan::wide_pair {

__aicore__ inline int32_t Run(AscendC::TPipe &pipe, AscendC::LocalTensor<int32_t> local, const PlanBuffers &b,
                              int64_t first, uint32_t rows, uint32_t shard, uint32_t shards, bool sameNeighbor,
                              __gm__ int32_t *exchange)
{
    auto *scan = reinterpret_cast<__ubuf__ int32_t *>(local.GetPhyAddr());
    auto *ctrl = scan + kScanStorageWords;
    const int32_t request = b.tokenToReq[first];
    bool rejected = sameNeighbor;
    if (rows <= 4U || kPrepareInUb) {
        rejected = rejected || request < 0 || request >= b.maxRequests;
        for (uint32_t r = 1; r < rows; ++r) {
            rejected = rejected || b.tokenToReq[first + r] != request;
        }
    }
    const bool prepareInUb = kPrepareInUb && rows > 4U && !rejected && shards == kMaxShards &&
                             b.rowModes[first] == kSharedLeader && b.lastReqIds[first] == b.reqIds[request];
    if (rows > 4U && !prepareInUb) {
        asc_vf_call<PrepareQueryGroupVf<>>(dim3(kPlanThreads), ctrl, scan + kMap, b.topkIndices, b.visibleSeqLens,
                                           b.tokenToReq, first, first + rows, kWideTopK, b.capacity, b.maxToken,
                                           b.maxRequests, false);
        WaitForVector(pipe);
        rejected = rejected || ctrl[kGroupStatus] != kGroupReady;
    }
    if (rejected) {
        AscendC::SyncAll<true>();
        return kGroupRejected;
    }
    const int64_t requestId = b.reqIds[request];
    const bool reset = b.rowModes[first] != kSharedLeader || b.lastReqIds[first] != requestId;
    int32_t stable = b.maxToken;
    for (uint32_t row = 0; row < rows; ++row) {
        const int32_t limit = b.stablePrefixLens[first + row];
        if (limit < stable) {
            stable = limit;
        }
    }
    const uint32_t maxToken = static_cast<uint32_t>(b.maxToken);
    const uint32_t step = ((maxToken + 64U * shards - 1U) / (64U * shards)) * 64U;
    const uint32_t low = shard * step < maxToken ? shard * step : maxToken;
    const uint32_t high = low + step < maxToken ? low + step : maxToken;
    if (rows <= 4U) {
        narrow_merge::MergeRange(pipe, local, b, first, rows, low, high, reset);
        if (reset) {
            asc_vf_call<cold_merge::PublishColdSummary>(dim3(kPlanThreads), scan);
        } else {
            asc_vf_call<IndexRange<true, true>>(dim3(kPlanThreads), scan, b, first, rows, low, high, false,
                                                stable < 0 ? 0 : stable);
        }
    } else if (reset && shards == kMaxShards) {
        cold_merge::MergeRange(pipe, local, b, first, rows, low, high);
        asc_vf_call<cold_merge::PublishColdSummary>(dim3(kPlanThreads), scan);
    } else if (shards == kMaxShards) {
        hot_merge::MergeRange(pipe, local, b, first, rows, low, high);
        ctrl[kUniqueCount] = ctrl[hot_merge::kUidBase];
        PublishScalarToVector(pipe);
        if constexpr (kPrefetchResidents) {
            PrefetchResidentTiles(pipe, local, b, first, low, high, stable < 0 ? 0 : stable);
            asc_vf_call<IndexRange<true, false, true>>(dim3(kPlanThreads), scan, b, first, rows, low, high, false,
                                                       stable < 0 ? 0 : stable);
        } else {
            asc_vf_call<IndexRange<true>>(dim3(kPlanThreads), scan, b, first, rows, low, high, false,
                                          stable < 0 ? 0 : stable);
        }
    } else {
        asc_vf_call<IndexRange<false>>(dim3(kPlanThreads), scan, b, first, rows, low, high, reset,
                                       stable < 0 ? 0 : stable);
    }
    const uint32_t count = reset ? kHeader : (kHeader + b.capacity / kWarpSize);
    dual_aiv::WriteWords(pipe, exchange + shard * count, local[kLocal], count);
    AscendC::SyncAll<true>();
    dual_aiv::ReadWords(pipe, local[kPeer], exchange, count * shards);
    asc_vf_call<CommitRange>(dim3(kPlanThreads), scan, b, first, rows, shard, shards, reset, requestId);
    WaitForVector(pipe);
    if (ctrl[kGroupStatus] == kGroupCommitted && ctrl[kDescriptorTailCount] != 0) {
        CopyStagedOutputs(pipe, local, ctrl, first, kWideTopK, b.capacity, reinterpret_cast<GM_ADDR>(b.lruSlots),
                          reinterpret_cast<GM_ADDR>(b.missTokens), reinterpret_cast<GM_ADDR>(b.missSlots), false,
                          kBitmap);
    }
    return ctrl[kGroupStatus];
}
} // namespace sparse_plan::wide_pair

#endif // SPARSE_KV_PLAN_WIDE_TEAM_H
