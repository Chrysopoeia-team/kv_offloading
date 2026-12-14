// SPDX-License-Identifier: Apache-2.0
#include "../op_kernel/sparse_kv_plan_tiling.h"

// The production segment builder uses only integer arithmetic.
#define __aicore__
#define __simt_callee__
#include "../op_kernel/sparse_kv_plan_merge_sources.h"
#undef __simt_callee__
#undef __aicore__

#include <array>
#include <cassert>
#include <numeric>

#ifdef NDEBUG
#error "Compile this test with assertions enabled"
#endif

namespace
{
void CheckVisibleRange()
{
    std::array<int32_t, 2048> tokens;
    uint32_t begin = 1, end = 1;
    sparse_plan::VisibleTokenRange(tokens.data(), 0, 0, 1, begin, end);
    assert(begin == 0 && end == 0);
    std::iota(tokens.begin(), tokens.end(), 0);
    sparse_plan::VisibleTokenRange(tokens.data(), tokens.size(), 2048, 2048, begin, end);
    assert(begin == 0 && end == tokens.size());

    // For every legal prefix length, test both padding conventions and visibility boundaries.
    for (uint32_t count = 0; count <= tokens.size(); ++count) {
        for (uint32_t start : {0U, static_cast<uint32_t>(tokens.size()) - count}) {
            tokens.fill(-1);
            for (uint32_t i = 0; i < count; ++i) {
                tokens[start + i] = 2 * i;
            }
            for (int32_t visible : {-1, 0, 1, 33, 2048, 4096, INT32_MAX}) {
                sparse_plan::VisibleTokenRange(tokens.data(), tokens.size(), visible, 4094, begin, end);
                uint32_t expected = 0;
                while (expected < count && tokens[start + expected] < visible && tokens[start + expected] < 4094) {
                    ++expected;
                }
                assert(begin <= end && end <= tokens.size() && end - begin == expected);
                assert(expected == 0 || begin == start);
            }
        }
    }
}

void CheckDispatch()
{
    struct Case {
        uint32_t aivs;
        int32_t requests;
        uint32_t singleRowBlocks;
        uint32_t multiRowBlocks;
    };
    constexpr std::array<Case, 15> cases{{
        {56, 14, 28, 56},
        {56, 15, 30, 30},
        {56, 28, 56, 56},
        {56, 29, 29, 29},
        {56, 57, 56, 56},
        {64, 16, 32, 64},
        {64, 17, 34, 34},
        {64, 32, 64, 64},
        {64, 33, 33, 33},
        {64, 65, 64, 64},
        {96, 24, 48, 96},
        {96, 25, 50, 50},
        {96, 48, 96, 96},
        {96, 49, 49, 49},
        {96, 97, 96, 96},
    }};
    for (const auto& test : cases) {
        for (int32_t width = 1; width <= 8; ++width) {
            const int32_t capacity = width <= 2 ? 4096 : (width <= 4 ? 8192 : 16384);
            const int32_t rows = test.requests * width;
            SparseKvPlanTiling tiling{};
            uint64_t workspace = 0;
            uint32_t blocks = 0;
            assert(sparse_kv_plan_config::MakeJointTiling(test.requests, rows, capacity, 1048576, 128, test.aivs,
                                                          tiling, workspace, blocks));
            assert(blocks == (width == 1 ? test.singleRowBlocks : test.multiRowBlocks));
            assert(workspace == static_cast<uint64_t>(rows) * 1024U);
            if (width >= 2 && width <= 4) {
                // A four-way merge must fit even when one range contains every token.
                const bool fourRanges = blocks == 4U * test.requests;
                assert((tiling.localMemoryBytes == 197408U) == fourRanges);
            }
        }
    }
}

void CheckBitmapWorkspace()
{
    // Use two AIVs per request to exercise the variable-size lookup area.
    // Four-way teams have a separate fixed layout, covered by CheckDispatch.
    const auto bytes = [](int32_t width, int32_t capacity, int32_t context) {
        SparseKvPlanTiling tiling{};
        uint64_t workspace = 0;
        uint32_t blocks = 0;
        assert(sparse_kv_plan_config::MakeJointTiling(32, 32 * width, capacity, context, 64, 64, tiling, workspace,
                                                      blocks));
        assert(blocks == 64);
        return tiling.localMemoryBytes;
    };
    constexpr int32_t limit = 512 * 1024;
    // First extra word grows the allocation by one 32-byte alignment unit.
    for (int32_t width : {1, 2}) {
        assert(bytes(width, 4096, 352 * 1024) == 123680);
        assert(bytes(width, 4096, 352 * 1024 + 1) == 123712);
        assert(bytes(width, 4096, limit) == 164640);
        assert(bytes(width, 4096, limit + 1) == 123680);
    }
    for (int32_t width : {3, 4}) {
        assert(bytes(width, 8192, 448 * 1024) == 181024);
        assert(bytes(width, 8192, 448 * 1024 + 1) == 181056);
        assert(bytes(width, 8192, limit) == 197408);
        assert(bytes(width, 8192, limit + 1) == 181024);
    }
    for (int32_t width : {5, 6, 7, 8}) {
        assert(bytes(width, 16384, limit) == 197408);
        assert(bytes(width, 16384, limit + 1) == 197408);
    }
}

void CheckTilingBounds()
{
    using sparse_kv_plan_config::IsSupportedShape;
    assert(IsSupportedShape(-1, -1, -1, 4096, 102400, 64));
    assert(IsSupportedShape(14, -1, 2048, 8192, 102400, 64));
    assert(!IsSupportedShape(14, 56, 2047, 8192, 102400, 64));
    assert(!IsSupportedShape(14, 56, 2048, 4096, 102400, 64));
    assert(!IsSupportedShape(-1, INT64_MAX, 2048, 4096, 1, 64));
    assert(!IsSupportedShape(1, 1, -1, 4096, 1, INT64_MAX));
    assert(!IsSupportedShape(-2, 1, 2048, 4096, 1, 64));
    assert(!IsSupportedShape(1, 0, 2048, 4096, 1, 64));
    assert(!IsSupportedShape(1, 1, 2048, 12288, 1, 64));
    assert(!IsSupportedShape(INT64_MAX, -1, 2048, 4096, 1, 64));
    assert(!IsSupportedShape(3, 2, 2048, 4096, 1, 64));
    const auto accepts = [](int64_t requests, int64_t rows, int64_t capacity, int64_t limit, int32_t pageSize,
                            uint32_t cores) {
        SparseKvPlanTiling tiling{};
        uint64_t workspace = 0;
        uint32_t blocks = 0;
        return sparse_kv_plan_config::MakeJointTiling(requests, rows, capacity, limit, pageSize, cores, tiling,
                                                      workspace, blocks);
    };
    assert(accepts(1, 1, 4096, 1, 64, 1));
    assert(!accepts(-1, -1, 4096, 1, 64, 64));
    assert(!accepts(0, 1, 4096, 1, 64, 64));
    assert(!accepts(1, 0, 4096, 1, 64, 64));
    assert(!accepts(2, 3, 4096, 1, 64, 64));
    assert(!accepts(1, 9, 16384, 1, 64, 64));
    assert(!accepts(1, 3, 4096, 1, 64, 64));
    assert(!accepts(1, 5, 8192, 1, 64, 64));
    assert(!accepts(1, 1, 4096, 0, 64, 64));
    assert(!accepts(1, 8, 16384, 1048577, 64, 64));
    assert(!accepts(1, 1, 4096, 1, 0, 64));
    assert(!accepts(1, 1, 4096, 1, 63, 64));
    assert(!accepts(1, 1, 4096, 1, 64, 0));

    // The last page number must be representable in resident_block_table.
    constexpr int64_t maxRows = INT32_MAX / (4096 / 64);
    assert(accepts(maxRows, maxRows, 4096, 1, 64, 64));
    assert(!accepts(maxRows + 1, maxRows + 1, 4096, 1, 64, 64));
}

void CheckFinalMergeSources()
{
    // The second level accepts at most 4095 records per input. Splits must
    // preserve the exact extent of each list and start on a 32-byte boundary.
    struct Case {
        uint16_t left;
        uint16_t right;
        uint32_t expectedSources;
    };
    constexpr Case cases[] = {
        {4095, 4095, 2}, {4096, 400, 3}, {400, 4096, 3}, {5200, 400, 3},
        {4096, 4096, 4}, {8187, 1, 3},   {8188, 1, 4},   {2048, 8192, 4},
    };
    for (const auto& test : cases) {
        // Offsets are in 32-bit words, each record occupies two words.
        const uint32_t leftStart = 8;
        const uint32_t rightStart = leftStart + 2U * ((test.left + 3U) & ~3U);
        uint32_t offsets[4] = {leftStart, rightStart};
        uint16_t lengths[4] = {test.left, test.right};
        const uint32_t count = sparse_plan::wide_pair::PrepareFinalMergeSources(offsets, lengths);
        assert(count == test.expectedSources);
        uint32_t source = 0;
        for (uint32_t size : {test.left, test.right}) {
            uint32_t offset = source == 0 ? leftStart : rightStart;
            while (size) {
                assert(source < count && offsets[source] == offset && offset % 8U == 0);
                const uint32_t length = lengths[source++];
                assert(length > 0 && length <= 4095 && length <= size);
                size -= length;
                offset += 2U * length;
            }
        }
        assert(source == count);
        for (; source < 4; ++source) {
            assert(offsets[source] == leftStart && lengths[source] == 0);
        }
    }
}
} // namespace

int main()
{
    CheckDispatch();
    CheckBitmapWorkspace();
    CheckVisibleRange();
    CheckTilingBounds();
    CheckFinalMergeSources();
}
