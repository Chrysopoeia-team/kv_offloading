// SPDX-License-Identifier: Apache-2.0
#include "../op_kernel/sparse_kv_plan_tiling.h"

#include <array>
#include <cassert>

int main()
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
    for (const auto &test : cases) {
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
    return 0;
}
