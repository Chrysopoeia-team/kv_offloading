# SPDX-License-Identifier: Apache-2.0
"""Exercise the packaged ACLNN entry and optionally compare PyTorch."""

import argparse
import ctypes as C
import importlib

import torch


class Plan:
    def __init__(self, opapi):
        acl = C.CDLL("libascendcl.so")
        nnopbase = C.CDLL("libnnopbase.so")
        self.create = nnopbase.aclCreateTensor
        self.create.argtypes = [
            C.POINTER(C.c_int64),
            C.c_uint64,
            C.c_int,
            C.POINTER(C.c_int64),
            C.c_int64,
            C.c_int,
            C.POINTER(C.c_int64),
            C.c_uint64,
            C.c_void_p,
        ]
        self.create.restype = C.c_void_p
        self.destroy = nnopbase.aclDestroyTensor
        self.destroy.argtypes = [C.c_void_p]
        acl.aclGetRecentErrMsg.restype = C.c_char_p
        self.error = acl.aclGetRecentErrMsg
        lib = C.CDLL(opapi)
        self.query = lib.aclnnSparseKvPlanGetWorkspaceSize
        self.query.argtypes = (
            [C.c_void_p] * 6
            + [C.c_int64] * 3
            + [C.c_void_p] * 11
            + [C.POINTER(C.c_uint64), C.POINTER(C.c_void_p)]
        )
        self.execute = lib.aclnnSparseKvPlan
        self.execute.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_void_p]

    def __call__(self, inputs, state, capacity, context):
        torch.npu.synchronize()
        descriptors = []
        try:
            for t in (*inputs, *state):
                shape = (C.c_int64 * t.ndim)(*t.shape)
                stride = (C.c_int64 * t.ndim)(*t.stride())
                # Values from aclDataType and aclFormat in acl_base_rt.h.
                desc = self.create(
                    shape,
                    t.ndim,
                    9 if t.dtype == torch.int64 else 3,
                    stride,
                    0,
                    2,
                    shape,
                    t.ndim,
                    t.data_ptr(),
                )
                if not desc:
                    raise RuntimeError(f"aclCreateTensor: {self.error()!r}")
                descriptors.append(desc)
            size = C.c_uint64()
            executor = C.c_void_p()
            rc = self.query(
                *descriptors[:6],
                capacity,
                context,
                64,
                *descriptors[6:],
                C.byref(size),
                C.byref(executor),
            )
            if rc:
                raise RuntimeError(f"aclnnSparseKvPlanGetWorkspaceSize: {rc}, {self.error()!r}")
            workspace = torch.empty(size.value, dtype=torch.uint8, device=inputs[0].device)
            stream = torch.npu.current_stream().npu_stream
            rc = self.execute(workspace.data_ptr(), size, executor, stream)
            if rc:
                raise RuntimeError(f"aclnnSparseKvPlan: {rc}, {self.error()!r}")
            torch.npu.synchronize()
        finally:
            for desc in descriptors:
                self.destroy(desc)


class TorchPlan:
    def __init__(self, package):
        self.op = importlib.import_module(package).ops.sparse_kv_plan

    def __call__(self, inputs, state, capacity, context):
        result = self.op(
            *inputs,
            *state,
            capacity=capacity,
            max_token=context,
            block_size=64,
        )
        assert result is None


class ComparePlans:
    """Run ACLNN and the PyTorch binding from identical caller-owned state."""

    def __init__(self, reference, actual):
        self.reference = reference
        self.actual = actual

    def __call__(self, inputs, state, capacity, context):
        expected = [tensor.clone() for tensor in state]
        self.reference(inputs, expected, capacity, context)
        self.actual(inputs, state, capacity, context)
        rows = inputs[1].shape[0]
        for index, (actual, reference) in enumerate(zip(state, expected)):
            if index == 7:
                # Only the per-row status prefix of plan_workspace is public.
                actual = actual[:rows]
                reference = reference[:rows]
            torch.testing.assert_close(actual.cpu(), reference.cpu(), rtol=0, atol=0)


def new_state(rows, capacity, device):
    def full(shape, value, dtype=torch.int32):
        return torch.full(shape, value, dtype=dtype, device=device)

    return [
        full((rows,), -1, torch.int64),
        full((rows, capacity), -1),
        torch.arange(capacity, dtype=torch.int32, device=device).repeat(rows, 1),
        full((rows, 2048), -1),
        full((rows,), 0),
        full((rows, 2048), -1),
        full((rows, 2048), -1),
        full((rows * 1024,), torch.iinfo(torch.int32).max),
        full((rows,), 0),
        full((rows,), -1),
        full((rows, capacity // 64), -1),
    ]


def plan_capacity(width):
    return 4096 if width <= 2 else (8192 if width <= 4 else 16384)


def check(plan, device, width, context):
    capacity = plan_capacity(width)
    ranges = torch.arange(2048, dtype=torch.int32)
    topk = torch.stack([ranges + i * 512 for i in range(width)])
    # Exercise the highest token and a shortened source row.
    topk[:, 1024:] += context - width * 2048
    topk[0, -1] = context - 1
    if width > 1:
        topk[-1, -3:] = -1
    union = torch.unique(topk[topk >= 0], sorted=True)
    count = union.numel()
    expected_slots = torch.where(topk >= 0, torch.searchsorted(union, topk), -1).int()
    expected_lru = torch.cat((torch.arange(count, capacity), torch.arange(count))).int()

    def full(shape, value, dtype=torch.int32):
        return torch.full(shape, value, dtype=dtype, device=device)

    req = full((1,), 100, torch.int64)
    active = full((1,), width)
    inputs = [
        req,
        topk.to(device),
        full((width,), context),
        full((width,), context),
        full((width,), 0),
        active,
    ]
    state = new_state(width, capacity, device)
    (
        last,
        cache,
        lru,
        slots,
        misses,
        tokens,
        miss_slots,
        status,
        modes,
        resident,
        table,
    ) = state
    expected_cache = torch.cat((union, torch.full((capacity - count,), -1, dtype=torch.int32)))
    expected_pages = torch.arange(capacity // 64, dtype=torch.int32).repeat(width, 1)
    expected_modes = [1] + [2] * (width - 1) if width > 1 else [0]

    calls = ((100, count, False), (100, 0, False), (101, count, False), (101, 0, True))
    for req_id, written, retry in calls:
        req.fill_(req_id)
        if retry:
            # Reject the malformed active prefix, then correct ONLY active_rows.
            # The retry must clear stale errors and still reuse the previous KV.
            active.fill_(width - 1 if width > 1 else -1)
            before = [(value, value.cpu().clone()) for value in state if value is not status]
            plan(inputs, state, capacity, context)
            flags = status[:width].cpu()
            assert flags[0].item() == -1 and (flags[1:] >= 0).all()
            for value, snapshot in before:
                torch.testing.assert_close(value.cpu(), snapshot, rtol=0, atol=0)
            active.fill_(width)
        snapshots = [value.cpu().clone() for value in inputs]
        plan(inputs, state, capacity, context)
        for value, snapshot in zip(inputs, snapshots):
            torch.testing.assert_close(value.cpu(), snapshot, rtol=0, atol=0)
        assert status[:width].cpu().min().item() >= 0
        assert last[0].item() == req_id
        assert resident.cpu().tolist() == [0] * width
        assert modes.cpu().tolist() == expected_modes
        torch.testing.assert_close(table.cpu(), expected_pages)
        torch.testing.assert_close(slots.cpu(), expected_slots)
        torch.testing.assert_close(cache[0].cpu(), expected_cache)
        torch.testing.assert_close(lru[0].cpu(), expected_lru)
        assert misses.cpu().tolist() == [min(2048, max(0, written - i * 2048)) for i in range(width)]
        torch.testing.assert_close(tokens.flatten()[:written].cpu(), union[:written])
        torch.testing.assert_close(
            miss_slots.flatten()[:written].cpu(),
            torch.arange(written, dtype=torch.int32),
        )
        assert (tokens.flatten()[written:] == -1).all().item()
        assert (miss_slots.flatten()[written:] == -1).all().item()


def check_reclamation(plan, device, width, context, high_tokens=False):
    capacity = plan_capacity(width)
    shortages = (0, 1, 7)
    requests = len(shortages)
    rows = requests * width
    shared = torch.arange(64, dtype=torch.int32)
    query = torch.stack(
        [
            torch.cat(
                (
                    shared,
                    torch.arange(64 + i * 1984, 64 + (i + 1) * 1984, dtype=torch.int32),
                )
            )
            for i in range(width)
        ]
    )
    token_offset = context - int(query.max()) - 1 if high_tokens else 0
    query += token_offset
    topk = query.repeat(requests, 1)
    selected = set(topk[0:width].flatten().tolist())
    state = new_state(rows, capacity, device)
    (
        last,
        cache,
        lru,
        slots,
        misses,
        tokens,
        miss_slots,
        status,
        modes,
        resident,
        table,
    ) = state
    request_ids = torch.arange(100, 100 + requests, dtype=torch.int64, device=device)
    inputs = [
        request_ids,
        topk.to(device),
        torch.full((rows,), context, dtype=torch.int32, device=device),
        torch.full((rows,), context, dtype=torch.int32, device=device),
        torch.arange(requests, dtype=torch.int32, device=device).repeat_interleave(width),
        torch.tensor([rows], dtype=torch.int32, device=device),
    ]
    generator = torch.Generator().manual_seed(2026 + width)
    expected_cache = torch.full((rows, capacity), -1, dtype=torch.int32)
    expected_lru = torch.arange(capacity, dtype=torch.int32).repeat(rows, 1)
    expected_slots = torch.empty_like(topk)
    expected_misses = torch.zeros(rows, dtype=torch.int32)
    expected_tokens = torch.full_like(topk, -1)
    expected_miss_slots = torch.full_like(topk, -1)

    for group, shortage in enumerate(shortages):
        first = group * width
        group_rows = slice(first, first + width)
        resident_count = capacity - len(selected) + 2 + shortage
        # Spread two duplicated tokens through the LRU order.
        contents = torch.full((capacity,), -1, dtype=torch.int32)
        contents[:resident_count] = token_offset + (torch.arange(resident_count, dtype=torch.int32) % 2)
        order = torch.randperm(capacity, generator=generator).tolist()
        cache[first].copy_(contents)
        lru[first].copy_(torch.tensor(order, dtype=torch.int32))
        modes[first] = int(width > 1)
        last[first] = request_ids[group]
        resident_tokens = contents.tolist()
        hits = [slot for slot in order if resident_tokens[slot] in selected]
        evictions = [slot for slot in order if resident_tokens[slot] not in selected]
        owner_by_token = {resident_tokens[slot]: slot for slot in hits}
        missing = sorted(selected.difference(owner_by_token))
        assert len(missing) - len(evictions) == shortage
        redundant = [slot for slot in hits if slot != owner_by_token[resident_tokens[slot]]]
        reclaimed = redundant[:shortage]
        assert len(reclaimed) == shortage
        target_slots = evictions + reclaimed
        for token, slot in zip(missing, target_slots):
            contents[slot] = token
            owner_by_token[token] = slot

        expected_cache[first] = contents
        expected_lru[first] = torch.tensor(
            target_slots + [s for s in hits if s not in reclaimed], dtype=torch.int32
        )
        expected_slots[group_rows] = torch.tensor(
            [[owner_by_token[token] for token in row] for row in query.tolist()],
            dtype=torch.int32,
        )
        expected_misses[group_rows] = torch.tensor(
            [min(2048, max(0, len(missing) - i * 2048)) for i in range(width)],
            dtype=torch.int32,
        )
        expected_tokens[group_rows].view(-1)[: len(missing)] = torch.tensor(missing, dtype=torch.int32)
        expected_miss_slots[group_rows].view(-1)[: len(missing)] = torch.tensor(
            target_slots, dtype=torch.int32
        )

    expected_resident = torch.arange(requests, dtype=torch.int32).repeat_interleave(width) * width
    pages = capacity // 64
    expected_table = expected_resident[:, None] * pages + torch.arange(pages, dtype=torch.int32)
    expected_modes = ([1] + [2] * (width - 1) if width > 1 else [0]) * requests
    plan(inputs, state, capacity, context)
    assert status[:rows].cpu().min().item() >= 0
    assert modes.cpu().tolist() == expected_modes
    for actual, expected in (
        (resident, expected_resident),
        (table, expected_table),
        (cache, expected_cache),
        (lru, expected_lru),
        (slots, expected_slots),
        (misses, expected_misses),
        (tokens, expected_tokens),
        (miss_slots, expected_miss_slots),
        (inputs[1], topk),
    ):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    plan(inputs, state, capacity, context)
    assert status[:rows].cpu().min().item() >= 0
    assert (misses.cpu() == 0).all().item()
    assert (tokens.cpu() == -1).all().item()
    assert (miss_slots.cpu() == -1).all().item()
    torch.testing.assert_close(cache.cpu(), expected_cache)
    torch.testing.assert_close(slots.cpu(), expected_slots)


def check_full_cache_turnover(plan, device):
    # Interleave rows so the union uses every slot, including UID and slot 16383.
    width, capacity, context = 8, 16384, 1048576
    row = torch.arange(width, dtype=torch.int32)[:, None]
    key = row + width * torch.arange(2048, dtype=torch.int32)[None, :]
    state = new_state(width, capacity, device)
    limit = torch.full((width,), context, dtype=torch.int32, device=device)
    inputs = [
        torch.tensor([73], device=device),
        None,
        limit,
        limit,
        torch.zeros_like(limit),
        torch.tensor([width], dtype=torch.int32, device=device),
    ]
    for offset, expected in [(0, capacity), (0, 0), (context - capacity, capacity)]:
        inputs[1] = (key + offset).to(device)
        plan(inputs, state, capacity, context)
        assert state[7][:width].min().item() >= 0 and state[4].sum().item() == expected
        slots = state[3].cpu().long()
        assert slots.min() == 0 and slots.max() == capacity - 1
        torch.testing.assert_close(state[1][0].cpu()[slots], key + offset)
        if expected:
            torch.testing.assert_close(
                state[5].cpu().flatten(), torch.arange(offset, offset + capacity).int()
            )
            torch.testing.assert_close(state[1][0].cpu()[state[6].cpu().long()], state[5].cpu())
    # Only the last lane rolls back. A group uses the smallest stable prefix,
    # so the final token is the sole miss even though every slot is occupied.
    inputs[2] = limit.clone()
    inputs[2][-1] -= 1
    plan(inputs, state, capacity, context)
    assert state[7][:width].min().item() >= 0 and state[4].sum().item() == 1
    assert state[5][0, 0].item() == context - 1
    torch.testing.assert_close(state[1][0].cpu()[state[3].cpu().long()], key + context - capacity)
    print("PASS MTP7 full 16384-slot fill, replay, full replacement and stable-prefix rollback")


def check_paired_dispatch(plan, device, width, requests=14):
    """Compare a full wave with the same active rows in a larger allocation."""
    context = 1024 * 1024
    capacity = plan_capacity(width)
    rows = requests * width

    def make_case(allocated):
        n = allocated * width
        row = torch.arange(n, dtype=torch.int32)[:, None]
        pos = torch.arange(2048, dtype=torch.int32)[None, :]
        # Spread the two middle rows over 1M. Short and empty rows exercise range boundaries.
        query = pos * 510 + row % 4
        query[row[:, 0] % 7 == 0, 19:] = -1
        query[row[:, 0] % 9 == 0] = -1
        return [
            torch.arange(allocated, dtype=torch.int64, device=device),
            query.to(device),
            torch.full((n,), context, dtype=torch.int32, device=device),
            torch.full((n,), context, dtype=torch.int32, device=device),
            torch.arange(allocated, dtype=torch.int32, device=device).repeat_interleave(width),
            torch.tensor([rows], dtype=torch.int32, device=device),
        ], new_state(n, capacity, device)

    paired = make_case(requests)
    # Force one AIV per request on the actual device, even with graph padding.
    aivs = torch.npu.get_device_properties(device).vector_core_num
    reference = make_case(max(requests, aivs // 2 + 1))
    partial = make_case(requests + 1)
    # Only the first Q entries of plan_workspace are public. Inactive groups
    # refresh their status too, but must leave their actual KV state untouched.
    partial[1][7][rows : rows + width] = -1
    inactive = [t[rows:].clone() if i != 7 else None for i, t in enumerate(partial[1])]
    for step in range(4):
        for inputs, state in (paired, partial, reference):
            if step == 1:
                inputs[0][::3] += 100  # cold and hot groups in one barrier wave
                inputs[2][::4] //= 2  # invalidate resident tokens beyond the stable prefix
            if step == 2:
                inputs[4][0] = -1  # reject one malformed group while other groups continue
            if step == 3:
                inputs[4][0] = 0  # retry using the same workspace
            plan(inputs, state, capacity, context)
        for i, (actual, expected) in enumerate(zip(paired[1], partial[1])):
            # Only the status prefix of plan_workspace is public.
            torch.testing.assert_close(actual[:rows], reference[1][i][:rows], rtol=0, atol=0)
            torch.testing.assert_close(actual[:rows], expected[:rows], rtol=0, atol=0)
            if i != 7:
                torch.testing.assert_close(expected[rows:], inactive[i], rtol=0, atol=0)
        flags = paired[1][7][:rows].cpu()
        assert (flags[1:] >= 0).all() and (flags[0] < 0).item() == (step == 2)
        assert (partial[1][7][rows : rows + width] >= 0).all().item()
    print(f"PASS MTP{width - 1} batch{requests} full/single outputs, inactive tail, mixed reset and retry")


def check_wide_replay(plan, device, query, visible):
    """Validate a cold eight-row merge and a hot replay against the exact union."""
    width, capacity, context = 8, 16384, 1048576
    valid = (query >= 0) & (query < visible[:, None])
    union = torch.unique(query[valid], sorted=True)
    expected = torch.full_like(query, -1)
    expected[valid] = torch.searchsorted(union, query[valid]).int()
    inputs = [
        torch.tensor([41], dtype=torch.int64),
        query,
        torch.full_like(visible, context),
        visible,
        torch.zeros(width, dtype=torch.int32),
        torch.tensor([width], dtype=torch.int32),
    ]
    inputs = [value.to(device) for value in inputs]
    state = new_state(width, capacity, device)
    for count in (union.numel(), 0):
        plan(inputs, state, capacity, context)
        assert state[7][:width].min().item() >= 0
        torch.testing.assert_close(state[3].cpu(), expected)
        assert state[4].sum().item() == count
        torch.testing.assert_close(state[1][0, : union.numel()].cpu(), union)
        for actual, prefix in ((state[5], union[:count]), (state[6], torch.arange(count, dtype=torch.int32))):
            flattened = actual.cpu().reshape(-1)
            torch.testing.assert_close(flattened[:count], prefix)
            assert (flattened[count:] == -1).all().item()


def check_wide_window_edges(plan, device):
    """Multiple rows select window endpoints, with padding and per-row visibility."""
    width, context = 8, 1048576
    edges = [0, 31, 32, 262143, 262144, 524287, 524288, 786431, 786432, context - 1]
    query = torch.full((width, 2048), -1, dtype=torch.int32)
    visible = torch.tensor([context, 0, 32, 262144, 524288, 524289, 786432, context], dtype=torch.int32)
    for row in range(width):
        if row % 2:
            query[row, -len(edges) :] = torch.tensor(edges)
        else:
            query[row, : len(edges)] = torch.tensor(edges)
    check_wide_replay(plan, device, query, visible)
    print("PASS wide bitmap word/window endpoints, mixed padding, row visibility and warm replay")


def check_merge_source_limits(plan, device):
    # All records fit in a single shard and packet. The first four rows form a
    # 4095/4096-record list, the other 400 records overlap its split boundary.
    visible = torch.full((8,), 1048576, dtype=torch.int32)
    query = torch.full((8, 2048), -1, dtype=torch.int32)
    query[:4, :1024] = torch.arange(4096, dtype=torch.int32).reshape(1024, 4).T
    query[4:, :100] = torch.arange(4000, 4400, dtype=torch.int32).reshape(100, 4).T
    for last in (-1, 4095):
        query[3, 1023] = last
        check_wide_replay(plan, device, query, visible)
        check_wide_replay(plan, device, query.roll(4, dims=0), visible)
    print("PASS MTP7 final merge source lengths 4095/4096 on both sides, cold and hot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--opapi", required=True)
    parser.add_argument(
        "--package",
        help="Compare the installed PyTorch binding with the ACLNN entry",
    )
    args = parser.parse_args()
    import torch_npu  # noqa: F401

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    plan = Plan(args.opapi)
    if args.package:
        print(f"INFO comparing ACLNN with PyTorch binding: {args.package}")
        plan = ComparePlans(plan, TorchPlan(args.package))
    for width in range(1, 9):
        short_context = 102400
        # 4K and 8K caches outgrow their base bitmap workspace at different lengths.
        first_expanded = (448 if width >= 3 else 352) * 1024 + 1
        for context in (
            short_context,
            first_expanded,
            512 * 1024,
            512 * 1024 + 1,
            1024 * 1024,
        ):
            check(plan, device, width, context)
            check_reclamation(plan, device, width, context, high_tokens=context != short_context)
            print(f"PASS MTP{width - 1}, context {context}, highest token, shortages 0/1/7 and replay")

    check_wide_window_edges(plan, device)
    check_merge_source_limits(plan, device)
    check_full_cache_turnover(plan, device)
    for width in range(1, 9):
        check_paired_dispatch(plan, device, width)
    # On 64 AIVs, 16 -> 17 requests crosses the four-shard launch boundary.
    # On 56 AIVs the same transition occurs at 14 -> 15 requests.
    for width in (5, 8):
        for requests in (1, 15, 16, 17):
            check_paired_dispatch(plan, device, width, requests)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the verification with Python assertions enabled")
    main()
