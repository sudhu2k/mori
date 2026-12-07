# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The cross-node reader: the node planner, and a node's ranks syncing against a fake
MORI engine that copies bytes between registrations, one thread per rank since each
waits on the others' mirrors."""

import itertools
import os
import re
import sys
import threading
import time
import types
from collections import deque
from typing import ClassVar

import pytest
import torch
from mori.pull.exec import node_reader as mn
from mori.pull.exec import weight_transfer as mwt
from mori.pull.exec.node_reader import MoriNodeReader
from mori.pull.exec.weight_transfer import _flat, read_hashes
from mori.pull.plan.exports import SourceExport
from mori.pull.plan.node import plan_node
from mori.pull.plan.plan import Plan

_MEMS: dict = {}  # registration -> flat uint8 tensor
_BY_ID: dict = {}  # packed registration -> registration
_ids = itertools.count()
_SMALL = 64 << 10
_BIG = 128 << 10
_SRC_NB = {0: 4096, 1: 64 * 64, 2: 4 * _BIG, 3: 2048, 4: 128 * 16}
_HOLDERS = {0: [0], 1: [0, 1], 2: [0, 1], 3: [0], 4: [1]}
# [dst_rank, round, src_rank, dst_param, dst_off, src_param, src_off, row_bytes, rows,
#  dst_stride, src_stride]. Trainer rank s is on GPU s.
_ROWS = torch.tensor(
    [
        [0, 0, 0, 0, 0, 0, 0, 4096, 1, 4096, 4096],
        [0, 0, 1, 1, 0, 1, 0, 32 * 64, 1, 32 * 64, 32 * 64],
        [1, 0, 0, 2, 0, 1, 32, 32, 64, 32, 64],  # small pieces
        [1, 0, 1, 3, 0, 2, _BIG // 2, _BIG // 2, 4, _BIG // 2, _BIG],  # large pieces
        [0, 0, 1, 4, 0, 2, 0, _BIG // 2, 4, _BIG // 2, _BIG],
        [1, 0, 0, 5, 0, 3, 0, 2048, 1, 2048, 2048],
        [0, 0, 0, 7, 0, 3, 0, 2048, 1, 2048, 2048],  # replicated
        [0, 0, 1, 6, 0, 4, 0, 64, 16, 64, 128],  # small pieces
    ]
)
_DST_NB = {
    0: 4096,
    1: 32 * 64,
    2: 32 * 64,
    3: 2 * _BIG,
    4: 2 * _BIG,
    5: 2048,
    6: 64 * 16,
    7: 2048,
}


def _plan():
    return Plan([f"d{i}" for i in range(8)], [f"s{q}" for q in range(5)], _ROWS.clone())


def _exports():
    out = []
    for s in (0, 1):
        mine = [q for q in _SRC_NB if s in _HOLDERS[q]]
        mems = [(s, q) for q in mine]
        out.append(
            SourceExport(
                s,
                b"xgmi",
                mems,
                {q: (i, 0, _SRC_NB[q]) for i, q in enumerate(mine)},
                rdma_engine=b"rdma",
                rdma_memories=mems,
                host="T",
                rail=s,
            )
        )
    return out


def _fetched(node):
    return [k[:4] for batches in node.fetch for b in batches for k in b]


def test_plan_node_mirrors_each_range_once_on_rail(monkeypatch):
    monkeypatch.setenv("MORI_PULL_NODE_PACK", "0")
    plan = _plan()
    node = plan_node(plan, _exports(), [0, 1], [0, 1], _SMALL)
    fetched = _fetched(node)
    assert len(fetched) == len(set(fetched))
    assert node.offrail_bytes == 0
    assert node.host == {0: 0, 1: 1}  # trainer rank s mirrored on rail s
    for p, batches in enumerate(node.fetch):
        ks = [k for b in batches for k in b]
        assert all(node.host[k[0]] == p for k in ks)
        # Ranges another position reads come first.
        foreign = [
            any(
                r[0] != node.group[p] and r[5] == k[1] and node.host[r[2]] == p
                for r in node.rows.tolist()
            )
            for k in ks
        ]
        assert foreign == sorted(foreign, reverse=True)
    # Source 3 is fetched once for both ranks, from the only holder.
    assert [k for k in fetched if k[1] == 3] == [(0, 3, 0, 2048)]
    # Large strided rows are fetched row by row; here the two ranks' halves of the
    # rows tile the tensor, so they merge into one read. Small ones as their span.
    assert [k[3] for k in fetched if k[1] == 2] == [4 * _BIG]
    assert [k[3] for k in fetched if k[1] == 4] == [15 * 128 + 64]
    # Rows are the plan's, reading from the chosen holder; nothing else changes.
    keep = [c for c in range(11) if c not in (1, 2)]
    assert torch.equal(node.rows[:, keep], plan.rows[:, keep])
    for r in node.rows.tolist():
        assert r[5] in {k[1] for k in fetched if k[0] == r[2]}


def test_plan_node_reads_local_trainers_without_mirrors(monkeypatch):
    monkeypatch.setenv("MORI_PULL_NODE_PACK", "0")
    plan = _plan()
    node = plan_node(plan, _exports(), [0, 1], [0, 1], _SMALL, local=[0])
    # Everything trainer rank 0 holds is read from it over XGMI; only source 4,
    # held by rank 1 alone, crosses the network.
    assert {k[1] for k in _fetched(node)} == {4}
    assert node.host == {1: 1} and node.mirror_bytes[0] == 0
    for r, loc in zip(node.rows.tolist(), node.local.tolist()):
        assert loc == (r[5] != 4)
        if loc:
            assert r[2] == 0 and r[1] == 0
    assert not bool((node.local & (node.in_place | node.staged)).any())
    # Every trainer on the node: no network at all, holders balanced by bytes read.
    both = plan_node(plan, _exports(), [0, 1], [0, 1], _SMALL, local=[0, 1])
    assert not _fetched(both) and bool(both.local.all()) and both.host == {}
    assert {r[2] for r in both.rows.tolist() if r[5] in (1, 2)} == {0, 1}
    # Another group's local trainers spend none of the trainers' network sends.
    second = _ROWS.clone()
    second[:, 0] += 2
    two = Plan(plan.dst_names, plan.src_names, torch.cat([_ROWS, second]))
    kw = {"groups": [[0, 1], [2, 3]]}
    later = plan_node(
        two, _exports(), [2, 3], [0, 1], _SMALL, **kw, groups_local=[[0, 1], []]
    )
    alone = plan_node(two, _exports(), [2, 3], [0, 1], _SMALL, groups=[[2, 3]])
    assert _fetched(later) == _fetched(alone)
    assert torch.equal(later.rows, alone.rows)


def _landed(node):
    return [k for batches in node.fetch for b in batches for k in b if k[4] >= 0]


def test_plan_node_lands_sources_only_their_mirror_gpu_reads_in_place():
    plan = _plan()
    node = plan_node(plan, _exports(), [0, 1], [0, 1], _SMALL)
    # Source 0 is read only by rank 0, the GPU on its holder's rail: no mirror.
    assert _landed(node) == [(0, 0, 0, 4096, 0, 0)]
    assert node.in_place.tolist() == [r[5] == 0 for r in node.rows.tolist()]
    assert (0, 0) not in node.offsets and node.land_bytes == [4096, 0]
    # Sources other GPUs also read stay mirrored, with their mirrors unchanged.
    every = plan_node(plan, _exports(), [0, 1], [0, 1], _SMALL, land=[False, False])
    assert not _landed(every) and not bool(every.in_place.any())
    assert every.mirror_bytes[0] == node.mirror_bytes[0] + 4096
    assert node.mirror_bytes[1] == every.mirror_bytes[1]
    assert not bool(node.staged.any()) and node.stage_bytes == [0, 0]
    # vLLM permutes d0 after loading: fetched straight into a staging slot instead.
    plan.meta["views"] = {"d0": {"sizes": [64, 64], "strides": [1, 64], "offset": 0}}
    staged = plan_node(plan, _exports(), [0, 1], [0, 1], _SMALL)
    assert not _landed(staged) and not bool(staged.in_place.any())
    assert staged.staged.tolist() == node.in_place.tolist()
    assert (0, 0) not in staged.offsets and staged.stage_bytes == [4096, 0]
    assert staged.mirror_bytes == node.mirror_bytes
    mirrored = plan_node(plan, _exports(), [0, 1], [0, 1], _SMALL, stage=[False, False])
    assert (
        not bool(mirrored.staged.any()) and mirrored.mirror_bytes == every.mirror_bytes
    )


def test_plan_node_stages_a_permuted_param_only_if_every_row_into_it_can_be():
    """d3 (permuted) reads own-only source 0 and source 3, which rank 1 also reads:
    d3 goes through the mirror, so source 0 is mirrored for d0 as well. A checkpoint
    plan may mix the two in one batch: source 0's rows are staged."""
    rows = torch.tensor(
        [
            [0, 0, 0, 3, 0, 0, 0, 2048, 1, 2048, 2048],
            [0, 0, 0, 3, 2048, 3, 0, 2048, 1, 2048, 2048],
            [1, 0, 0, 5, 0, 3, 0, 2048, 1, 2048, 2048],
            [0, 0, 0, 0, 0, 0, 2048, 2048, 1, 2048, 2048],
        ]
    )
    plan = Plan(_plan().dst_names, _plan().src_names, rows)
    assert plan_node(plan, _exports(), [0, 1], [0, 1], _SMALL).in_place.tolist() == [
        True,
        False,
        False,
        True,
    ]
    plan.meta["views"] = {"d3": {"sizes": [64, 64], "strides": [1, 64], "offset": 0}}
    node = plan_node(plan, _exports(), [0, 1], [0, 1], _SMALL)
    assert not bool(node.in_place.any()) and not bool(node.staged.any())
    assert set(node.offsets) == {(0, 0), (0, 3)}
    plan.meta = {
        "staged_checkpoint": {
            n: {"dtype": "uint8", "shape": [2 * _BIG]} for n in plan.dst_names
        }
    }
    node = plan_node(plan, _exports(), [0, 1], [0, 1], _SMALL)
    assert node.staged.tolist() == [True, False, False, True]
    assert not bool(node.in_place.any()) and set(node.offsets) == {(0, 3)}


def test_plan_node_lands_large_strided_rows_in_place_row_by_row():
    """Rank 0 alone reads a strided slice of source 2 (large rows) and a contiguous
    run of source 3 split over two rows; small strided rows (source 4) keep the
    whole source mirrored."""
    rows = torch.tensor(
        [
            [0, 0, 0, 4, 0, 2, 0, _BIG // 2, 4, _BIG // 2, _BIG],
            [0, 0, 0, 5, 0, 3, 0, 1024, 1, 1024, 1024],
            [0, 0, 0, 5, 1024, 3, 1024, 1024, 1, 1024, 1024],
            [0, 0, 1, 6, 0, 4, 0, 64, 16, 64, 128],
        ]
    )
    plan = Plan(_plan().dst_names, _plan().src_names, rows)
    node = plan_node(plan, _exports(), [0, 1], [0, 1], _SMALL)
    landed = _landed(node)
    assert sorted(k for k in landed if k[1] == 2) == [
        (0, 2, i * _BIG, _BIG // 2, 4, i * _BIG // 2) for i in range(4)
    ]
    assert [k for k in landed if k[1] == 3] == [(0, 3, 0, 2048, 5, 0)]  # merged
    assert node.in_place.tolist() == [True, True, True, False]
    assert set(node.offsets) == {(1, 4)}


def test_plan_node_rounds_follow_the_mirror_batches():
    """With one range per batch, a row's round is the batch that lands its bytes."""
    node = plan_node(_plan(), _exports(), [0, 1], [0, 1], _SMALL, batch=1)
    where = {
        k[1]: i for batches in node.fetch for i, b in enumerate(batches) for k in b
    }
    assert max(len(b) for batches in node.fetch for b in batches) == 1
    assert [r[1] for r in node.rows.tolist()] == [
        where[r[5]] for r in node.rows.tolist()
    ]


def test_plan_node_reads_off_rail_without_a_gpu_on_the_holders_rail():
    node = plan_node(_plan(), _exports(), [0, 1], [0, 5], _SMALL)
    fetched = _fetched(node)
    assert {k[0] for k in fetched if k[1] in (1, 2)} == {0}  # the holder on rail 0
    assert node.offrail_bytes == 15 * 128 + 64  # source 4, held on rail 1 only
    assert [k[0] for k in fetched if k[1] == 4] == [1]
    assert node.host[1] == 0  # by its only consumer


def _two_trainer_nodes():
    """Trainer nodes T1 (ranks 0, 1) and T2 (ranks 2, 3), each holding the model as
    ``_exports`` does, rank s on rail s % 2; two rollout instances [0, 1], [2, 3]."""
    out = []
    for s in range(4):
        mine = [q for q in _SRC_NB if s % 2 in _HOLDERS[q]]
        mems = [(s, q) for q in mine]
        out.append(
            SourceExport(
                s,
                b"xgmi",
                mems,
                {q: (i, 0, _SRC_NB[q]) for i, q in enumerate(mine)},
                rdma_engine=b"rdma",
                rdma_memories=mems,
                host=f"T{s // 2 + 1}",
                rail=s % 2,
            )
        )
    rows = torch.cat([_ROWS, _ROWS + torch.tensor([2] + [0] * 10)])
    return Plan([f"d{i}" for i in range(8)], [f"s{q}" for q in range(5)], rows), out


def _sent_by_host(plans):
    out = {"T1": 0, "T2": 0}
    for node in plans:
        for k in _fetched(node):
            out[f"T{k[0] // 2 + 1}"] += k[3]
    return out


_GROUPS, _RAILS = [[0, 1], [2, 3]], {0: 0, 1: 1, 2: 0, 3: 1}


def _one_tensor():
    """Each instance's rank on rail 0 reads only source 0, held by ranks 0 (T1) and 2 (T2)."""
    plan, sources = _two_trainer_nodes()
    rows = torch.tensor([[d, 0, 0, 0, 0, 0, 0, 4096, 1, 4096, 4096] for d in (0, 2)])
    return Plan(plan.dst_names, plan.src_names, rows), sources


def test_plan_node_spreads_instances_over_trainer_nodes():
    plan, sources = _one_tensor()
    alone = [plan_node(plan, sources, g, [0, 1], _SMALL) for g in _GROUPS]
    assert [_fetched(node)[0][0] for node in alone] == [0, 0]
    joint = [
        plan_node(plan, sources, g, [0, 1], _SMALL, _GROUPS, _RAILS) for g in _GROUPS
    ]
    assert [_fetched(node)[0][0] for node in joint] == [0, 2]

    plan, sources = _two_trainer_nodes()
    joint = [
        plan_node(plan, sources, g, [0, 1], _SMALL, _GROUPS, _RAILS) for g in _GROUPS
    ]
    sent = _sent_by_host(joint)
    assert abs(sent["T1"] - sent["T2"]) <= 4 * _BIG  # within the largest fetch
    for node in joint:
        assert node.offrail_bytes == 0
        assert all(node.host[k[0]] == k[0] % 2 for k in _fetched(node))


_TENSORS: list = []  # device tensors a registration's address can fall in


def test_plan_node_mirrors_two_trainer_nodes_holding_different_layers():
    """Trainer PP across nodes: T1 (ranks 0, 1) holds sources 0-2, T2 (ranks 2, 3) holds
    3-4, rank s on rail s % 2. Each rollout GPU mirrors the trainer GPU on its rail on
    both nodes, so both trainer nodes send and every read stays on-rail."""
    stage = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1}
    sources = []
    for s in range(4):
        mine = [q for q in _SRC_NB if stage[q] == s // 2 and s % 2 in _HOLDERS[q]]
        mems = [(s, q) for q in mine]
        sources.append(
            SourceExport(
                s,
                b"xgmi",
                mems,
                {q: (i, 0, _SRC_NB[q]) for i, q in enumerate(mine)},
                rdma_engine=b"rdma",
                rdma_memories=mems,
                host=f"T{s // 2 + 1}",
                rail=s % 2,
            )
        )
    node = plan_node(_plan(), sources, [0, 1], [0, 1], _SMALL)
    fetched = _fetched(node)
    assert node.offrail_bytes == 0
    assert {k[0] // 2 for k in fetched} == {0, 1}  # both trainer nodes send
    assert all(node.host[k[0]] == k[0] % 2 for k in fetched)  # on-rail
    assert {h for s, h in node.host.items() if s // 2 == 0} == {0, 1}
    assert {h for s, h in node.host.items() if s // 2 == 1} <= {0, 1}
    for r in node.rows.tolist():
        assert stage[r[5]] == r[2] // 2  # read from its own stage


class _Reg:
    """A registration at a device address; packed, an id that unpacks to it."""

    def __init__(self, ptr):
        self.ptr = int(ptr)
        self.id = next(_ids).to_bytes(8, "little")
        _BY_ID[self.id] = self

    def pack(self):
        return self.id


def _at(mem, off, n):
    """``n`` bytes at ``off`` in a registration or a trainer memory (``_MEMS``)."""
    if not isinstance(mem, _Reg):
        return _MEMS[mem][off : off + n]
    addr = mem.ptr + off
    for t in _TENSORS:
        p = t.data_ptr()
        if p <= addr and addr + n <= p + t.numel() * t.element_size():
            return _flat(t)[addr - p : addr - p + n]
    raise AssertionError(f"no tensor holds {n} bytes at {addr:#x}")


class _Status:
    def Wait(self):
        pass

    def Succeeded(self):
        return True

    def InProgress(self):
        return False


class _Engine:
    def __init__(self, name, cfg):
        pass

    def create_backend(self, kind, cfg):
        pass

    def register_remote_engine(self, desc):
        pass

    def allocate_transfer_uid(self):
        return 0

    def get_engine_desc(self):
        return types.SimpleNamespace(pack=lambda: b"eng")

    # Copies finish before the reads report completion, as MORI's do.
    def batch_read(self, ld, lo, rd, ro, sz, uids):
        for l, los, r, ros, sizes in zip(ld, lo, rd, ro, sz):
            for a, b, n in zip(los, ros, sizes):
                _at(l, a, n).copy_(_at(r, b, n))
        torch.cuda.current_stream().synchronize()
        return [_Status() for _ in sz]


class _StridedEngine(_Engine):
    def batch_read_strided(self, ld, lo, rd, ro, sz, nr, lp, rp, uids):
        for l, los, r, ros, sizes, nrs, lps, rps in zip(ld, lo, rd, ro, sz, nr, lp, rp):
            for a, b, n, k, pa, pb in zip(los, ros, sizes, nrs, lps, rps):
                for i in range(k):
                    _at(l, a + i * pa, n).copy_(_at(r, b + i * pb, n))
        torch.cuda.current_stream().synchronize()
        return [_Status() for _ in sz]


@pytest.fixture(params=[_Engine, _StridedEngine], ids=["plain", "strided"])
def mori(monkeypatch, request):
    io = types.ModuleType("mori.io")
    io.IOEngine = request.param
    io.IOEngineConfig = io.RdmaBackendConfig = io.XgmiBackendConfig = (
        lambda **kw: types.SimpleNamespace(**kw)
    )
    io.BackendType = types.SimpleNamespace(RDMA="rdma", XGMI="xgmi")
    io.EngineDesc = types.SimpleNamespace(unpack=lambda b: b)
    io.MemoryDesc = types.SimpleNamespace(unpack=lambda b: _BY_ID.get(b, b))
    monkeypatch.setitem(sys.modules, "mori", types.ModuleType("mori"))
    monkeypatch.setitem(sys.modules, "mori.io", io)
    for m in (mwt, mn):
        monkeypatch.setattr(m, "_register", lambda eng, ptr, nbytes, device: _Reg(ptr))
    monkeypatch.setattr(mn, "_allocation_of", lambda ptr, segments: (ptr, 0))
    yield request.param is _StridedEngine
    _MEMS.clear()
    _BY_ID.clear()
    _TENSORS.clear()


class _Group:
    """``exchange`` for ranks running in threads of one process."""

    def __init__(self, n):
        self.barrier, self.vals = threading.Barrier(n, timeout=30), [None] * n

    def exchange(self, i):
        def ex(obj):
            self.vals[i] = obj
            self.barrier.wait()
            out = list(self.vals)
            self.barrier.wait()
            return out

        return ex


def test_node_exchange_gathers_across_processes_without_a_group():
    key, n, out, errors = f"test-{os.getpid()}-{next(_ids)}", 3, [None] * 3, []

    def rank(i):
        try:
            ex = mn.NodeExchange(key, n, i, timeout_s=30)
            out[i] = (ex({"rank": i}), ex(i * 10))
        except BaseException as e:  # noqa: BLE001 - re-raised in the test thread
            errors.append(e)

    threads = [threading.Thread(target=rank, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert out == [([{"rank": 0}, {"rank": 1}, {"rank": 2}], [0, 10, 20])] * n


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("in_place", [True, False], ids=["in-place", "mirrors-only"])
@pytest.mark.parametrize("permuted", [False, True], ids=["as-loaded", "permuted"])
@pytest.mark.parametrize("rails", [[0, 1], [0, 5]])
@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_node_sync_reads_every_row(mori, monkeypatch, rails, permuted, in_place, pack):
    """With ``permuted``, vLLM transposes ``d0`` (64 x 64 bytes) after loading: the
    reader stages it and moves it into place, as on one node, its bytes fetched
    straight into the staging slot. Otherwise source 0 lands straight in ``d0``.
    With in-place landing off, both go through the mirror. With ``pack``, mirrors
    hold their strided reads contiguously once landed."""
    monkeypatch.setattr(
        mn,
        "_rails",
        lambda sources, exchange, device: (
            {s.src_rank: s.rail for s in sources},
            list(rails),
        ),
    )
    monkeypatch.setenv("MORI_PULL_RDMA_IN_PLACE", "1" if in_place else "0")
    monkeypatch.setenv("MORI_PULL_NODE_PACK", "1" if pack else "0")
    monkeypatch.setenv("MORI_PULL_SLOW_SYNC_S", "0")
    monkeypatch.setattr(torch.cuda, "memory_snapshot", list)
    gen = torch.Generator().manual_seed(0)
    src = {
        q: torch.randint(0, 255, (n,), dtype=torch.uint8, generator=gen).cuda()
        for q, n in _SRC_NB.items()
    }
    for s, q in ((s, q) for s in (0, 1) for q in _SRC_NB if s in _HOLDERS[q]):
        _MEMS[(s, q)] = src[q]
    plan, exports = _plan(), _exports()
    view = {"sizes": [64, 64], "strides": [1, 64], "offset": 0}
    if permuted:
        plan.meta["views"] = {"d0": view}
    group, key = _Group(2), f"test-{os.getpid()}-{next(_ids)}"
    readers, params, errors = [None, None], [None, None], []

    def rank(d):
        try:
            torch.cuda.set_device(0)
            rows = plan.rows[plan.rows[:, 0] == d]
            params[d] = {
                f"d{q}": torch.zeros(_DST_NB[q], dtype=torch.uint8, device="cuda")
                for q in rows[:, 3].tolist()
            }
            _TENSORS.extend(params[d].values())
            r = MoriNodeReader(
                plan,
                d,
                params[d],
                exports,
                group=[0, 1],
                host="h",
                exchange=group.exchange(d),
                signal_key=key,
                window=2,
                batch=_BIG,
            )
            _TENSORS.extend([r.mirror, *r.reader.slots, r.reader.unstage_buf])
            readers[d] = r
            for _ in range(2):  # trainer weights change between syncs
                group.barrier.wait()
                if d == 0:
                    for t in src.values():
                        t.add_(1)
                    torch.cuda.synchronize()
                group.barrier.wait()
                r.sync()
                group.barrier.wait()
                for row in rows.tolist():
                    if permuted and row[3] == 0:
                        want = src[0].view(64, 64).t().reshape(-1)
                        assert torch.equal(params[d]["d0"], want)
                        continue
                    want = src[row[5]].as_strided(
                        (row[8], row[7]), (row[10], 1), row[6]
                    )
                    got = params[d][f"d{row[3]}"].as_strided(
                        (row[8], row[7]), (row[9], 1), row[4]
                    )
                    assert torch.equal(got, want), row
            ref = read_hashes(rows, {q: _flat(t) for q, t in src.items()}, 5, 6, 10)
            assert torch.equal(r.hashes(), ref)
        except BaseException as e:  # noqa: BLE001 - re-raised in the test thread
            errors.append(e)
            group.barrier.abort()

    threads = [threading.Thread(target=rank, args=(d,)) for d in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    if errors:
        raise errors[0]
    assert readers[1].in_bytes > 0
    assert sum(r.out_bytes for r in readers) == sum(r.in_bytes for r in readers)
    for r in readers:  # what the vLLM worker logs for every reader
        assert r.strided == mori and r.staging_bytes > 0
    assert set(readers[0].views) == ({0} if permuted else set())
    assert readers[0].land_bytes == (4096 if in_place and not permuted else 0)
    assert readers[0].stage_bytes == (4096 if in_place and permuted else 0)
    assert readers[1].land_bytes == readers[1].stage_bytes == 0
    assert sum(len(r.calls) for r in readers) > 2  # several mirror batches, gated


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("permuted", [False, True], ids=["as-loaded", "permuted"])
def test_node_sync_reads_local_trainer_over_xgmi(mori, monkeypatch, permuted):
    """Trainer rank 0 is on the rollout node: its sources are read from its own
    export, ungated, while rank 1's go through the mirrors; both syncs right."""
    monkeypatch.setattr(
        mn,
        "_rails",
        lambda sources, exchange, device: (
            {s.src_rank: s.rail for s in sources},
            [0, 1],
        ),
    )
    monkeypatch.setenv("MORI_PULL_SLOW_SYNC_S", "0")
    monkeypatch.setattr(torch.cuda, "memory_snapshot", list)
    gen = torch.Generator().manual_seed(2)
    src = {
        q: torch.randint(0, 255, (n,), dtype=torch.uint8, generator=gen).cuda()
        for q, n in _SRC_NB.items()
    }
    for s, q in ((s, q) for s in (0, 1) for q in _SRC_NB if s in _HOLDERS[q]):
        _MEMS[(s, q)] = src[q]
    plan, exports = _plan(), _exports()
    if permuted:
        plan.meta["views"] = {
            "d0": {"sizes": [64, 64], "strides": [1, 64], "offset": 0}
        }
    group, key = _Group(2), f"test-{os.getpid()}-{next(_ids)}"
    readers, errors = [None, None], []

    def rank(d):
        try:
            torch.cuda.set_device(0)
            rows = plan.rows[plan.rows[:, 0] == d]
            params = {
                f"d{q}": torch.zeros(_DST_NB[q], dtype=torch.uint8, device="cuda")
                for q in rows[:, 3].tolist()
            }
            _TENSORS.extend(params.values())
            r = MoriNodeReader(
                plan,
                d,
                params,
                exports,
                group=[0, 1],
                host="h",
                exchange=group.exchange(d),
                signal_key=key,
                window=2,
                batch=_BIG,
                local_trainers=[0],
            )
            _TENSORS.extend([r.mirror, *r.reader.slots, r.reader.unstage_buf])
            readers[d] = r
            for _ in range(2):
                group.barrier.wait()
                if d == 0:
                    for t in src.values():
                        t.add_(1)
                    torch.cuda.synchronize()
                group.barrier.wait()
                r.sync()
                group.barrier.wait()
                if permuted and d == 0:
                    want = src[0].view(64, 64).t().reshape(-1)
                    assert torch.equal(params["d0"], want)
                ref = read_hashes(rows, {q: _flat(t) for q, t in src.items()}, 5, 6, 10)
                assert torch.equal(r.hashes(), ref)
        except BaseException as e:  # noqa: BLE001 - re-raised in the test thread
            errors.append(e)
            group.barrier.abort()

    threads = [threading.Thread(target=rank, args=(d,)) for d in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    if errors:
        raise errors[0]
    node = readers[0].node
    assert node.host == {1: 1} and bool(node.local.any())
    assert {k[1] for b in node.fetch for bb in b for k in bb} == {4}
    assert all(r.local_bytes > 0 for r in readers)
    assert readers[0].hosts == [1] and readers[1].hosts == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_node_sync_engine_split_over_machines(mori, monkeypatch):
    """One engine's two ranks on two machines: each rank is its own node group,
    with its own signals and exchange, and still reads every row of its own."""
    monkeypatch.setattr(
        mn,
        "_rails",
        lambda sources, exchange, device: (
            {s.src_rank: s.rail for s in sources},
            [0] * len(exchange(None)),
        ),
    )
    monkeypatch.setenv("MORI_PULL_SLOW_SYNC_S", "0")
    monkeypatch.setattr(torch.cuda, "memory_snapshot", list)
    gen = torch.Generator().manual_seed(1)
    src = {
        q: torch.randint(0, 255, (n,), dtype=torch.uint8, generator=gen).cuda()
        for q, n in _SRC_NB.items()
    }
    for s, q in ((s, q) for s in (0, 1) for q in _SRC_NB if s in _HOLDERS[q]):
        _MEMS[(s, q)] = src[q]
    plan, exports = _plan(), _exports()
    keys = [f"test-{os.getpid()}-{next(_ids)}" for _ in range(2)]
    errors = []

    def rank(d):
        try:
            torch.cuda.set_device(0)
            rows = plan.rows[plan.rows[:, 0] == d]
            params = {
                f"d{q}": torch.zeros(_DST_NB[q], dtype=torch.uint8, device="cuda")
                for q in rows[:, 3].tolist()
            }
            _TENSORS.extend(params.values())
            r = MoriNodeReader(
                plan,
                d,
                params,
                exports,
                group=[d],
                host=f"h{d}",
                exchange=lambda obj: [obj],
                signal_key=keys[d],
                groups=[[0], [1]],
                window=2,
                batch=_BIG,
            )
            _TENSORS.extend([r.mirror, *r.reader.slots, r.reader.unstage_buf])
            r.sync()
            ref = read_hashes(rows, {q: _flat(t) for q, t in src.items()}, 5, 6, 10)
            assert torch.equal(r.hashes(), ref)
            assert r.in_bytes == r.out_bytes == 0  # no peer on its machine
        except BaseException as e:  # noqa: BLE001 - re-raised in the test thread
            errors.append(e)

    threads = [threading.Thread(target=rank, args=(d,)) for d in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    if errors:
        raise errors[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("direct", [True, False], ids=["staged", "mirrors-only"])
def test_node_sync_stages_checkpoint_tensors_for_load(mori, monkeypatch, direct):
    """Online FP8: the plan's destinations are checkpoint tensors, staged in slot
    batches and handed to ``load``. Source 0's bytes are fetched straight into the
    slot; the rest come from the mirrors, each batch gated on its rounds."""
    monkeypatch.setattr(
        mn,
        "_rails",
        lambda sources, exchange, device: (
            {s.src_rank: s.rail for s in sources},
            [0, 1],
        ),
    )
    monkeypatch.setenv("MORI_PULL_RDMA_IN_PLACE", "1" if direct else "0")
    monkeypatch.setattr(torch.cuda, "memory_snapshot", list)
    gen = torch.Generator().manual_seed(1)
    src = {
        q: torch.randint(0, 255, (n,), dtype=torch.uint8, generator=gen).cuda()
        for q, n in _SRC_NB.items()
    }
    for s, q in ((s, q) for s in (0, 1) for q in _SRC_NB if s in _HOLDERS[q]):
        _MEMS[(s, q)] = src[q]
    plan, exports = _plan(), _exports()
    plan.meta = {
        "round_bytes": 4096,
        "staged_checkpoint": {
            f"d{q}": {"dtype": "uint8", "shape": [n]} for q, n in _DST_NB.items()
        },
    }
    group, key = _Group(2), f"test-{os.getpid()}-{next(_ids)}"
    readers, errors = [None, None], []

    def rank(d):
        try:
            torch.cuda.set_device(0)
            rows = plan.rows[plan.rows[:, 0] == d]
            r = MoriNodeReader(
                plan,
                d,
                {},
                exports,
                group=[0, 1],
                host="h",
                exchange=group.exchange(d),
                signal_key=key,
                window=2,
                batch=_BIG,
            )
            _TENSORS.extend([r.mirror, *r.reader.slots])
            readers[d] = r
            assert len(r.reader.batches) > 1
            for _ in range(2):
                group.barrier.wait()
                if d == 0:
                    for t in src.values():
                        t.add_(1)
                    torch.cuda.synchronize()
                group.barrier.wait()
                loaded: dict[str, torch.Tensor] = {}
                st = r.sync(lambda ws, loaded=loaded: loaded.update(ws), verify=True)
                group.barrier.wait()
                assert st["load_s"] >= 0 and sorted(loaded) == sorted(
                    f"d{q}" for q in set(rows[:, 3].tolist())
                )
                for row in rows.tolist():
                    want = src[row[5]].as_strided(
                        (row[8], row[7]), (row[10], 1), row[6]
                    )
                    got = loaded[f"d{row[3]}"].as_strided(
                        (row[8], row[7]), (row[9], 1), row[4]
                    )
                    assert torch.equal(got, want), row
                ref = read_hashes(rows, {q: _flat(t) for q, t in src.items()}, 5, 6, 10)
                assert torch.equal(r.hashes(), ref)
        except BaseException as e:  # noqa: BLE001 - re-raised in the test thread
            errors.append(e)
            group.barrier.abort()

    threads = [threading.Thread(target=rank, args=(d,)) for d in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    if errors:
        raise errors[0]
    assert readers[0].checkpoint and readers[0].land_bytes == 0
    assert readers[0].stage_bytes == (4096 if direct else 0)
    assert readers[1].in_bytes > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("fault", ["none", "late", "lost"])
def test_node_debug_finds_bytes_written_after_completion(
    mori, monkeypatch, caplog, fault
):
    """``MORI_PULL_NODE_DEBUG``: the mirror bytes of the first batch that owns a chunk
    are overwritten with the sentinel as the batch completes. ``late``: they come back
    5 ms later, before the recheck, so the chunk shows as changed and the sync is
    still right. ``lost``: they never do, and readers copy the sentinel into vLLM's
    weights."""
    monkeypatch.setattr(
        mn,
        "_rails",
        lambda sources, exchange, device: (
            {s.src_rank: s.rail for s in sources},
            [0, 1],
        ),
    )
    monkeypatch.setenv("MORI_PULL_RDMA_IN_PLACE", "0")
    monkeypatch.setenv("MORI_PULL_NODE_DEBUG", "1")
    monkeypatch.setenv("MORI_PULL_NODE_DEBUG_DELAY_MS", "50")
    monkeypatch.setattr(torch.cuda, "memory_snapshot", list)
    gen = torch.Generator().manual_seed(2)
    src = {
        q: torch.randint(0, 255, (n,), dtype=torch.uint8, generator=gen).cuda()
        for q, n in _SRC_NB.items()
    }
    for t in src.values():  # no sentinel bytes in the weights themselves
        t[(t == mn._MIRROR_FILL) | (t == mn._SCRATCH_FILL)] = 0
    for s, q in ((s, q) for s in (0, 1) for q in _SRC_NB if s in _HOLDERS[q]):
        _MEMS[(s, q)] = src[q]
    plan, exports = _plan(), _exports()
    real = MoriNodeReader._debug_batch

    def debug_batch(self, i):
        if fault != "none" and self.debug_chunks[i] and not any(self.debug_chunks[:i]):
            spans = [
                (self.node.offsets[(s, q)] + so, n)
                for s, q, so, n, dp, _ in self.node.fetch[self.me][i]
                if dp < 0
            ]
            saved = [self.mirror[a : a + n].clone() for a, n in spans]
            for a, n in spans:
                self.mirror[a : a + n].fill_(mn._MIRROR_FILL)
            torch.cuda.synchronize()
            if fault == "late":

                def arrive():
                    time.sleep(0.005)
                    for (a, n), b in zip(spans, saved):
                        self.mirror[a : a + n].copy_(b)
                    torch.cuda.synchronize()

                threading.Thread(target=arrive).start()
        real(self, i)

    monkeypatch.setattr(MoriNodeReader, "_debug_batch", debug_batch)
    group, key = _Group(2), f"test-{os.getpid()}-{next(_ids)}"
    readers, params, errors, rights = [None, None], [None, None], [], [None, None]

    def rank(d):
        try:
            torch.cuda.set_device(0)
            rows = plan.rows[plan.rows[:, 0] == d]
            params[d] = {
                f"d{q}": torch.zeros(_DST_NB[q], dtype=torch.uint8, device="cuda")
                for q in rows[:, 3].tolist()
            }
            _TENSORS.extend(params[d].values())
            r = MoriNodeReader(
                plan,
                d,
                params[d],
                exports,
                group=[0, 1],
                host="h",
                exchange=group.exchange(d),
                signal_key=key,
                window=2,
                batch=_BIG,
            )
            _TENSORS.extend([r.mirror, *r.reader.slots, r.reader.unstage_buf])
            readers[d] = r
            group.barrier.wait()
            r.sync()
            group.barrier.wait()
            rights[d] = all(
                torch.equal(
                    params[d][f"d{row[3]}"].as_strided(
                        (row[8], row[7]), (row[9], 1), row[4]
                    ),
                    src[row[5]].as_strided((row[8], row[7]), (row[10], 1), row[6]),
                )
                for row in rows.tolist()
            )
        except BaseException as e:  # noqa: BLE001 - re-raised in the test thread
            errors.append(e)
            group.barrier.abort()

    with caplog.at_level("WARNING", logger=mn.__name__):
        threads = [threading.Thread(target=rank, args=(d,)) for d in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
    if errors:
        raise errors[0]
    logs = [m for m in caplog.messages if m.startswith("MORI node debug")]
    assert len(logs) == 2
    faulted = sum(1 for r in readers if any(r.debug_chunks))
    assert faulted > 0
    assert all(rights) == (fault != "lost")
    changed = sum(int(re.search(r"; (\d+) mirror chunks changed", m)[1]) for m in logs)
    sentinel = sum(
        int(re.search(r"; (\d+) of \d+ reads from mirrors left", m)[1]) for m in logs
    )
    assert changed == (faulted if fault == "late" else 0)
    assert (sentinel > 0) == (fault == "lost")


class _LateStatus(_Status):
    def __init__(self, at):
        self.at = at

    def Wait(self):
        time.sleep(max(0.0, self.at - time.perf_counter()))

    def InProgress(self):
        return time.perf_counter() < self.at


class _StallingEngine(_Engine):
    """Network reads complete 20 ms after they are issued; rank 0's first XGMI
    batch_read blocks for ``stall_s``, like MORI's setup on first use."""

    stall_s = 1.5
    stalled: ClassVar[list] = []

    def __init__(self, name, cfg):
        self.name = name

    def batch_read(self, ld, lo, rd, ro, sz, uids):
        if "-dst0-" in self.name and not self.stalled:
            self.stalled.append(time.perf_counter())
            time.sleep(self.stall_s)
        statuses = super().batch_read(ld, lo, rd, ro, sz, uids)
        if "-node" not in self.name:
            return statuses
        return [_LateStatus(time.perf_counter() + 0.02) for _ in statuses]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("poller", [True, False], ids=["poller", "reader-polls"])
def test_node_sync_flags_batches_while_a_read_blocks(mori, monkeypatch, poller):
    """Rank 0's first XGMI read blocks for longer than the sync timeout. With the poller
    its network batches are still flagged, so rank 1's gates pass and both syncs are
    right; when the reading thread polls between its reads, rank 1 times out waiting
    on rank 0's mirror."""
    if mori:
        pytest.skip("the read path doesn't matter here")
    monkeypatch.setattr(
        mn,
        "_rails",
        lambda sources, exchange, device: (
            {s.src_rank: s.rail for s in sources},
            [0, 1],
        ),
    )
    monkeypatch.setenv("MORI_PULL_NODE_POLLER", "1" if poller else "0")
    monkeypatch.setenv("MORI_PULL_RDMA_IN_PLACE", "0")
    monkeypatch.setattr(torch.cuda, "memory_snapshot", list)
    monkeypatch.setattr(sys.modules["mori.io"], "IOEngine", _StallingEngine)
    monkeypatch.setattr(_StallingEngine, "stalled", [])
    gen = torch.Generator().manual_seed(3)
    src = {
        q: torch.randint(0, 255, (n,), dtype=torch.uint8, generator=gen).cuda()
        for q, n in _SRC_NB.items()
    }
    for s, q in ((s, q) for s in (0, 1) for q in _SRC_NB if s in _HOLDERS[q]):
        _MEMS[(s, q)] = src[q]
    plan, exports = _plan(), _exports()
    group, key = _Group(2), f"test-{os.getpid()}-{next(_ids)}"
    errors, rights = [], [None, None]

    def rank(d):
        try:
            torch.cuda.set_device(0)
            rows = plan.rows[plan.rows[:, 0] == d]
            params = {
                f"d{q}": torch.zeros(_DST_NB[q], dtype=torch.uint8, device="cuda")
                for q in rows[:, 3].tolist()
            }
            _TENSORS.extend(params.values())
            r = MoriNodeReader(
                plan,
                d,
                params,
                exports,
                group=[0, 1],
                host="h",
                exchange=group.exchange(d),
                signal_key=key,
                window=1,
                batch=_SMALL,
                timeout_s=1.0,
            )
            _TENSORS.extend([r.mirror, *r.reader.slots, r.reader.unstage_buf])
            group.barrier.wait()
            r.sync()
            rights[d] = all(
                torch.equal(
                    params[f"d{row[3]}"].as_strided(
                        (row[8], row[7]), (row[9], 1), row[4]
                    ),
                    src[row[5]].as_strided((row[8], row[7]), (row[10], 1), row[6]),
                )
                for row in rows.tolist()
            )
        except BaseException as e:  # noqa: BLE001 - re-raised in the test thread
            errors.append(e)

    threads = [threading.Thread(target=rank, args=(d,)) for d in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert _StallingEngine.stalled
    if poller:
        if errors:
            raise errors[0]
        assert rights == [True, True]
    else:
        assert any(isinstance(e, TimeoutError) for e in errors), errors


def test_wait_gate_stall_no_progress():
    """Frozen peer landed counters trip the soft stall before the hard timeout."""
    r = object.__new__(MoriNodeReader)
    r.dst_rank = 0
    r.timeout_s = 30.0
    r.gate_stall_s = 0.05
    r._sync = {"v": 1}
    r.signals = types.SimpleNamespace(landed=[(1 << 24) | 5, (1 << 24) | 5])
    r.report = lambda why: why
    t0 = time.perf_counter()
    with pytest.raises(TimeoutError, match="no landed progress"):
        r._wait(lambda: False, "mirror batches up to 10", t0, {0: 10, 1: 10})
    assert time.perf_counter() - t0 < 2.0


def test_advance_batch_soft_timeout(monkeypatch):
    """A head batch that stays InProgress past BATCH_SOFT_S raises on the poller path."""

    class _Stuck:
        def InProgress(self):
            return True

    r = object.__new__(MoriNodeReader)
    r.dst_rank = 0
    r.me = 3
    r.batch_soft_s = 0.05
    r.window = 1
    r.calls = [object()]  # unused once next is past
    r.debug = False
    r._sync = {
        "next": 1,
        "inflight": deque([(_Stuck(),)]),
        "inflight_t": deque([time.perf_counter() - 1.0]),
        "issued": [0.0],
        "ready": [],
        "failures": [],
        "wait_s": 0.0,
        "t0": time.perf_counter(),
        "v": 1,
    }
    with pytest.raises(TimeoutError, match="still in flight"):
        r._advance_inner(block=False)


def test_gate_any_returns_ready_holders_without_waiting_on_slow():
    """G7: wait_any returns the fast holder as soon as it lands; slow stays out."""
    r = object.__new__(MoriNodeReader)
    r.dst_rank = 0
    r.timeout_s = 5.0
    r.gate_stall_s = 15.0
    r.poller = False
    r._advance = lambda block=False: None
    r._poll_error = lambda: None
    r.report = lambda why: why
    v = 1
    # position 0 already past batch 3; position 1 still at batch 1
    r.signals = types.SimpleNamespace(landed=[(v << 24) | 4, (v << 24) | 1])
    r._sync = {
        "v": v,
        "t0": time.perf_counter(),
        "gate_s": 0.0,
        "gate_calls": 0,
        "gate_waits": [],
    }
    ready = r._gate_any(3, {0, 1})
    assert ready == {0}


def test_weight_reader_issues_holder_parts_as_ready(monkeypatch):
    """G7 scheduler: stage-2 issues for holder 0 before holder 1 lands the same round."""
    from mori.pull.exec import weight_transfer as wt

    monkeypatch.setenv("MORI_PULL_NODE_GATE", "holder")
    monkeypatch.setenv("MORI_PULL_NODE_OVERLAP", "1")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)

    issued: list[tuple] = []
    land_events: dict[int, threading.Event] = {
        0: threading.Event(),
        1: threading.Event(),
    }
    land_events[0].set()  # holder 0 ready immediately

    class _Gate:
        def __call__(self, rnd: int) -> None:
            raise AssertionError("full-round gate should not run in holder mode")

        def wait_any(self, rnd: int, remaining: set[int]) -> set[int]:
            # Wait until at least one remaining holder has been marked ready.
            while True:
                ready = {h for h in remaining if land_events[h].is_set()}
                if ready:
                    return ready
                time.sleep(0.001)

    class _Eng:
        def allocate_transfer_uid(self):
            return 0

        def batch_read(self, *args, **kwargs):
            # args layout from _issue: we record which remote groups via lo lengths
            issued.append(("read", time.perf_counter(), args))
            if len(issued) == 1:
                # After first part issues, release the slow holder.
                land_events[1].set()

            class _St:
                def Wait(self):
                    return None

                def Succeeded(self):
                    return True

            return [_St()]

        def batch_read_strided(self, *args, **kwargs):
            return self.batch_read(*args, **kwargs)

    reader = object.__new__(wt.MoriWeightReader)
    reader.dst_rank = 0
    reader.device = torch.device("cpu")
    reader.window = 2
    reader.strided = False
    reader.src_holder = {10: 0, 11: 1}  # trainer src -> node position
    reader.calls_by_src = {
        0: {
            10: ([object()], [0], [object()], [0], [8], [1], [8], [8]),
            11: ([object()], [0], [object()], [0], [8], [1], [8], [8]),
        }
    }
    reader.calls = [_merge_for_test(reader.calls_by_src[0])]
    reader.call_rounds = [0]
    reader.direct_copies = {}
    reader.unstage = {}
    reader.fetched = []
    reader.staged = []
    reader.staged_rounds = {}
    reader.relay = None
    reader.entries = []
    reader.bytes = 16
    reader.slots = []
    reader.views = {}
    reader.tensors = {}
    reader.eng = _Eng()
    reader.in_call = None
    reader.fetch = None

    st = reader.sync(gate=_Gate())
    assert st["gate_parts_issued"] == 2
    assert len(issued) == 2
    # First issue happened while holder 1 was still not ready.
    assert land_events[1].is_set()


def _merge_for_test(parts: dict):
    from mori.pull.exec.weight_transfer import _merge_calls

    return _merge_calls(list(parts.values()))


def test_direct_copies_wait_for_own_mirror_gate(monkeypatch):
    """Own-GPU mirror copies must not run before the holder for that mirror lands.

    Regression for the Monaco cross-node startup check: moving direct_copies ahead of
    the round gate copied 0xA5 sentinel bytes from an unfilled mirror into vLLM.
    """
    from mori.pull.exec import weight_transfer as wt

    monkeypatch.setenv("MORI_PULL_NODE_GATE", "holder")
    monkeypatch.setenv("MORI_PULL_NODE_OVERLAP", "1")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)

    mirror = torch.full((8,), 0xA5, dtype=torch.uint8)
    dst = torch.zeros(8, dtype=torch.uint8)
    landed = threading.Event()
    order: list[str] = []

    class _Gate:
        def __call__(self, rnd: int) -> None:
            raise AssertionError("full-round gate should not run in holder mode")

        def wait_any(self, rnd: int, remaining: set[int]) -> set[int]:
            order.append(f"wait:{sorted(remaining)}")
            if not landed.wait(timeout=2.0):
                raise TimeoutError("holder never landed")
            return set(remaining)

    reader = object.__new__(wt.MoriWeightReader)
    reader.dst_rank = 0
    reader.device = torch.device("cpu")
    reader.window = 1
    reader.strided = False
    reader.src_holder = {10: 0}  # trainer src 10 mirrored at position 0 (this GPU)
    reader.calls_by_src = {}
    reader.calls = []
    reader.call_rounds = []
    reader.direct_copies = {0: [(10, (dst, mirror))]}
    reader.unstage = {}
    reader.fetched = []
    reader.staged = []
    reader.staged_rounds = {}
    reader.relay = None
    reader.entries = []
    reader.bytes = 8
    reader.slots = []
    reader.views = {}
    reader.tensors = {}
    reader.eng = object()
    reader.in_call = None
    reader.fetch = None

    def release_then_check():
        time.sleep(0.05)
        # Copy must not have happened yet: destination still zeros, not sentinel.
        assert torch.equal(
            dst, torch.zeros(8, dtype=torch.uint8)
        ), "direct_copy ran before own-mirror holder landed"
        order.append("land")
        mirror[:] = torch.arange(8, dtype=torch.uint8)
        landed.set()

    t = threading.Thread(target=release_then_check)
    t.start()
    st = reader.sync(gate=_Gate())
    t.join(timeout=2.0)
    assert order[0].startswith("wait:")
    assert "land" in order
    assert torch.equal(dst, torch.arange(8, dtype=torch.uint8))
    assert st["seconds"] >= 0.0


def test_xgmi_window_defaults_env_and_no_cap(monkeypatch):
    from mori.pull.exec.node_reader import _xgmi_window

    monkeypatch.delenv("MORI_PULL_XGMI_WINDOW", raising=False)
    assert _xgmi_window(None) == 1 << 30
    monkeypatch.setenv("MORI_PULL_XGMI_WINDOW", "5")
    assert _xgmi_window(None) == 5
    assert _xgmi_window(3) == 3
    # window <= 0 means no cap on stage-2 rounds in flight.
    assert _xgmi_window(0) == _xgmi_window(-1) == 1 << 30
    # The one-node reader and the node reader share one rule.
    from mori.pull.exec.weight_transfer import stage2_window

    assert _xgmi_window is stage2_window
    monkeypatch.setenv("MORI_PULL_XGMI_WINDOW", "3")
    assert (
        stage2_window(None) == 3
        and stage2_window(2) == 2
        and stage2_window(0) == 1 << 30
    )
