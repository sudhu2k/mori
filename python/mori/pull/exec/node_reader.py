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

"""Cross-node MORI weight sync: mirror the trainer GPUs on the rollout node over their
rails, then run the single-node reader against the mirrors.

``plan_node``: for the plan ranks on one rollout node, every plan source tensor gets
one trainer holder, on the rail of one of the node's GPUs where possible (among
several, the one whose rail and trainer GPU carry the fewest bytes so far, counting
what the trainer GPU sends to the instances planned before). The GPU on that rail
keeps a mirror of the holder: the byte ranges the node's ranks read, at the
trainer's own offsets, fetched once over the network. A holder with no node GPU on
its rail is mirrored off-rail by the consumer that lands the fewest bytes. A source
whose only reader on the node is its mirror's GPU skips the mirror and is fetched
straight into that GPU's parameters, or into the staging slot it is read through
(permuted parameters, online-FP8 checkpoint tensors) as the reader works through
them, so mirrors hold only what other GPUs read and what needs a local copy. The
plan rows are unchanged except for their source rank (the holder) and round (the
network batch that lands their bytes).

``MoriNodeReader`` runs one rank's part: it fetches the mirrors it hosts and the
parameters it lands in place in batches, flagging each landed batch in a per-node
shared-memory area, while
``MoriWeightReader`` reads the node plan from every mirror as if the trainers were
on this node, over XGMI and by local copies, each round once its batches have
landed. Strided reads, permuted parameters and per-row hashes are the single-node
reader's. A mirror is fetched again only after every consumer has released the
previous version. There is no barrier.
"""

from __future__ import annotations

import bisect
import logging
import math
import mmap
import os
import threading
import time
import weakref
from collections import defaultdict, deque
from collections.abc import Callable, Collection, Mapping
from typing import Any

import torch

from mori.pull.exec.weight_transfer import (
    MoriCheckpointReader,
    MoriWeightReader,
    _allocation_of,
    _connect,
    _drain,
    _issue,
    _new_engine,
    _read_calls,
    _register,
    check_bounds,
    stage2_window,
)
from mori.pull.plan.exports import SourceExport
from mori.pull.plan.node import (
    _ALIGN,
    _aligned,
    in_place_enabled,
    merge_pieces,
    plan_node,
    row_pieces,
    small_row_bytes,
)
from mori.pull.plan.plan import _DO, _DP, _DS, _NR, _RB, _ROUND, _SP, _SRC, Plan
from mori.pull.plan.topology import gpu_rail
from mori.pull.torch.pack import apply_pack

logger = logging.getLogger(__name__)

__all__ = ["MoriNodeReader", "NodeExchange"]

# MORI_PULL_NODE_DEBUG=1: mirrors and packing scratch filled with these bytes before
# every sync, mirror hashes checked per 1 MB chunk when each network batch completes
# and again MORI_PULL_NODE_DEBUG_DELAY_MS later, before packing.
_DEBUG_CHUNK = 1 << 20
_MIRROR_FILL, _SCRATCH_FILL = 0xA5, 0x5A


def _rails(sources: list, exchange: Callable[[Any], list], device: int):
    """(trainer rank -> its GPU's own rail, the rail each rank of the group reads
    through), or (None, None) when any is unknown (``rail_topology``)."""
    src_rail = {s.src_rank: s.rail for s in sources}
    topo = gpu_rail(device)
    dst_rail = [int(d) for d in exchange(topo.rail if topo is not None else -1)]
    if all(r >= 0 for r in [*src_rail.values(), *dst_rail]):
        return src_rail, dst_rail
    return None, None


class NodeExchange:
    """``exchange(obj)`` over the ranks of one rollout node, which may belong to
    several vLLM instances with no process group in common: a ``torch`` FileStore
    in ``/dev/shm`` named by ``key`` (the same on every rank of the node, unique per
    job), ``size`` ranks, this one at position ``me``."""

    def __init__(self, key: str, size: int, me: int, timeout_s: float = 300.0) -> None:
        from datetime import timedelta

        import torch.distributed as dist

        self.store = dist.FileStore(f"/dev/shm/mori-pull-x-{key}", int(size))
        self.store.set_timeout(timedelta(seconds=float(timeout_s)))
        self.size, self.me, self.n = int(size), int(me), 0

    def __call__(self, obj: Any) -> list:
        import pickle

        k, self.n = self.n, self.n + 1
        self.store.set(f"{k}/{self.me}", pickle.dumps(obj))
        return [pickle.loads(self.store.get(f"{k}/{i}")) for i in range(self.size)]


_FLAG_BITS = 24
_FLAG_MASK = (1 << _FLAG_BITS) - 1


class _Signals:
    """Per-node flags in shared memory, one writer each: ``landed[L]``, the sync
    position ``L`` is fetching (high bits) and how many of its mirror batches have
    landed (low ``_FLAG_BITS``); ``released[L, c]``, the last sync consumer ``c``
    has finished reading ``L``'s mirror for."""

    def __init__(self, path: str, n: int, create: bool) -> None:
        import numpy as np

        size = 8 * (n + n * n)
        if create:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, size)
            weakref.finalize(self, _unlink, path)
        else:
            fd = os.open(path, os.O_RDWR)
        try:
            self._mm = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        a = np.frombuffer(self._mm, dtype=np.int64)
        self.landed, self.released = a[:n], a[n:].reshape(n, n)


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


_xgmi_window = stage2_window


class MoriNodeReader:
    """Rollout rank ``dst_rank`` of the plan ranks ``group`` on its node (every vLLM
    instance's ranks there), on another node than the trainers (module docstring).
    ``exchange(obj)`` gathers one object from every rank of ``group`` in order
    (``NodeExchange`` when the group spans several instances);
    ``signal_key`` names the node's shared-memory flags, the same on every rank of
    the group and unique per job. Every rank of the group must call ``sync`` for
    every version: a rank waits on the others' mirrors. ``groups`` and ``rails``:
    every instance reading over RDMA and its ranks' rails (``plan_node``).
    """

    def __init__(
        self,
        plan: Plan,
        dst_rank: int,
        params: Mapping[str, torch.Tensor],
        sources: list,
        group: list[int],
        host: str,
        exchange: Callable[[Any], list],
        signal_key: str,
        num_streams: int = 64,
        small_row: int | None = None,
        window: int | None = None,
        xgmi_window: int | None = None,
        batch: int | None = None,
        timeout_s: float = 60.0,
        groups: list[list[int]] | None = None,
        rails: Mapping[int, int] | None = None,
        strided: bool = True,
        local_trainers: Collection[int] = (),
        groups_local: list[Collection[int]] | None = None,
    ) -> None:
        t0 = time.perf_counter()
        # MORI_PULL_NODE_LOCAL=0 (on every node alike): mirror local trainers too.
        if os.environ.get("MORI_PULL_NODE_LOCAL", "1") == "0":
            local_trainers, groups_local = (), None
        local_set = {int(s) for s in local_trainers}
        sources = [SourceExport.from_wire(s) for s in sources]
        sources = [s if s.src_rank in local_set else s.over_rdma() for s in sources]
        self.dst_rank, self.timeout_s = int(dst_rank), float(timeout_s)
        self.device = torch.cuda.current_device()
        group = list(group)
        self.me = me = group.index(self.dst_rank)
        rows = plan.rows[plan.col("dst_rank") == self.dst_rank]
        if rows.numel() == 0:
            raise ValueError(f"plan has no reads for rollout rank {dst_rank}")
        used = sorted(set(rows[:, _DP].tolist()))
        ckpt = plan.meta.get("staged_checkpoint")
        self.checkpoint = bool(ckpt)
        if ckpt:
            spec = {plan.dst_names[q]: ckpt.get(plan.dst_names[q]) for q in used}
            if any(s is None for s in spec.values()):
                raise ValueError(
                    "plan reads into tensors meta['staged_checkpoint'] lacks"
                )
            dst_nbytes = {
                q: torch.empty(
                    (), dtype=getattr(torch, spec[plan.dst_names[q]]["dtype"])
                ).element_size()
                * math.prod(spec[plan.dst_names[q]]["shape"])
                for q in used
            }
        else:
            missing = [
                plan.dst_names[q] for q in used if plan.dst_names[q] not in params
            ]
            if missing:
                raise KeyError(
                    f"rollout engine lacks {len(missing)} plan params, "
                    f"e.g. {missing[:5]}"
                )
            dst_nbytes = {
                q: params[plan.dst_names[q]].numel()
                * params[plan.dst_names[q]].element_size()
                for q in used
            }
        # Against the trainers' sizes; the reader checks the mirrors'.
        check_bounds(
            rows,
            dst_nbytes,
            {(s.src_rank, q): v[2] for s in sources for q, v in s.params.items()},
            plan,
        )
        src_rail, dst_rail = _rails(sources, exchange, self.device)
        if src_rail is None:
            raise ValueError(
                "the node reader needs every trainer and rollout GPU's rail "
                "(rail_topology found no RDMA NICs or GPUs in sysfs)"
            )
        self.rail = dst_rail[me]
        # Parameters this rank can land in place: registered per caching-allocator
        # segment, since an RDMA registration must not span unmapped addresses.
        views = plan.meta.get("views") or {}
        segments = [
            (s["address"], s["total_size"])
            for s in torch.cuda.memory_snapshot()
            if s.get("device", self.device) == self.device
        ]
        direct = in_place_enabled()
        try:
            seg = {
                q: _allocation_of(params[plan.dst_names[q]].data_ptr(), segments)
                for q in ([] if ckpt else used)
                if plan.dst_names[q] not in views
            }
            ok = direct and not ckpt
        except RuntimeError:
            seg, ok = {}, False
        flags = exchange((ok, direct))
        node = plan_node(
            plan,
            sources,
            group,
            dst_rail,
            int(small_row or small_row_bytes()),
            groups,
            {**(rails or {}), **dict(zip(group, dst_rail))},
            batch,
            [bool(f[0]) for f in flags],
            [bool(f[1]) for f in flags],
            local_set,
            groups_local,
        )
        self.node = node
        path = f"/dev/shm/mori-pull-node-{signal_key}"
        if me == 0:
            self.signals = _Signals(path, len(group), create=True)

        # Network: the mirrors this position hosts and the parameters it lands in
        # place, fetched in source order so MORI merges adjacent reads.
        self.debug = os.environ.get("MORI_PULL_NODE_DEBUG", "0") == "1"
        size = max(_ALIGN, node.mirror_bytes[me])
        if self.debug:
            size = -(-size // _DEBUG_CHUNK) * _DEBUG_CHUNK
        self.mirror = torch.empty(size, dtype=torch.uint8, device=self.device)
        self.eng, remote = _connect(
            [s for s in sources if s.src_rank not in local_set],
            f"node{self.dst_rank}",
            num_streams,
            host,
        )
        self.net_mem = _register(
            self.eng, self.mirror.data_ptr(), self.mirror.numel(), self.device
        )
        self.land_mems: dict[int, Any] = {}
        land_mem, land_at = {}, {}
        for dp in sorted({k[4] for b in node.fetch[me] for k in b if k[4] >= 0}):
            base, size = seg[dp]
            if base not in self.land_mems:
                self.land_mems[base] = _register(self.eng, base, size, self.device)
            land_mem[dp] = self.land_mems[base]
            land_at[dp] = params[plan.dst_names[dp]].data_ptr() - base
        by_rank = {s.src_rank: s for s in sources}

        def entry(k):
            s, q, so, n, dp, do = k
            at = do if dp >= 0 else node.offsets[(s, q)] + so
            return (0, s, dp, at, q, so, n, 1, n, n)

        self.calls = [
            _read_calls(
                [entry(k) for k in b],
                by_rank,
                remote,
                self.net_mem,
                lambda dp: land_at.get(dp, 0),
                lambda dp: land_mem.get(dp, self.net_mem),
            )[0]
            for b in node.fetch[me]
        ]
        self.entries = [k for b in node.fetch[me] for k in b]
        self.net_bytes = int(sum(k[3] for k in self.entries))
        self.land_bytes = int(node.land_bytes[me])
        self.rail_local_bytes = int(
            sum(k[3] for k in self.entries if src_rail[k[0]] == self.rail)
        )
        self.window = max(
            1, int(window or int(os.environ.get("MORI_PULL_RDMA_WINDOW", "3")))
        )
        # A thread of its own issues and flags the network batches, so a long batch_read
        # on the reading thread can't hold back the batches other ranks wait on.
        # MORI_PULL_NODE_POLLER=0: the reading thread polls between its reads.
        self.poller = os.environ.get("MORI_PULL_NODE_POLLER", "1") != "0"
        # Soft deadlines (0 disables). Stuck RDMA or frozen peer landed counters fail
        # the sync before the hard 60 s gate timeout (design-gaps G10 / WeightBridge-style
        # peer-progressive fail-fast).
        self.batch_soft_s = float(os.environ.get("MORI_PULL_BATCH_SOFT_S", "15"))
        self.gate_stall_s = float(os.environ.get("MORI_PULL_GATE_STALL_S", "15"))
        self._net_lock = threading.Lock()

        # Node: the mirrors exported over XGMI as the trainer ranks they mirror.
        self.xgmi = _new_engine(f"node{self.dst_rank}-xgmi", num_streams)
        segments = [
            (s["address"], s["total_size"])
            for s in torch.cuda.memory_snapshot()
            if s.get("device", self.device) == self.device
        ]
        base, size = _allocation_of(self.mirror.data_ptr(), segments)
        self.mirror_mem = _register(self.xgmi, base, size, self.device)
        at = self.mirror.data_ptr() - base
        hosted = sorted(s for s, h in node.host.items() if h == me)
        mine: dict[int, dict[int, int]] = defaultdict(dict)
        for (s, q), off in node.offsets.items():
            mine[s][q] = off
        desc, mem = bytes(self.xgmi.get_engine_desc().pack()), bytes(
            self.mirror_mem.pack()
        )
        ext = node.view_extent or node.extent
        peers = exchange(
            [
                SourceExport(
                    s,
                    desc,
                    [mem],
                    {q: (0, at + o, ext[(s, q)]) for q, o in mine[s].items()},
                ).to_wire()
                for s in hosted
            ]
        )
        if me != 0:
            self.signals = _Signals(path, len(group), create=False)
        local = {
            s: {q: self.mirror[o : o + ext[(s, q)]] for q, o in mine[s].items()}
            for s in hosted
        }
        # Packing: one scratch buffer for the largest run, on a stream of its own.
        self.pack = node.pack[me] if node.pack else {}
        runs = [p for ps in self.pack.values() for p in ps]
        self.pack_bytes = int(sum(p.nbytes * p.elem for p in runs))
        self.scratch = torch.empty(
            _aligned(max((p.nbytes * p.elem for p in runs), default=0)),
            dtype=torch.uint8,
            device=self.device,
        )
        self.pack_stream = torch.cuda.Stream(self.device) if runs else None
        mine_rows = node.rows[:, 0] == self.dst_rank
        node_plan = Plan(plan.dst_names, plan.src_names, node.rows, plan.meta)
        others = [e for i, es in enumerate(peers) if i != me for e in es]
        read_local = set(node.rows[mine_rows & node.local][:, _SRC].tolist())
        others += [s for s in sources if s.src_rank in read_local]
        self.local_bytes = int(
            (node.rows[:, _RB] * node.rows[:, _NR])[mine_rows & node.local].sum()
        )
        self.stage_calls: dict[int, list] = {}
        if ckpt:
            self.reader = MoriCheckpointReader(
                node_plan,
                self.dst_rank,
                others,
                self.device,
                num_streams=num_streams,
                strided=strided,
                local_sources=local,
                fetched=node.staged[mine_rows],
                fetch=self._fetch,
            )
            units = {
                i: {q: o for q, o, _ in b.tensors}
                for i, b in enumerate(self.reader.batches)
            }
        else:
            self.reader = MoriWeightReader(
                node_plan,
                self.dst_rank,
                params,
                others,
                num_streams=num_streams,
                strided=strided,
                local_sources=local,
                in_place=node.in_place[mine_rows],
                fetched=node.staged[mine_rows],
                fetch=self._fetch,
                num_slots=self.window + 1,
                src_holder=node.host,
                window=_xgmi_window(xgmi_window),
            )
            units = {q: {q: 0} for q in self.reader.fetched}
        # Staged rows: fetched over the network into the reader's slots, one batch per
        # unit (a permuted param, or a checkpoint batch) and slot.
        staged = node.rows[mine_rows & node.staged].tolist()
        self.slot_mems = (
            [
                _register(self.eng, s.data_ptr(), s.numel(), self.device)
                for s in self.reader.slots
            ]
            if staged
            else []
        )
        for u, off in units.items():
            ks = [
                (k, []) for r in staged if r[_DP] in off for k in row_pieces(r, r[_SRC])
            ]
            if not ks:
                continue
            es = [
                (0, s, dp, off[dp] + do, q, so, n, 1, n, n)
                for (s, q, so, n, dp, do), _ in merge_pieces(ks)
            ]
            self.stage_calls[u] = [
                _read_calls(es, by_rank, remote, m, lambda _: 0)[0]
                for m in self.slot_mems
            ]
        self.stage_bytes = int(node.stage_bytes[me])
        self.net_bytes += self.stage_bytes
        self.rail_local_bytes += int(
            sum(r[_RB] * r[_NR] for r in staged if src_rail[r[_SRC]] == self.rail)
        )

        nb = node.rows[:, _RB] * node.rows[:, _NR]
        at_host = torch.tensor(
            [node.host.get(s, -1) for s in node.rows[:, _SRC].tolist()]
        )
        pos = torch.tensor([group.index(d) for d in node.rows[:, 0].tolist()])
        peer = (at_host != me) & ~node.local
        self.out_bytes = int(nb[(at_host == me) & (pos != me)].sum())
        self.in_bytes = int(nb[peer & (pos == me)].sum())
        self.consumers = sorted(set(pos[(at_host == me) & (pos != me)].tolist()))
        self.hosts = sorted(set(at_host[peer & (pos == me)].tolist()))
        self.waits_on: dict[int, set[int]] = defaultdict(set)
        read = (pos == me) & ~node.in_place & ~node.staged & ~node.local
        for r, h in zip(node.rows[read].tolist(), at_host[read].tolist()):
            self.waits_on[r[_ROUND]].add(h)
        # Round r's gate: every host's batches up to its last round <= r that this
        # rank reads, so a gate also covers the rounds before it.
        self.gate_rounds = sorted(self.waits_on)
        self.gate_need: list[dict[int, int]] = []
        upto: dict[int, int] = {}
        for rnd in self.gate_rounds:
            upto.update({h: rnd for h in self.waits_on[rnd]})
            self.gate_need.append(dict(upto))
        if os.environ.get("MORI_PULL_NODE_OVERLAP", "1") == "0" and self.gate_need:
            self.gate_need = [dict(upto) for _ in self.gate_need]
        self.version = 0
        self.bytes, self.strided = self.reader.bytes, self.reader.strided
        self.views = getattr(self.reader, "views", {})
        self.staging_bytes = self.mirror.numel() + self.reader.staging_bytes
        if self.debug:
            self._debug_setup(plan, params, mine_rows)
        self.setup_s = time.perf_counter() - t0

    def _debug_setup(
        self, plan: Plan, params: Mapping[str, torch.Tensor], mine_rows: torch.Tensor
    ) -> None:
        """Per network batch, the mirror chunks no later batch writes (its ranges, and
        whether every byte of each chunk is fetched); the rows read from mirrors into
        vLLM parameters, for the sentinel count after a sync."""
        node, me = self.node, self.me
        self.debug_delay = (
            float(os.environ.get("MORI_PULL_NODE_DEBUG_DELAY_MS", "20")) / 1e3
        )
        self.names = (plan.src_names, plan.dst_names)
        n = self.mirror.numel() // _DEBUG_CHUNK
        owner, covered, first = [-1] * n, [0] * n, {}
        for i, b in enumerate(node.fetch[me]):
            for s, q, so, nb, dp, _ in b:
                if dp >= 0:
                    continue
                at = node.offsets[(s, q)] + so
                for c in range(at // _DEBUG_CHUNK, (at + nb - 1) // _DEBUG_CHUNK + 1):
                    owner[c] = max(owner[c], i)
                    covered[c] += min(at + nb, (c + 1) * _DEBUG_CHUNK) - max(
                        at, c * _DEBUG_CHUNK
                    )
                    first.setdefault(c, (s, q))
        self.debug_chunks: list[list[int]] = [[] for _ in node.fetch[me]]
        for c, i in enumerate(owner):
            if i >= 0:
                self.debug_chunks[i].append(c)
        self.debug_full = [
            [covered[c] == _DEBUG_CHUNK for c in cs] for cs in self.debug_chunks
        ]
        self.debug_first = first
        rows = node.rows[mine_rows & ~node.in_place & ~node.staged]
        self.debug_rows = (
            []
            if self.checkpoint
            else [
                r
                for r in rows.tolist()
                if r[_DP] not in self.views
                and r[_DO] % 2 == 0
                and r[_RB] % 2 == 0
                and (r[_NR] == 1 or r[_DS] % 2 == 0)
            ]
        )
        self.debug_dst = {
            q: params[plan.dst_names[q]].detach().view(-1).view(torch.int16)
            for q in {r[_DP] for r in self.debug_rows}
        }

    def _debug_hash(self, chunks: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Word sum and mirror-sentinel word count of each of ``chunks``."""
        words = self.mirror.view(torch.int32).view(-1, _DEBUG_CHUNK // 4)
        fill = int.from_bytes(bytes([_MIRROR_FILL]) * 4, "little", signed=True)
        sums, sent = [], []
        j = 0
        while j < len(chunks):
            k = j + 1
            while k < len(chunks) and chunks[k] == chunks[k - 1] + 1:
                k += 1
            x = words[chunks[j] : chunks[k - 1] + 1]
            sums.append(x.sum(dim=1, dtype=torch.int64))
            sent.append((x == fill).sum(dim=1))
            j = k
        return torch.cat(sums).cpu(), torch.cat(sent).cpu()

    def _debug_batch(self, i: int) -> None:
        """Hash batch ``i``'s mirror chunks as it completes and ``debug_delay`` later: a
        chunk that changed was written after MORI reported the batch done."""
        chunks = self.debug_chunks[i]
        if not chunks:
            return
        torch.cuda.synchronize(self.device)
        s1, n1 = self._debug_hash(chunks)
        if self.debug_delay > 0:
            time.sleep(self.debug_delay)
        s2, n2 = self._debug_hash(chunks)
        s = self._sync
        for j in torch.nonzero((s1 != s2) | (n1 != n2)).flatten().tolist():
            s["debug_changed"].append((i, chunks[j], int(n1[j]), int(n2[j])))
        for j in torch.nonzero(n2 > 0).flatten().tolist():
            if self.debug_full[i][j]:
                s["debug_missing"].append((i, chunks[j], int(n2[j])))

    def _debug_dest(self) -> torch.Tensor:
        """Per debug row: mirror- and scratch-sentinel half-words in its vLLM destination."""
        a = int.from_bytes(bytes([_MIRROR_FILL]) * 2, "little", signed=True)
        b = int.from_bytes(bytes([_SCRATCH_FILL]) * 2, "little", signed=True)
        out = []
        for r in self.debug_rows:
            v = self.debug_dst[r[_DP]].as_strided(
                (r[_NR], r[_RB] // 2), (max(r[_DS] // 2, 1), 1), r[_DO] // 2
            )
            out.append(torch.stack([(v == a).sum(), (v == b).sum()]))
        return torch.stack(out).cpu() if out else torch.zeros(0, 2, dtype=torch.int64)

    def _debug_report(self, before: torch.Tensor) -> None:
        s, (src_names, dst_names) = self._sync, self.names
        after = self._debug_dest()
        gained = torch.nonzero((after > before).any(dim=1)).flatten().tolist()

        def chunk(i, c):
            sr, q = self.debug_first.get(c, (-1, -1))
            return f"batch {i} chunk {c} (trainer rank {sr} {src_names[q] if q >= 0 else '?'})"

        changed = "; ".join(
            f"{chunk(i, c)} sentinel words {a}->{b}"
            for i, c, a, b in s["debug_changed"][:4]
        )
        missing = "; ".join(
            f"{chunk(i, c)} {w} sentinel words" for i, c, w in s["debug_missing"][:4]
        )
        rows = "; ".join(
            f"{dst_names[r[_DP]]} at {r[_DO]} <- trainer rank {r[_SRC]} {src_names[r[_SP]]} "
            f"round {r[_ROUND]}: {int(after[j, 0] - before[j, 0])} mirror and "
            f"{int(after[j, 1] - before[j, 1])} scratch sentinel half-words"
            for j in gained[:4]
            for r in [self.debug_rows[j]]
        )
        logger.warning(
            "MORI node debug on rollout rank %d (position %d, rail %d), version %d: %d "
            "batches rechecked after %.0f ms; %d mirror chunks changed after their batch "
            "completed%s; %d fully fetched chunks still held mirror sentinel words%s; %d of "
            "%d reads from mirrors left sentinel words in vLLM's weights%s",
            self.dst_rank,
            self.me,
            self.rail,
            s["v"],
            sum(1 for c in self.debug_chunks if c),
            self.debug_delay * 1e3,
            len(s["debug_changed"]),
            f" ({changed})" if changed else "",
            len(s["debug_missing"]),
            f" ({missing})" if missing else "",
            len(gained),
            len(self.debug_rows),
            f" ({rows})" if rows else "",
        )

    def _wait(
        self,
        ready: Callable[[], bool],
        what: str,
        t0: float,
        need: Mapping[int, int] | None = None,
    ) -> None:
        last_snap: tuple[int, ...] | None = None
        last_change = time.perf_counter()
        while not ready():
            now = time.perf_counter()
            if now - t0 > self.timeout_s:
                late = ""
                if need is not None:
                    v = self._sync["v"]
                    late = "; late: " + ", ".join(
                        f"position {h} has {self._landed_of(h, v)} of {r + 1}"
                        for h, r in sorted(need.items())
                        if self._landed_of(h, v) <= r
                    )
                    logger.warning("%s", self.report("timed out"))
                raise TimeoutError(
                    f"MORI node sync: rollout rank {self.dst_rank} waited "
                    f"{self.timeout_s:.0f} s for {what}{late}"
                )
            # No movement on any waited landed counter: fail soft (G10) instead of
            # sitting until the hard deadline while one peer is wedged at N of N+1.
            if need is not None and self.gate_stall_s > 0:
                v = self._sync["v"]
                snap = tuple(self._landed_of(h, v) for h in sorted(need))
                if snap != last_snap:
                    last_snap, last_change = snap, now
                elif now - last_change > self.gate_stall_s:
                    late = "; late: " + ", ".join(
                        f"position {h} has {self._landed_of(h, v)} of {r + 1}"
                        for h, r in sorted(need.items())
                        if self._landed_of(h, v) <= r
                    )
                    logger.warning("%s", self.report("gate stall (no landed progress)"))
                    raise TimeoutError(
                        f"MORI node sync: rollout rank {self.dst_rank} saw no "
                        f"landed progress for {self.gate_stall_s:.0f} s waiting for "
                        f"{what}{late}"
                    )
            time.sleep(20e-6)

    def _landed_of(self, h: int, v: int) -> int:
        """Batches position ``h`` has flagged for version ``v`` (0 if still on an older one)."""
        x = int(self.signals.landed[h])
        return x & _FLAG_MASK if x >> _FLAG_BITS == v else 0

    def report(self, why: str) -> str:
        """This rank's network fetch in the current sync: each batch's issue and landing
        time, its trainer ranks and bytes, and the longest gap between polls."""
        s = self._sync
        now = time.perf_counter() - s["t0"]
        rows = []
        for i, b in enumerate(self.node.fetch[self.me]):
            if i >= len(s["issued"]):
                break
            done = s["ready"][i] if i < len(s["ready"]) else None
            rows.append(
                f"{i}: {s['issued'][i]:.3f}-"
                + (f"{done:.3f}" if done is not None else "...")
                + f" src {sorted({k[0] for k in b})} {sum(k[3] for k in b) / 1e6:.0f}MB"
            )
        rd = s.get("reader")
        call = getattr(self.reader, "in_call", None)
        if rd is not None and "issue_s" in rd:
            reads = (
                f" (batch_read {rd['issues']:.0f} calls {rd['issue_s']:.3f}s, first "
                f"{rd['first_issue_s']:.3f}s, longest {rd['issue_max_s']:.3f}s in round "
                f"{rd['issue_max_round']:.0f}; waiting on reads {rd['drain_s']:.3f}s)"
            )
        elif call is not None:
            reads = (
                f" (in batch_read for round {call[0]} for "
                f"{time.perf_counter() - call[1]:.3f}s)"
            )
        else:
            reads = ""
        waits = sorted(s["gate_waits"], key=lambda w: -w[0])
        gates = "; ".join(
            f"{dt:.3f}s from {at:.3f}s for round {rnd} behind "
            + ",".join(f"{h}@{n}" for h, n in sorted(b.items()))
            for dt, rnd, at, b in waits[:4]
        )
        return (
            f"MORI node fetch on rollout rank {self.dst_rank} (position {self.me}, rail "
            f"{self.rail}) {why} at {now:.3f}s, started at wall {s['wall0']:.3f}, "
            f"reader {'done' if s.get('read_end') is not None else 'not done'}"
            + (f" at {s['read_end']:.3f}s" if s.get("read_end") is not None else "")
            + reads
            + f": {len(s['ready'])} of {len(self.calls)} "
            f"batches landed, {len(s['inflight'])} in flight; longest gap between polls "
            f"{s['max_gap']:.3f}s at {s['gap_at']:.3f}s; {s['gate_calls']} gate calls, "
            f"{len(waits)} waited, {sum(w[0] for w in waits):.3f}s, longest (position@landed): "
            f"{gates or 'none'}; batches (issued-landed): " + "; ".join(rows)
        )

    def _advance(self, block: bool) -> None:
        """Issue network batches up to ``window`` in flight and flag the ones landed, in
        order; ``block``: wait for at least one."""
        s = self._sync
        t = time.perf_counter()
        if t - s["polled"] > s["max_gap"]:
            s["max_gap"], s["gap_at"] = t - s["polled"], s["polled"] - s["t0"]
        try:
            with self._net_lock:
                self._advance_inner(block)
        finally:
            s["polled"] = time.perf_counter()

    def _poll(self, s: dict) -> None:
        """Poller thread body for one sync: advance its network batches until all have
        landed or the sync stops; an error is left in ``s["error"]``."""
        try:
            # Optional pin so the completion loop is less likely to starve under
            # heavy stage-2 host work (MORI_PULL_NODE_POLLER_CPU=N, or "auto").
            pin = os.environ.get("MORI_PULL_NODE_POLLER_CPU", "").strip()
            if pin and hasattr(os, "sched_setaffinity"):
                try:
                    cpu = (
                        (os.getpid() + self.me) % os.cpu_count()
                        if pin.lower() == "auto"
                        else int(pin)
                    )
                    os.sched_setaffinity(0, {cpu})
                except (OSError, ValueError):
                    pass
            torch.cuda.set_device(self.device)
            while not s["stop"] and (s["next"] < len(self.calls) or s["inflight"]):
                self._advance(block=False)
                time.sleep(50e-6)
        except BaseException as e:  # noqa: BLE001 - re-raised on the reading thread
            s["error"] = e

    def _poll_error(self) -> None:
        err = self._sync.get("error")
        if err is not None:
            raise err

    def _advance_inner(self, block: bool) -> None:
        s = self._sync
        while True:
            while s["next"] < len(self.calls) and len(s["inflight"]) < self.window:
                s["issued"].append(time.perf_counter() - s["t0"])
                s["inflight"].append(_issue(self.eng, False, self.calls[s["next"]]))
                s.setdefault("inflight_t", deque()).append(time.perf_counter())
                s["next"] += 1
            if not s["inflight"]:
                return
            head = s["inflight"][0]
            if not block and any(st.InProgress() for st in head):
                # Soft fail a wedged head batch so peers do not sit on a frozen
                # landed counter until the hard gate timeout (G10).
                if self.batch_soft_s > 0 and s.get("inflight_t"):
                    age = time.perf_counter() - s["inflight_t"][0]
                    if age > self.batch_soft_s:
                        raise TimeoutError(
                            f"MORI node sync: rollout rank {self.dst_rank} "
                            f"position {self.me} network batch {len(s['ready'])} "
                            f"still in flight after {age:.1f} s "
                            f"(MORI_PULL_BATCH_SOFT_S={self.batch_soft_s:g})"
                        )
                return
            t = time.perf_counter()
            _drain(s["inflight"].popleft(), s["failures"])
            if s.get("inflight_t"):
                s["inflight_t"].popleft()
            s["wait_s"] += time.perf_counter() - t
            if s["failures"]:
                raise RuntimeError(
                    f"MORI weight sync: {len(s['failures'])} RDMA reads failed "
                    f"on rollout rank {self.dst_rank}: "
                    f"{[f for f in s['failures'] if f][:4]}"
                )
            if self.debug:
                self._debug_batch(len(s["ready"]))
            self._pack(len(s["ready"]))
            s["ready"].append(time.perf_counter() - s["t0"])
            self.signals.landed[self.me] = s["v"] << _FLAG_BITS | len(s["ready"])
            block = False

    def _pack(self, batch: int) -> None:
        """Pack the mirror runs network batch ``batch`` completes, before it is flagged."""
        runs = self.pack.get(batch)
        if not runs:
            return
        t = time.perf_counter()
        with torch.cuda.stream(self.pack_stream):
            apply_pack(self.mirror, self.scratch, runs)
        self.pack_stream.synchronize()
        self._sync["pack_s"] += time.perf_counter() - t

    def _fetch(self, unit: int, slot: int) -> list:
        """Issue staging unit ``unit``'s network reads into reader slot ``slot``."""
        if self.poller:
            self._poll_error()
        else:
            self._advance(block=False)
        calls = self.stage_calls.get(unit)
        if not calls:
            return []
        with self._net_lock:
            return list(_issue(self.eng, False, calls[slot]))

    def _gate(self, rnd: int) -> None:
        """Returns once every mirror this rank reads in rounds up to ``rnd`` has landed
        them."""
        i = bisect.bisect_right(self.gate_rounds, rnd) - 1
        need = self.gate_need[i] if i >= 0 else {}
        self._gate_need(rnd, need)

    def _gate_any(self, rnd: int, remaining: set[int]) -> set[int]:
        """Block until at least one holder in ``remaining`` has landed batch ``rnd``;
        return every holder among them that is ready now (G7)."""
        if not remaining:
            return set()
        need = {h: rnd for h in remaining}
        self._gate_need(rnd, need, any_ready=True)
        v = self._sync["v"]
        return {h for h in remaining if self._landed_of(h, v) > rnd}

    def _gate_need(
        self, rnd: int, need: dict[int, int], *, any_ready: bool = False
    ) -> None:
        """Wait until every (or, if ``any_ready``, at least one) entry in ``need``
        (position -> max batch index) has landed."""
        s, sig = self._sync, self.signals
        if not need:
            return
        t = time.perf_counter()
        behind = {
            h: self._landed_of(h, s["v"])
            for h, r in need.items()
            if self._landed_of(h, s["v"]) <= r
        }

        def ready() -> bool:
            if self.poller:
                self._poll_error()
            else:
                self._advance(block=False)
            ok = [
                int(sig.landed[h]) >> _FLAG_BITS == s["v"]
                and int(sig.landed[h]) & _FLAG_MASK > r
                for h, r in need.items()
            ]
            return any(ok) if any_ready else all(ok)

        what = (
            f"any of mirror batch {rnd} at positions {sorted(need)}"
            if any_ready
            else f"mirror batches up to {rnd} of positions {sorted(need)}"
        )
        self._wait(ready, what, s["t0"], need)
        dt = time.perf_counter() - t
        s["gate_s"] += dt
        s["gate_calls"] += 1
        if behind:
            s["gate_waits"].append((dt, rnd, t - s["t0"], behind))

    def sync(
        self,
        load: Callable[[list[tuple[str, torch.Tensor]]], Any] | None = None,
        verify: bool = False,
    ) -> dict[str, Any]:
        """Fetch this rank's mirrors, flagging each landed batch, while the node plan
        reads every round from the mirrors once its batches have landed. A checkpoint
        plan passes each staged batch to ``load`` (``MoriCheckpointReader.sync``)."""
        t0 = time.perf_counter()
        v = self.version + 1
        sig, me = self.signals, self.me
        self._wait(
            lambda: all(sig.released[me, c] >= v - 1 for c in self.consumers),
            f"its mirror's release of version {v - 1}",
            t0,
        )
        release_s = time.perf_counter() - t0
        if self.debug:
            self.mirror.fill_(_MIRROR_FILL)
            self.scratch.fill_(_SCRATCH_FILL)
            before = self._debug_dest()
            torch.cuda.synchronize(self.device)
        sig.landed[me] = v << _FLAG_BITS
        self._sync = s = {
            "v": v,
            "t0": t0,
            "next": 0,
            "inflight": deque(),
            "issued": [],
            "ready": [],
            "failures": [],
            "wait_s": 0.0,
            "gate_s": 0.0,
            "pack_s": 0.0,
            "polled": time.perf_counter(),
            "max_gap": 0.0,
            "gap_at": 0.0,
            "wall0": time.time() - (time.perf_counter() - t0),
            "gate_calls": 0,
            "gate_waits": [],
            "debug_changed": [],
            "debug_missing": [],
            "stop": False,
            "error": None,
            "inflight_t": deque(),
        }
        self._advance(block=False)
        poller = None
        if self.poller:
            poller = threading.Thread(
                target=self._poll, args=(s,), name=f"mori-node{self.me}", daemon=True
            )
            poller.start()
        gate = _NodeGate(self)
        try:
            if self.checkpoint:
                st = self.reader.sync(load, verify=verify, gate=gate)
            else:
                st = self.reader.sync(gate=gate)
            s["read_end"] = time.perf_counter() - t0
            s["reader"] = st
            if poller is not None:

                def landed() -> bool:
                    self._poll_error()
                    return not poller.is_alive()

                self._wait(landed, "its network batches", time.perf_counter())
            else:
                while s["next"] < len(self.calls) or s["inflight"]:
                    self._advance(block=True)
        finally:
            if poller is not None:
                s["stop"] = True
                poller.join()
        net_s = s["ready"][-1] if s["ready"] else 0.0
        if self.debug:
            torch.cuda.synchronize(self.device)
            self._debug_report(before)
        for h in self.hosts:
            sig.released[h, me] = v
        seconds = time.perf_counter() - t0
        self.version = v
        self.timeline = list(zip(s["issued"], s["ready"]))
        if seconds > float(os.environ.get("MORI_PULL_SLOW_SYNC_S", "2.0")):
            logger.warning(
                "%s",
                self.report(
                    f"slow sync ({seconds:.3f}s, gate wait " f"{s['gate_s']:.3f}s)"
                ),
            )
        return {
            "seconds": seconds,
            "bytes": float(self.bytes),
            "rounds": float(len(self.calls)),
            "reads": float(len(self.entries)),
            "read_wait_s": s["wait_s"],
            "net_bytes": float(self.net_bytes),
            "land_bytes": float(self.land_bytes),
            "stage_bytes": float(self.stage_bytes),
            "mirror_bytes": float(self.mirror.numel()),
            "out_bytes": float(self.out_bytes),
            "in_bytes": float(self.in_bytes),
            "local_bytes": float(self.local_bytes),
            "release_s": release_s,
            "net_s": net_s,
            "gate_wait_s": s["gate_s"],
            "direct_s": st.get("direct_s", 0.0),
            "pack_s": s["pack_s"],
            "pack_bytes": float(self.pack_bytes),
            "poll_gap_s": s["max_gap"],
            **{
                k: st[k]
                for k in (
                    "issue_s",
                    "issue_max_s",
                    "first_issue_s",
                    "drain_s",
                    "gate_parts_issued",
                )
                if k in st
            },
            "permuted": st.get("permuted", 0.0),
            **(
                {"load_s": st["load_s"], "slot_wait_s": st["read_wait_s"]}
                if self.checkpoint
                else {}
            ),
            "rail_local_bytes": float(self.rail_local_bytes),
            "rail": float(self.rail),
            "gbps": self.bytes / seconds / 1e9 if seconds > 0 else 0.0,
            "net_gbps": self.net_bytes / seconds / 1e9 if seconds > 0 else 0.0,
        }

    def hashes(self) -> torch.Tensor:
        """Hash of every plan read for this rank, in plan row order."""
        return self.reader.hashes()


class _NodeGate:
    """Round gate for ``MoriWeightReader.sync``; ``wait_any`` enables G7 holder parts."""

    def __init__(self, node: MoriNodeReader) -> None:
        self._node = node

    def __call__(self, rnd: int) -> None:
        self._node._gate(rnd)

    def wait_any(self, rnd: int, remaining: set[int]) -> set[int]:
        return self._node._gate_any(rnd, remaining)
