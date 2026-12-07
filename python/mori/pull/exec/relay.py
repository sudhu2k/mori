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

"""XGMI relay: rollout GPUs copy each other's hot reads over their own links.

On one node a rollout rank reads each plan row over the link from the trainer GPU
holding it. When the plan loads one link far past the others (``plan_relay``),
other rollout ranks of the node take pieces of its rows: rank k issues
``IOEngine.batch_copy`` trainer -> rank j on its own GPU, so the bytes take links
trainer -> k -> j through k's copy engines, with no buffer and no kernel. Rank j
skips those pieces and, before its sync returns, waits until every rank relaying for
it has flagged that sync done in a per-node shared-memory counter.

Needs HIP 7.15 or later (ROCm/rocm-systems#4073): older HIP picks a copy's engine
number from the source GPU's table and runs it on the issuing GPU, so relay copies
share engines with that GPU's own reads and gain nothing. ``MORI_PULL_RELAY``:
``auto`` (default: HIP 7.15+), ``1`` (on regardless), ``0`` (off).
"""

from __future__ import annotations

import logging
import mmap
import os
import time
import weakref
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import torch

from mori.pull.plan.relay import plan_relay

__all__ = ["XgmiRelay", "relay_wanted"]

logger = logging.getLogger(__name__)

_HIP_RELAY = 7 * 10**7 + 15 * 10**5


def relay_wanted() -> bool:
    mode = os.environ.get("MORI_PULL_RELAY", "auto").strip().lower()
    if mode in ("0", "off", "false", ""):
        return False
    if mode in ("1", "on", "true"):
        return True
    from mori.pull.plan.topology import hip_version

    try:
        return hip_version() >= _HIP_RELAY
    except OSError:
        return False


class _Counters:
    """``done[p]``: syncs position ``p`` has finished relaying, in shared memory."""

    def __init__(self, path: str, n: int, create: bool) -> None:
        import numpy as np

        size = 8 * n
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
        self.done = np.frombuffer(self._mm, dtype=np.int64)


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


class XgmiRelay:
    """Rollout rank ``dst_rank``'s relay duties and the pieces others relay for it.

    ``candidates``: global plan rows of this rank it can hand off (contiguous, read
    over XGMI straight into a parameter); ``params[q]``: its tensor for dst param
    ``q``. ``sources`` / ``remote``: every trainer rank's export and memory descs.
    ``group``: every rollout rank on the node, all of which build a relay together;
    ``exchange`` gathers one object from each in ``group`` order; ``key`` names the
    node's shared-memory counters (unique per job). ``enabled``: whether this rank
    can relay; the relay is on only when every rank can and the plan has a hot link.
    """

    def __init__(
        self,
        plan,
        dst_rank: int,
        eng,
        device: int,
        params: dict[int, torch.Tensor],
        candidates: torch.Tensor,
        sources: list,
        remote: dict[int, list],
        group: list[int],
        exchange: Callable[[Any], list],
        key: str,
        enabled: bool = True,
        timeout_s: float = 60.0,
    ) -> None:
        from mori.io import EngineDesc, MemoryDesc
        from mori.pull.exec.weight_transfer import _allocation_of, _gpu_bus, _register
        from mori.pull.plan.plan import _DO, _DP, _NR, _RB, _ROUND, _SO, _SP, _SRC

        t0 = time.perf_counter()
        self.dst_rank, self.timeout_s = int(dst_rank), float(timeout_s)
        group = [int(d) for d in group]
        self.me = group.index(self.dst_rank)
        self.cut: dict[int, list[tuple[int, int]]] = defaultdict(list)
        self.calls: dict[int, list[tuple]] = {}
        self.inbound: list[int] = []
        self.eng, self.syncs, self.on = eng, 0, False
        self.moved_bytes = self.relay_bytes = 0
        rows = plan.rows
        cand = [int(r) for r in candidates.tolist()]
        gpu = _gpu_bus(device)
        why = (
            "relay disabled"
            if not enabled
            else (
                "no GPU PCI address"
                if not gpu
                else "MORI has no batch_copy" if not hasattr(eng, "batch_copy") else ""
            )
        )
        ok = not why
        mems, where = [], {}
        if ok and cand:
            segments = [
                (s["address"], s["total_size"])
                for s in torch.cuda.memory_snapshot()
                if s.get("device", device) == device
            ]
            try:
                bases: dict[int, int] = {}
                for q in sorted({int(rows[r, _DP]) for r in cand}):
                    t = params[q]
                    base, size = _allocation_of(t.data_ptr(), segments)
                    if base not in bases:
                        bases[base] = len(mems)
                        mems.append(_register(eng, base, size, device))
                    where[q] = (bases[base], t.data_ptr() - base)
            except RuntimeError:
                ok, mems, where = False, [], {}
                why = "parameters not in caching-allocator segments"
        info = exchange(
            {
                "ok": ok,
                "why": why,
                "gpu": gpu,
                "engine": eng.get_engine_desc().pack(),
                "mems": [m.pack() for m in mems],
                "where": [[q, m, o] for q, (m, o) in where.items()],
                "rows": cand if ok else [],
            }
        )
        src_gpu = {s.src_rank: s.gpu for s in sources}
        off = {d: i["why"] for d, i in zip(group, info) if not i["ok"]}
        if not all(src_gpu.values()):
            off[-1] = "a trainer export has no GPU PCI address"
        if off:
            if self.me == 0 and enabled:
                logger.warning("mori.pull XGMI relay off: %s", off)
            self.setup_s = time.perf_counter() - t0
            return
        dst_gpu = dict(zip(group, (i["gpu"] for i in info)))
        relayable = []
        for d, i in zip(group, info):
            for r in i["rows"]:
                row = rows[r].tolist()
                relayable.append((r, row[_SRC], d, row[_RB] * row[_NR]))
        piece = int(os.environ.get("MORI_PULL_RELAY_PIECE_MB", "32")) << 20
        moved = plan_relay(relayable, src_gpu, dst_gpu, piece=piece)
        if not moved:
            self.setup_s = time.perf_counter() - t0
            return

        self.on = True
        path = f"/dev/shm/mori-pull-relay-{key}"
        if self.me == 0:
            self.counters = _Counters(path, len(group), create=True)
        exchange(None)
        if self.me != 0:
            self.counters = _Counters(path, len(group), create=False)

        pos = {d: p for p, d in enumerate(group)}
        dst_mems = {
            d: [MemoryDesc.unpack(m) for m in i["mems"]] for d, i in zip(group, info)
        }
        dst_where = {
            d: {int(q): (int(m), int(o)) for q, m, o in i["where"]}
            for d, i in zip(group, info)
        }
        by_rank = {s.src_rank: s for s in sources}
        relaying_for: set[int] = set()
        groups: dict[int, dict[tuple, tuple]] = defaultdict(dict)
        for r, off, n, k in moved:
            row = rows[r].tolist()
            d = int(row[0])
            if d == self.dst_rank:
                self.cut[r].append((off, n))
                self.inbound.append(pos[k])
                self.moved_bytes += n
            if k != self.dst_rank:
                continue
            relaying_for.add(d)
            self.relay_bytes += n
            mem, base, _ = by_rank[row[_SRC]].params[row[_SP]]
            m, at = dst_where[d][row[_DP]]
            g = groups[row[_ROUND]].setdefault(
                (d, m, row[_SRC], mem),
                (dst_mems[d][m], [], remote[row[_SRC]][mem], [], []),
            )
            g[1].append(at + row[_DO] + off)
            g[3].append(base + row[_SO] + off)
            g[4].append(n)
        for d in sorted(relaying_for):
            if d != self.dst_rank:
                eng.register_remote_engine(EngineDesc.unpack(info[pos[d]]["engine"]))
        for rnd, g in groups.items():
            keys = sorted(g)
            self.calls[rnd] = [g[k] for k in keys]
        self.inbound = sorted(set(self.inbound))
        self.setup_s = time.perf_counter() - t0

    def issue(self, rnd: int) -> list:
        """Round ``rnd``'s relay copies, one ``batch_copy`` (one stream) per
        (destination, its memory, source rank, source memory)."""
        calls = self.calls.get(rnd)
        if not calls:
            return []
        dst = [c[0] for c in calls]
        uids = [self.eng.allocate_transfer_uid() for _ in calls]
        device = torch.cuda.current_device()
        return self.eng.batch_copy(
            device,
            dst,
            [c[1] for c in calls],
            [c[2] for c in calls],
            [c[3] for c in calls],
            [c[4] for c in calls],
            uids,
        )

    def finish(self) -> float:
        """After this rank's relay copies have landed: flag the sync done, then wait
        for every rank relaying into this one. Returns seconds waited."""
        if not self.on:
            return 0.0
        self.syncs += 1
        self.counters.done[self.me] = self.syncs
        t0 = time.perf_counter()
        while any(self.counters.done[p] < self.syncs for p in self.inbound):
            if time.perf_counter() - t0 > self.timeout_s:
                late = [p for p in self.inbound if self.counters.done[p] < self.syncs]
                raise TimeoutError(
                    f"rollout rank {self.dst_rank}: relay positions {late} did not "
                    f"finish sync {self.syncs} in {self.timeout_s:.0f}s"
                )
            time.sleep(0.0002)
        return time.perf_counter() - t0
