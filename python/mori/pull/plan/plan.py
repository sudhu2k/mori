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

"""Transfer plans from two source maps: which bytes each rollout rank reads from where.

Both maps say which checkpoint element each parameter element holds
(``weight_source_map``), so the checkpoint is the pivot: intersecting a rollout
run's id range with the trainer runs holding those ids gives contiguous copies
``(dst param, dst offset) <- (src param, src offset)``. The planner then splits
copies into pieces, cuts them into rounds of a fixed byte budget per rollout rank,
and assigns each piece to one trainer replica, balancing bytes per (trainer,
rollout) pair. Every rollout rank's read list per round and source is what a
batched MORI read takes.
"""

from __future__ import annotations

import bisect
import heapq
import logging
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "Copies",
    "Plan",
    "load_plan",
    "merge_plans",
    "piece_name",
    "plan_rounds",
    "shard_sources",
]

# Plan row columns, after dst_rank (0).
_ROUND, _SRC, _DP, _DO, _SP, _SO, _RB, _NR, _DS, _SS = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10


@dataclass
class Copies:
    """Element copies of ``rows`` rows of ``n`` elements: row ``i`` is
    ``dst[dst_off + i*dst_stride :][:n] <- src[src_off + i*src_stride :][:n]``.

    ``rows`` and the strides are None for single-row copies (before ``_rectangles``).
    """

    dst_names: list[str]
    src_names: list[str]
    dst: torch.Tensor
    dst_off: torch.Tensor
    src: torch.Tensor
    src_off: torch.Tensor
    n: torch.Tensor
    elem: torch.Tensor
    report: dict = field(default_factory=dict)
    rows: torch.Tensor | None = None
    dst_stride: torch.Tensor | None = None
    src_stride: torch.Tensor | None = None

    def __len__(self) -> int:
        return int(self.n.numel())

    def nrows(self) -> torch.Tensor:
        return self.rows if self.rows is not None else torch.ones_like(self.n)

    def total_bytes(self) -> int:
        return int((self.n * self.elem * self.nrows()).sum())


@dataclass
class Plan:
    """Reads, one row each: ``[dst_rank, round, src_rank, dst_param, dst_off, src_param,
    src_off, row_bytes, rows, dst_row_stride, src_row_stride]`` (bytes).

    Row ``i`` of a read copies ``row_bytes`` from ``src_off + i * src_row_stride`` to
    ``dst_off + i * dst_row_stride``. With ``src_row_stride == row_bytes`` the source is
    one contiguous range (one transport read); a strided destination is a local scatter.
    """

    dst_names: list[str]
    src_names: list[str]
    rows: torch.Tensor
    meta: dict = field(default_factory=dict)

    COLS = (
        "dst_rank",
        "round",
        "src_rank",
        "dst_param",
        "dst_off",
        "src_param",
        "src_off",
        "row_bytes",
        "rows",
        "dst_row_stride",
        "src_row_stride",
    )

    def col(self, name: str) -> torch.Tensor:
        return self.rows[:, self.COLS.index(name)]

    def save(self, path: str) -> None:
        torch.save(
            {
                "dst_names": self.dst_names,
                "src_names": self.src_names,
                "rows": self.rows,
                "meta": self.meta,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> Plan:
        b = torch.load(path, weights_only=False)
        rows = b["rows"]
        if rows.shape[1] == 8:  # plans saved before multi-row reads: one row each
            nb = rows[:, 7:8]
            rows = torch.cat([rows, torch.ones_like(nb), nb, nb], 1)
        return cls(b["dst_names"], b["src_names"], rows, b["meta"])

    def nbytes(self) -> torch.Tensor:
        return self.col("row_bytes") * self.col("rows")

    def traffic(self) -> dict:
        """Bytes per source, per destination and per (source, destination) pair, and
        how many transport reads and local scatters the plan needs."""
        nb, s, d = self.nbytes(), self.col("src_rank"), self.col("dst_rank")
        rb, nr = self.col("row_bytes"), self.col("rows")
        src_contig = (nr == 1) | (self.col("src_row_stride") == rb)
        dst_contig = (nr == 1) | (self.col("dst_row_stride") == rb)
        ns, nd = int(s.max()) + 1, int(d.max()) + 1
        pair = (
            torch.zeros(ns * nd, dtype=torch.int64)
            .index_add_(0, s * nd + d, nb)
            .view(ns, nd)
        )
        r = self.col("round")
        n_rounds = int(r.max()) + 1
        per_round = (
            torch.zeros(n_rounds * ns, dtype=torch.int64)
            .index_add_(0, r * ns + s, nb)
            .view(n_rounds, ns)
        )
        mean = per_round.sum(1).double() / ns
        return {
            "per_src": pair.sum(1).tolist(),
            "per_dst": pair.sum(0).tolist(),
            "pair": pair.tolist(),
            "rounds": n_rounds,
            "reads": int(self.rows.shape[0]),
            # Contiguous source: one read; strided source: one read per row.
            "transport_reads": int(src_contig.sum() + nr[~src_contig].sum()),
            "strided_dst_reads": int((~dst_contig).sum()),
            # Busiest source's bytes over the mean, per round: 1.0 is perfectly spread.
            "round_src_skew_max": round(
                float((per_round.max(1).values / mean).max()), 3
            ),
            "round_src_skew_mean": round(
                float((per_round.max(1).values / mean).mean()), 3
            ),
        }


def _interleave(items: list, keys: list, nbytes: list[int]) -> list:
    """Merge the per-key subsequences of ``items``, each kept in order, so that every
    prefix holds about the same fraction of each key's bytes."""
    groups: dict = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    if len(groups) < 2:
        return items
    total = {k: sum(nbytes[i] for i in g) for k, g in groups.items()}
    heap = [(0.0, j, k, 0, 0) for j, k in enumerate(groups)]
    out = []
    while heap:
        _, j, k, pos, done = heapq.heappop(heap)
        i = groups[k][pos]
        out.append(items[i])
        done += nbytes[i]
        if pos + 1 < len(groups[k]):
            heapq.heappush(heap, (done / total[k], j, k, pos + 1, done))
    return out


def plan_rounds(
    copies: Copies,
    n_src: int,
    n_dst: int,
    round_bytes: int = 512 << 20,
    max_piece_bytes: int = 32 << 20,
    holders: Mapping[str, list[int]] | None = None,
    interleave: bool = False,
) -> Plan:
    """Rounds and source assignment for ``n_dst`` identical rollout ranks.

    Every rollout rank needs all of ``copies`` (TP=1 replicas). Copies are cut into
    pieces of at most ``max_piece_bytes``, in destination order, then into rounds
    of at most ``round_bytes`` per rollout rank. With ``interleave``, pieces whose
    tensors have different holders are first interleaved by bytes, so under EP
    every round reads each rank's experts in proportion; this needs a transport
    that splits copies by bytes (MORI's default XGMI path got slower with it).
    Within a round, pieces go to the
    least-loaded source among those holding the piece's source tensor
    (``holders``, by source name; default every source), starting from a different
    source on each rollout rank, so the ``n_src x n_dst`` links carry about the
    same bytes.
    """
    every = list(range(n_src))
    can = [list(holders[n]) if holders is not None else every for n in copies.src_names]
    elem_l = copies.elem.tolist()
    row_b = (copies.n * copies.elem).tolist()
    nrows = copies.nrows().tolist()
    d_b = (copies.dst_off * copies.elem).tolist()
    s_b = (copies.src_off * copies.elem).tolist()
    ds_b = (
        (copies.dst_stride if copies.dst_stride is not None else copies.n) * copies.elem
    ).tolist()
    ss_b = (
        (copies.src_stride if copies.src_stride is not None else copies.n) * copies.elem
    ).tolist()
    # Piece: (copy, first row, rows, byte offset in row, bytes per row). Multi-row
    # copies split by whole rows; a row longer than a piece splits like a 1-D copy.
    pieces = []
    for i in range(len(copies)):
        rb, R, e = row_b[i], nrows[i], elem_l[i]
        if R > 1 and rb <= max_piece_bytes:
            per = max(1, max_piece_bytes // rb)
            for r0 in range(0, R, per):
                pieces.append((i, r0, min(per, R - r0), 0, rb))
            continue
        step = max(e, (max_piece_bytes // e) * e)
        for r in range(R):
            for off in range(0, rb, step):
                pieces.append((i, r, 1, off, min(step, rb - off)))
    src_l = copies.src.tolist()
    if interleave:
        pieces = _interleave(
            pieces,
            [tuple(can[src_l[p[0]]]) for p in pieces],
            [p[2] * p[4] for p in pieces],
        )
    rounds, cur, cur_b = [], [], 0
    for p in pieces:
        b = p[2] * p[4]
        if cur and cur_b + b > round_bytes:
            rounds.append(cur)
            cur, cur_b = [], 0
        cur.append(p)
        cur_b += b
    if cur:
        rounds.append(cur)
    dst_l = copies.dst.tolist()
    rows = []
    for d in range(n_dst):
        # Each rollout rank starts at a different round: under EP a round's experts
        # sit on one trainer rank, which all rollout ranks would otherwise hit at once.
        k = d * len(rounds) // n_dst
        for ri, rnd in enumerate(rounds[k:] + rounds[:k]):
            load = [0] * n_src
            # Pieces with fewer holders first, so replicated ones fill the gaps.
            for ci, r0, nr, off, nb in sorted(
                rnd, key=lambda p: (len(can[src_l[p[0]]]), -p[2] * p[4])
            ):
                s = min(can[src_l[ci]], key=lambda q: (load[q], (q - d) % n_src))
                load[s] += nr * nb
                dstr, sstr = (ds_b[ci], ss_b[ci]) if nr > 1 else (nb, nb)
                rows.append(
                    (
                        d,
                        ri,
                        s,
                        dst_l[ci],
                        d_b[ci] + r0 * ds_b[ci] + off,
                        src_l[ci],
                        s_b[ci] + r0 * ss_b[ci] + off,
                        nb,
                        nr,
                        dstr,
                        sstr,
                    )
                )
    plan = Plan(
        copies.dst_names,
        copies.src_names,
        torch.tensor(rows, dtype=torch.int64),
        {
            "n_src": n_src,
            "n_dst": n_dst,
            "round_bytes": round_bytes,
            "max_piece_bytes": max_piece_bytes,
            "interleave": interleave,
        },
    )
    total = copies.total_bytes()
    plan.meta["model_bytes"] = total
    plan.meta["traffic"] = plan.traffic()
    plan.meta["ideal_per_src"] = total * n_dst / n_src
    return plan


def merge_plans(
    groups: list[tuple[Plan, list[int]]], world: int, replicas: int
) -> Plan:
    """One plan for ``replicas`` copies of a rollout instance of ``world`` ranks.

    ``groups`` pairs each distinct rank's plan with the instance ranks that share it
    (TP ranks differ, DP ranks repeat); that plan's rollout rank ``d`` is replica
    ``d // len(ranks)``, instance rank ``ranks[d % len(ranks)]``. Rollout ranks in the
    result are global: ``replica * world + instance rank``.
    """
    dst_names: list[str] = []
    src_names: list[str] = []
    dst_at: dict[str, int] = {}
    src_at: dict[str, int] = {}
    parts, local, views, not_synced = [], {}, {}, set()
    for plan, ranks in groups:
        for n, v in (plan.meta.get("views") or {}).items():
            if views.setdefault(n, v) != v:
                raise ValueError(
                    f"{n} is permuted differently on different rollout ranks"
                )
        not_synced |= set(plan.meta.get("not_synced") or ())
        if int(plan.meta["n_dst"]) != len(ranks) * replicas:
            raise ValueError(
                f"plan for {plan.meta['n_dst']} rollout ranks, expected "
                f"{len(ranks)} x {replicas}"
            )
        for names, at in ((plan.dst_names, dst_at), (plan.src_names, src_at)):
            out = dst_names if at is dst_at else src_names
            for n in names:
                if n not in at:
                    at[n] = len(out)
                    out.append(n)
        dmap = torch.tensor([dst_at[n] for n in plan.dst_names], dtype=torch.int64)
        smap = torch.tensor([src_at[n] for n in plan.src_names], dtype=torch.int64)
        rank_of = torch.tensor(
            [
                (d // len(ranks)) * world + ranks[d % len(ranks)]
                for d in range(len(ranks) * replicas)
            ],
            dtype=torch.int64,
        )
        rows = plan.rows.clone()
        rows[:, Plan.COLS.index("dst_rank")] = rank_of[
            rows[:, Plan.COLS.index("dst_rank")]
        ]
        rows[:, Plan.COLS.index("dst_param")] = dmap[
            rows[:, Plan.COLS.index("dst_param")]
        ]
        rows[:, Plan.COLS.index("src_param")] = smap[
            rows[:, Plan.COLS.index("src_param")]
        ]
        parts.append(rows)
        local.update(plan.meta.get("src_local_names") or {})
    first = groups[0][0].meta
    covered = sorted(set(torch.cat(parts)[:, 0].tolist()))
    if covered != list(range(world * replicas)):
        raise ValueError(f"rollout ranks {covered} do not cover {world} x {replicas}")
    plan = Plan(
        dst_names,
        src_names,
        torch.cat(parts),
        {
            k: first[k]
            for k in ("n_src", "round_bytes", "max_piece_bytes", "interleave")
            if k in first
        },
    )
    plan.meta.update(
        n_dst=world * replicas,
        vllm_world=world,
        vllm_replicas=replicas,
        src_local_names=local,
        views=views,
        not_synced=sorted(not_synced),
        traffic=plan.traffic(),
        model_bytes=int(plan.nbytes().sum()) // replicas,
    )
    return plan


def piece_name(name: str, lo: int, hi: int) -> str:
    """Bytes ``[lo, hi)`` of source ``name``, as a source of their own."""
    return f"{name}#{lo}:{hi}"


def shard_sources(plan: Plan, shards: Mapping[int, Mapping[str, tuple]]) -> Plan:
    """The plan for trainers that keep only a byte range of some parameters.

    ``shards[r][local_name] = (group, lo, hi)``: trainer rank ``r`` keeps bytes
    ``[lo, hi)`` of that parameter, whose data-parallel ``group`` (ranks) holds it
    between them (Megatron FSDP ``optim_grads_params``). A read the plan assigns to
    ``r`` is cut at the group's range boundaries and each part goes to the rank that
    keeps it, from a new source per range (``piece_name``, local name likewise), at
    offsets within that range. Rows, rounds and destinations are otherwise
    unchanged. Deterministic, so the trainers, the rollout ranks and the controller
    derive the same plan from the same ``shards``.
    """
    if not any(shards.get(r) for r in shards):
        return plan
    local = dict(plan.meta.get("src_local_names") or {})
    names = list(plan.src_names)
    at = {n: i for i, n in enumerate(names)}
    owners: dict[tuple[int, str], tuple[list[int], list[tuple[int, int, int]]]] = {}

    def owners_of(s: int, lname: str):
        key = (s, lname)
        if key not in owners:
            group = shards[s][lname][0]
            got = []
            for r in group:
                g, lo, hi = shards[r][lname]
                if sorted(g) != sorted(group):
                    raise ValueError(
                        f"{lname}: trainer ranks {s} and {r} disagree on its "
                        f"data-parallel group ({group} vs {g})"
                    )
                if hi > lo:
                    got.append((int(lo), int(hi), int(r)))
            got.sort()
            owners[key] = ([lo for lo, _, _ in got], got)
        return owners[key]

    def piece(q: int, lo: int, hi: int) -> int:
        n = piece_name(names[q], lo, hi)
        if n not in at:
            at[n] = len(names)
            names.append(n)
            base = plan.src_names[q]
            local[n] = piece_name(local.get(base, base), lo, hi)
        return at[n]

    out = []
    for row in plan.rows.tolist():
        d, rnd, s, dp, do, q, so, rb, nr, ds, ss = row
        base = plan.src_names[q]
        lname = local.get(base, base)
        if lname not in (shards.get(s) or {}):
            out.append(row)
            continue
        los, got = owners_of(s, lname)

        def owner(x: int, los=los, got=got, lname=lname) -> tuple[int, int, int]:
            j = bisect.bisect_right(los, x) - 1
            if j < 0 or not got[j][0] <= x < got[j][1]:
                raise ValueError(f"{lname}: byte {x} is kept by no rank of its group")
            return got[j]

        i = 0
        while i < nr:
            start = so + i * ss
            lo, hi, r = owner(start)
            if start + rb <= hi:
                j = min(nr, (hi - rb - so) // ss + 1) if nr > 1 else 1
                k = j - i
                out.append(
                    [
                        d,
                        rnd,
                        r,
                        dp,
                        do + i * ds,
                        piece(q, lo, hi),
                        start - lo,
                        rb,
                        k,
                        ds if k > 1 else rb,
                        ss if k > 1 else rb,
                    ]
                )
                i = j
                continue
            x = start
            while x < start + rb:
                lo, hi, r = owner(x)
                e = min(hi, start + rb)
                out.append(
                    [
                        d,
                        rnd,
                        r,
                        dp,
                        do + i * ds + (x - start),
                        piece(q, lo, hi),
                        x - lo,
                        e - x,
                        1,
                        e - x,
                        e - x,
                    ]
                )
                x = e
            i += 1
    sharded = Plan(
        plan.dst_names, names, torch.tensor(out, dtype=torch.int64), dict(plan.meta)
    )
    sharded.meta["src_local_names"] = local
    sharded.meta["traffic"] = sharded.traffic()
    return sharded


def load_plan(path: str, n_src: int, n_dst: int) -> Plan:
    """The cached plan, checked against the live layout.

    Retries briefly on ``FileNotFoundError`` so a plan just written on one node can
    show up on another when there is no shared NFS (e.g. Monaco plan-cache mirror).
    """
    wait_s = float(os.environ.get("MORI_PULL_PLAN_WAIT_S", "90"))
    t0 = time.perf_counter()
    last: BaseException | None = None
    while True:
        try:
            plan = Plan.load(path)
            break
        except FileNotFoundError as e:
            last = e
            if time.perf_counter() - t0 >= wait_s:
                raise
            time.sleep(min(2.0, max(0.2, wait_s / 30.0)))
    if last is not None:
        logger.info(
            "plan %s appeared after %.1fs (waited through mirror)",
            path,
            time.perf_counter() - t0,
        )
    meta = plan.meta
    if int(meta.get("n_src", -1)) != n_src or int(meta.get("n_dst", -1)) != n_dst:
        raise ValueError(
            f"MORI weight plan {path} is for {meta.get('n_src')} trainer ranks and "
            f"{meta.get('n_dst')} rollout ranks; this job has {n_src} and {n_dst}"
        )
    return plan
