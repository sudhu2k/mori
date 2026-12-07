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
import itertools
import math
import os
from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

import torch

from mori.pull.plan.exports import SourceExport
from mori.pull.plan.plan import (
    _DO,
    _DP,
    _DS,
    _NR,
    _RB,
    _ROUND,
    _SO,
    _SP,
    _SRC,
    _SS,
    Plan,
)

__all__ = ["NodePlan", "PackRun", "merge_pieces", "plan_node", "row_pieces"]

_ALIGN = 256


def small_row_bytes() -> int:
    return int(os.environ.get("MORI_PULL_SMALL_ROW_KB", "64")) << 10


def batch_bytes() -> int:
    return int(os.environ.get("MORI_PULL_RDMA_BATCH_MB", "256")) << 20


def in_place_enabled() -> bool:
    return os.environ.get("MORI_PULL_RDMA_IN_PLACE", "1") != "0"


def pack_enabled() -> bool:
    """Pack strided mirror regions after they land (opt-in). Off, stage 2 reads them in
    place: with ``batch_read_strided`` where MORI has it, else one read per row."""
    return os.environ.get("MORI_PULL_NODE_PACK", "0") == "1"


def _aligned(n: int) -> int:
    return -(-n // _ALIGN) * _ALIGN


@dataclass
class NodePlan:
    """One rollout node's mirrors; positions index ``group``.

    ``rows``: the group's plan rows, in plan order, each reading from its source's
    chosen holder (``src_rank``) in the round of the network batch that lands its
    bytes. ``in_place``: rows whose bytes the network batches write straight into
    the rollout parameter. ``host``: trainer rank -> position keeping its mirror.
    ``offsets``: (trainer rank, src param) -> where the param's bytes
    ``[0, extent)`` sit in the host's mirror buffer, for sources not landed in
    place. ``fetch[L]``: position ``L``'s network batches, as (src rank, src param,
    src offset, bytes, dst param, dst offset), dst param -1 for the mirror; ranges
    other positions read first. ``land_bytes[L]``: the bytes it lands in place.
    ``staged``: rows the reader fetches over the network straight into its staging
    slots (permuted params, checkpoint tensors), in none of the batches;
    ``stage_bytes[L]``: their bytes. ``pack[L]``: network batch -> the runs position
    ``L`` packs in its mirror once that batch has landed (``_plan_packing``);
    ``view_extent``: the bytes exported per mirrored source, past ``extent`` where a
    run's packed rows now read from it. ``local``: rows reading a trainer rank on this
    node over XGMI, which has no position in ``host``.
    """

    group: list[int]
    rows: torch.Tensor
    host: dict[int, int]
    offsets: dict[tuple[int, int], int]
    extent: dict[tuple[int, int], int]
    mirror_bytes: list[int]
    fetch: list[list[list[tuple[int, ...]]]]
    rail_bytes: dict[int, int] = field(default_factory=dict)
    offrail_bytes: int = 0
    in_place: torch.Tensor | None = None
    land_bytes: list[int] = field(default_factory=list)
    staged: torch.Tensor | None = None
    stage_bytes: list[int] = field(default_factory=list)
    pack: list[dict[int, list[PackRun]]] = field(default_factory=list)
    view_extent: dict[tuple[int, int], int] = field(default_factory=dict)
    local: torch.Tensor | None = None


@dataclass
class PackRun:
    """One packing step in a mirror, in units of ``elem`` bytes: each copy (scratch
    offset, mirror offset, shape, strides) gathers into the scratch buffer, which
    then goes back to the mirror at ``lo`` (``nbytes`` in all)."""

    lo: int
    nbytes: int
    elem: int
    copies: list[tuple[int, int, tuple[int, ...], tuple[int, ...]]]


def plan_node(
    plan: Plan,
    sources: list,
    group: list[int],
    dst_rail: list[int],
    small_row: int,
    groups: list[list[int]] | None = None,
    rails: Mapping[int, int] | None = None,
    batch: int | None = None,
    land: list[bool] | None = None,
    stage: list[bool] | None = None,
    local: Collection[int] = (),
    groups_local: list[Collection[int]] | None = None,
) -> NodePlan:
    """The node plan for the plan ranks ``group`` on one rollout node, ``dst_rail``
    the rail each reads through (module docstring). Deterministic: every rank of the
    node computes the same plan from the same inputs.

    ``groups`` lists every vLLM instance reading over RDMA, ``rails`` the rail of
    each of their ranks. Instances choose holders in that order, each seeing the
    bytes every trainer GPU already sends to the ones before it, so instances spread
    over the trainer copies (each trainer node's, when every node holds the model).

    A multi-row read with a source stride and rows of at least ``small_row`` bytes
    is fetched row by row; any other read as the whole range it spans. Network
    batches hold up to ``batch`` bytes (``MORI_PULL_RDMA_BATCH_MB``).

    A source read only by its mirror's position, by rows that are contiguous or at
    least ``small_row`` bytes each, skips the mirror: rows into parameters it can
    land in (``land[L]``, default all) are fetched straight into them; rows into a
    staging slot (a permuted param or, for ``meta["staged_checkpoint"]``, any
    checkpoint tensor; ``stage[L]``, default all) straight into the slot. A
    permuted param is staged so only if every row into it is.

    Trainer ranks on this node (``local``; ``groups_local[j]`` for ``groups[j]``)
    hold every source they can: their rows keep them as source, in round 0, read
    over XGMI with no mirror, fetch or gate (``NodePlan.local``).
    """
    sources = [SourceExport.from_wire(s) for s in sources]
    local = {int(s) for s in local}
    holders: dict[int, list[int]] = {}
    for s in sources:
        for q in s.params:
            holders.setdefault(q, []).append(s.src_rank)
    src_rail = {s.src_rank: s.rail for s in sources}
    by_rank = {s.src_rank: s for s in sources}
    sent: dict[int, int] = defaultdict(int)
    for j, g in enumerate(groups or []):
        if list(g) == list(group):
            break
        g_rail = [
            int((rails or {}).get(d, dst_rail[i % len(dst_rail)]))
            for i, d in enumerate(g)
        ]
        g_local = {int(s) for s in (groups_local[j] if groups_local else ())}
        _choose(plan, holders, src_rail, list(g), g_rail, small_row, sent, g_local)
    need, spans, choice, load, offrail = _choose(
        plan,
        holders,
        src_rail,
        list(group),
        [int(r) for r in dst_rail],
        small_row,
        sent,
        local,
    )

    local_q = {q for q, (_, at) in choice.items() if at < 0}
    host = {s: at for s, at in choice.values() if at >= 0}
    sel = torch.isin(plan.rows[:, 0], torch.tensor(list(group), dtype=torch.int64))
    rows = plan.rows[sel].clone()
    rl = rows.tolist()
    pos = {d: i for i, d in enumerate(group)}
    lands = [True] * len(group) if land is None else [bool(x) for x in land]
    stages = [True] * len(group) if stage is None else [bool(x) for x in stage]
    views = plan.meta.get("views") or {}
    fp8 = bool(plan.meta.get("staged_checkpoint"))

    def into_slot(dp: int) -> bool:
        return fp8 or plan.dst_names[dp] in views

    fits: dict[int, bool] = {}
    feeds: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for r in rl:
        slot = into_slot(r[_DP])
        ok = (stages if slot else lands)[pos[r[0]]] and (
            r[_NR] == 1 or r[_SS] == r[_RB] == r[_DS] or r[_RB] >= small_row
        )
        fits[r[_SP]] = fits.get(r[_SP], True) and ok
        if slot and not fp8:
            feeds[r[_SP]].add((r[0], r[_DP]))
    direct_q = {
        q
        for q in need
        if q not in local_q and fits[q] and {e[0] for e in need[q]} == {choice[q][1]}
    }
    # A permuted param is staged from the network only if all its rows are.
    while True:
        mixed = {(r[0], r[_DP]) for r in rl if r[_SP] not in direct_q}
        keep = {q for q in direct_q if not feeds[q] & mixed}
        if keep == direct_q:
            break
        direct_q = keep

    extent: dict[tuple[int, int], int] = {}
    for q, rs in need.items():
        if q not in direct_q and q not in local_q:
            extent[(choice[q][0], q)] = max(
                so + (nr - 1) * ss + rb for _, _, _, nr, rb, _, so, ss in rs
            )

    def place(k):
        mem, base, _ = by_rank[k[0]].params[k[1]]
        return (k[0], mem, base)

    offsets: dict[tuple[int, int], int] = {}
    mirror_bytes = [0] * len(group)
    for k in sorted(extent, key=place):
        at = host[k[0]]
        offsets[k] = mirror_bytes[at]
        mirror_bytes[at] += _aligned(extent[k])

    # (piece, read first, plan rows it lands); a piece is (src rank, src param, src
    # off, bytes, dst param, dst off), dst param -1 for the mirror.
    pieces: list[list[tuple[tuple[int, ...], bool, list[int]]]] = [[] for _ in group]
    mirrored_q = set(need) - direct_q - local_q
    for q in sorted(mirrored_q):
        s, at = choice[q]
        users = [
            (so, so + (nr - 1) * ss + rb, p) for p, _, _, nr, rb, _, so, ss in need[q]
        ]
        for lo, hi in spans[q]:
            foreign = any(p != at and a < hi and b > lo for a, b, p in users)
            pieces[at].append(((s, q, lo, hi - lo, -1, 0), foreign, []))
    direct: list[list[tuple[tuple[int, ...], list[int]]]] = [[] for _ in group]
    for i, r in enumerate(rl):
        q = r[_SP]
        if q in direct_q and not into_slot(r[_DP]):
            direct[choice[q][1]] += [(k, [i]) for k in row_pieces(r, choice[q][0])]
    for at, ks in enumerate(direct):
        pieces[at] += [(k, False, idx) for k, idx in merge_pieces(ks)]

    cap = int(batch or batch_bytes())
    fetch: list[list[list[tuple[int, ...]]]] = []
    batch_of: dict[tuple[int, int], int] = {}
    row_round = [0] * len(rl)
    for ks in pieces:
        ks.sort(key=lambda x: (not x[1], *place(x[0]), x[0][2]))
        out: list[list[tuple[int, ...]]] = []
        fill = cap
        for k, _, idx in ks:
            if fill + k[3] > cap:
                out.append([])
                fill = 0
            out[-1].append(k)
            fill += _aligned(k[3])
            if k[4] < 0:
                batch_of[(k[1], k[2])] = len(out) - 1
            for i in idx:
                row_round[i] = max(row_round[i], len(out) - 1)
        fetch.append(out)

    slotted = torch.tensor([into_slot(r[_DP]) for r in rl], dtype=torch.bool)
    direct_rows = torch.tensor([r[_SP] in direct_q for r in rl], dtype=torch.bool)
    in_place, staged = direct_rows & ~slotted, direct_rows & slotted
    for i, r in enumerate(rl):
        q, so = r[_SP], r[_SO]
        rnd = row_round[i]
        if q in mirrored_q:
            end = so + (r[_NR] - 1) * r[_SS] + r[_RB]
            iv = spans[q]
            j = max(bisect.bisect_right([lo for lo, _ in iv], so) - 1, 0)
            while j < len(iv) and iv[j][0] < end:
                if iv[j][1] > so:
                    rnd = max(rnd, batch_of[(q, iv[j][0])])
                j += 1
        rows[i, _SRC], rows[i, _ROUND] = choice[q][0], rnd
    land_bytes = [sum(k[3] for b in f for k in b if k[4] >= 0) for f in fetch]
    stage_bytes = [0] * len(group)
    for r in rows[staged].tolist():
        stage_bytes[pos[r[0]]] += r[_RB] * r[_NR]
    pack: list[dict[int, list[PackRun]]] = [{} for _ in group]
    view_extent = dict(extent)
    local_rows = torch.tensor([r[_SP] in local_q for r in rl], dtype=torch.bool)
    if pack_enabled() and not fp8:
        last = {q: max(batch_of[(q, lo)] for lo, _ in spans[q]) for q in mirrored_q}
        pack = _plan_packing(
            rows,
            ~direct_rows & ~local_rows,
            choice,
            offsets,
            extent,
            last,
            pos,
            view_extent,
        )
    return NodePlan(
        list(group),
        rows,
        host,
        offsets,
        extent,
        mirror_bytes,
        fetch,
        dict(load),
        offrail,
        in_place,
        land_bytes,
        staged,
        stage_bytes,
        pack,
        view_extent,
        local_rows,
    )


def row_pieces(r: list, s: int) -> list[tuple[int, ...]]:
    """Plan row ``r`` as network reads from trainer rank ``s``, (src rank, src param,
    src off, bytes, dst param, dst off): one when contiguous, else one per row."""
    q, rb, nr, ds, ss = r[_SP], r[_RB], r[_NR], r[_DS], r[_SS]
    if nr == 1 or ss == rb == ds:
        return [(s, q, r[_SO], rb * nr, r[_DP], r[_DO])]
    return [(s, q, r[_SO] + k * ss, rb, r[_DP], r[_DO] + k * ds) for k in range(nr)]


def merge_pieces(ks: list) -> list[tuple[tuple[int, ...], list[int]]]:
    """(piece, rows) pairs with adjacent pieces merged where both sides are
    contiguous."""
    merged: list[tuple[tuple[int, ...], list[int]]] = []
    for k, idx in sorted(ks, key=lambda x: (x[0][0], x[0][1], x[0][4], x[0][2])):
        if merged:
            p, pidx = merged[-1]
            if (
                p[:2] == k[:2]
                and p[4] == k[4]
                and p[2] + p[3] == k[2]
                and p[5] + p[3] == k[5]
            ):
                merged[-1] = ((*p[:3], p[3] + k[3], p[4], p[5]), pidx + idx)
                continue
        merged.append((k, list(idx)))
    return merged


def _plan_packing(
    rows: torch.Tensor,
    mirrored: torch.Tensor,
    choice: Mapping[int, tuple[int, int]],
    offsets: Mapping[tuple[int, int], int],
    extent: Mapping[tuple[int, int], int],
    last: Mapping[int, int],
    pos: Mapping[int, int],
    view_extent: dict[tuple[int, int], int],
) -> list[dict[int, list[PackRun]]]:
    """Packing of the mirrors, so that the node plan's strided reads from them become
    contiguous ones; rewrites ``rows`` (and ``view_extent``) to read the packed bytes.

    A mirrored source is packable if every read of it either is the only one touching
    its bytes or shares them with reads of the same row count and stride whose row
    pieces are column ranges of that stride, identical or disjoint (a TP split), with
    at least one strided read whose destination rows are contiguous. Runs of
    packable sources adjacent in one mirror, from one trainer rank and landed by the
    same network batch, are packed together: each distinct read's bytes are laid
    out contiguously from the run's start, ordered by (destination param, first
    reader, destination offset), so a reader's reads of one param from the run are
    one range. Every read of a run then reads from its first source, landing with
    that batch; the host packs the run once the batch has landed."""
    import numpy as np

    rl = rows.tolist()
    flags = mirrored.tolist()
    by_q: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(rl):
        if flags[i]:
            by_q[r[_SP]].append(i)
    pats: dict[int, dict[tuple[int, int, int, int], list[int]]] = {}
    for q, idx in by_q.items():
        ps: dict[tuple[int, int, int, int], list[int]] = {}
        good = True
        for i in idx:
            r = rl[i]
            nr, rb, ss = r[_NR], r[_RB], r[_SS]
            if nr == 1 or ss == rb:
                key = (r[_SO], 1, rb * nr, rb * nr)
            elif r[_DS] != rb or ss < rb:
                good = False
                break
            else:
                key = (r[_SO], nr, rb, ss)
            ps.setdefault(key, []).append(i)
        if not good or all(k[1] == 1 for k in ps):
            continue
        groups: list[list[tuple[int, int, int, int]]] = []
        end = -1
        for k in sorted(ps):
            so, nr, rb, ss = k
            hi = so + (nr - 1) * ss + rb
            if groups and so < end:
                groups[-1].append(k)
                end = max(end, hi)
            else:
                groups.append([k])
                end = hi
        for g in groups:
            if len(g) == 1:
                continue
            nr, ss = g[0][1], g[0][3]
            if any(k[1] != nr or k[3] != ss or k[1] == 1 for k in g):
                good = False
                break
            b = g[0][0]
            iv = sorted((k[0] - b, k[0] - b + k[2]) for k in g)
            if iv[-1][1] > ss or any(a[1] > c[0] for a, c in itertools.pairwise(iv)):
                good = False
                break
        if good:
            pats[q] = ps

    out: list[dict[int, list[PackRun]]] = [
        {} for _ in range(max(pos.values(), default=-1) + 1)
    ]
    runs: list[list] = []
    cur: list | None = None
    for k in sorted(extent, key=lambda k: (choice[k[1]][1], offsets[k])):
        s, q = k
        if q not in pats:
            cur = None
            continue
        tag = (choice[q][1], s, last[q])
        if cur is not None and cur[0] == tag and cur[2] == offsets[k]:
            cur[1].append(q)
        else:
            cur = [tag, [q], 0]
            runs.append(cur)
        cur[2] = offsets[k] + _aligned(extent[k])

    for (at, s, rnd), qs, _ in runs:
        anchor = offsets[(s, qs[0])]
        items = []
        for q in qs:
            base = offsets[(s, q)]
            for (so, nr, rb, ss), idx in pats[q].items():
                f = min(idx, key=lambda i: (pos[rl[i][0]], rl[i][_DP], rl[i][_DO]))
                items.append(
                    (
                        (rl[f][_DP], pos[rl[f][0]], rl[f][_DO]),
                        base + so,
                        nr,
                        rb,
                        ss,
                        idx,
                    )
                )
        items.sort(key=lambda x: x[0])
        packed, fill = [], 0
        for _, x, nr, rb, ss, idx in items:
            packed.append(fill)
            for i in idx:
                rows[i, _SP], rows[i, _SO], rows[i, _ROUND] = qs[0], fill, rnd
                rows[i, _SS] = rows[i, _RB]
            fill += nr * rb
        # Consecutive reads of one shape whose mirror offsets form a grid: one copy each.
        copies = []
        j = 0
        while j < len(items):
            nr, rb, ss = items[j][2:5]
            k = j
            while k < len(items) and items[k][2:5] == (nr, rb, ss):
                k += 1
            xs = np.array([it[1] for it in items[j:k]], dtype=np.int64)
            for x0, dims, n in _factor(xs):
                copies.append(
                    (
                        packed[j],
                        x0,
                        tuple(d for d, _ in dims) + (nr, rb),
                        tuple(st for _, st in dims) + (ss, 1),
                    )
                )
                j += n
        g = math.gcd(anchor, fill)
        for so, x0, sh, st in copies:
            g = math.gcd(g, so, x0, sh[-1], *st[:-1])
        elem = next(e for e in (8, 4, 2, 1) if g % e == 0)
        copies = [
            (
                so // elem,
                x0 // elem,
                sh[:-1] + (sh[-1] // elem,),
                tuple(v // elem for v in st[:-1]) + (1,),
            )
            for so, x0, sh, st in copies
        ]
        out[at].setdefault(rnd, []).append(
            PackRun(anchor // elem, fill // elem, elem, copies)
        )
        view_extent[(s, qs[0])] = max(view_extent[(s, qs[0])], fill)
    return out


def _factor(xs) -> list[tuple[int, list[tuple[int, int]], int]]:
    """``xs`` (offsets) in order as blocks (first offset, dims, count): each block's
    offsets are ``first + sum(i_d * stride_d)`` over its dims (size, stride), outermost
    first, in row-major order; strides are positive."""
    import numpy as np

    out = []
    i = 0
    while i < len(xs):
        x = xs[i:]
        if len(x) == 1 or int(x[1] - x[0]) <= 0:
            out.append((int(x[0]), [], 1))
            i += 1
            continue
        d = int(x[1] - x[0])
        off = (x[1:] - x[:-1]) != d
        n1 = int(off.argmax()) + 1 if off.any() else len(x)
        if n1 == len(x) or len(x) % n1:
            out.append((int(x[0]), [(n1, d)], n1))
            i += n1
            continue
        m = x.reshape(-1, n1)
        if not ((m - m[:, :1]) == np.arange(n1, dtype=np.int64) * d).all():
            out.append((int(x[0]), [(n1, d)], n1))
            i += n1
            continue
        for x0, dims, n in _factor(m[:, 0]):
            out.append((x0, dims + [(n1, d)], n * n1))
        i += len(x)
    return out


def _choose(
    plan: Plan,
    holders: Mapping[int, list[int]],
    src_rail: Mapping[int, int],
    group: list[int],
    dst_rail: list[int],
    small_row: int,
    sent: dict[int, int],
    local: Collection[int] = (),
):
    """Holder and mirror position of every plan source the ranks ``group`` read, and
    what each reads; ``sent`` (bytes per trainer rank) is updated.

    Largest tensors first. A tensor held by a trainer rank on the node itself
    (``local``) goes to the one of those reading the fewest bytes so far, position -1:
    read over XGMI, no mirror. Otherwise it goes to a holder on one of the node's rails,
    minimizing the busier of that rail and that trainer GPU, then the rail's bytes,
    a mirror GPU that consumes it, the trainer GPU's bytes; with none on the node's
    rails, to the holder sending the fewest, mirrored off-rail by the consumer
    landing the fewest bytes (the same position for every tensor of that holder)."""
    pos = {d: i for i, d in enumerate(group)}
    land_on: dict[int, int] = {}
    for i, r in enumerate(dst_rail):
        land_on.setdefault(int(r), i)

    sel = torch.isin(plan.rows[:, 0], torch.tensor(list(group), dtype=torch.int64))
    need: dict[int, list[tuple[int, ...]]] = {}
    for r in plan.rows[sel].tolist():
        q = r[_SP]
        if q not in holders:
            raise KeyError(f"no trainer rank exports plan source {plan.src_names[q]}")
        p, rb, nr = pos[r[0]], r[_RB], r[_NR]
        if nr > 1 and r[_SS] != rb and rb >= small_row:
            need.setdefault(q, []).extend(
                (p, r[_DP], r[_DO] + i * r[_DS], 1, rb, rb, r[_SO] + i * r[_SS], rb)
                for i in range(nr)
            )
        else:
            need.setdefault(q, []).append(
                (p, r[_DP], r[_DO], nr, rb, r[_DS], r[_SO], r[_SS])
            )

    spans: dict[int, list[list[int]]] = {}
    for q, rs in need.items():
        merged: list[list[int]] = []
        for lo, hi in sorted(
            (so, so + (nr - 1) * ss + rb) for _, _, _, nr, rb, _, so, ss in rs
        ):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        spans[q] = merged

    load: dict[int, int] = defaultdict(int)
    landed = [0] * len(group)
    off_host: dict[int, int] = {}
    choice: dict[int, tuple[int, int]] = {}
    offrail = 0
    local_read: dict[int, int] = defaultdict(int)
    for q in sorted(need, key=lambda q: (-sum(h - lo for lo, h in spans[q]), q)):
        b = sum(h - lo for lo, h in spans[q])
        mine = [s for s in sorted(holders[q]) if s in local]
        if mine:
            s = min(mine, key=lambda s: (local_read[s], s))
            local_read[s] += b
            choice[q] = (s, -1)
            continue
        users = {x[0] for x in need[q]}
        near = [s for s in sorted(holders[q]) if src_rail[s] in land_on]
        if near:
            s = min(
                near,
                key=lambda s: (
                    max(load[src_rail[s]], sent[s]),
                    load[src_rail[s]],
                    land_on[src_rail[s]] not in users,
                    sent[s],
                    s,
                ),
            )
            at = land_on[src_rail[s]]
        else:
            s = min(sorted(holders[q]), key=lambda s: (sent[s], s))
            at = off_host.setdefault(
                s, min(sorted(users), key=lambda p: (landed[p], p))
            )
            offrail += b
        load[int(dst_rail[at])] += b
        landed[at] += b
        sent[s] += b
        choice[q] = (s, at)
    return need, spans, choice, load, offrail
