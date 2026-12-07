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

"""Relay routes: move reads off a hot XGMI link onto two-hop routes through other
rollout GPUs.

Plan rows read bytes over the link between the trainer GPU holding them and the
rollout GPU wanting them. When one pair carries far more than its fair share (EP
into the same EP layout: rollout rank j's experts all live on trainer rank j, so its
whole share takes one of its seven links), the other links sit idle. A relay
route sends a piece of such a row through rollout GPU k instead: k issues the copy
trainer -> rollout j on its own stream, so HIP runs it on k's copy engines and the
bytes take links trainer -> k and k -> j, with no buffer on k.

The assignment is a pure function of its inputs, so every rank computes the same
one from the same exchange.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

__all__ = ["Piece", "plan_relay"]

# (plan row, byte offset within the row, bytes, relaying rollout rank)
Piece = tuple[int, int, int, int]


def plan_relay(
    rows: Sequence[tuple[int, int, int, int]],
    src_gpu: Mapping[int, str],
    dst_gpu: Mapping[int, str],
    piece: int = 32 << 20,
    hot: float = 1.5,
) -> list[Piece]:
    """Pieces of ``rows`` to relay, each through another rollout rank.

    ``rows``: relayable plan rows as (plan row, src rank, dst rank, contiguous bytes).
    ``src_gpu`` / ``dst_gpu``: each trainer / rollout rank's GPU (any id unique per
    GPU on the node); a pair on one GPU has no link. A link's load is the bytes it
    carries per sync. The floor is the busiest GPU's share spread over every link it
    could use: a rollout GPU's bytes over its links from all other GPUs, a trainer
    GPU's bytes over its links to rollout GPUs. Relaying starts only when some link
    carries over ``hot`` times that floor, then moves ``piece``-sized pieces off the
    busiest link while that lowers its load, onto the route whose busier hop stays
    least loaded.
    """
    gpus_r = sorted(set(dst_gpu.values()))
    relays = sorted(dst_gpu)
    load: dict[tuple[str, str], int] = defaultdict(int)
    into: dict[str, int] = defaultdict(int)
    out_of: dict[str, int] = defaultdict(int)
    by_link: dict[tuple[str, str], list[tuple[int, int, int, int]]] = defaultdict(list)
    for r, s, d, n in rows:
        a, b = src_gpu[s], dst_gpu[d]
        if a == b or n <= 0:
            continue
        load[(a, b)] += n
        into[b] += n
        out_of[a] += n
        for off in range(0, n, piece):
            by_link[(a, b)].append((r, off, min(piece, n - off), d))
    if not load:
        return []
    every = set(gpus_r) | {src_gpu[s] for s in src_gpu}
    floor = max(
        [into[g] / max(1, len(every) - 1) for g in into]
        + [out_of[g] / max(1, len(set(gpus_r) - {g})) for g in out_of]
    )
    if max(load.values()) <= hot * floor:
        return []

    moved: list[Piece] = []
    for pieces in by_link.values():
        pieces.sort(key=lambda p: (-p[2], p[0], p[1]))
    done: set[tuple[str, str]] = set()
    while True:
        cand = [l for l in by_link if l not in done and by_link[l]]
        if not cand:
            break
        link = max(cand, key=lambda l: (load[l], l))
        if load[link] <= floor:
            break
        a, b = link
        r, off, n, d = by_link[link][0]
        best = None
        for k in relays:
            g = dst_gpu[k]
            if g in (a, b):
                continue
            worse = max(load[(a, g)], load[(g, b)]) + n
            if best is None or worse < best[0]:
                best = (worse, k, g)
        if best is None or best[0] >= load[link]:
            done.add(link)
            continue
        _, k, g = best
        by_link[link].pop(0)
        load[link] -= n
        load[(a, g)] += n
        load[(g, b)] += n
        moved.append((r, off, n, k))
    return sorted(moved)
