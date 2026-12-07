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

"""``shard_sources``: a plan for whole trainer parameters, rewritten for data-parallel
ranks that each keep a byte range, reads the same bytes into every destination."""

import itertools
import random

import pytest
import torch
from mori.pull.plan.plan import Plan, piece_name, shard_sources
from mori.pull.torch.apply import apply_plan


def _cuts(n: int, k: int, rng: random.Random) -> list[tuple[int, int]]:
    """``k`` contiguous ranges over ``[0, n)``, some possibly empty."""
    at = sorted(rng.randint(0, n) for _ in range(k - 1))
    edges = [0, *at, n]
    return list(itertools.pairwise(edges))


def _random_plan(
    rng: random.Random, sizes: dict[str, int], holders: dict[str, list[int]], n_dst: int
) -> Plan:
    src_names = list(sizes)
    dst_names = [f"d{i}" for i in range(4)]
    dst_size = {n: 4096 for n in dst_names}
    rows, used = [], {(d, n): 0 for d in range(n_dst) for n in dst_names}
    for d in range(n_dst):
        for rnd in range(3):
            for q, name in enumerate(src_names):
                dn = rng.choice(dst_names)
                rb = rng.randint(1, 40)
                nr = rng.choice([1, 1, rng.randint(2, 9)])
                ss = rb + rng.randint(0, 24) if nr > 1 else rb
                ds = rb + rng.randint(0, 8) if nr > 1 else rb
                span = (nr - 1) * ss + rb
                if span > sizes[name]:
                    continue
                do = used[(d, dn)]
                if do + (nr - 1) * ds + rb > dst_size[dn]:
                    continue
                used[(d, dn)] = do + (nr - 1) * ds + rb
                so = rng.randint(0, sizes[name] - span)
                s = rng.choice(holders[name])
                rows.append([d, rnd, s, dst_names.index(dn), do, q, so, rb, nr, ds, ss])
    return Plan(
        dst_names,
        src_names,
        torch.tensor(rows, dtype=torch.int64),
        {"src_local_names": {n: f"local.{n}" for n in src_names}},
    )


@pytest.mark.parametrize("seed", range(20))
def test_sharded_plan_reads_the_same_bytes(seed):
    rng = random.Random(seed)
    sizes = {"a": 997, "b": 640, "c": 300, "e": 211}
    # a and b are sharded over DP groups {0, 1} and {2, 3, 4}; c is whole on every
    # rank; e is an expert on rank 3 alone.
    groups = {"a": [0, 1], "b": [2, 3, 4], "c": [0, 1, 2, 3, 4], "e": [3]}
    whole = {n: torch.randint(0, 256, (sizes[n],), dtype=torch.uint8) for n in sizes}
    n_dst = 3
    plan = _random_plan(rng, sizes, groups, n_dst)
    shards = {r: {} for r in range(5)}
    for n in ("a", "b"):
        for r, (lo, hi) in zip(groups[n], _cuts(sizes[n], len(groups[n]), rng)):
            shards[r][f"local.{n}"] = (groups[n], lo, hi)
    sharded = shard_sources(plan, shards)

    full_src = {r: dict(whole) for r in range(5)}
    piece_src = {r: {"c": whole["c"], "e": whole["e"]} for r in range(5)}
    for r, mine in shards.items():
        for lname, (_, lo, hi) in mine.items():
            n = lname.split(".", 1)[1]
            piece_src[r][piece_name(n, lo, hi)] = whole[n][lo:hi]
    for d in range(n_dst):
        want = {n: torch.zeros(4096, dtype=torch.uint8) for n in plan.dst_names}
        got = {n: torch.zeros(4096, dtype=torch.uint8) for n in plan.dst_names}
        w1 = apply_plan(plan, d, full_src, want)
        w2 = apply_plan(sharded, d, piece_src, got)
        assert w1 == w2
        for n in plan.dst_names:
            assert torch.equal(want[n], got[n]), (seed, d, n)

    # Every read of a sharded parameter now names the rank that keeps those bytes.
    local = sharded.meta["src_local_names"]
    for row in sharded.rows.tolist():
        name = sharded.src_names[row[5]]
        if "#" in name:
            base, rng_ = name.split("#")
            lo, hi = map(int, rng_.split(":"))
            assert shards[row[2]][f"local.{base}"][1:] == (lo, hi)
            assert local[name] == piece_name(f"local.{base}", lo, hi)
            assert row[6] + (row[8] - 1) * row[10] + row[7] <= hi - lo
    assert sharded.nbytes().sum() == plan.nbytes().sum()


def test_no_shards_leaves_plan_unchanged():
    plan = Plan(["d"], ["a"], torch.tensor([[0, 0, 0, 0, 0, 0, 0, 8, 1, 8, 8]]), {})
    assert shard_sources(plan, {0: {}, 1: {}}) is plan


def test_bytes_kept_by_no_rank_are_refused():
    plan = Plan(["d"], ["a"], torch.tensor([[0, 0, 0, 0, 0, 0, 0, 8, 1, 8, 8]]), {})
    shards = {0: {"a": ([0, 1], 0, 4)}, 1: {"a": ([0, 1], 6, 8)}}
    with pytest.raises(ValueError, match="kept by no rank"):
        shard_sources(plan, shards)
