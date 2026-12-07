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

import itertools
from collections import defaultdict

from mori.pull.plan.relay import plan_relay

GB = 1 << 30


def _loads(rows, moved, src, dst):
    load = defaultdict(int)
    for _, s, d, n in rows:
        load[(src[s], dst[d])] += n
    row = {r: (s, d) for r, s, d, _ in rows}
    for r, _, n, k in moved:
        s, d = row[r]
        load[(src[s], dst[d])] -= n
        load[(src[s], dst[k])] += n
        load[(dst[k], dst[d])] += n
    return load


def test_matching_expert_layouts_spread_over_relays():
    src = {s: f"g{s}" for s in range(4)}
    dst = {d: f"g{d + 4}" for d in range(4)}
    rows = [(d, d, d, 15 * GB) for d in range(4)]
    moved = plan_relay(rows, src, dst)
    load = _loads(rows, moved, src, dst)
    assert max(load.values()) < 5 * GB
    assert all(k != rows[r][2] for r, _, _, k in moved)
    pieces = defaultdict(list)
    for r, off, n, _ in moved:
        pieces[r].append((off, n))
    for r, ps in pieces.items():
        ps.sort()
        assert all(a[0] + a[1] <= b[0] for a, b in itertools.pairwise(ps))
        assert ps[-1][0] + ps[-1][1] <= rows[r][3]


def test_balanced_plan_is_left_alone():
    src = {s: f"g{s}" for s in range(4)}
    dst = {d: f"g{d + 4}" for d in range(4)}
    rows = [(4 * s + d, s, d, 4 * GB) for s in range(4) for d in range(4)]
    assert plan_relay(rows, src, dst) == []


def test_same_gpu_pairs_have_no_link():
    src = {s: f"g{s}" for s in range(4)}
    dst = {d: f"g{d}" for d in range(4)}
    rows = [(d, d, d, 15 * GB) for d in range(4)]
    assert plan_relay(rows, src, dst) == []


def test_deterministic():
    src = {s: f"g{s}" for s in range(4)}
    dst = {d: f"g{d + 4}" for d in range(4)}
    rows = [(i, i % 4, i % 4, (i + 1) * 100 << 20) for i in range(40)]
    assert plan_relay(rows, src, dst) == plan_relay(list(reversed(rows)), src, dst)
