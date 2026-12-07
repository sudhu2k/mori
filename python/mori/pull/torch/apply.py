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

"""Run a plan with local torch copies: the reference for what the executor writes."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from mori.pull.plan.plan import Plan

__all__ = ["apply_plan"]


def apply_plan(
    plan: Plan,
    dst_rank: int,
    src: Mapping[int, Mapping[str, torch.Tensor]],
    dst: Mapping[str, torch.Tensor],
) -> dict[str, int]:
    """Execute one rollout rank's reads with local copies; returns bytes written per param.

    A multi-row read is done as the transport would: the source rows (one contiguous
    range when ``src_row_stride == row_bytes``) are staged, then scattered with a
    strided copy into the destination.
    """
    rows = plan.rows[plan.col("dst_rank") == dst_rank]
    flat_dst = {
        n: dst[n].view(-1).view(torch.uint8) for n in plan.dst_names if n in dst
    }
    flat_src: dict[tuple[int, str], torch.Tensor] = {}
    written: dict[str, int] = {}
    for _, _, s, dp, do, sp, so, rb, nr, dstr, sstr in rows.tolist():
        dn, sn = plan.dst_names[dp], plan.src_names[sp]
        key = (s, sn)
        if key not in flat_src:
            flat_src[key] = src[s][sn].contiguous().view(-1).view(torch.uint8)
        fs, fd = flat_src[key], flat_dst[dn]
        if nr == 1:
            fd[do : do + rb].copy_(fs[so : so + rb])
        else:
            staged = fs.as_strided((nr, rb), (sstr, 1), fs.storage_offset() + so)
            fd.as_strided((nr, rb), (dstr, 1), fd.storage_offset() + do).copy_(staged)
        written[dn] = written.get(dn, 0) + nr * rb
    return written
