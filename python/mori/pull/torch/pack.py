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

"""Pack strided mirror regions with torch copies (``NodePlan.pack``)."""

from __future__ import annotations

import math

import torch

from mori.pull.plan.node import PackRun

__all__ = ["apply_pack"]

_ELEM_DTYPE = {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.uint8}


def apply_pack(
    mirror: torch.Tensor, scratch: torch.Tensor, runs: list[PackRun]
) -> None:
    """Pack ``runs`` in ``mirror`` (flat uint8) through ``scratch``, on the current stream."""
    for p in runs:
        dt = _ELEM_DTYPE[p.elem]
        m, sc = mirror.view(dt), scratch.view(dt)
        for so, x0, shape, strides in p.copies:
            sc[so : so + math.prod(shape)].view(shape).copy_(
                m.as_strided(shape, strides, x0)
            )
        m[p.lo : p.lo + p.nbytes].copy_(sc[: p.nbytes])
