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

"""Apply a strided view (``factor_view``) to flat tensors."""

from __future__ import annotations

import math

import torch

__all__ = ["apply_view", "is_view_of", "unapply_view"]


@torch.no_grad()
def apply_view(
    view: dict, x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``x`` (flat) rearranged by a ``factor_view`` view: ``out[i] = x[perm[i]]``, as one
    strided copy into ``out`` (contiguous, same numel) when given. ``out`` may be a
    parameter that requires grad (vLLM's ``e_score_correction_bias`` is one)."""
    src = x.as_strided(
        view["sizes"], view["strides"], x.storage_offset() + view["offset"]
    )
    if out is None:
        return src.reshape(-1)
    out.view(view["sizes"]).copy_(src)
    return out


@torch.no_grad()
def unapply_view(view: dict, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The inverse of ``apply_view``: ``out`` (flat) such that ``apply_view(view, out)``
    equals ``y``."""
    out.as_strided(
        view["sizes"], view["strides"], out.storage_offset() + view["offset"]
    ).copy_(y.reshape(view["sizes"]))
    return out


def is_view_of(view: dict, dst: torch.Tensor, src: torch.Tensor) -> bool:
    """Whether ``dst`` already is ``apply_view(view, src)`` in ``src``'s own memory, so
    writing ``src`` updates it (vLLM MLA's ``W_UK_T`` over ``kv_b_proj``)."""
    if (
        dst.dtype != src.dtype
        or dst.device != src.device
        or not src.is_contiguous()
        or dst.untyped_storage().data_ptr() != src.untyped_storage().data_ptr()
        or math.prod(view["sizes"]) != dst.numel()
    ):
        return False
    want = torch.arange(src.numel()).as_strided(
        view["sizes"], view["strides"], view["offset"]
    )
    have = torch.tensor(dst.storage_offset() - src.storage_offset())
    for n, s in zip(dst.shape, dst.stride()):
        have = have.unsqueeze(-1) + torch.arange(n) * s
    return torch.equal(have.reshape(-1), want.reshape(-1))
