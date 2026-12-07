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

import torch

__all__ = ["apply_view", "unapply_view"]


def apply_view(
    view: dict, x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``x`` (flat) rearranged by a ``factor_view`` view: ``out[i] = x[perm[i]]``, as one
    strided copy into ``out`` (contiguous, same numel) when given."""
    src = x.as_strided(
        view["sizes"], view["strides"], x.storage_offset() + view["offset"]
    )
    if out is None:
        return src.reshape(-1)
    out.view(view["sizes"]).copy_(src)
    return out


def unapply_view(view: dict, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The inverse of ``apply_view``: ``out`` (flat) such that ``apply_view(view, out)``
    equals ``y``."""
    out.as_strided(
        view["sizes"], view["strides"], out.storage_offset() + view["offset"]
    ).copy_(y.reshape(view["sizes"]))
    return out
