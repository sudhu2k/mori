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

"""Load MORI's IO library before anything else in the process.

MORI's ``IOEngine`` aborts (``free(): invalid size``) when ``mori.io`` is first
imported after transformer_engine. Run :func:`mori` first in every process that
may build a mori.pull engine, e.g. as a Ray worker setup hook::

    +ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=mori.pull.exec.preload.mori

Avoid ``LD_PRELOAD=libmori_io.so`` instead: it makes every torch process abort
at exit.
"""


def mori():
    try:
        import mori.io  # noqa: F401
    except ImportError:
        pass
