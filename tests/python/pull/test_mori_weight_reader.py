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

"""MoriWeightReader's reads: strided when MORI has batch_read_strided, else one per row."""

import sys
import types

import pytest
import torch
from mori.pull.exec import weight_transfer as mwt
from mori.pull.exec.weight_transfer import MoriWeightReader
from mori.pull.plan.exports import SourceExport
from mori.pull.plan.plan import Plan

# [dst_rank, round, src_rank, dst_param, dst_off, src_param, src_off, row_bytes, rows,
#  dst_stride, src_stride]: three 16 B rows, 32 B apart locally, then one contiguous read.
_ROWS = torch.tensor(
    [[0, 0, 0, 0, 0, 0, 0, 16, 3, 32, 16], [0, 0, 0, 0, 96, 0, 64, 32, 1, 32, 32]]
)


class _Status:
    def Wait(self):
        pass

    def Succeeded(self):
        return True


class _Engine:
    def __init__(self, name, cfg):
        self.calls = []

    def create_backend(self, kind, cfg):
        pass

    def register_remote_engine(self, desc):
        pass

    def allocate_transfer_uid(self):
        return 0

    def batch_read(self, ld, lo, rd, ro, sz, uids):
        self.calls.append(("plain", lo, ro, sz))
        return [_Status() for _ in sz]


class _StridedEngine(_Engine):
    def batch_read_strided(self, ld, lo, rd, ro, sz, nr, lp, rp, uids):
        self.calls.append(("strided", lo, ro, sz, nr, lp, rp))
        return [_Status() for _ in sz]


@pytest.fixture
def mori(monkeypatch):
    def install(engine_cls):
        io = types.ModuleType("mori.io")
        io.IOEngine = engine_cls
        io.IOEngineConfig = io.XgmiBackendConfig = lambda **kw: kw
        io.BackendType = types.SimpleNamespace(XGMI="xgmi")
        io.MemoryLocationType = types.SimpleNamespace(GPU="gpu")
        io.EngineDesc = io.MemoryDesc = types.SimpleNamespace(unpack=lambda b: b)
        monkeypatch.setitem(sys.modules, "mori", types.ModuleType("mori"))
        monkeypatch.setitem(sys.modules, "mori.io", io)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
        monkeypatch.setattr(
            mwt, "_register", lambda eng, ptr, nbytes, device: ("local", ptr)
        )

    return install


def _reader(**kw):
    plan = Plan(["w"], ["a"], _ROWS.clone())
    w = torch.zeros(128, dtype=torch.uint8)
    src = SourceExport(0, b"eng", [b"mem"], {0: (0, 0, 96)})
    return MoriWeightReader(plan, 0, {"w": w}, [src], **kw)


def test_strided_reads_one_per_plan_row(mori):
    mori(_StridedEngine)
    r = _reader()
    assert r.strided and len(r.entries) == 2
    r.sync()
    ((kind, lo, ro, sz, nr, lp, rp),) = r.eng.calls
    assert kind == "strided"
    assert (lo[0], ro[0], sz[0], nr[0], lp[0], rp[0]) == (
        [0, 96],
        [0, 64],
        [16, 32],
        [3, 1],
        [32, 32],
        [16, 32],
    )
    assert r.bytes == 3 * 16 + 32


_SRC = torch.arange(64, dtype=torch.int16).view(torch.uint8)  # source memory b"mem"


class _CopyEngine(_StridedEngine):
    """Does the reads: local memories are uint8 tensors, b"mem" is ``_SRC``."""

    def batch_read_strided(self, ld, lo, rd, ro, sz, nr, lp, rp, uids):
        super().batch_read_strided(ld, lo, rd, ro, sz, nr, lp, rp, uids)
        for dst, los, _, ros, szs, nrs, lps, rps in zip(ld, lo, rd, ro, sz, nr, lp, rp):
            for a, b, n, k, pa, pb in zip(los, ros, szs, nrs, lps, rps):
                for i in range(k):
                    dst[a + i * pa : a + i * pa + n] = _SRC[b + i * pb : b + i * pb + n]
        return [_Status() for _ in sz]


def _checkpoint_reader(monkeypatch, slot_bytes):
    """Checkpoint tensors a (4x4), b (8,), c (4x4) in BF16; this rank's loader reads
    a's first two columns, all of b and c's first row. A 32 B slot holds one tensor
    at a time, so the third batch reuses the first slot."""
    import ctypes

    monkeypatch.setattr(
        mwt,
        "_register",
        lambda eng, ptr, nbytes, device: torch.frombuffer(
            (ctypes.c_uint8 * nbytes).from_address(ptr), dtype=torch.uint8
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda: types.SimpleNamespace(record=lambda: None, synchronize=lambda: None),
    )
    # Bytes; words are BF16 elements: a[:, :2] <- words 0-7, b <- 16-23, c[0] <- 32-35.
    rows = torch.tensor(
        [
            [0, 0, 0, 0, 0, 0, 0, 4, 4, 8, 4],
            [0, 1, 0, 1, 0, 0, 32, 16, 1, 16, 16],
            [0, 2, 0, 2, 0, 0, 64, 8, 1, 8, 8],
        ]
    )
    staged = {
        "a": {"shape": [4, 4], "dtype": "bfloat16"},
        "b": {"shape": [8], "dtype": "bfloat16"},
        "c": {"shape": [4, 4], "dtype": "bfloat16"},
    }
    plan = Plan(["a", "b", "c"], ["s"], rows, {"staged_checkpoint": staged})
    src = SourceExport(0, b"eng", [b"mem"], {0: (0, 0, _SRC.numel())})
    return mwt.MoriCheckpointReader(plan, 0, [src], device="cpu", slot_bytes=slot_bytes)


@pytest.mark.parametrize("slot_bytes", [32, 1 << 20])
def test_checkpoint_reader_stages_whole_tensors_and_hands_over_clones(
    mori, monkeypatch, slot_bytes
):
    mori(_CopyEngine)
    r = _checkpoint_reader(monkeypatch, slot_bytes)
    assert len(r.batches) == (3 if slot_bytes == 32 else 1) and len(r.slots) == min(
        2, len(r.batches)
    )
    loaded = []
    stats = r.sync(loaded.extend, verify=True)
    got = dict(loaded)
    words = _SRC.view(torch.int16)
    assert [n for n, _ in loaded] == ["a", "b", "c"]
    assert torch.equal(
        got["a"][:, :2].contiguous().view(torch.int16).view(-1), words[0:8]
    )
    assert torch.equal(got["b"].view(torch.int16), words[16:24])
    assert torch.equal(got["c"][0].view(torch.int16), words[32:36])
    want = mwt.read_hashes(r.rows, {0: _SRC}, mwt._SP, mwt._SO, mwt._SS)
    assert torch.equal(r.hashes(), want)
    assert stats["bytes"] == 16 + 16 + 8


@pytest.mark.parametrize("n", [1, 7, 65521, 65521 * 3 + 5])
def test_tensor_digest_independent_of_chunking(n):
    t = torch.randn(n, dtype=torch.float32).to(torch.bfloat16)
    assert mwt.tensor_digest(t, chunk=65521) == mwt.tensor_digest(t, chunk=65521 << 4)
    flat = t.view(torch.int16).to(torch.int64)
    assert mwt.tensor_digest(t) == int((flat * (torch.arange(n) % 65521 + 1)).sum())


@pytest.mark.parametrize("engine, strided", [(_Engine, True), (_StridedEngine, False)])
def test_plain_reads_without_strided_api_or_when_off(mori, engine, strided):
    """The strided row is contiguous at the source: one read per row."""
    mori(engine)
    r = _reader(strided=strided)
    assert not r.strided and len(r.entries) == 4
    r.sync()
    ((kind, lo, ro, sz),) = r.eng.calls
    assert kind == "plain"
    reads = sorted((a, b, n) for g in zip(lo, ro, sz) for a, b, n in zip(*g))
    assert reads == [(0, 0, 16), (32, 16, 16), (64, 32, 16), (96, 64, 32)]
    assert r.bytes == 3 * 16 + 32


class _PlainCopyEngine(_Engine):
    """Does the reads without a strided API: local memories are uint8 tensors."""

    def batch_read(self, ld, lo, rd, ro, sz, uids):
        super().batch_read(ld, lo, rd, ro, sz, uids)
        for dst, los, _, ros, szs in zip(ld, lo, rd, ro, sz):
            for a, b, n in zip(los, ros, szs):
                dst[a : a + n] = _SRC[b : b + n]
        return [_Status() for _ in sz]


def test_plain_reads_land_destination_strided_rows(mori, monkeypatch):
    import ctypes

    mori(_PlainCopyEngine)
    monkeypatch.setattr(
        mwt,
        "_register",
        lambda eng, ptr, nbytes, device: torch.frombuffer(
            (ctypes.c_uint8 * nbytes).from_address(ptr), dtype=torch.uint8
        ),
    )
    r = _reader()
    r.sync()
    want = torch.zeros(128, dtype=torch.uint8)
    want.as_strided((3, 16), (32, 1)).copy_(_SRC[:48].view(3, 16))
    want[96:] = _SRC[64:96]
    assert torch.equal(r.tensors[0], want)


_T_VIEW = {"sizes": [8, 16], "strides": [1, 8], "offset": 0, "src": "w"}


@pytest.mark.parametrize("aliased", [True, False])
def test_view_of_another_parameter_follows_its_source(mori, monkeypatch, aliased):
    """``wt`` is ``w`` transposed (vLLM MLA's W_UK_T of kv_b_proj): nothing is read
    for it; held in ``w``'s memory it needs nothing, else it is copied after the reads.
    """
    import ctypes

    mori(_PlainCopyEngine)
    monkeypatch.setattr(
        mwt,
        "_register",
        lambda eng, ptr, nbytes, device: torch.frombuffer(
            (ctypes.c_uint8 * nbytes).from_address(ptr), dtype=torch.uint8
        ),
    )
    w = torch.zeros(128, dtype=torch.uint8)
    wt = w.view(16, 8).t() if aliased else torch.zeros(8, 16, dtype=torch.uint8)
    plan = Plan(["w"], ["a"], _ROWS.clone(), {"views": {"wt": dict(_T_VIEW)}})
    src = SourceExport(0, b"eng", [b"mem"], {0: (0, 0, 96)})
    r = MoriWeightReader(plan, 0, {"w": w, "wt": wt}, [src])
    assert (r.aliased, len(r.derived)) == ((1, 0) if aliased else (0, 1))
    stats = r.sync()
    assert torch.equal(wt, w.view(16, 8).t())
    assert bool(w.any()) and stats["derived"] == (0.0 if aliased else 1.0)


def test_view_of_another_parameter_may_require_grad(mori, monkeypatch):
    """A derived view the engine keeps as a parameter that requires grad is written
    in place, as a loader writes ``param.data``, and stays a leaf."""
    import ctypes

    mori(_PlainCopyEngine)
    monkeypatch.setattr(
        mwt,
        "_register",
        lambda eng, ptr, nbytes, device: torch.frombuffer(
            (ctypes.c_uint8 * nbytes).from_address(ptr), dtype=torch.uint8
        ),
    )
    w = torch.nn.Parameter(torch.zeros(64, dtype=torch.float16))
    wt = torch.nn.Parameter(torch.zeros(8, 8, dtype=torch.float16))
    view = {"sizes": [8, 8], "strides": [1, 8], "offset": 0, "src": "w"}
    plan = Plan(["w"], ["a"], _ROWS.clone(), {"views": {"wt": view}})
    src = SourceExport(0, b"eng", [b"mem"], {0: (0, 0, 96)})
    r = MoriWeightReader(plan, 0, {"w": w, "wt": wt}, [src])
    assert len(r.derived) == 1
    r.sync()
    bits = w.detach().view(torch.int16)
    assert bool(bits.any())
    assert torch.equal(wt.detach().view(torch.int16), bits.view(8, 8).t().contiguous())
    assert wt.is_leaf and wt.grad_fn is None


def test_padded_view_is_staged_in_a_zeroed_slot(mori, monkeypatch):
    """No read covers a padded view's padding (vLLM pads AITER MoE weights and needs
    the padding zero), so its slot is zeroed before the reads, whatever it held."""
    import ctypes

    mori(_PlainCopyEngine)
    monkeypatch.setattr(
        mwt,
        "_register",
        lambda eng, ptr, nbytes, device: torch.frombuffer(
            (ctypes.c_uint8 * nbytes).from_address(ptr), dtype=torch.uint8
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda: types.SimpleNamespace(record=lambda: None, synchronize=lambda: None),
    )
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda *a: types.SimpleNamespace(synchronize=lambda: None),
    )
    # _ROWS writes bytes 0-15, 32-47, 64-79 and 96-127; 48 B are padding.
    view = {"sizes": [8, 16], "strides": [16, 1], "offset": 0, "padded": 48}
    plan = Plan(["w"], ["a"], _ROWS.clone(), {"views": {"w": view}})
    w = torch.full((128,), 7, dtype=torch.uint8)
    src = SourceExport(0, b"eng", [b"mem"], {0: (0, 0, 96)})
    r = MoriWeightReader(plan, 0, {"w": w}, [src])
    for s in r.slots:
        s.fill_(255)
    r.sync()
    want = torch.zeros(128, dtype=torch.uint8)
    want.as_strided((3, 16), (32, 1)).copy_(_SRC[:48].view(3, 16))
    want[96:] = _SRC[64:96]
    assert torch.equal(w, want)


_F32 = torch.randn(16, generator=torch.Generator().manual_seed(0))
_CAST = {
    "sizes": [16],
    "strides": [1],
    "offset": 0,
    "cast_from": "float32",
    "cast_to": "bfloat16",
}


class _F32Engine(_Engine):
    """Does the reads from b"mem" holding ``_F32``."""

    def batch_read(self, ld, lo, rd, ro, sz, uids):
        src = _F32.view(torch.uint8)
        for dst, los, _, ros, szs in zip(ld, lo, rd, ro, sz):
            for a, b, n in zip(los, ros, szs):
                dst[a : a + n] = src[b : b + n]
        return [_Status() for _ in sz]


def _cast_plan():
    rows = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 64, 1, 64, 64]])
    return Plan(["b"], ["a"], rows, {"views": {"b": dict(_CAST)}})


def test_cast_is_read_in_its_source_dtype_and_rounded(mori, monkeypatch):
    """A float32 trainer bias into vLLM's bfloat16 one: 64 B land in a float32 slot,
    placing them rounds as the loader's copy_ does, and both sides hash the rounded
    values."""
    import ctypes

    mori(_F32Engine)
    monkeypatch.setattr(
        mwt,
        "_register",
        lambda eng, ptr, nbytes, device: torch.frombuffer(
            (ctypes.c_uint8 * nbytes).from_address(ptr), dtype=torch.uint8
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda: types.SimpleNamespace(record=lambda: None, synchronize=lambda: None),
    )
    # vLLM's e_score_correction_bias is a leaf parameter that requires grad.
    b = torch.nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
    plan = _cast_plan()
    src = SourceExport(0, b"eng", [b"mem"], {0: (0, 0, 64)})
    r = MoriWeightReader(plan, 0, {"b": b}, [src])
    assert r.staging_bytes >= 64
    stats = r.sync()
    assert torch.equal(b, _F32.to(torch.bfloat16)) and stats["casts"] == 1.0
    source = object.__new__(mwt.MoriWeightSource)
    source.plan, source.src_rank, source.tensors = plan, 0, {0: _F32}
    idx, want = source.hashes()[0]
    assert idx.tolist() == [0] and torch.equal(r.hashes(), want)


def test_cast_into_an_engine_tensor_of_another_dtype_is_refused(mori):
    mori(_F32Engine)
    src = SourceExport(0, b"eng", [b"mem"], {0: (0, 0, 64)})
    b = torch.zeros(16, dtype=torch.float16)
    with pytest.raises(ValueError, match="differ from the plan's casts"):
        MoriWeightReader(_cast_plan(), 0, {"b": b}, [src])


def test_view_of_another_parameter_must_exist_in_the_engine(mori):
    mori(_StridedEngine)
    plan = Plan(["w"], ["a"], _ROWS.clone(), {"views": {"wt": dict(_T_VIEW)}})
    src = SourceExport(0, b"eng", [b"mem"], {0: (0, 0, 96)})
    with pytest.raises(KeyError, match="a view of w"):
        MoriWeightReader(plan, 0, {"w": torch.zeros(128, dtype=torch.uint8)}, [src])
