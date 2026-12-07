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

"""Microbenchmark: raw MORI XGMI read bandwidth, no plan, no mori.pull reader.

Answers "how much of the link does one MORI ``batch_read`` actually use?" under the
access patterns a weight sync produces. Sources hold a flat byte buffer; readers pull
from it. Rates are payload bytes / wall time from before the first ``batch_read`` call
to the last status completing.

  MODE=mori  torchrun --nproc_per_node=8 tools/bench/mori_link_bench.py
             ranks [0, N_SRC) are sources, [N_SRC, N_SRC+N_DST) are readers
  MODE=p2p   python tools/bench/mori_link_bench.py        # torch peer copies: hardware reference

Env: N_SRC=4 N_DST=4 SRC_GIB=4 ITERS=5 CHUNKS_MIB=1,4,16,64,256 NUM_STREAMS=64
"""

from __future__ import annotations

import json
import os
import statistics
import time

import torch

GIB = 1 << 30
MIB = 1 << 20


def _env_list(name: str, default: str) -> list[float]:
    return [float(x) for x in os.environ.get(name, default).split(",") if x]


def _stat(xs: list[float]) -> dict:
    return {"min": min(xs), "med": statistics.median(xs), "max": max(xs)}


def p2p_reference() -> None:
    """Torch peer copies: what the XGMI hardware gives with no MORI in the way."""
    n = torch.cuda.device_count()
    size = int(float(os.environ.get("SRC_GIB", 4)) * GIB)
    iters = int(os.environ.get("ITERS", 5))
    n_src, n_dst = int(os.environ.get("N_SRC", 4)), int(os.environ.get("N_DST", 4))
    assert n >= n_src + n_dst, f"need {n_src + n_dst} GPUs, have {n}"
    src = [
        torch.empty(size, dtype=torch.uint8, device=f"cuda:{i}") for i in range(n_src)
    ]
    dst = [
        torch.empty(size * n_src, dtype=torch.uint8, device=f"cuda:{n_src + j}")
        for j in range(n_dst)
    ]
    streams = {}

    def run(pairs):  # pairs: (src idx, dst idx, nbytes)
        for _, j, _ in pairs:
            torch.cuda.synchronize(n_src + j)
        for i in range(n_src):
            torch.cuda.synchronize(i)
        t0 = time.perf_counter()
        slot: dict[int, int] = {}
        for i, j, nb in pairs:
            k = slot[j] = slot.get(j, -1) + 1
            st = streams.setdefault((j, k), torch.cuda.Stream(device=n_src + j))
            with torch.cuda.stream(st):
                dst[j][k * size : k * size + nb].copy_(src[i][:nb], non_blocking=True)
        for j in {j for _, j, _ in pairs}:
            torch.cuda.synchronize(n_src + j)
        return time.perf_counter() - t0

    cases = {
        "1 link (src0 -> dst0)": [(0, 0, size)],
        "4 disjoint links (src r -> dst r)": [
            (r, r, size) for r in range(min(n_src, n_dst))
        ],
        "1 reader, 4 sources (ingress)": [(i, 0, size) for i in range(n_src)],
        "4 readers x 4 sources (16 links)": [
            (i, j, size) for j in range(n_dst) for i in range(n_src)
        ],
    }
    print("== p2p reference (torch copy_) ==")
    for name, pairs in cases.items():
        run(pairs)
        ts = [run(pairs) for _ in range(iters)]
        total = sum(nb for _, _, nb in pairs)
        per_link = size / min(ts)
        print(
            f"{name:38s} {total / GIB:6.1f} GiB  best {min(ts):.4f}s  "
            f"agg {total / min(ts) / 1e9:7.1f} GB/s  per-link {per_link / 1e9:6.1f} GB/s"
        )


def mori_bench() -> None:
    import torch.distributed as dist
    from mori.io import EngineDesc, MemoryDesc
    from mori.pull.exec.weight_transfer import _new_engine, _register

    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    n_src, n_dst = int(os.environ.get("N_SRC", 4)), int(os.environ.get("N_DST", 4))
    assert world >= n_src + n_dst
    size = int(float(os.environ.get("SRC_GIB", 4)) * GIB)
    iters = int(os.environ.get("ITERS", 5))
    chunks = [int(c * MIB) for c in _env_list("CHUNKS_MIB", "1,4,16,64,256")]
    streams = int(os.environ.get("NUM_STREAMS", 64))
    is_src, is_dst = rank < n_src, n_src <= rank < n_src + n_dst
    torch.cuda.set_device(rank)

    eng = _new_engine("bench", streams)
    buf = torch.empty(size * (1 if is_src else n_src), dtype=torch.uint8, device="cuda")
    buf.view(torch.uint8)[:: 1 << 20] = rank + 1  # touch pages
    torch.cuda.synchronize()
    mem = _register(eng, buf.data_ptr(), buf.numel(), rank)
    mine = (eng.get_engine_desc().pack(), mem.pack())
    allp = [None] * world
    dist.all_gather_object(allp, mine)
    remote = {}
    if is_dst:
        for s in range(n_src):
            eng.register_remote_engine(EngineDesc.unpack(allp[s][0]))
            remote[s] = MemoryDesc.unpack(allp[s][1])

    def barrier():
        dist.barrier()

    def read(plan, strided=None):
        """plan: list of (src, src_off, dst_off, nbytes[, rows, dpitch, spitch]) -> seconds."""
        groups: dict[int, list] = {}
        for p in plan:
            groups.setdefault(p[0], []).append(p)
        srcs = list(groups)
        col = lambda i: [[p[i] for p in groups[s]] for s in srcs]
        ld, rd = [mem] * len(srcs), [remote[s] for s in srcs]
        uids = [eng.allocate_transfer_uid() for _ in srcs]
        t0 = time.perf_counter()
        if strided is None:
            sts = eng.batch_read(ld, col(2), rd, col(1), col(3), uids)
        else:
            sts = eng.batch_read_strided(
                ld, col(2), rd, col(1), col(3), col(4), col(5), col(6), uids
            )
        issued = time.perf_counter() - t0
        for st in sts:
            st.Wait()
            assert st.Succeeded(), st.Message()
        return time.perf_counter() - t0, issued

    def contiguous(sources: list[int], reader_slot: int, per_source: int, chunk: int):
        plan = []
        for k, s in enumerate(sources):
            for off in range(0, per_source, chunk):
                n = min(chunk, per_source - off)
                plan.append((s, off, k * size + off, n))
        return plan

    results = []

    def experiment(name, active, build, strided=False):
        """``active``: reader ranks taking part; ``build(slot)`` -> plan for that reader."""
        times, issues, nbytes = [], [], 0
        for it in range(iters + 1):
            barrier()
            dt = iss = None
            if rank in active:
                plan = build(active.index(rank))
                nbytes = sum(p[3] * (p[4] if strided else 1) for p in plan)
                dt, iss = read(plan, True if strided else None)
            barrier()
            if it:  # first is warmup
                times.append(dt)
                issues.append(iss)
        allt = [None] * world
        dist.all_gather_object(
            allt, (nbytes, times, issues) if rank in active else None
        )
        if rank == 0:
            rows = [a for a in allt if a]
            per_iter = [max(r[1][i] for r in rows) for i in range(iters)]
            tot = sum(r[0] for r in rows)
            best = min(per_iter)
            rd_bw = [r[0] / min(r[1]) / 1e9 for r in rows]
            res = {
                "case": name,
                "readers": len(rows),
                "reader_GiB": rows[0][0] / GIB,
                "best_s": best,
                "agg_GBps": tot / best / 1e9,
                "per_reader_GBps": rd_bw,
                "issue_s_max": max(max(r[2]) for r in rows),
                "iter_s": _stat(per_iter),
            }
            results.append(res)
            print(
                f"{name:46s} readers={len(rows)} {res['reader_GiB']:5.2f} GiB/reader "
                f"best {best:.4f}s agg {res['agg_GBps']:7.1f} GB/s "
                f"per-reader {min(rd_bw):6.1f}-{max(rd_bw):6.1f} GB/s issue {res['issue_s_max'] * 1e3:.1f}ms",
                flush=True,
            )

    readers = list(range(n_src, n_src + n_dst))
    quarter = size // n_src
    if rank == 0:
        print("== MORI XGMI batch_read ==", flush=True)

    # A. one link, message size sweep (the per-read cost)
    for c in chunks:
        experiment(
            f"A 1 link, chunk {c // MIB} MiB",
            readers[:1],
            lambda slot, c=c: contiguous([0], slot, size, c),
        )
    # B. ingress limit of one GPU: one reader from 1, 2, 4 sources
    for ns in (1, 2, n_src):
        experiment(
            f"B 1 reader x {ns} src, chunk 64 MiB",
            readers[:1],
            lambda slot, ns=ns: contiguous(list(range(ns)), slot, size // ns, 64 * MIB),
        )
    # C. 4t4r pattern: every reader takes a quarter from every source
    for c in chunks:
        experiment(
            f"C {n_dst}r x {n_src}s all-to-all, chunk {c // MIB} MiB",
            readers,
            lambda slot, c=c: contiguous(list(range(n_src)), slot, quarter, c),
        )
    # D. disjoint links only (reader r <- source r), no egress sharing
    experiment(
        f"D {min(n_src, n_dst)} disjoint links, chunk 64 MiB",
        readers[: min(n_src, n_dst)],
        lambda slot: contiguous([slot % n_src], slot, size, 64 * MIB),
    )
    # E. strided pieces like a TP-sliced param: ROW bytes every PITCH bytes
    for row, pitch, nrows in (
        (192, 1536, 2048),
        (1536, 6144, 2048),
        (16384, 65536, 1024),
    ):
        per = row * nrows
        n_calls = max(1, (quarter // 4) // (pitch * nrows))

        def build(slot, row=row, pitch=pitch, nrows=nrows, n_calls=n_calls):
            plan = []
            for k in range(n_src):
                for q in range(n_calls):
                    off = q * pitch * nrows
                    plan.append((k, off, k * size + off, row, nrows, pitch, pitch))
            return plan

        experiment(
            f"E strided {row} B / {pitch} B pitch, 4r x 4s",
            readers,
            build,
            strided=True,
        )

    if rank == 0:
        out = os.environ.get("OUT")
        if out:
            with open(out, "w") as f:
                json.dump(results, f, indent=1)
    barrier()


if __name__ == "__main__":
    if os.environ.get("MODE", "mori") == "p2p":
        p2p_reference()
    else:
        mori_bench()
