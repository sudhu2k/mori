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

"""Microbenchmark: MORI ``batch_read_strided`` vs ``batch_read`` (contiguous) on XGMI.

Moves the same payload three ways, for a sweep of row sizes (a TP-sliced matrix: the reader
wants ROW bytes out of every ROW*SPLIT bytes of the source):

  strided   one ``batch_read_strided`` entry per ENTRY_ROWS rows (what a mori.pull plan issues
            when packing is off)
  per-row   one ``batch_read`` entry per row (what it issues without strided reads)
  packed    one ``batch_read`` over the whole payload as contiguous bytes (what stage 2
            reads when the mirror was packed first)

plus ``pack``: the local torch strided->contiguous copy a packing step costs on the
reader's GPU, and ``p2p`` strided/contiguous torch copies as the hardware reference.

Patterns: ``1x1`` (one reader, one source) and ``NxN`` (N readers, every one reads from every
source: the node reader's stage 2).

  torchrun --nproc_per_node=8 tools/bench/mori_strided_vs_contig.py

Env: N_SRC=4 N_DST=4 PAYLOAD_MIB=256 SPLIT=4 ROWS=256,1024,4096,16384,65536,262144
     ENTRY_ROWS=2048 MAX_PER_ROW_ENTRIES=200000 ITERS=7 CONTIG_CHUNK_MIB=16 OUT=file.json
"""

from __future__ import annotations

import json
import os
import statistics
import time

import torch

MIB = 1 << 20
GIB = 1 << 30


def main() -> None:
    import torch.distributed as dist
    from mori.io import EngineDesc, MemoryDesc
    from mori.pull.exec.weight_transfer import _new_engine, _register

    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    n_src, n_dst = int(os.environ.get("N_SRC", "4")), int(os.environ.get("N_DST", "4"))
    assert world >= n_src + n_dst
    payload = int(
        float(os.environ.get("PAYLOAD_MIB", "256")) * MIB
    )  # per (reader, source)
    split = int(os.environ.get("SPLIT", "4"))
    rows_list = [
        int(x)
        for x in os.environ.get("ROWS", "256,1024,4096,16384,65536,262144").split(",")
    ]
    entry_rows = int(os.environ.get("ENTRY_ROWS", "2048"))
    max_entries = int(os.environ.get("MAX_PER_ROW_ENTRIES", "200000"))
    iters = int(os.environ.get("ITERS", "7"))
    chunk = int(float(os.environ.get("CONTIG_CHUNK_MIB", "16")) * MIB)
    is_src, is_dst = rank < n_src, n_src <= rank < n_src + n_dst
    torch.cuda.set_device(rank)

    src_size = payload * split  # source span for one reader's strided view
    eng = _new_engine("bench", 64)
    buf = torch.empty(
        src_size if is_src else payload * n_src, dtype=torch.uint8, device="cuda"
    )
    buf.view(torch.uint8)[:: 1 << 20] = rank + 1
    torch.cuda.synchronize()
    mem = _register(eng, buf.data_ptr(), buf.numel(), rank)
    allp = [None] * world
    dist.all_gather_object(allp, (eng.get_engine_desc().pack(), mem.pack()))
    remote = {}
    if is_dst:
        for s in range(n_src):
            eng.register_remote_engine(EngineDesc.unpack(allp[s][0]))
            remote[s] = MemoryDesc.unpack(allp[s][1])
    results: list[dict] = []

    def issue(plan, kind):
        groups: dict[int, list] = {}
        for p in plan:
            groups.setdefault(p[0], []).append(p)
        srcs = list(groups)
        col = lambda i: [[p[i] for p in groups[s]] for s in srcs]
        ld, rd = [mem] * len(srcs), [remote[s] for s in srcs]
        uids = [eng.allocate_transfer_uid() for _ in srcs]
        t0 = time.perf_counter()
        if kind == "strided":
            sts = eng.batch_read_strided(
                ld, col(2), rd, col(1), col(3), col(4), col(5), col(6), uids
            )
        else:
            sts = eng.batch_read(ld, col(2), rd, col(1), col(3), uids)
        issued = time.perf_counter() - t0
        for st in sts:
            st.Wait()
            assert st.Succeeded(), st.Message()
        return time.perf_counter() - t0, issued

    def run(label, active, build, kind, row):
        times, issues, nbytes, nent = [], [], 0, 0
        for it in range(iters + 1):
            dist.barrier()
            dt = iss = None
            if rank in active:
                plan = build(active.index(rank))
                nent = len(plan)
                nbytes = sum(p[3] * (p[4] if kind == "strided" else 1) for p in plan)
                dt, iss = issue(plan, kind)
            dist.barrier()
            if it:
                times.append(dt)
                issues.append(iss)
        allt = [None] * world
        dist.all_gather_object(
            allt, (nbytes, times, issues, nent) if rank in active else None
        )
        if rank == 0:
            rows = [a for a in allt if a]
            per_iter = [max(r[1][i] for r in rows) for i in range(iters)]
            tot = sum(r[0] for r in rows)
            best, med = min(per_iter), statistics.median(per_iter)
            res = {
                "label": label,
                "kind": kind,
                "row_bytes": row,
                "readers": len(rows),
                "entries_per_reader": rows[0][3],
                "reader_MiB": rows[0][0] / MIB,
                "best_s": best,
                "med_s": med,
                "agg_GBps_best": tot / best / 1e9,
                "agg_GBps_med": tot / med / 1e9,
                "per_reader_GBps_med": rows[0][0] / statistics.median(rows[0][1]) / 1e9,
                "issue_ms": max(max(r[2]) for r in rows) * 1e3,
            }
            results.append(res)
            print(
                f"{label:34s} {kind:8s} row={row:7d} ent/rdr={res['entries_per_reader']:7d} "
                f"{res['reader_MiB']:7.0f} MiB/rdr med {med * 1e3:8.2f} ms "
                f"agg {res['agg_GBps_med']:7.1f} GB/s per-rdr {res['per_reader_GBps_med']:6.1f} "
                f"issue {res['issue_ms']:7.1f} ms",
                flush=True,
            )

    readers = list(range(n_src, n_src + n_dst))
    patterns = {
        "1x1": (readers[:1], [0]),
        f"{n_dst}x{n_src}": (readers, list(range(n_src))),
    }

    def strided_plan(srcs, slot, row):
        n_rows = payload // row
        plan = []
        for k, s in enumerate(srcs):
            for r0 in range(0, n_rows, entry_rows):
                nr = min(entry_rows, n_rows - r0)
                plan.append(
                    (
                        s,
                        r0 * row * split,
                        k * payload + r0 * row,
                        row,
                        nr,
                        row,
                        row * split,
                    )
                )
        return plan

    def perrow_plan(srcs, slot, row):
        n_rows = min(payload // row, max_entries // max(1, len(srcs)))
        plan = []
        for k, s in enumerate(srcs):
            for r in range(n_rows):
                plan.append((s, r * row * split, k * payload + r * row, row))
        return plan

    def packed_plan(srcs, slot, row):
        plan = []
        for k, s in enumerate(srcs):
            for off in range(0, payload, chunk):
                plan.append((s, off, k * payload + off, min(chunk, payload - off)))
        return plan

    if rank == 0:
        print(
            f"== MORI strided vs contiguous: payload {payload // MIB} MiB per (reader, source), "
            f"split {split}, entry_rows {entry_rows} ==",
            flush=True,
        )
    for pname, (active, srcs) in patterns.items():
        for row in rows_list:
            for kind, plan_fn in (
                ("strided", strided_plan),
                ("per-row", perrow_plan),
                ("packed", packed_plan),
            ):
                run(
                    f"{pname} {kind}",
                    active,
                    lambda slot, f=plan_fn, row=row, srcs=srcs: f(srcs, slot, row),
                    "strided" if kind == "strided" else "contig",
                    row,
                )

    # Local pack cost on a reader GPU and torch p2p strided/contiguous references.
    if is_dst and rank == readers[0]:
        for row in rows_list:
            n_rows = payload // row
            span = torch.empty(payload * split, dtype=torch.uint8, device="cuda")
            out = torch.empty(payload, dtype=torch.uint8, device="cuda")
            view = span.as_strided((n_rows, row), (row * split, 1))
            for _ in range(2):
                out.view(n_rows, row).copy_(view)
            torch.cuda.synchronize()
            ts = []
            for _ in range(iters):
                t0 = time.perf_counter()
                out.view(n_rows, row).copy_(view)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            m = statistics.median(ts)
            print(
                f"{'local pack (torch strided copy)':34s} {'-':8s} row={row:7d} "
                f"{payload / MIB:7.0f} MiB med {m * 1e3:8.2f} ms {payload / m / 1e9:7.1f} GB/s",
                flush=True,
            )
            results.append(
                {
                    "label": "local pack",
                    "row_bytes": row,
                    "med_s": m,
                    "GBps": payload / m / 1e9,
                }
            )
            del span, out
    dist.barrier()
    if rank == 0 and os.environ.get("OUT"):
        with open(os.environ["OUT"], "w") as f:
            json.dump(results, f, indent=1)
    dist.barrier()


if __name__ == "__main__":
    main()
