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

"""Standalone stage 2 of the node reader with MORI batch_read_strided, Qwen3-30B-A3B experts:
trainer TP4 EP8 mirrors -> rollout TP (no EP), one node, no RDMA, no Lumen.

GPU j hosts a mirror of trainer GPU j's 16 experts per layer, trainer layout:
w13 (16, 2*768, 2048) then w2 (16, 2048, 768), bf16. Rollout rank r (GPU r, TP rank r % TP)
reads its TP strip of all 128 experts from the 8 mirrors into its weights, vLLM layout:
w13 (128, 2*S, 2048), w2 (128, 2048, S), S = 768 / TP. Its own mirror with local copies.

As in Lumen's TP2 plan, each expert's w13 strip is one strided entry of 2 rows (gate, up)
of S*2048*2 bytes, source pitch 768*2048*2, destination contiguous; each expert's w2 strip
is one entry of 2048 rows of S*2 bytes, source pitch 1536. Variants:

  strided  batch_read_strided (MORI_IO_XGMI_SDMA_RECT=0 in the environment: row by row)
  w13      strided w13 entries only, w2 as contiguous rows
  w2       strided w2 entries only, w13 as contiguous rows
  rows     batch_read only: one entry per contiguous row

Every iteration refills the mirrors with new bytes, then reads and checks every byte, so
stale or partial copies show up. Mismatches are reported per (layer, mirror, expert, tensor).

  python stage2_strided.py VARIANT TP LAYERS ITERS [batch=layers per call] [order=fwd|rev]
"""

import os
import socket
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

E, H, I = 16, 2048, 768
W13B, W2B = E * 2 * I * H * 2, E * H * I * 2
LAYER = W13B + W2B
NGPU = int(os.environ.get("NGPU", "8"))


def fill(t, seed):
    g = torch.Generator(device=t.device).manual_seed(seed)
    t.copy_(
        torch.randint(0, 256, t.shape, dtype=torch.uint8, device=t.device, generator=g)
    )


def seed_of(j, it):
    return 1000 + 97 * it + j


def mirror_views(m, l, TP):
    """Layer l of a mirror as w13 (16, 2, TP, S, H) and w2 (16, H, TP, S), bf16."""
    S = I // TP
    a = m[l * LAYER : l * LAYER + W13B].view(torch.bfloat16).view(E, 2, TP, S, H)
    b = m[l * LAYER + W13B : (l + 1) * LAYER].view(torch.bfloat16).view(E, H, TP, S)
    return a, b


def dest_layer(TP):
    S = I // TP
    return NGPU * E * 2 * S * H * 2, NGPU * E * H * S * 2


def dest_views(d, l, j, TP):
    """Rank's layer-l weights for mirror j's 16 experts: w13 (16, 2, S, H), w2 (16, H, S)."""
    S = I // TP
    a13, a2 = dest_layer(TP)
    base = l * (a13 + a2)
    a = (
        d[base : base + a13]
        .view(torch.bfloat16)
        .view(NGPU * E, 2, S, H)[j * E : (j + 1) * E]
    )
    b = (
        d[base + a13 : base + a13 + a2]
        .view(torch.bfloat16)
        .view(NGPU * E, H, S)[j * E : (j + 1) * E]
    )
    return a, b


def entries(variant, t, j, layers, TP):
    """(dst off, src off, size, rows, dst pitch, src pitch) arrays for TP rank t from mirror j."""
    S = I // TP
    a13, a2 = dest_layer(TP)
    e = np.arange(E)
    out = [[] for _ in range(6)]

    def add(lo, ro, sz, nr, lp, rp):
        for k, v in enumerate((lo, ro, sz, nr, lp, rp)):
            out[k].append(
                np.broadcast_to(np.asarray(v, np.int64), np.shape(lo)).ravel()
            )

    for l in layers:
        db = l * (a13 + a2)
        # w13: gate and up strips of each expert.
        d0 = db + (j * E + e) * 2 * S * H * 2
        s0 = l * LAYER + (e * 2 * I + t * S) * H * 2
        if variant in ("strided", "w13"):
            add(d0, s0, S * H * 2, 2, S * H * 2, I * H * 2)
        else:
            h = np.arange(2)
            add(
                (d0[:, None] + h * S * H * 2),
                (s0[:, None] + h * I * H * 2),
                S * H * 2,
                1,
                S * H * 2,
                S * H * 2,
            )
        # w2: 2048 rows of S per expert.
        d1 = db + a13 + (j * E + e) * H * S * 2
        s1 = l * LAYER + W13B + (e * H * I + t * S) * 2
        if variant in ("strided", "w2"):
            add(d1, s1, S * 2, H, S * 2, I * 2)
        else:
            rr = np.arange(H)
            add(
                d1[:, None] + rr * S * 2,
                s1[:, None] + rr * I * 2,
                S * 2,
                1,
                S * 2,
                S * 2,
            )
    return [np.concatenate(c).tolist() for c in out]


def check(dest, r, TP, L, it):
    """Mismatches as (layer, mirror, expert, tensor, bad bytes, of) against iteration it's fill."""
    t = r % TP
    bad = []
    ref = torch.empty(L * LAYER, dtype=torch.uint8, device=dest.device)
    for j in range(NGPU):
        fill(ref, seed_of(j, it))
        for l in range(L):
            a, b = mirror_views(ref, l, TP)
            da, db = dest_views(dest, l, j, TP)
            for name, want, got in (("w13", a[:, :, t], da), ("w2", b[:, :, t], db)):
                ne = got.view(torch.int16) != want.view(torch.int16)
                if ne.any():
                    per = ne.reshape(E, -1).sum(1)
                    for ex in per.nonzero().flatten().tolist():
                        bad.append(
                            (l, j, ex, name, int(per[ex]) * 2, got[ex].numel() * 2)
                        )
    return bad


def worker(r, port, variant, TP, L, iters, batch, order, out):
    torch.cuda.set_device(r)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=r, world_size=NGPU
    )
    from mori.io import (
        BackendType,
        EngineDesc,
        IOEngine,
        IOEngineConfig,
        MemoryDesc,
        MemoryLocationType,
        XgmiBackendConfig,
    )

    dev = torch.device("cuda", r)
    t = r % TP
    a13, a2 = dest_layer(TP)
    mirror = torch.empty(L * LAYER, dtype=torch.uint8, device=dev)
    dest = torch.zeros(L * (a13 + a2), dtype=torch.uint8, device=dev)
    torch.cuda.synchronize()

    eng = IOEngine(f"s2s-{r}-{os.getpid()}", IOEngineConfig(host="127.0.0.1", port=0))
    eng.create_backend(
        BackendType.XGMI, XgmiBackendConfig(num_streams=64, num_events=64)
    )
    reg = lambda x: eng.register_memory(
        x.data_ptr(), x.numel(), r, MemoryLocationType.GPU
    )
    mirror_mem, dest_mem = reg(mirror), reg(dest)
    descs = [None] * NGPU
    dist.all_gather_object(
        descs, (bytes(eng.get_engine_desc().pack()), bytes(mirror_mem.pack()))
    )
    remote = {}
    for j, (ed, md) in enumerate(descs):
        if j != r:
            eng.register_remote_engine(EngineDesc.unpack(ed))
            remote[j] = MemoryDesc.unpack(md)

    groups = [list(range(L))[i : i + batch] for i in range(0, L, batch)]
    if order == "rev":
        groups = groups[::-1]
    calls = [(j, entries(variant, t, j, g, TP)) for g in groups for j in sorted(remote)]
    n_entries = sum(len(c[1][0]) for c in calls)
    side = torch.cuda.Stream(dev)
    times, bads = [], []
    for it in range(iters):
        fill(mirror, seed_of(r, it))
        dest.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        sts = []
        for j, (lo, ro, sz, nr, lp, rp) in calls:
            uid = [eng.allocate_transfer_uid()]
            if variant == "rows":
                sts += eng.batch_read([dest_mem], [lo], [remote[j]], [ro], [sz], uid)
            else:
                sts += eng.batch_read_strided(
                    [dest_mem], [lo], [remote[j]], [ro], [sz], [nr], [lp], [rp], uid
                )
        with torch.cuda.stream(side):
            for l in range(L):
                a, b = mirror_views(mirror, l, TP)
                da, db = dest_views(dest, l, r, TP)
                da.copy_(a[:, :, t])
                db.copy_(b[:, :, t])
        for s in sts:
            s.Wait()
            assert s.Succeeded(), s.Message()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        bads.append(check(dest, r, TP, L, it))
        dist.barrier()
    res = [None] * NGPU
    dist.all_gather_object(res, (times, n_entries, bads))
    if r == 0:
        out.put(res)
    dist.barrier()
    dist.destroy_process_group()


def main():
    variant, TP, L, iters = (
        sys.argv[1],
        int(sys.argv[2]),
        int(sys.argv[3]),
        int(sys.argv[4]),
    )
    kw = dict(a.split("=", 1) for a in sys.argv[5:])
    batch, order = int(kw.get("batch", L)), kw.get("order", "fwd")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [
        ctx.Process(
            target=worker, args=(r, port, variant, TP, L, iters, batch, order, out)
        )
        for r in range(NGPU)
    ]
    for p in procs:
        p.start()
    res = out.get()
    for p in procs:
        p.join()
    a13, a2 = dest_layer(TP)
    gb = L * (a13 + a2) / 1e9
    rect = os.environ.get("MORI_IO_XGMI_SDMA_RECT", "1")
    print(
        f"== {variant} TP={TP} L={L} batch={batch} order={order} rect={rect} "
        f"({gb:.2f} GB per rank, {res[0][1]} entries per rank)"
    )
    total_bad = 0
    for it in range(iters):
        tmax = max(x[0][it] for x in res)
        bad = [(r, b) for r, x in enumerate(res) for b in x[2][it]]
        nbytes = sum(b[4] for _, b in bad)
        total_bad += len(bad)
        print(
            f"  iter {it}: {tmax * 1e3:9.2f} ms ({gb / tmax:6.1f} GB/s per rank) | "
            f"{'OK' if not bad else f'MISMATCH {len(bad)} tensors, {nbytes} bytes'}"
        )
        for r, (l, j, ex, name, nb, of) in bad[:12]:
            print(
                f"    rank {r} layer {l} mirror {j} expert {ex} {name}: {nb}/{of} bytes differ"
            )
    print(
        f"RESULT {variant} TP={TP} L={L} batch={batch} order={order} rect={rect}: "
        f"{'PASS' if total_bad == 0 else f'FAIL ({total_bad} bad tensors)'}"
    )


if __name__ == "__main__":
    main()
