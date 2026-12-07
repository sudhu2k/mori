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

"""Microbenchmark: does stage-2 XGMI traffic slow the RDMA stage on the same node?

Two nodes. Node 0 (rollout) GPUs each read NET_GIB over RDMA from the same-index GPU of
node 1 (trainer), into their own HBM, like stage 1 of the node reader. At the same time
they read from the other node-0 GPUs over XGMI, like stage 2: either strided with the
plan's geometry (pack off: entries of 2 x 786432 B and 2048 x 384 B, source pitch 4 x the
row) or contiguous (pack on). Reports RDMA and XGMI completion times alone and together.

  node 0: torchrun --nnodes 2 --node_rank 0 --nproc_per_node 8 --master_addr R --master_port P \
            tools/bench/mori_rdma_xgmi_conc.py
  node 1: same with --node_rank 1
Env: NET_GIB=2 XGMI_MIB=1536 (per reader, per source) SPLIT=4 ITERS=5 NET_CHUNK_MIB=64
     RDMA_HOST_0 / RDMA_HOST_1 (this node's address on the NIC network)
"""

from __future__ import annotations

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
    local = int(os.environ["LOCAL_RANK"])
    node = rank // 8
    torch.cuda.set_device(local)
    net = int(float(os.environ.get("NET_GIB", "2")) * GIB)
    xg = int(float(os.environ.get("XGMI_MIB", "1536")) * MIB)
    split = int(os.environ.get("SPLIT", "4"))
    iters = int(os.environ.get("ITERS", "5"))
    net_chunk = int(float(os.environ.get("NET_CHUNK_MIB", "64")) * MIB)
    host = os.environ[f"RDMA_HOST_{node}"]

    rdma = _new_engine(f"conc-rdma{local}", 64, rdma_host=host)
    net_buf = torch.empty(net, dtype=torch.uint8, device="cuda")
    net_buf[:: 1 << 20] = rank
    net_mem = _register(rdma, net_buf.data_ptr(), net, local)
    xgmi = mirror = mirror_mem = dst = dst_mem = None
    if node == 0:
        xgmi = _new_engine(f"conc-xgmi{local}", 64)
        mirror = torch.empty(xg * split, dtype=torch.uint8, device="cuda")
        mirror[:: 1 << 20] = rank
        mirror_mem = _register(xgmi, mirror.data_ptr(), mirror.numel(), local)
        dst = torch.empty(xg * 7, dtype=torch.uint8, device="cuda")
        dst_mem = _register(xgmi, dst.data_ptr(), dst.numel(), local)
    torch.cuda.synchronize()
    allp = [None] * world
    dist.all_gather_object(
        allp,
        (
            rdma.get_engine_desc().pack(),
            net_mem.pack(),
            xgmi.get_engine_desc().pack() if xgmi else None,
            mirror_mem.pack() if mirror_mem else None,
        ),
    )
    peers: list[int] = []
    if node == 0:
        t = 8 + local
        rdma.register_remote_engine(EngineDesc.unpack(allp[t][0]))
        net_remote = MemoryDesc.unpack(allp[t][1])
        peers = [p for p in range(8) if p != local]
        mir_remote = {}
        for p in peers:
            xgmi.register_remote_engine(EngineDesc.unpack(allp[p][2]))
            mir_remote[p] = MemoryDesc.unpack(allp[p][3])

    def net_issue():
        offs = list(range(0, net, net_chunk))
        sizes = [min(net_chunk, net - o) for o in offs]
        return rdma.batch_read(
            [net_mem],
            [offs],
            [net_remote],
            [offs],
            [sizes],
            [rdma.allocate_transfer_uid()],
        )

    def xgmi_issue(kind):
        lo, ro, sz, nr, lp, rp = [], [], [], [], [], []
        for k, p in enumerate(peers):
            l_, r_, s_, n_, a_, b_ = [], [], [], [], [], []
            d = k * xg
            if kind == "contig":
                for o in range(0, xg, 16 * MIB):
                    n = min(16 * MIB, xg - o)
                    l_.append(d + o)
                    r_.append(o)
                    s_.append(n)
                    n_.append(1)
                    a_.append(n)
                    b_.append(n)
            else:
                parts = [(786432, 2, 2 / 3), (384, 2048, 1 / 3)]
                todo = [
                    (row, rows, int(xg * sh) // (row * rows)) for row, rows, sh in parts
                ]
                src = 0
                while any(c for _, _, c in todo):
                    for i, (row, rows, c) in enumerate(todo):
                        if c:
                            l_.append(d)
                            r_.append(src)
                            s_.append(row)
                            n_.append(rows)
                            a_.append(row)
                            b_.append(row * split)
                            d += row * rows
                            src += row * rows * split
                            todo[i] = (row, rows, c - 1)
            for col, v in zip((lo, ro, sz, nr, lp, rp), (l_, r_, s_, n_, a_, b_)):
                col.append(v)
        uids = [xgmi.allocate_transfer_uid() for _ in peers]
        rd = [mir_remote[p] for p in peers]
        ld = [dst_mem] * len(peers)
        if kind == "contig":
            return xgmi.batch_read(ld, lo, rd, ro, sz, uids)
        return xgmi.batch_read_strided(ld, lo, rd, ro, sz, nr, lp, rp, uids)

    def wait_all(groups):
        """groups: name -> statuses. Returns name -> seconds until all of them completed."""
        t0 = time.perf_counter()
        done: dict[str, float] = {}
        while len(done) < len(groups):
            for name, sts in groups.items():
                if name not in done and not any(s.InProgress() for s in sts):
                    done[name] = time.perf_counter() - t0
                    for s in sts:
                        assert s.Succeeded(), s.Message()
            time.sleep(20e-6)
        return done

    cases = [
        ("rdma only", True, None),
        ("xgmi strided only", False, "strided"),
        ("xgmi contig only", False, "contig"),
        ("rdma + xgmi strided", True, "strided"),
        ("rdma + xgmi contig", True, "contig"),
    ]
    for name, use_net, kind in cases:
        res = []
        for it in range(iters + 1):
            dist.barrier()
            r = None
            if node == 0:
                t0 = time.perf_counter()
                groups = {}
                if use_net:
                    groups["rdma"] = net_issue()
                if kind:
                    groups["xgmi"] = xgmi_issue(kind)
                issue = time.perf_counter() - t0
                r = {k: v + issue for k, v in wait_all(groups).items()}
            dist.barrier()
            if it:
                res.append(r)
        allr = [None] * world
        dist.all_gather_object(allr, res if node == 0 else None)
        if rank == 0:
            rows = [x for x in allr if x]
            out = []
            for key, nbytes in (("rdma", net), ("xgmi", xg * 7)):
                if key not in rows[0][0]:
                    continue
                per_iter = [max(r[i][key] for r in rows) for i in range(iters)]
                med = statistics.median(per_iter)
                out.append(
                    f"{key} {med * 1e3:7.2f} ms ({nbytes / med / 1e9:6.1f} GB/s per GPU)"
                )
            print(f"{name:24s} " + "   ".join(out), flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
