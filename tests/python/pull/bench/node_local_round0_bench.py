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

"""Microbenchmark: node reader stage 2 round 0 — mirror-only vs local-trainer holders (G13).

Simulates one rollout node: ``N_SRC`` trainer GPUs export weights (with RDMA),
``N_DST`` rollout ranks on the same node run :class:`MoriNodeReader` and ``sync``.
Compare:

  MODE=mirror   ``local_trainers=[]`` (every byte through RDMA mirrors)
  MODE=local    ``local_trainers`` = all trainers on this node (G13 phase 2)

Reports ``first_issue_s``, ``issue_max_round``, ``net_s``, ``gate_wait_s``, ``local_bytes``.

Single-node (8 GPUs): 4 trainers + 4 readers exercises the local-vs-mirror split
on one machine (loopback RDMA for mirrors). Faithful 8+8 mixed placement needs
two nodes (see ``run_node_local_round0_bench.sh``).

  torchrun --nproc_per_node=8 node_local_round0_bench.py /path/to/plan.pt
  MODE=local ITERS=5 MORI_PULL_SLOW_SYNC_S=0 torchrun ...
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from typing import Any

import torch
import torch.distributed as dist
from mori.pull.exec.node_reader import MoriNodeReader, NodeExchange
from mori.pull.exec.weight_transfer import MoriWeightSource
from mori.pull.plan.exports import SourceExport, with_shards
from mori.pull.plan.plan import Plan


def _node_ip() -> str:
    host = (os.environ.get("NODE_HOST") or "").strip()
    if host:
        return host
    try:
        import ray

        if ray.is_initialized():
            return ray.util.get_node_ip_address()
    except ImportError:
        pass
    try:
        from ray._private.services import get_node_ip_address

        return get_node_ip_address()
    except Exception:
        pass
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return socket.gethostbyname(socket.gethostname())
    finally:
        s.close()


def _sizes(plan: Plan, n_src: int, n_dst: int) -> tuple[dict, dict]:
    sr, sp, so, rb, nr, ss = (
        plan.col(c)
        for c in (
            "src_rank",
            "src_param",
            "src_off",
            "row_bytes",
            "rows",
            "src_row_stride",
        )
    )
    dr, dp, do, ds = (
        plan.col(c) for c in ("dst_rank", "dst_param", "dst_off", "dst_row_stride")
    )
    src_size = torch.zeros(len(plan.src_names), dtype=torch.int64)
    src_size.scatter_reduce_(
        0,
        sp,
        so + (nr - 1) * ss + rb,
        "amax",
        include_self=False,
    )
    dst_size = torch.zeros(len(plan.dst_names), dtype=torch.int64)
    dst_size.scatter_reduce_(
        0,
        dp,
        do + (nr - 1) * ds + rb,
        "amax",
        include_self=False,
    )
    return {q: int(src_size[q]) for q in range(len(plan.src_names))}, {
        q: int(dst_size[q]) for q in range(len(plan.dst_names))
    }


def _trainer_buffers(
    plan: Plan, rank: int, src_nb: dict[int, int]
) -> dict[str, torch.Tensor]:
    sp, sr = plan.col("src_param"), plan.col("src_rank")
    mine = sorted(set(sp[sr == rank].tolist()))
    local = plan.meta.get("src_local_names") or {}
    params: dict[str, torch.Tensor] = {}
    gen = torch.Generator(device="cuda").manual_seed(17 + rank)
    for q in mine:
        name = local.get(plan.src_names[q], plan.src_names[q])
        n = src_nb[q]
        params[name] = torch.randint(
            0, 255, (n,), dtype=torch.uint8, device="cuda", generator=gen
        )
    return params


def _gather_objects(obj: Any) -> list:
    if dist.get_world_size() == 1:
        return [obj]
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(f"usage: torchrun ... {sys.argv[0]} PLAN.pt")

    plan_path = sys.argv[1]
    n_src = int(os.environ.get("N_SRC", "4"))
    n_dst = int(os.environ.get("N_DST", "4"))
    dst_base = int(os.environ.get("DST_BASE", "0"))
    mode = os.environ.get("MODE", "mirror").strip().lower()
    iters = int(os.environ.get("ITERS", "5"))
    strided = os.environ.get("STRIDED", "0") != "0"
    host = _node_ip()
    expected = n_src + n_dst
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))

    if world != expected:
        raise SystemExit(
            f"WORLD_SIZE={world} but need N_SRC+N_DST={expected} "
            f"(set N_SRC/N_DST; use 2 nodes for 8+8)"
        )

    os.environ.setdefault("MORI_PULL_SLOW_SYNC_S", "0")
    dist.init_process_group(backend="gloo", init_method="env://")
    torch.cuda.set_device(local_rank)

    plan = with_shards(Plan.load(plan_path), [])
    subset = int(os.environ.get("SUBSET", "0"))
    if subset > 0:
        sr, dr = plan.col("src_rank"), plan.col("dst_rank")
        keep = (sr < subset) & (dr < subset)
        plan = Plan(plan.dst_names, plan.src_names, plan.rows[keep], plan.meta)
        n_src = min(n_src, subset)
        n_dst = min(n_dst, subset)
    src_nb, dst_nb = _sizes(plan, n_src, n_dst)
    group = [dst_base + i for i in range(n_dst)]
    trainers_on_node = list(range(n_src))
    local_trainers = trainers_on_node if mode == "local" else []
    groups = [group]
    groups_local = [trainers_on_node]

    if rank == 0:
        print(
            f"BENCH config mode={mode} n_src={n_src} n_dst={n_dst} dst={group} "
            f"local_trainers={local_trainers} host={host} strided={strided} "
            f"rdma_qps={os.environ.get('MORI_PULL_RDMA_QPS', '4')}",
            flush=True,
        )

    export = None
    trainer_params: dict[str, torch.Tensor] | None = None
    if rank < n_src:
        trainer_params = _trainer_buffers(plan, rank, src_nb)
        torch.cuda.synchronize()
        src = MoriWeightSource(plan, rank, trainer_params, rdma_host=host)
        export = src.export().to_wire()
        if rank == 0:
            print(
                f"trainer0: {len(src.memories)} xgmi regs, "
                f"{len(src.rdma_memories or [])} rdma regs",
                flush=True,
            )

    gathered = _gather_objects(export)
    exports = [SourceExport.from_wire(e) for e in gathered[:n_src] if e is not None]
    if len(exports) != n_src:
        raise RuntimeError(f"expected {n_src} exports, got {len(exports)}")

    reader = None
    if rank >= n_src:
        d = rank - n_src
        dst_rank = dst_base + d
        dp = plan.col("dst_param")
        dr = plan.col("dst_rank")
        qs = sorted(set(dp[dr == dst_rank].tolist()))
        params = {
            plan.dst_names[q]: torch.zeros(dst_nb[q], dtype=torch.uint8, device="cuda")
            for q in qs
        }
        key = f"bench-{os.environ.get('MASTER_PORT', '29500')}-{mode}"
        me = d

        node_ex = NodeExchange(key, n_dst, me)
        t0 = time.perf_counter()
        reader = MoriNodeReader(
            plan,
            dst_rank,
            params,
            [e.to_wire() for e in exports],
            group=group,
            host=host,
            exchange=node_ex,
            signal_key=key,
            groups=groups,
            groups_local=groups_local,
            local_trainers=local_trainers,
            strided=strided,
            window=int(os.environ.get("MORI_PULL_RDMA_WINDOW", "3")),
        )
        setup_s = time.perf_counter() - t0
        r0 = reader.reader
        # First BatchRead composition (the 297855 long pole is issue #0 / round 0).
        call0 = r0.calls[0] if r0.calls else None
        if call0 is not None:
            # call = (local_mems, local_offs, remote_mems, remote_offs, sizes, n_rows, ...)
            sizes0 = call0[4]
            n_segs = sum(len(s) for s in sizes0)
            n_bytes0 = sum(sum(s) for s in sizes0)
        else:
            n_segs = n_bytes0 = 0
        print(
            f"reader dst={dst_rank}: node plan rows={reader.node.rows.shape[0]} "
            f"local_rows={int(reader.node.local.sum()) if reader.node.local is not None else 0} "
            f"stage2 rounds={len(r0.calls)} entries={len(r0.entries)} "
            f"call0_segs={n_segs} call0_bytes={n_bytes0 / 1e9:.3f}GB "
            f"net_calls={len(reader.calls)} mirror={reader.mirror.numel() / 1e6:.1f}MB "
            f"local_bytes_plan={reader.local_bytes / 1e9:.2f}GB "
            f"strided={r0.strided} setup {setup_s:.2f}s",
            flush=True,
        )

    dist.barrier()

    for it in range(iters):
        if trainer_params is not None:
            for t in trainer_params.values():
                t.add_(1)
            torch.cuda.synchronize()
        dist.barrier()
        stats = reader.sync() if reader is not None else None
        all_s = _gather_objects(stats)
        if rank == 0:
            rows = [s for s in all_s if s]
            worst = max(rows, key=lambda s: float(s.get("first_issue_s", 0)))
            line = {
                "iter": it,
                "mode": mode,
                "max_sync_s": max(float(s["seconds"]) for s in rows),
                "first_issue_s": max(float(s.get("first_issue_s", -1)) for s in rows),
                "issue_max_round": max(
                    float(s.get("issue_max_round", -1)) for s in rows
                ),
                "issue_s": max(float(s.get("issue_s", 0)) for s in rows),
                "gate_wait_s": max(float(s.get("gate_wait_s", 0)) for s in rows),
                "net_s": max(float(s.get("net_s", 0)) for s in rows),
                "local_bytes": max(float(s.get("local_bytes", 0)) for s in rows),
            }
            print("BENCH " + json.dumps(line), flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
