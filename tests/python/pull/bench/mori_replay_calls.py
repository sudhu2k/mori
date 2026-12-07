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

"""Replay a live sync's stage-2 MORI calls on one node, outside the RL job.

Input: the ``full.<pid>.pkl`` dumps of ``MORI_PULL_DUMP_FULL=1`` (one per rollout rank):
every ``batch_read[_strided]`` call with its offsets, sizes, rows and pitches, and the
local/remote memory descriptors. Each rank here stands for one GPU (by PCI bus id),
allocates a local buffer and a mirror of the recorded sizes, and reissues the strided
calls of one recorded sync, back to back, as recorded and with pitches set to the row
size (what the calls look like when the mirror is packed).

  DUMP=/path/to/dump torchrun --nproc_per_node=8 tools/bench/mori_replay_calls.py
Env: SYNC=-1 (which recorded sync, by time gaps) ITERS=5
"""

from __future__ import annotations

import glob
import os
import pickle
import statistics
import time

import torch


def load(path):
    out = []
    with open(path, "rb") as f:
        while True:
            try:
                out.append(pickle.load(f))
            except EOFError:
                return out


def main() -> None:
    import torch.distributed as dist
    from mori.io import EngineDesc, MemoryDesc
    from mori.pull.exec.weight_transfer import _new_engine, _register

    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    iters = int(os.environ.get("ITERS", "5"))
    which = int(os.environ.get("SYNC", "-1"))
    dumps = {
        p: load(p)
        for p in sorted(glob.glob(os.path.join(os.environ["DUMP"], "full.*.pkl")))
    }
    buses = sorted(
        {
            r["ld"][0]["device_bus_id"]
            for recs in dumps.values()
            for r in recs
            if r["strided"]
        }
    )
    assert len(buses) == world, (buses, world)
    me = buses[rank]
    recs = next(
        v
        for v in dumps.values()
        if any(r["strided"] and r["ld"][0]["device_bus_id"] == me for r in v)
    )
    calls = [r for r in recs if r["strided"]]
    calls.sort(key=lambda r: r["t"])
    syncs = [[calls[0]]]
    for r in calls[1:]:
        if r["t"] - syncs[-1][-1]["t"] > 1.0:
            syncs.append([])
        syncs[-1].append(r)
    sync = syncs[which]
    local_size = max(r["ld"][0]["size"] for r in sync)
    mirror_size = max(
        m["size"]
        for v in dumps.values()
        for r in v
        if r["strided"]
        for m in r["rd"]
        if m["device_bus_id"] == me
    )
    eng = _new_engine(f"replay{rank}", 64)
    local = torch.empty(local_size, dtype=torch.uint8, device="cuda")
    mirror = torch.empty(mirror_size, dtype=torch.uint8, device="cuda")
    local[:: 1 << 20] = 1
    mirror[:: 1 << 20] = 2
    torch.cuda.synchronize()
    lmem = _register(eng, local.data_ptr(), local_size, rank)
    mmem = _register(eng, mirror.data_ptr(), mirror_size, rank)
    allp = [None] * world
    dist.all_gather_object(allp, (me, eng.get_engine_desc().pack(), mmem.pack()))
    remote = {}
    for bus, desc, mem in allp:
        if bus != me:
            eng.register_remote_engine(EngineDesc.unpack(desc))
            remote[bus] = MemoryDesc.unpack(mem)
    n_ent = sum(len(x) for r in sync for x in r["sz"])
    nbytes = sum(
        a * b for r in sync for xs, ns in zip(r["sz"], r["nr"]) for a, b in zip(xs, ns)
    )
    if rank == 0:
        print(
            f"replaying sync {which} of {len(syncs)}: {len(sync)} calls, rank0 {n_ent} entries "
            f"{nbytes / 2**30:.2f} GiB; local {local_size / 2**30:.1f} GiB mirror {mirror_size / 2**30:.1f} GiB",
            flush=True,
        )

    def run(packed: bool) -> tuple[float, float]:
        t0 = time.perf_counter()
        sts, issue = [], 0.0
        for r in sync:
            rd = [remote[m["device_bus_id"]] for m in r["rd"]]
            ld = [lmem] * len(rd)
            rp = [list(x) for x in r["sz"]] if packed else r["rp"]
            lp = [list(x) for x in r["sz"]] if packed else r["lp"]
            uids = [eng.allocate_transfer_uid() for _ in rd]
            ti = time.perf_counter()
            sts += list(
                eng.batch_read_strided(
                    ld, r["lo"], rd, r["ro"], r["sz"], r["nr"], lp, rp, uids
                )
            )
            issue += time.perf_counter() - ti
        for s in sts:
            s.Wait()
            assert s.Succeeded(), s.Message()
        return time.perf_counter() - t0, issue

    for label, packed in (
        ("as recorded (strided)", False),
        ("pitch = row (packed layout)", True),
        ("as recorded (strided)", False),
    ):
        ts = []
        for it in range(iters + 1):
            dist.barrier()
            dt = run(packed)
            dist.barrier()
            if it:
                ts.append(dt)
        allt = [None] * world
        dist.all_gather_object(allt, (ts, nbytes))
        if rank == 0:
            per = [max(a[0][i][0] for a in allt) for i in range(iters)]
            iss = [max(a[0][i][1] for a in allt) for i in range(iters)]
            med = statistics.median(per)
            print(
                f"{label:30s} med {med * 1e3:7.2f} ms (host issue {statistics.median(iss) * 1e3:6.2f} ms) "
                f"{allt[0][1] / med / 1e9:6.1f} GB/s per GPU",
                flush=True,
            )
    dist.barrier()


if __name__ == "__main__":
    main()
