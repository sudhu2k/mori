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

"""What each trainer rank exports to the rollout ranks once, at setup."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mori.pull.plan.plan import Plan, shard_sources

__all__ = ["SourceExport", "with_shards"]


@dataclass
class SourceExport:
    """What a trainer rank sends to the rollout ranks once, at setup."""

    src_rank: int
    engine: bytes  # packed EngineDesc
    memories: list[bytes]  # packed MemoryDesc per allocation
    params: dict[
        int, tuple[int, int, int]
    ]  # plan src index -> (memory, offset, nbytes)
    # The same allocations behind an RDMA engine, for readers on other nodes.
    rdma_engine: bytes | None = None
    rdma_memories: list[bytes] | None = None
    host: str = ""  # its node's address
    rail: int = -1  # its GPU's own NIC's rail (rail_topology)
    # local name -> (data-parallel group, lo, hi): the byte range of a parameter this
    # rank keeps when its group shards it (``shard_sources``); the plan's ``params``
    # indices are of the plan rewritten with every rank's ``shards``.
    shards: dict[str, tuple[list[int], int, int]] = field(default_factory=dict)
    gpu: str = ""  # its GPU's PCI address (``gpu_bus``)

    def to_wire(self) -> dict[str, Any]:
        """Plain types only: vLLM's RPC path to its workers is msgpack."""
        out = {
            "src_rank": self.src_rank,
            "engine": bytes(self.engine),
            "memories": [bytes(m) for m in self.memories],
            "params": [[q, *v] for q, v in self.params.items()],
            "host": self.host,
            "rail": self.rail,
            "shards": [[n, list(g), lo, hi] for n, (g, lo, hi) in self.shards.items()],
            "gpu": self.gpu,
        }
        if self.rdma_engine is not None:
            out["rdma_engine"] = bytes(self.rdma_engine)
            out["rdma_memories"] = [bytes(m) for m in self.rdma_memories or ()]
        return out

    @classmethod
    def from_wire(cls, d: Any) -> SourceExport:
        if isinstance(d, SourceExport):
            return d
        rdma = d.get("rdma_engine")
        return cls(
            int(d["src_rank"]),
            bytes(d["engine"]),
            [bytes(m) for m in d["memories"]],
            {int(q): (int(m), int(o), int(n)) for q, m, o, n in d["params"]},
            bytes(rdma) if rdma is not None else None,
            [bytes(m) for m in d["rdma_memories"]] if rdma is not None else None,
            str(d.get("host", "")),
            int(d.get("rail", -1)),
            {
                str(n): ([int(r) for r in g], int(lo), int(hi))
                for n, g, lo, hi in d.get("shards", ())
            },
            str(d.get("gpu", "")),
        )

    def over_rdma(self) -> SourceExport:
        """This export with its RDMA engine and memories in the XGMI ones' place."""
        if self.rdma_engine is None:
            raise ValueError(
                f"trainer rank {self.src_rank} has no RDMA engine; cross-node "
                "MORI weight sync needs the sources registered with rdma_host"
            )
        return SourceExport(
            self.src_rank,
            self.rdma_engine,
            list(self.rdma_memories or ()),
            dict(self.params),
            host=self.host,
            rail=self.rail,
            shards=dict(self.shards),
            gpu=self.gpu,
        )


def with_shards(plan: Plan, sources: list) -> Plan:
    """``plan`` rewritten for the trainer ranks' kept byte ranges (``shard_sources``),
    from their exports; unchanged when no rank shards its parameters."""
    exports = [SourceExport.from_wire(s) for s in sources]
    return shard_sources(plan, {e.src_rank: e.shards for e in exports})
