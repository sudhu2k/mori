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

"""Which NIC MORI's RDMA backend reads a GPU's buffers through, from the PCIe topology.

A rail is a NIC position: on a rail-only fabric NIC k of one node reaches only NIC k
of the others. MORI picks the NIC of a GPU buffer as ``TopoSystem::MatchAllGpusAndNics``
does: it walks the process's visible GPUs in order and gives each the best NIC no
earlier GPU took (fastest, then on the GPU's NUMA node, then fewest PCIe hops, then by
name). A reader's NIC therefore follows its device's position in ``*_VISIBLE_DEVICES``,
not which physical GPU it is; with ``MORI_IO_RAIL_AFFINITY=1`` the passive side answers
on the NIC with the same index. A GPU's own NIC is the one that match gives it with
every GPU of the node visible, in the order HIP numbers them: KFD topology node order,
which can differ from PCI bus order. A NIC reading another GPU's memory crosses
the host's PCIe fabric, which hypervisors may hide (all devices under one root).
MORI matches over every GPU of the host and then looks up the visible ones
(ROCm/mori#1123), so each GPU gets its own NIC whichever GPUs a process sees; this
module models that. Without the node's GPU list it falls back to the visible ones.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

logger = logging.getLogger(__name__)

__all__ = ["GpuRail", "Nic", "gpu_rail", "match_nics", "rails_of", "visible_order"]

_GPU_CLASSES = ("0x03", "0x12")  # display, processing accelerator
_AMD = "0x1002"


@dataclass(frozen=True)
class Nic:
    name: str
    bus: str
    gbps: float  # over its active ports; 0 when none is active
    numa: int


@dataclass(frozen=True)
class GpuRail:
    """A process's GPU: its PCI address, the NIC MORI reads its buffers through and
    that NIC's rail, and the GPU's own NIC and rail."""

    bus: str
    nic: str
    rail: int
    own_nic: str
    own_rail: int

    def to_wire(self) -> dict:
        return asdict(self)


def _hops(a: Sequence[str], b: Sequence[str]) -> int:
    """PCIe hops between two devices given their paths from the root: the devices on
    the path through their lowest common ancestor, less the two ends."""
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    if not common:
        return len(a) + len(b)
    return max(len(a) + len(b) - 2 * common + 1 - 2, 0)


def match_nics(
    gpus: Sequence[str],
    nics: Sequence[Nic],
    paths: Mapping[str, Sequence[str]],
    numa: Mapping[str, int],
) -> list[str]:
    """The NIC MORI gives each of ``gpus`` (PCI addresses, in visible-device order);
    ``paths`` maps a PCI address to its path from the root, ``numa`` to its node."""
    taken: set[str] = set()
    out = []
    for g in gpus:
        cands = sorted(
            (n for n in nics if n.bus in paths and g in paths),
            key=lambda n: (
                -n.gbps,
                n.numa != numa.get(g, -1),
                _hops(paths[g], paths[n.bus]),
                n.name,
            ),
        )
        free = [n.name for n in cands if n.name not in taken]
        if free:
            taken.add(free[0])
            out.append(free[0])
        else:
            out.append(cands[len(out) % len(cands)].name if cands else "")
    return out


def _read(path: str, default: str = "") -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def _pci_path(bus: str, root: str) -> tuple[str, ...]:
    """``bus``'s ancestors and itself from the root complex, from its sysfs device path."""
    base = os.path.realpath(os.path.join(root, "sys/devices"))
    real = os.path.realpath(os.path.join(root, "sys/bus/pci/devices", bus))
    if not real.startswith(base + os.sep):
        return ()
    return tuple(os.path.relpath(real, base).split(os.sep))


def _nics(root: str) -> list[Nic]:
    base = os.path.join(root, "sys/class/infiniband")
    out = []
    for name in sorted(os.listdir(base)) if os.path.isdir(base) else ():
        dev = os.path.realpath(os.path.join(base, name, "device"))
        bus = os.path.basename(dev)
        gbps = 0.0
        ports = os.path.join(base, name, "ports")
        for p in sorted(os.listdir(ports)) if os.path.isdir(ports) else ():
            if "ACTIVE" in _read(os.path.join(ports, p, "state")):
                rate = _read(os.path.join(ports, p, "rate"), "0").split()
                gbps += float(rate[0]) if rate else 0.0
        out.append(
            Nic(name, bus, gbps, int(_read(os.path.join(dev, "numa_node"), "-1")))
        )
    return out


def _kfd_nodes(root: str) -> dict[str, int]:
    """The KFD topology node of every GPU of the host, by PCI address."""
    base = os.path.join(root, "sys/class/kfd/kfd/topology/nodes")
    out = {}
    for node in os.listdir(base) if os.path.isdir(base) else ():
        d = os.path.join(base, node)
        if not node.isdigit() or _read(os.path.join(d, "gpu_id"), "0") in ("", "0"):
            continue
        props = {}
        for line in _read(os.path.join(d, "properties")).splitlines():
            kv = line.split()
            if len(kv) == 2:
                props[kv[0]] = kv[1]
        if "location_id" not in props:
            continue
        loc, dom = int(props["location_id"]), int(props.get("domain", "0"))
        out[
            f"{dom:04x}:{(loc >> 8) & 0xff:02x}:{(loc >> 3) & 0x1f:02x}.{loc & 7:x}"
        ] = int(node)
    return out


def _node_gpus(root: str) -> list[str]:
    """Every GPU of the node in HIP's device order: by KFD node, which MORI's host-wide
    NIC match also walks; GPUs KFD doesn't list (or no KFD sysfs) after, by address."""
    base = os.path.join(root, "sys/bus/pci/devices")
    kfd = _kfd_nodes(root)
    gpus = [
        b
        for b in (os.listdir(base) if os.path.isdir(base) else ())
        if _read(os.path.join(base, b, "vendor")) == _AMD
        and _read(os.path.join(base, b, "class")).startswith(_GPU_CLASSES)
    ]
    return sorted(gpus, key=lambda b: (b not in kfd, kfd.get(b, 0), b))


@functools.cache
def _hip() -> ctypes.CDLL:
    """The HIP runtime this process already loaded (torch's), else the loader's."""
    import torch  # noqa: F401

    with open("/proc/self/maps") as f:
        paths = {ln.split()[-1] for ln in f if "libamdhip64.so" in ln}
    for p in sorted(paths):
        if os.path.exists(p):
            return ctypes.CDLL(p)
    return ctypes.CDLL("libamdhip64.so")


def _visible_gpus() -> list[str]:
    """PCI addresses of this process's GPUs, in device order."""
    import torch

    hip = _hip()
    out = []
    for i in range(torch.cuda.device_count()):
        buf = ctypes.create_string_buffer(32)
        err = hip.hipDeviceGetPCIBusId(buf, ctypes.c_int(len(buf)), ctypes.c_int(i))
        if err != 0:
            raise OSError(f"hipDeviceGetPCIBusId({i}) failed: hipError {err}")
        out.append(buf.value.decode().lower())
    return out


def gpu_bus(device: int) -> str:
    """PCI address of this process's GPU ``device``: one id per GPU across processes."""
    return _visible_gpus()[int(device)]


def hip_version() -> int:
    """The HIP runtime's version, major * 10**7 + minor * 10**5 + patch."""
    hip = _hip()
    v = ctypes.c_int(0)
    if hip.hipRuntimeGetVersion(ctypes.byref(v)) != 0:
        return 0
    return int(v.value)


def mori_allowed(nics: Sequence[Nic], spec: str | None) -> list[Nic]:
    """The NICs MORI's RDMA backend sees under ``MORI_RDMA_DEVICES=spec``."""
    names = {s.strip() for s in (spec or "").lstrip("^").split(",") if s.strip()}
    if not names:
        return list(nics)
    exclude = (spec or "").startswith("^")
    return [n for n in nics if (n.name in names) != exclude]


def rails_of(
    nics: Sequence[Nic],
    gpu: str,
    visible: Sequence[str],
    node: Sequence[str],
    paths: Mapping[str, Sequence[str]],
    numa: Mapping[str, int],
    mori_devices: str | None = None,
) -> GpuRail:
    """``gpu``'s NICs and rails, ``visible`` the process's GPUs in device order and
    ``node`` every GPU of the node; ``mori_devices`` is ``MORI_RDMA_DEVICES``. Rails
    number the NICs with an active port by name, the same on every node of the same
    build."""
    active = sorted(n.name for n in nics if n.gbps > 0)
    seen = mori_allowed(nics, mori_devices)
    if gpu in node:
        nic = match_nics(node, seen, paths, numa)[list(node).index(gpu)]
    else:
        nic = match_nics(visible, seen, paths, numa)[list(visible).index(gpu)]
    own = (
        match_nics(node, nics, paths, numa)[list(node).index(gpu)]
        if gpu in node
        else ""
    )
    return GpuRail(
        gpu,
        nic,
        active.index(nic) if nic in active else -1,
        own,
        active.index(own) if own in active else -1,
    )


@functools.cache
def gpu_rail(device: int, root: str = "/") -> GpuRail | None:
    """This process's GPU ``device``'s NICs and rails; None when the GPUs or NICs cannot
    be read (no RDMA devices, no sysfs)."""
    try:
        nics = _nics(root)
        if not nics:
            return None
        visible, node = _visible_gpus(), _node_gpus(root)
        buses = {*visible, *node, *(n.bus for n in nics)}
        paths = {b: _pci_path(b, root) for b in buses}
        paths = {b: p for b, p in paths.items() if p}
        numa = {
            b: int(
                _read(os.path.join(root, "sys/bus/pci/devices", b, "numa_node"), "-1")
            )
            for b in buses
        }
        return rails_of(
            nics,
            visible[int(device)],
            visible,
            node,
            paths,
            numa,
            os.environ.get("MORI_RDMA_DEVICES"),
        )
    except (OSError, ValueError, IndexError) as e:
        logger.warning("rail topology unavailable for GPU %s: %s", device, e)
        return None


def visible_order() -> str:
    """The visible-device list this process was started with, for messages."""
    for var in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        if os.environ.get(var, "").strip():
            return f"{var}={os.environ[var].strip()}"
    return "all GPUs visible"
