#!/usr/bin/env python3
"""Simulate a VRAM / RAM / disk expert cache on a LLAMA_MOE_CACHE_TRACE file.

The trace lists the experts that each MoE layer selects for each ubatch. The
simulator replays it through a VRAM tier and a RAM tier and reports how many
bytes each decode token must read from disk and upload to the GPU.

    python3 scripts/moe_trace_sim.py trace.bin --vram-gib 1.8 --ram-gib 0,8,16,20
"""

from __future__ import annotations

import argparse
import struct
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

MIB = 1024 * 1024
GIB = 1024 * MIB


@dataclass(frozen=True)
class Lookup:
    layer: int
    tokens: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Trace:
    expert_bytes: int
    experts_per_layer: int
    lookups: list[Lookup]


def read_trace(path: Path) -> Trace:
    data = path.read_bytes()
    if data[:4] != b"MCT1":
        raise SystemExit(f"{path}: not a MoE cache trace")
    offset = 4

    def take(fmt: str) -> tuple:
        nonlocal offset
        values = struct.unpack_from("<" + fmt, data, offset)
        offset += struct.calcsize("<" + fmt)
        return values

    _n_layer, _n_used, n_group = take("III")
    expert_bytes = 0
    experts_per_layer = 0
    for _ in range(n_group):
        _device, experts_per_layer, n_layers = take("III")
        take(f"{n_layers}I")
        take("ddQQQ")
        (n_tensors,) = take("I")
        expert_bytes = sum(take(f"{n_tensors}Q"))

    lookups = []
    while offset < len(data):
        layer, n_used, n_ids = take("iii")
        ids = take(f"{n_ids}i")
        lookups.append(Lookup(layer, tuple(ids[i:i + n_used] for i in range(0, n_ids, n_used))))
    return Trace(expert_bytes, experts_per_layer, lookups)


class LruTier:
    def __init__(self, slots: int):
        self.slots = slots
        self.entries: OrderedDict[tuple[int, int], None] = OrderedDict()

    def touch(self, key: tuple[int, int]) -> bool:
        """Return True on a hit. A miss inserts the key and evicts the oldest one."""
        if self.slots == 0:
            return False
        if key in self.entries:
            self.entries.move_to_end(key)
            return True
        self.entries[key] = None
        if len(self.entries) > self.slots:
            self.entries.popitem(last=False)
        return False


class StaticTier:
    """Holds a fixed set of experts, for a RAM tier chosen by popularity ahead of time."""

    def __init__(self, keys: set[tuple[int, int]]):
        self.keys = keys

    def touch(self, key: tuple[int, int]) -> bool:
        return key in self.keys


@dataclass
class Result:
    decode_tokens: int = 0
    selected: int = 0
    vram_hits: int = 0
    ram_hits: int = 0
    disk: int = 0


def simulate(trace: Trace, vram, ram, decode_max_tokens: int, measure_from: int = 0) -> Result:
    result = Result()
    first_layer = min(lookup.layer for lookup in trace.lookups)
    for index, lookup in enumerate(trace.lookups):
        is_decode = len(lookup.tokens) <= decode_max_tokens
        measured = is_decode and index >= measure_from
        if measured and lookup.layer == first_layer:
            result.decode_tokens += len(lookup.tokens)
        for expert in {expert for token in lookup.tokens for expert in token}:
            key = (lookup.layer, expert)
            in_vram = vram.touch(key)
            in_ram = in_vram or ram.touch(key)
            if not measured:
                continue
            result.selected += 1
            result.vram_hits += in_vram
            result.ram_hits += in_ram and not in_vram
            result.disk += not in_ram
    return result


def popular_keys(lookups: list[Lookup], slots: int) -> set[tuple[int, int]]:
    counts = Counter((lookup.layer, expert) for lookup in lookups for token in lookup.tokens for expert in token)
    return {key for key, _count in counts.most_common(slots)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--vram-gib", default="1.8", help="comma-separated VRAM cache sizes")
    parser.add_argument("--ram-gib", default="0,8,16,20,24", help="comma-separated RAM tier sizes")
    parser.add_argument("--disk-mib-s", type=float, default=830.0)
    parser.add_argument("--decode-max-tokens", type=int, default=8, help="a larger ubatch counts as prefill")
    parser.add_argument("--static-ram", action="store_true",
                        help="fill the RAM tier once with the most used experts of the first half, measure on the second half")
    args = parser.parse_args()

    trace = read_trace(args.trace)
    expert_mib = trace.expert_bytes / MIB
    half = len(trace.lookups) // 2
    print(f"{len(trace.lookups)} lookups, {expert_mib:.2f} MiB per expert, {trace.experts_per_layer} experts per layer")
    print(f"{'VRAM GiB':>8} {'RAM GiB':>8} {'VRAM hit':>9} {'RAM hit':>8} {'disk miss':>9} {'disk MiB/tok':>12} {'PCIe MiB/tok':>12} {'disk limit tok/s':>16}")
    for vram_gib in map(float, args.vram_gib.split(",")):
        for ram_gib in map(float, args.ram_gib.split(",")):
            ram_slots = int(ram_gib * GIB / trace.expert_bytes)
            ram = StaticTier(popular_keys(trace.lookups[:half], ram_slots)) if args.static_ram else LruTier(ram_slots)
            result = simulate(trace, LruTier(int(vram_gib * GIB / trace.expert_bytes)), ram, args.decode_max_tokens,
                              measure_from=half if args.static_ram else 0)
            if result.decode_tokens == 0:
                raise SystemExit("no decode lookups in the trace")
            disk_per_token = result.disk * expert_mib / result.decode_tokens
            pcie_per_token = (result.selected - result.vram_hits) * expert_mib / result.decode_tokens
            limit = args.disk_mib_s / disk_per_token if disk_per_token > 0 else float("inf")
            print(f"{vram_gib:8.1f} {ram_gib:8.1f} {result.vram_hits / result.selected:9.1%} {result.ram_hits / result.selected:8.1%} "
                  f"{result.disk / result.selected:9.1%} {disk_per_token:12.1f} {pcie_per_token:12.1f} {limit:16.1f}")


if __name__ == "__main__":
    main()
