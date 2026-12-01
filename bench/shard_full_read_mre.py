# /// script
# requires-python = ">=3.12"
# dependencies = ["zarr>=3.4.2", "numpy"]
# ///
"""MRE: zarr-python fetches a fully covered shard in one GET, so on object storage
a read over a few large shards is limited by single-stream throughput.

Each store request costs LATENCY_S plus nbytes / STREAM_BPS, like one S3 GET stream.
A full map read from a (time, y, x) array chunked along time touches every inner
chunk of every shard, so every shard goes through ``_load_full_shard_maybe``.

    uv run bench/shard_full_read_mre.py
"""

import asyncio
import time
from collections import Counter
from typing import ClassVar

import numpy as np
import zarr
from zarr.abc.store import Store
from zarr.codecs.sharding import ShardingCodec
from zarr.storage import MemoryStore, WrapperStore

LATENCY_S = 0.03  # S3 time to first byte
STREAM_BPS = 50e6  # one GET stream; we measured 40-55 MB/s per shard GET from EC2
SHAPE, CHUNK = (256, 512, 512), (256, 32, 32)  # float32, 256 MiB, uncompressed


class ThrottledStore(WrapperStore):
    """Every read costs latency plus bytes over one stream's bandwidth."""

    calls: ClassVar[Counter] = Counter()

    async def get(self, key, prototype, byte_range=None):
        buf = await self._store.get(key, prototype, byte_range)
        n = len(buf) if buf is not None else 0
        ThrottledStore.calls[key.rsplit("/", 1)[0] if "/c/" in key else "meta"] += 1
        await asyncio.sleep(LATENCY_S + n / STREAM_BPS)
        return buf

    # route through the throttled get, not the wrapped store's own implementations
    get_ranges = Store.get_ranges

    async def get_partial_values(self, prototype, key_ranges):
        return await asyncio.gather(*(self.get(k, prototype, r) for k, r in key_ranges))

    def supports_sync_io(self) -> bool:  # keep zarr on the async (throttled) path
        return False


def build(k: int) -> zarr.Array:
    store = ThrottledStore(MemoryStore())
    shards = (CHUNK[0], CHUNK[1] * k, CHUNK[2] * k)
    a = zarr.create_array(
        store, shape=SHAPE, chunks=CHUNK, shards=shards, dtype="f4", compressors=None
    )
    a[:] = np.random.default_rng(0).random(SHAPE, dtype="f4")
    return a


def time_map_read(a: zarr.Array, reps: int = 3) -> tuple[float, int]:
    ThrottledStore.calls.clear()
    t0 = time.perf_counter()
    for _ in range(reps):
        a[0:1]  # one full map: every inner chunk of every shard
    return (time.perf_counter() - t0) / reps, sum(ThrottledStore.calls.values()) // reps


def main() -> None:
    print(f"array {SHAPE} f4, inner chunk {CHUNK}, uncompressed")
    print(
        f"store: {LATENCY_S * 1e3:.0f} ms + bytes / {STREAM_BPS / 1e6:.0f} MB/s per request"
    )
    print(
        f"{'chunks/shard':>12} {'shards':>6} {'MiB/shard':>9} {'stock s':>8} {'GETs':>5}"
        f" {'patched s':>9} {'GETs':>5}"
    )
    stock_is_total = ShardingCodec._is_total_shard
    for k in (2, 4, 8, 16):
        a = build(k)
        n_shards = (SHAPE[1] // (CHUNK[1] * k)) * (SHAPE[2] // (CHUNK[2] * k))
        mib = SHAPE[0] * (CHUNK[1] * k) * (CHUNK[2] * k) * 4 / 2**20
        stock, stock_gets = time_map_read(a)
        # the fix, approximated: send whole-shard reads down the partial path, which
        # reads the index and then fetches <=16 MiB coalesced ranges concurrently
        ShardingCodec._is_total_shard = lambda self, coords, cps: False
        try:
            patched, patched_gets = time_map_read(a)
        finally:
            ShardingCodec._is_total_shard = stock_is_total
        print(
            f"{k}x{k:<10} {n_shards:>6} {mib:>9.0f} {stock:>8.2f} {stock_gets:>5}"
            f" {patched:>9.2f} {patched_gets:>5}"
        )


if __name__ == "__main__":
    main()
