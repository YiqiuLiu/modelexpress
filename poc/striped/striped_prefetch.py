#!/usr/bin/env python3
"""Cooperative striped prefetch of a safetensors checkpoint (RFC 3 prototype, test only).

Each of N replicas claims one slice with an MX donor lease, reads its 1/N byte range of the
checkpoint from shared storage, shares it through a Mooncake store, fetches the other slices,
and leaves a full copy in DEST. vLLM then loads from DEST.

Env: STRIPE_SRC, STRIPE_DEST, STRIPE_N, STRIPE_GROUP, STRIPE_MX (host:port), MC_MASTER, MC_META,
POD_IP; optional STRIPE_CHUNK_MB (64), STRIPE_SEGMENT_GB (8), STRIPE_TIMEOUT (900).
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import sys
import time
import uuid

T0 = time.monotonic()


def log(msg):
    print(f"[stripe +{time.monotonic() - T0:7.1f}s] {msg}", flush=True)


def env(name, default=None):
    value = os.environ.get(name, default)
    if value is None:
        sys.exit(f"{name} is required")
    return value


SRC = env("STRIPE_SRC")
DEST = env("STRIPE_DEST")
N = int(env("STRIPE_N"))
GROUP = env("STRIPE_GROUP")
CHUNK = int(env("STRIPE_CHUNK_MB", "64")) << 20
TIMEOUT = float(env("STRIPE_TIMEOUT", "900"))
THREADS = int(env("STRIPE_THREADS", "4"))


def claim_slice():
    import grpc
    from modelexpress import p2p_pb2, p2p_pb2_grpc

    stub = p2p_pb2_grpc.P2pServiceStub(grpc.insecure_channel(env("STRIPE_MX")))
    token = uuid.uuid4().hex
    first = int.from_bytes(os.urandom(4), "big") % N
    for i in [(first + j) % N for j in range(N)]:
        identity = p2p_pb2.SourceIdentity(model_name=GROUP, revision=f"slice-{i}")
        request = p2p_pb2.DonorLeaseRequest(
            identity=identity, owner_token=token,
            action=p2p_pb2.DONOR_LEASE_ACTION_ACQUIRE, ttl_seconds=600)
        if stub.DonorLease(request, timeout=10).success:
            return i
    return None


def layout():
    """Sorted safetensors files and their offsets in one virtual byte stream."""
    files = sorted(f for f in os.listdir(SRC) if f.endswith(".safetensors"))
    spans, offset = [], 0
    for name in files:
        size = os.path.getsize(os.path.join(SRC, name))
        spans.append((name, offset, size))
        offset += size
    return spans, offset


def chunks(total):
    return [(k, k * CHUNK, min(CHUNK, total - k * CHUNK)) for k in range((total + CHUNK - 1) // CHUNK)]


def pieces(spans, start, length):
    """(file, file_offset, length) pieces covering [start, start+length) of the stream."""
    end = start + length
    for name, offset, size in spans:
        lo, hi = max(start, offset), min(end, offset + size)
        if lo < hi:
            yield name, lo - offset, hi - lo


def open_store():
    from mooncake.store import MooncakeDistributedStore

    store = MooncakeDistributedStore()
    ret = store.setup(env("POD_IP"), env("MC_META"), int(env("STRIPE_SEGMENT_GB", "8")) << 30,
                      1 << 30, "tcp", "", env("MC_MASTER"))
    if ret != 0:
        sys.exit(f"mooncake setup failed: {ret}")
    return store


def main():
    os.makedirs(DEST, exist_ok=True)
    for name in os.listdir(SRC):
        path = os.path.join(SRC, name)
        if os.path.isfile(path) and not name.endswith(".safetensors"):
            shutil.copy2(path, os.path.join(DEST, name))
    spans, total = layout()
    fds = {}
    for name, _, size in spans:
        fd = os.open(os.path.join(DEST, name), os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(fd, size)
        fds[name] = fd
    src_fds = {name: os.open(os.path.join(SRC, name), os.O_RDONLY) for name, _, _ in spans}
    all_chunks = chunks(total)

    store = open_store()
    index = claim_slice()
    log(f"group={GROUP} n={N} slice={index} total={total} chunks={len(all_chunks)}")
    if index is None:
        sys.exit("no free slice")
    mine = [c for c in all_chunks if c[0] % N == index]

    t = time.monotonic()

    def read_and_put(chunk):
        k, start, length = chunk
        buf = bytearray(length)
        view, pos = memoryview(buf), 0
        for name, off, n in pieces(spans, start, length):
            got = os.preadv(src_fds[name], [view[pos:pos + n]], off)
            if got != n:
                raise RuntimeError(f"short read {name}@{off}: {got}/{n}")
            os.pwrite(fds[name], view[pos:pos + n], off)
            pos += n
        data = bytes(buf)
        if store.put(f"{GROUP}/c/{k}", data) != 0 or store.put(f"{GROUP}/h/{k}", hashlib.sha256(data).hexdigest().encode()) != 0:
            raise RuntimeError(f"put failed for chunk {k}")
        return length

    with ThreadPoolExecutor(THREADS) as pool:
        read_bytes = sum(pool.map(read_and_put, mine))
    secs = time.monotonic() - t
    log(f"read+put own slice: {read_bytes / 1e9:.2f} GB in {secs:.1f} s ({read_bytes / 1e6 / max(secs, 1e-6):.0f} MB/s)")

    pending = [c for c in all_chunks if c[0] % N != index]
    got_bytes, t, deadline = 0, time.monotonic(), time.monotonic() + TIMEOUT

    def fetch(chunk):
        k, start, length = chunk
        if store.is_exist(f"{GROUP}/h/{k}") != 1:
            return 0
        data = store.get(f"{GROUP}/c/{k}")
        digest = store.get(f"{GROUP}/h/{k}")
        if len(data) != length or hashlib.sha256(data).hexdigest().encode() != digest:
            return 0
        view, pos = memoryview(data), 0
        for name, off, n in pieces(spans, start, length):
            os.pwrite(fds[name], view[pos:pos + n], off)
            pos += n
        return length

    with ThreadPoolExecutor(THREADS) as pool:
        while pending:
            if time.monotonic() > deadline:
                sys.exit(f"timeout with {len(pending)} chunks missing")
            results = list(pool.map(fetch, pending))
            got_bytes += sum(results)
            pending = [c for c, r in zip(pending, results) if r == 0]
            if pending:
                time.sleep(0.5)
    secs = time.monotonic() - t
    log(f"fetched other slices: {got_bytes / 1e9:.2f} GB in {secs:.1f} s ({got_bytes / 1e6 / max(secs, 1e-6):.0f} MB/s)")

    # Owners keep their segment mounted until every member has its full copy.
    store.put(f"{GROUP}/done/{index}", b"1")
    t = time.monotonic()
    while time.monotonic() - t < 120 and sum(store.is_exist(f"{GROUP}/done/{i}") == 1 for i in range(N)) < N:
        time.sleep(0.5)
    for fd in list(fds.values()) + list(src_fds.values()):
        os.close(fd)
    log(f"done; all members finished: {sum(store.is_exist(f'{GROUP}/done/{i}') == 1 for i in range(N))}/{N}")
    store.close()


if __name__ == "__main__":
    main()
