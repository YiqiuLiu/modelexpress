#!/usr/bin/env python3
"""Cooperative striped prefetch with an RDMA exchange over NIXL (RFC 3 prototype, test only).

Each of N replicas claims a slice with an MX donor lease, reads its contiguous 1/N byte range of the
checkpoint from shared storage straight into tmpfs files it has registered with NIXL, posts its NIXL
agent metadata to a Mooncake store (used only as a rendezvous board), and RDMA-reads every other
slice from its owner into the same files. vLLM then loads from DEST.

Env: STRIPE_SRC, STRIPE_DEST, STRIPE_N, STRIPE_GROUP, STRIPE_MX (host:port), MC_MASTER, MC_META,
POD_IP; optional STRIPE_THREADS (8), STRIPE_XFER_MB (64), STRIPE_TIMEOUT (900).
"""
import ctypes
import json
import mmap
import os
import pickle
import shutil
import struct
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

T0 = time.monotonic()


def log(msg):
    print(f"[stripe +{time.monotonic() - T0:7.1f}s] {msg}", flush=True)


def env(name, default=None):
    value = os.environ.get(name, default)
    if value is None:
        sys.exit(f"{name} is required")
    return value


SRC, DEST, GROUP = env("STRIPE_SRC"), env("STRIPE_DEST"), env("STRIPE_GROUP")
N = int(env("STRIPE_N"))
THREADS = int(env("STRIPE_THREADS", "8"))
XFER = int(env("STRIPE_XFER_MB", "64")) << 20
READ = 16 << 20
TIMEOUT = float(env("STRIPE_TIMEOUT", "900"))
STRAGGLER = float(env("STRIPE_STRAGGLER_SECS", "10"))
BACKENDS = ["LIBFABRIC"]


def claim_slice():
    import grpc
    from modelexpress import p2p_pb2, p2p_pb2_grpc

    stub = p2p_pb2_grpc.P2pServiceStub(grpc.insecure_channel(env("STRIPE_MX")))
    token = uuid.uuid4().hex
    first = int.from_bytes(os.urandom(4), "big") % N
    for i in [(first + j) % N for j in range(N)]:
        request = p2p_pb2.DonorLeaseRequest(
            identity=p2p_pb2.SourceIdentity(model_name=GROUP, revision=f"slice-{i}"),
            owner_token=token, action=p2p_pb2.DONOR_LEASE_ACTION_ACQUIRE, ttl_seconds=600)
        if stub.DonorLease(request, timeout=10).success:
            return i
    return None


def pieces(spans, start, end):
    for name, offset, size in spans:
        lo, hi = max(start, offset), min(end, offset + size)
        if lo < hi:
            yield name, lo - offset, hi - lo


def split(items, step):
    for name, off, n in items:
        while n > 0:
            m = min(step, n)
            yield name, off, m
            off, n = off + m, n - m


def main():
    from mooncake.store import MooncakeDistributedStore
    from nixl._api import nixl_agent, nixl_agent_config

    os.makedirs(DEST, exist_ok=True)
    for name in os.listdir(SRC):
        path = os.path.join(SRC, name)
        if os.path.isfile(path) and not name.endswith(".safetensors"):
            shutil.copy2(path, os.path.join(DEST, name))
    files = sorted(f for f in os.listdir(SRC) if f.endswith(".safetensors"))
    spans, total = [], 0
    for name in files:
        size = os.path.getsize(os.path.join(SRC, name))
        spans.append((name, total, size))
        total += size

    maps, addrs = {}, {}
    for name, _, size in spans:
        fd = os.open(os.path.join(DEST, name), os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(fd, size)
        maps[name] = mmap.mmap(fd, size)
        os.close(fd)
        addrs[name] = ctypes.addressof(ctypes.c_char.from_buffer(maps[name]))

    store = MooncakeDistributedStore()
    if store.setup(env("POD_IP"), env("MC_META"), 64 << 20, 64 << 20, "tcp", "", env("MC_MASTER")) != 0:
        sys.exit("mooncake setup failed")
    index = claim_slice()
    if index is None:
        # A restarted or late member: every slice is owned, so fetch them all.
        index, lo, hi = -1, 0, 0
    else:
        lo, hi = index * total // N, (index + 1) * total // N
    log(f"group={GROUP} n={N} slice={index} range={lo}-{hi} ({(hi - lo) / 1e9:.2f} GB)")

    # Registration pins every tmpfs page (~20 s for 31 GB), so it overlaps the storage read.
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    MADV_POPULATE_WRITE = 23

    def populate(job):
        addr, n = job
        if libc.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(n), MADV_POPULATE_WRITE) != 0:
            raise OSError(ctypes.get_errno(), "madvise(MADV_POPULATE_WRITE) failed")

    def setup_nixl():
        t1 = time.monotonic()
        jobs = [(addrs[n] + off, m) for n, off, m in split([(n, 0, sz) for n, _, sz in spans], 1 << 30)]
        with ThreadPoolExecutor(16) as pre:
            list(pre.map(populate, jobs))
        log(f"pre-faulted {total / 1e9:.1f} GB in {time.monotonic() - t1:.1f} s")
        t1 = time.monotonic()
        a = nixl_agent(f"{GROUP}-{index}-{uuid.uuid4().hex[:8]}", nixl_agent_config(backends=BACKENDS))
        r = a.register_memory([(addrs[n], s, 0, "") for n, _, s in spans], mem_type="DRAM", backends=BACKENDS)
        log(f"nixl agent + register in {time.monotonic() - t1:.1f} s")
        return a, r

    nixl_pool = ThreadPoolExecutor(1)
    nixl_future = nixl_pool.submit(setup_nixl)
    t = time.monotonic()
    src_fds = {n: os.open(os.path.join(SRC, n), os.O_RDONLY) for n, _, _ in spans}

    def read_piece(piece):
        name, off, n = piece
        view = memoryview(maps[name])[off:off + n]
        got = os.preadv(src_fds[name], [view], off)
        if got != n:
            raise RuntimeError(f"short read {name}@{off}: {got}/{n}")
        return n

    with ThreadPoolExecutor(THREADS) as pool:
        read_bytes = sum(pool.map(read_piece, split(pieces(spans, lo, hi), READ)))
    secs = time.monotonic() - t
    log(f"read own slice: {read_bytes / 1e9:.2f} GB in {secs:.1f} s ({read_bytes / 1e6 / max(secs, 1e-6):.0f} MB/s)")

    t = time.monotonic()
    agent, reg = nixl_future.result()
    log(f"nixl ready (waited {time.monotonic() - t:.1f} s after the read)")
    if index >= 0:
        info = {"meta": agent.get_agent_metadata(), "addrs": addrs, "range": (lo, hi)}
        if store.put(f"{GROUP}/meta/{index}", pickle.dumps(info)) != 0:
            sys.exit("meta put failed")

    t, deadline = time.monotonic(), time.monotonic() + TIMEOUT
    timing = {"add": 0.0, "prep": 0.0, "post": 0.0}

    import threading
    state_lock, from_storage = threading.Lock(), set()
    waited_since = time.monotonic()

    def connect(j):
        while store.is_exist(f"{GROUP}/meta/{j}") != 1:
            if time.monotonic() > deadline:
                raise TimeoutError(f"slice {j} never posted")
            if time.monotonic() - waited_since > STRAGGLER:
                with state_lock:
                    from_storage.add(j)
                jlo, jhi = j * total // N, (j + 1) * total // N
                with ThreadPoolExecutor(4) as rp:
                    n = sum(rp.map(read_piece, split(pieces(spans, jlo, jhi), READ)))
                return None, n
            time.sleep(0.2)
        peer = pickle.loads(store.get(f"{GROUP}/meta/{j}"))
        a0 = time.monotonic()
        remote = agent.add_remote_agent(peer["meta"])
        a1 = time.monotonic()
        parts = list(split(pieces(spans, *peer["range"]), XFER))
        rside = agent.prep_xfer_dlist(agent_name=remote, xfer_list=[(peer["addrs"][n] + off, m, 0) for n, off, m in parts],
                                      mem_type="DRAM", backends=BACKENDS)
        lside = agent.prep_xfer_dlist(agent_name="", xfer_list=[(addrs[n] + off, m, 0) for n, off, m in parts],
                                      mem_type="DRAM", backends=BACKENDS)
        idx = list(range(len(parts)))
        handle = agent.make_prepped_xfer(operation="READ", local_xfer_side=lside, local_indices=idx,
                                         remote_xfer_side=rside, remote_indices=idx, backends=BACKENDS)
        a2 = time.monotonic()
        agent.transfer(handle)
        a3 = time.monotonic()
        timing["add"] += a1 - a0; timing["prep"] += a2 - a1; timing["post"] += a3 - a2
        return handle, sum(m for _, _, m in parts)

    peers = [j for j in range(N) if j != index]
    with ThreadPoolExecutor(int(env("STRIPE_PEER_THREADS", "8"))) as pool:
        results = list(pool.map(connect, peers))
    handles = [h for h, _ in results if h is not None]
    if from_storage:
        log(f"straggler slices read from storage instead: {sorted(from_storage)}")
    got_bytes = sum(b for _, b in results)
    log(f"peer setup totals: add_remote_agent {timing['add']:.1f} s, prep {timing['prep']:.1f} s, transfer() {timing['post']:.1f} s")
    posted = time.monotonic() - t
    while True:
        states = [agent.check_xfer_state(h) for h in handles]
        if any(s == "ERR" for s in states):
            sys.exit("NIXL transfer error")
        if all(s == "DONE" for s in states):
            break
        if time.monotonic() > deadline:
            sys.exit("NIXL transfer timeout")
        time.sleep(0.01)
    secs = time.monotonic() - t
    log(f"rdma exchange: {got_bytes / 1e9:.2f} GB in {secs:.1f} s ({got_bytes * 8 / 1e9 / max(secs, 1e-6):.0f} Gbps; "
        f"last peer posted after {posted:.1f} s)")

    for name, _, size in spans:
        header_len = struct.unpack("<Q", maps[name][:8])[0]
        json.loads(bytes(maps[name][8:8 + header_len]))
    log("safetensors headers parse")
    # The engine can start now; this process stays up only to serve slices to slower peers.
    ready_flag = os.environ.get("STRIPE_READY_FLAG")
    if ready_flag:
        open(ready_flag, "w").close()

    store.put(f"{GROUP}/done/{index}", b"1") if index >= 0 else None
    t = time.monotonic()
    while index >= 0 and time.monotonic() - t < 120 and sum(store.is_exist(f"{GROUP}/done/{i}") == 1 for i in range(N)) < N:
        time.sleep(0.2)
    log(f"done; members finished: {sum(store.is_exist(f'{GROUP}/done/{i}') == 1 for i in range(N))}/{N}")
    for h in handles:
        agent.release_xfer_handle(h)
    agent.deregister_memory(reg)
    for m in maps.values():
        m.flush()
    store.close()


if __name__ == "__main__":
    main()
