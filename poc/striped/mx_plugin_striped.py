"""Striped cold-start load strategy (RFC 3 prototype, test only).

N replicas of one identity each claim a slice with a donor lease, read their 1/N byte range of the
safetensors checkpoint from storage into tmpfs files registered with NIXL, and publish that range as
an MX source under a per-slice identity. Each replica RDMA-reads the other ranges from their owners;
a slice that is not posted in time, or whose transfer fails, is read from storage instead. Weights are
then loaded from the staged files. Owners keep serving from a background thread for a fixed window.

Env: MX_STRIPED_GROUP_SIZE (N, required), MX_STRIPED_STAGING (default /dev/shm/mx-striped),
MX_STRIPED_STRAGGLER_SECS (10), MX_STRIPED_SERVE_SECS (180), MX_STRIPED_THREADS (8).
"""

from __future__ import annotations

import copy
import ctypes
import json
import logging
import mmap
import os
import shutil
import struct
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from modelexpress import envs, p2p_pb2
from modelexpress.load_strategy import LoadContext, LoadResult
from modelexpress.load_strategy.base import WeightsIteratorLoadStrategy

logger = logging.getLogger("modelexpress.strategy_striped")

READ = 16 << 20
XFER = 64 << 20
MADV_POPULATE_WRITE = 23


def _env_int(name, default):
    return int(os.environ.get(name, default))


def _env_float(name, default):
    return float(os.environ.get(name, default))


def _pieces(spans, start, end):
    for name, offset, size in spans:
        lo, hi = max(start, offset), min(end, offset + size)
        if lo < hi:
            yield name, lo - offset, hi - lo


def _split(items, step):
    for name, off, n in items:
        while n > 0:
            m = min(step, n)
            yield name, off, m
            off, n = off + m, n - m


class StripedStrategy(WeightsIteratorLoadStrategy):
    name = "striped"

    def __init__(self):
        self._staging = None

    def is_available(self, ctx: LoadContext) -> bool:
        n = _env_int("MX_STRIPED_GROUP_SIZE", "0")
        model_dir = getattr(ctx.model_config, "model", "")
        return (
            n > 1
            and ctx.p2p_role == "main"
            and ctx.adapter is not None
            and os.path.isdir(model_dir)
            and any(f.endswith(".safetensors") for f in os.listdir(model_dir))
        )

    def rollback(self, ctx: LoadContext) -> None:
        pass

    def _slice_identity(self, ctx, n, i):
        identity = p2p_pb2.SourceIdentity()
        identity.CopyFrom(ctx.identity)
        tag = os.environ.get("MX_STRIPED_GROUP_TAG", "")
        identity.revision = f"{identity.revision}#stripe{tag}{n}-{i}"
        return identity

    def _claim(self, ctx, n, token):
        first = int.from_bytes(os.urandom(4), "big") % n
        for i in [(first + j) % n for j in range(n)]:
            if ctx.mx_client.donor_lease(
                self._slice_identity(ctx, n, i), token, p2p_pb2.DONOR_LEASE_ACTION_ACQUIRE, 600
            ):
                return i
        return None

    def load(self, result: LoadResult, ctx: LoadContext) -> LoadResult:
        group = f"{ctx.identity.model_name}#{ctx.identity.revision}".replace("/", "_")
        tag = os.environ.get("MX_STRIPED_GROUP_TAG", "")
        staging = os.path.join(os.environ.get("MX_STRIPED_STAGING", "/dev/shm/mx-striped"), f"{group}{tag}")
        tp = int(getattr(ctx.identity, "tensor_parallel_size", 1) or 1)
        from modelexpress.adapter import StrategyFailed

        if ctx.local_rank == 0:
            try:
                self._stage(ctx, staging, tp)
            except Exception as exc:
                os.makedirs(staging, exist_ok=True)
                open(os.path.join(staging, ".failed"), "w").close()
                raise StrategyFailed(f"striped staging failed: {exc}", mutated=False) from exc
        else:
            # Ranks of one pod share the staged copy that local rank 0 builds in /dev/shm.
            marker = os.path.join(staging, ".complete")
            deadline = time.monotonic() + _env_float("MX_STRIPED_TIMEOUT_SECS", "1800")
            while not os.path.exists(marker):
                if os.path.exists(os.path.join(staging, ".failed")):
                    raise StrategyFailed("striped staging failed on local rank 0", mutated=False)
                if time.monotonic() > deadline:
                    raise StrategyFailed(f"striped staging at {staging} did not complete", mutated=False)
                time.sleep(0.5)
        result = self._load_from(result, ctx, staging)
        open(os.path.join(staging, f".loaded-{ctx.local_rank}"), "w").close()
        return result

    def _load_from(self, result, ctx, staging):
        from modelexpress.engines.vllm.adapter import _instanttensor_allocator_context
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

        model_config = copy.copy(ctx.adapter.model_config)
        object.__setattr__(model_config, "model", staging)
        load_config = copy.copy(ctx.adapter.load_config)
        object.__setattr__(load_config, "load_format", "instanttensor")
        loader = DefaultModelLoader(load_config)

        def weights():
            with _instanttensor_allocator_context():
                yield from loader.get_all_weights(model_config, result.model)

        return ctx.adapter.apply_weight_iter(result, weights())

    def _stage(self, ctx, staging, tp):
        from nixl._api import nixl_agent, nixl_agent_config

        t0 = time.monotonic()
        n = _env_int("MX_STRIPED_GROUP_SIZE", "0")
        straggler = _env_float("MX_STRIPED_STRAGGLER_SECS", "45")
        threads = _env_int("MX_STRIPED_THREADS", "8")
        backends = [envs.MX_NIXL_BACKEND or "UCX"]
        src = ctx.model_config.model
        os.makedirs(staging, exist_ok=True)

        for name in os.listdir(src):
            path = os.path.join(src, name)
            if os.path.isfile(path) and not name.endswith(".safetensors"):
                shutil.copy2(path, os.path.join(staging, name))
        spans, total = [], 0
        for name in sorted(f for f in os.listdir(src) if f.endswith(".safetensors")):
            size = os.path.getsize(os.path.join(src, name))
            spans.append((name, total, size))
            total += size

        maps, addrs = {}, {}
        for name, _, size in spans:
            fd = os.open(os.path.join(staging, name), os.O_RDWR | os.O_CREAT, 0o644)
            os.ftruncate(fd, size)
            maps[name] = mmap.mmap(fd, size)
            os.close(fd)
            addrs[name] = ctypes.addressof(ctypes.c_char.from_buffer(maps[name]))
        src_fds = {name: os.open(os.path.join(src, name), os.O_RDONLY) for name, _, _ in spans}

        def read_piece(piece):
            name, off, m = piece
            got = os.preadv(src_fds[name], [memoryview(maps[name])[off:off + m]], off)
            if got != m:
                raise RuntimeError(f"short read {name}@{off}: {got}/{m}")
            return m

        def read_range(lo, hi):
            with ThreadPoolExecutor(4) as pool:
                return sum(pool.map(read_piece, _split(_pieces(spans, lo, hi), READ)))

        libc = ctypes.CDLL("libc.so.6", use_errno=True)

        def setup_nixl():
            jobs = [(addrs[nm] + off, m) for nm, off, m in _split([(nm, 0, sz) for nm, _, sz in spans], 1 << 30)]
            with ThreadPoolExecutor(16) as pool:
                list(pool.map(lambda j: libc.madvise(ctypes.c_void_p(j[0]), ctypes.c_size_t(j[1]), MADV_POPULATE_WRITE), jobs))
            agent = nixl_agent(f"mx-striped-{uuid.uuid4().hex[:12]}", nixl_agent_config(backends=backends))
            # An EFA rail cannot register the whole staging area for large models (fi_mr_reg ENOMEM at 127 GB),
            # so only the slice this pod serves stays registered; incoming slices register per transfer.
            own = [(addrs[nm] + off, m, 0, "") for nm, off, m in _pieces(spans, lo, hi)] if index is not None else []
            reg = agent.register_memory(own, mem_type="DRAM", backends=backends) if own else None
            return agent, reg

        token = uuid.uuid4().hex
        index = self._claim(ctx, n, token)
        lo, hi = (index * total // n, (index + 1) * total // n) if index is not None else (0, 0)
        nixl_future = ThreadPoolExecutor(1).submit(setup_nixl)
        t1 = time.monotonic()
        read_range(lo, hi)
        own_read = time.monotonic() - t1
        logger.info(f"[striped] slice {index}/{n}: read {(hi - lo) / 1e9:.2f} GB in {own_read:.1f} s")
        # Reading a missing slice ourselves costs about one slice read, so waiting is cheaper until then.
        straggler = max(straggler, own_read)
        agent, reg = nixl_future.result()

        published = None
        if index is not None:
            identity = self._slice_identity(ctx, n, index)
            worker = p2p_pb2.WorkerMetadata(
                worker_rank=0, nixl_metadata=agent.get_agent_metadata(), agent_name=agent.name,
                status=p2p_pb2.SOURCE_STATUS_READY)
            for nm, off, m in _pieces(spans, lo, hi):
                worker.tensors.append(p2p_pb2.TensorDescriptor(
                    name=f"{nm}@{off}", addr=addrs[nm] + off, size=m, device_id=0, dtype="uint8",
                    mem_type=p2p_pb2.TENSOR_MEMORY_TYPE_DRAM))
            worker_id = uuid.uuid4().hex
            source_id = ctx.mx_client.publish_metadata(identity, worker, worker_id)
            ctx.mx_client.update_status(source_id, worker_id, 0, p2p_pb2.SOURCE_STATUS_READY)
            published = (source_id, worker_id)

        stats = {"rdma": 0, "storage": [], "errors": 0}
        window = _env_int("MX_STRIPED_RECV_WINDOW_MB", "4096") << 20
        lock, nixl_lock = threading.Lock(), threading.Lock()
        recv_slots = threading.Semaphore(_env_int("MX_STRIPED_RECV_WINDOWS", "4"))
        waited_since = time.monotonic()

        def fetch(j):
            jlo, jhi = j * total // n, (j + 1) * total // n
            identity = self._slice_identity(ctx, n, j)
            while True:
                try:
                    refs = ctx.mx_client.list_sources(identity, p2p_pb2.SOURCE_STATUS_READY, strict=True).instances
                except Exception:
                    refs = []
                if refs:
                    break
                # A slice whose owner has not started yet looks the same as one whose owner died, so
                # never take its lease: wait out the window, then read it from storage.
                if time.monotonic() - waited_since > straggler:
                    with lock:
                        stats["storage"].append(j)
                    return read_range(jlo, jhi)
                time.sleep(0.5)
            try:
                meta = ctx.mx_client.get_metadata(refs[0].mx_source_id, refs[0].worker_id).worker
                with nixl_lock:
                    remote = agent.add_remote_agent(meta.nixl_metadata)
                pairs = []
                for t in meta.tensors:
                    nm, off = t.name.rsplit("@", 1)
                    off = int(off)
                    for _, o2, m in _split([(nm, off, t.size)], window):
                        pairs.append((t.addr + (o2 - off), nm, o2, m))
                total_bytes = 0
                for raddr, nm, o2, m in pairs:
                    with recv_slots:
                        parts = list(_split([(nm, o2, m)], XFER))
                        with nixl_lock:
                            dst = agent.register_memory([(addrs[nm] + o2, m, 0, "")], mem_type="DRAM", backends=backends)
                            rside = agent.prep_xfer_dlist(agent_name=remote, mem_type="DRAM", backends=backends,
                                                          xfer_list=[(raddr + (p - o2), q, 0) for _, p, q in parts])
                            lside = agent.prep_xfer_dlist(agent_name="", mem_type="DRAM", backends=backends,
                                                          xfer_list=[(addrs[nm] + p, q, 0) for _, p, q in parts])
                            idx = list(range(len(parts)))
                            handle = agent.make_prepped_xfer(operation="READ", local_xfer_side=lside, local_indices=idx,
                                                             remote_xfer_side=rside, remote_indices=idx, backends=backends)
                            agent.transfer(handle)
                        try:
                            while True:
                                state = agent.check_xfer_state(handle)
                                if state == "DONE":
                                    break
                                if state == "ERR":
                                    raise RuntimeError("NIXL transfer error")
                                time.sleep(0.005)
                        finally:
                            with nixl_lock:
                                agent.release_xfer_handle(handle)
                                agent.deregister_memory(dst)
                    total_bytes += m
                with lock:
                    stats["rdma"] += 1
                return total_bytes
            except Exception as exc:
                logger.warning(f"[striped] slice {j} RDMA failed ({exc}); reading it from storage")
                with lock:
                    stats["errors"] += 1
                    stats["storage"].append(j)
                return read_range(jlo, jhi)

        t2 = time.monotonic()
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(fetch, [j for j in range(n) if j != index]))
        logger.info(
            f"[striped] exchange done in {time.monotonic() - t2:.1f} s: {stats['rdma']} slices over RDMA, "
            f"{len(stats['storage'])} from storage {sorted(stats['storage'])[:16]}, {stats['errors']} RDMA errors")
        for nm, _, _ in spans:
            header_len = struct.unpack("<Q", maps[nm][:8])[0]
            json.loads(bytes(maps[nm][8:8 + header_len]))
        for fd in src_fds.values():
            os.close(fd)
        logger.info(f"[striped] staged {total / 1e9:.1f} GB in {time.monotonic() - t0:.1f} s")
        open(os.path.join(staging, ".complete"), "w").close()

        serve = _env_float("MX_STRIPED_SERVE_SECS", "180")

        def retire():
            time.sleep(serve)
            end = time.monotonic() + 1800
            while time.monotonic() < end and sum(
                    os.path.exists(os.path.join(staging, f".loaded-{r}")) for r in range(tp)) < tp:
                time.sleep(1)
            try:
                if published:
                    ctx.mx_client.update_status(published[0], published[1], 0, p2p_pb2.SOURCE_STATUS_STALE)
                if reg is not None:
                    agent.deregister_memory(reg)
            except Exception as exc:
                logger.warning(f"[striped] retire failed: {exc}")
            shutil.rmtree(staging, ignore_errors=True)

        threading.Thread(target=retire, name="mx-striped-retire", daemon=True).start()


def register_plugin():
    return StripedStrategy
