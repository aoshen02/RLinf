# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unified vLLM Weight Transfer Engine (WTE) adapter for FSDP actors.

Delegates transport (``ipc``, ``nccl`` with packed + ``use_load_plan``, and
``nccl_m2n`` zero-gather resharding) directly to upstream vLLM's
``WeightTransferTrainerFactory`` while reusing RLinf's batched FSDP2 gather
inside ``FSDPWeightSource.iter_full()``.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from typing import TYPE_CHECKING, Any

import requests
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from vllm.distributed.weight_transfer.base import (
    ParamMeta,
    Replicate,
    Shard,
    WeightSource,
    WeightTransferUpdatePayload,
    _dtensor_layout,
    _is_member,
)
from vllm.distributed.weight_transfer.clients import _json_safe_update_payload
from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo
from vllm.distributed.weight_transfer.m2n_trainer import M2NTrainerInitInfo
from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo

from rlinf.hybrid_engines.weight_syncer.bucket_syncer import iter_named_tensor_buckets
from rlinf.scheduler import Worker, WorkerAddress
from rlinf.scheduler.manager import ConnectionManager
from rlinf.utils.precision import torch_dtype_from_precision

if TYPE_CHECKING:
    from rlinf.utils.placement import ModelParallelComponentPlacement


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


def _get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class MultiHTTPWeightSyncClient:
    """Structural ``VLLMWeightSyncClient`` fanning out to 1..N vLLM HTTP servers."""

    def __init__(
        self,
        urls: list[str],
        *,
        workers_per_server: int = 1,
        timeout: float = 300.0,
    ) -> None:
        if not urls:
            raise ValueError("Expected at least one vLLM server URL")
        self.urls = [u.rstrip("/") for u in urls]
        self.workers_per_server = workers_per_server
        self.timeout = timeout
        self._next_version: str | None = None
        self._sessions = [requests.Session() for _ in self.urls]
        for sess in self._sessions:
            sess.trust_env = False
        self._pool = (
            ThreadPoolExecutor(max_workers=len(self.urls))
            if len(self.urls) > 1
            else None
        )

    def set_next_version(self, version: int | str | None) -> None:
        self._next_version = None if version is None else str(version)

    def _post_one(
        self, idx: int, path: str, payload: dict[str, Any] | None = None
    ) -> Any:
        resp = self._sessions[idx].post(
            f"{self.urls[idx]}/{path}", json=payload, timeout=self.timeout
        )
        resp.raise_for_status()
        return resp.json()

    def _post_all(
        self, path: str, payloads: list[dict[str, Any] | None]
    ) -> list[Any]:
        if self._pool is None:
            return [self._post_one(0, path, payloads[0])]
        futs = [
            self._pool.submit(self._post_one, i, path, payloads[i])
            for i in range(len(self.urls))
        ]
        return [f.result() for f in futs]

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        payloads: list[dict[str, Any]] = []
        base_offset = init_info.get("rank_offset")
        is_m2n = "dst_mesh_dims" in init_info
        for idx in range(len(self.urls)):
            info = dict(init_info)
            if base_offset is not None and len(self.urls) > 1:
                if is_m2n:
                    info["worker_rank_offset"] = (
                        int(base_offset) + idx * self.workers_per_server
                    )
                else:
                    info["rank_offset"] = (
                        int(base_offset) + idx * self.workers_per_server
                    )
            payloads.append({"init_info": info})
        self._post_all("init_weight_transfer_engine", payloads)

    def shutdown_weight_transfer_engine(self) -> None:
        self._post_all("shutdown_weight_transfer_engine", [None] * len(self.urls))

    def start_weight_update(self) -> None:
        self._post_all("start_weight_update", [None] * len(self.urls))

    def update_weights(self, update_info: WeightTransferUpdatePayload) -> None:
        safe = {"update_info": _json_safe_update_payload(update_info)}
        self._post_all("update_weights", [safe] * len(self.urls))

    def finish_weight_update(
        self,
        weight_version: str | None = None,
        baseline: dict[str, str] | None = None,
    ) -> None:
        ver = weight_version if weight_version is not None else self._next_version
        body: dict[str, Any] = {}
        if ver is not None:
            body["weight_version"] = ver
        if baseline is not None:
            body["baseline"] = baseline
        results = self._post_all("finish_weight_update", [body or None] * len(self.urls))
        if baseline is not None:
            for url, result in zip(self.urls, results):
                if not result.get("match", True):
                    mismatches = result.get("mismatches", [])
                    raise RuntimeError(
                        f"{len(mismatches)} weights differ from baseline on {url}: "
                        f"{mismatches[:5]}"
                    )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
        for sess in self._sessions:
            sess.close()


class FSDPWeightSource(WeightSource):
    """RLinf ``WeightSource`` combining batched FSDP2 gathers with zero-gather M2N."""

    def __init__(
        self,
        state_dict: dict[str, torch.Tensor | DTensor],
        param_names: list[str],
        *,
        rank: int,
        device: torch.device,
        bucket_size: int,
        sync_dtype: torch.dtype | None = None,
        discard_non_sender: bool = False,
        is_sender: bool = True,
        owners_override: dict[str, tuple[int, ...]] | None = None,
    ) -> None:
        self._state_dict = state_dict
        self._rank = rank
        self._device = device
        self._bucket_size = bucket_size
        self._sync_dtype = sync_dtype
        self._discard_non_sender = discard_non_sender
        self._is_sender = is_sender
        self._owners_override = owners_override or {}
        has_visual = any("visual." in k for k in param_names if k in state_dict)
        self._key_pairs: list[tuple[str, str]] = []
        for raw_name in sorted(param_names):
            if "_extra_state" in raw_name or raw_name not in state_dict:
                continue
            wire_name = (
                "model." + raw_name[len("model.language_model.") :]
                if has_visual and raw_name.startswith("model.language_model.")
                else raw_name
            )
            self._key_pairs.append((raw_name, wire_name))

    def bind(self, state_dict: dict[str, torch.Tensor | DTensor]) -> None:
        self._state_dict = state_dict

    def _wire_dtype(self, dtype: torch.dtype) -> torch.dtype:
        if self._sync_dtype is not None and dtype.is_floating_point:
            return self._sync_dtype
        return dtype

    @cached_property
    def metadata(self) -> list[ParamMeta]:
        metas: list[ParamMeta] = []
        for raw_name, wire_name in self._key_pairs:
            p = self._state_dict[raw_name]
            dtype = self._wire_dtype(p.dtype)
            if wire_name in self._owners_override:
                owners = self._owners_override[wire_name]
                metas.append(ParamMeta(wire_name, dtype, tuple(p.shape), owners=owners))
                continue
            layout = _dtensor_layout(p)
            if layout is None:
                metas.append(ParamMeta(wire_name, dtype, tuple(p.shape)))
            else:
                owners, mesh_shape, placements = layout
                metas.append(
                    ParamMeta(
                        wire_name,
                        dtype,
                        tuple(p.shape),
                        owners=owners,
                        mesh_shape=mesh_shape,
                        placements=placements,
                    )
                )
        return metas

    def _is_owned(self, raw_name: str, wire_name: str) -> bool:
        owners = self._owners_override.get(wire_name)
        if owners is not None:
            return self._rank in owners
        return _is_member(self._state_dict[raw_name])

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        # Reuse RLinf's batched FSDP2 all-gather (~22 ms vs ~95 ms per-tensor full_tensor).
        items = [
            (wire_name, self._state_dict[raw_name])
            for raw_name, wire_name in self._key_pairs
            if self._is_owned(raw_name, wire_name)
        ]
        if not items:
            return
        discard = self._discard_non_sender and not self._is_sender
        for bucket in iter_named_tensor_buckets(
            items,
            policy_step=0,
            version=0,
            bucket_size=self._bucket_size,
            bucket_device=self._device,
            dtype_resolver=lambda _, dt: self._wire_dtype(dt),
            discard_output=discard,
        ):
            if discard:
                continue
            bucket.pop("total_buckets", None)
            bucket.pop("syncer_policy_step", None)
            bucket.pop("syncer_version", None)
            yield from bucket.items()

    def iter_local(self) -> Iterator[tuple[str, torch.Tensor]]:
        # Zero-gather path for nccl_m2n: yield local FSDP shards directly.
        for raw_name, wire_name in self._key_pairs:
            if not self._is_owned(raw_name, wire_name):
                continue
            p = self._state_dict[raw_name]
            local = p.to_local() if isinstance(p, DTensor) else p
            target_dtype = self._wire_dtype(local.dtype)
            if local.dtype != target_dtype or local.device != self._device:
                local = local.to(device=self._device, dtype=target_dtype)
            yield wire_name, local


class WteWeightSyncer:
    """Thin FSDP weight syncer backed by upstream vLLM ``WeightTransferTrainerFactory``."""

    def __init__(
        self,
        group_name: str,
        placement: ModelParallelComponentPlacement,
        *,
        rank: int,
        device: int,
        bucket_size: int,
        sync_precision: int | str | None,
        param_names: list[str],
        backend: str | None = None,
        use_load_plan: bool = True,
        packed: bool = True,
    ) -> None:
        self._placement = placement
        self._rank = rank
        self._device = torch.device(Worker.torch_device_type, device)
        self._bucket_size = bucket_size
        self._sync_dtype = torch_dtype_from_precision(sync_precision)
        self._param_names = list(param_names)
        self._backend = backend or ("nccl" if placement.is_disaggregated else "ipc")
        self._use_load_plan = use_load_plan
        self._packed = packed
        self._engine: Any = None
        self._source: FSDPWeightSource | None = None

        manager = ConnectionManager.get_proxy()
        num_instances = placement.rollout_num_model_instances
        urls: list[str] = []
        for instance in range(num_instances):
            receiver = placement.rollout_model_instance_entry_process_rank(instance)
            name = WorkerAddress(group_name, receiver).get_name()
            url = manager.get_http_endpoint(name)
            if not url:
                raise RuntimeError(f"No vLLM endpoint registered for {name}")
            urls.append(url)
        self._urls = urls
        self._client = MultiHTTPWeightSyncClient(
            urls, workers_per_server=placement.rollout_gpus_per_process
        )

    def _ensure_initialized(
        self, state_dict: dict[str, torch.Tensor | DTensor]
    ) -> None:
        if self._engine is not None:
            return
        actor_world = self._placement.actor_world_size
        rollout_world = self._placement.rollout_world_size
        rollout_tp = self._placement.rollout_tp_size
        self._source = FSDPWeightSource(
            state_dict,
            self._param_names,
            rank=self._rank,
            device=self._device,
            bucket_size=self._bucket_size,
            sync_dtype=self._sync_dtype,
            discard_non_sender=(self._backend == "nccl"),
            is_sender=(self._rank == 0),
        )
        if self._backend == "ipc":
            init_info: Any = IPCTrainerInitInfo(
                rank=self._rank,
                packed=self._packed,
                packed_buffer_size_bytes=self._bucket_size,
            )
        else:
            addr_port = [_get_local_ip(), _find_free_port()] if self._rank == 0 else [None, None]
            if dist.is_initialized() and dist.get_world_size() > 1:
                dist.broadcast_object_list(addr_port, src=0)
            master_addr, master_port = str(addr_port[0]), int(addr_port[1])
            if self._backend == "nccl_m2n":
                dp_size = rollout_world // rollout_tp
                init_info = M2NTrainerInitInfo(
                    master_address=master_addr,
                    master_port=master_port,
                    world_size=actor_world + rollout_world,
                    num_trainer_ranks=actor_world,
                    dst_mesh_dims=(dp_size, rollout_tp),
                    rank=self._rank,
                )
            elif self._backend == "nccl":
                init_info = NCCLTrainerInitInfo(
                    master_address=master_addr,
                    master_port=master_port,
                    world_size=1 + rollout_world,
                    packed=self._packed,
                    packed_buffer_size_bytes=self._bucket_size,
                    use_load_plan=self._use_load_plan,
                    rank=self._rank,
                )
            else:
                raise ValueError(f"Unsupported WTE backend: {self._backend!r}")

        self._engine = WeightTransferTrainerFactory.trainer_init(
            init_info, client=self._client, source=self._source
        )

    def sync(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        version: int | None = None,
    ) -> None:
        """Stream one sharded FSDP checkpoint to vLLM via upstream WTE."""
        if version is None:
            raise ValueError("Expected the target rollout version")
        self._client.set_next_version(version)
        first_init = self._engine is None
        self._ensure_initialized(state_dict)
        assert self._source is not None and self._engine is not None
        if first_init and self._backend == "nccl_m2n":
            # M2NTrainerWeightTransferEngine.trainer_init runs the initial sync.
            return
        self._source.bind(state_dict)
        self._engine.send_weights()

    def close(self) -> None:
        """Release the upstream WTE engine and HTTP client."""
        try:
            if self._engine is not None:
                if self._rank == 0:
                    try:
                        self._client.shutdown_weight_transfer_engine()
                    except Exception:
                        pass
                self._engine.shutdown()
        finally:
            self._engine = None
            self._client.close()


# Suppress unused import lint if callers import Replicate/Shard from here.
__all__ = [
    "FSDPWeightSource",
    "MultiHTTPWeightSyncClient",
    "Replicate",
    "Shard",
    "WteWeightSyncer",
]
