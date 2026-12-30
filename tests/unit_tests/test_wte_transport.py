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

"""Unit tests for the upstream vLLM WTE integration."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo
from vllm.distributed.weight_transfer.m2n_trainer import M2NTrainerInitInfo
from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo

from rlinf.workers.rollout.vllm.wte import (
    FSDPWeightSource,
    MultiHTTPWeightSyncClient,
    WteWeightSyncer,
)


@dataclass
class _FakePlacement:
    actor_world_size: int = 4
    rollout_world_size: int = 3
    rollout_tp_size: int = 1
    rollout_num_model_instances: int = 3
    rollout_gpus_per_process: int = 1
    is_disaggregated: bool = True

    def rollout_model_instance_entry_process_rank(self, instance: int) -> int:
        return instance


class _FakeProxy:
    def __init__(self, urls: list[str], group_name: str = "rollout") -> None:
        self._urls = {f"{group_name}:{i}": u for i, u in enumerate(urls)}

    def get_http_endpoint(self, name: str) -> str | None:
        return self._urls.get(name)


def test_fsdp_weight_source_metadata_iter_full_and_iter_local() -> None:
    sd = {
        "model.language_model.layers.0.weight": torch.ones((2, 3), dtype=torch.float32),
        "visual.patch.weight": torch.full((2, 2), 2.0, dtype=torch.float32),
        "model.layers.0._extra_state": torch.zeros(1),
    }
    src = FSDPWeightSource(
        sd,
        list(sd.keys()),
        rank=0,
        device=torch.device("cpu"),
        bucket_size=1024,
        sync_dtype=torch.bfloat16,
        owners_override={"visual.patch.weight": (1,)},
    )
    metas = src.metadata
    assert [m.name for m in metas] == ["model.layers.0.weight", "visual.patch.weight"]
    assert all(m.dtype == torch.bfloat16 for m in metas)
    assert (metas[0].owners, metas[1].owners) == (None, (1,))

    full_items = list(src.iter_full())
    local_items = list(src.iter_local())
    assert [n for n, _ in full_items] == ["model.layers.0.weight"]
    assert [n for n, _ in local_items] == ["model.layers.0.weight"]
    assert torch.equal(local_items[0][1], torch.ones((2, 3), dtype=torch.bfloat16))


def test_fsdp_weight_source_discard_non_sender() -> None:
    src = FSDPWeightSource(
        {"a": torch.ones(4, dtype=torch.bfloat16)},
        ["a"],
        rank=1,
        device=torch.device("cpu"),
        bucket_size=1024,
        discard_non_sender=True,
        is_sender=False,
    )
    assert list(src.iter_full()) == []


def test_multi_http_client_offsets_version_and_baseline() -> None:
    client = MultiHTTPWeightSyncClient(
        ["http://h0:8000/", "http://h1:8001", "http://h2:8002"],
        workers_per_server=2,
    )
    calls: list[tuple[int, str, dict | None]] = []
    resp: dict[str, object] = {"match": True}

    def fake_post(idx: int, path: str, payload: dict | None = None):
        calls.append((idx, path, payload))
        return resp

    client._post_one = fake_post  # type: ignore[method-assign]
    try:
        client.init_weight_transfer_engine({"rank_offset": 1, "world_size": 7})
        assert [p["init_info"]["rank_offset"] for _, _, p in calls] == [1, 3, 5]
        calls.clear()

        client.init_weight_transfer_engine(
            {"rank_offset": 4, "world_size": 10, "dst_mesh_dims": [3, 2]}
        )
        m2n_infos = [p["init_info"] for _, _, p in calls]
        assert [info["rank_offset"] for info in m2n_infos] == [4, 4, 4]
        assert [info["worker_rank_offset"] for info in m2n_infos] == [4, 6, 8]
        calls.clear()

        client.set_next_version(42)
        client.finish_weight_update()
        assert [p for _, _, p in calls] == [{"weight_version": "42"}] * 3

        resp = {"match": False, "mismatches": ["w"]}
        with pytest.raises(RuntimeError, match="1 weights differ"):
            client.finish_weight_update(baseline={"w": "abc"})
    finally:
        client.close()


@pytest.mark.parametrize(
    ("backend", "is_disagg", "tp", "n_inst", "wps", "expected_cls"),
    [
        ("ipc", False, 1, 4, 1, IPCTrainerInitInfo),
        ("nccl", True, 1, 3, 1, NCCLTrainerInitInfo),
        ("nccl_m2n", True, 4, 1, 4, M2NTrainerInitInfo),
    ],
)
def test_wte_weight_syncer_backend_routing(
    backend: str, is_disagg: bool, tp: int, n_inst: int, wps: int, expected_cls: type
) -> None:
    urls = [f"http://127.0.0.1:{18000 + i}" for i in range(n_inst)]
    placement = _FakePlacement(4, n_inst * wps, tp, n_inst, wps, is_disagg)
    fake_engine = MagicMock()
    captured: dict[str, object] = {}

    def fake_trainer_init(init_info, *, client, source):
        captured["init_info"] = init_info
        return fake_engine

    with (
        patch(
            "rlinf.workers.rollout.vllm.wte.fsdp.ConnectionManager.get_proxy",
            return_value=_FakeProxy(urls),
        ),
        patch("rlinf.workers.rollout.vllm.wte.fsdp.Worker.torch_device_type", "cpu"),
        patch(
            "rlinf.workers.rollout.vllm.wte.fsdp.WeightTransferTrainerFactory.trainer_init",
            side_effect=fake_trainer_init,
        ),
    ):
        syncer = WteWeightSyncer(
            "rollout",
            placement,  # type: ignore[arg-type]
            rank=0,
            device=0,
            bucket_size=4096,
            sync_precision="bf16",
            param_names=["w"],
            backend=backend,
        )
        sd = {"w": torch.ones(4, dtype=torch.bfloat16)}
        syncer.sync(sd, version=1)
        info = captured["init_info"]
        assert isinstance(info, expected_cls)
        if backend == "nccl_m2n":
            assert fake_engine.send_weights.call_count == 0
            assert (info.dst_mesh_dims, info.world_size) == ((1, 4), 8)
            syncer.sync(sd, version=2)
            assert fake_engine.send_weights.call_count == 1
        elif backend == "nccl":
            assert (info.world_size, info.use_load_plan) == (1 + n_inst * wps, True)
            assert fake_engine.send_weights.call_count == 1
        else:
            assert (info.packed, fake_engine.send_weights.call_count) == (True, 1)

        syncer._client.shutdown_weight_transfer_engine = MagicMock()  # type: ignore[method-assign]
        syncer.close()
        syncer._client.shutdown_weight_transfer_engine.assert_called_once()
        fake_engine.shutdown.assert_called_once()


def test_validate_session_config_rejects_invalid_wte_backend() -> None:
    from omegaconf import OmegaConf

    from rlinf.workers.rollout.vllm.agentic_adapter import VLLMSessionBackend

    cfg = OmegaConf.create(
        {
            "rollout": {
                "vllm": {
                    "backend_type": "server",
                    "weight_transfer_backend": "invalid_backend",
                }
            },
            "actor": {"training_backend": "fsdp"},
        }
    )
    with pytest.raises(ValueError, match="weight_transfer_backend"):
        VLLMSessionBackend.validate_session_config(cfg, placement_factory=lambda: None)
