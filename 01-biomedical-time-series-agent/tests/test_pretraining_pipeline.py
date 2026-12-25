from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from biomedical_time_series_agent import pretraining_pipeline
from biomedical_time_series_agent.contrastive_pretraining import (
    ECGPretrainingConfig,
)


def test_discover_ptbxl_records_returns_sorted_extensionless_paths(
    tmp_path: Path,
) -> None:
    records_directory = tmp_path / "records500" / "00000"
    records_directory.mkdir(parents=True)

    for record_name in ("00003", "00001", "00002"):
        (records_directory / f"{record_name}.hea").write_text(
            "",
            encoding="utf-8",
        )

    records = pretraining_pipeline.discover_ptbxl_records(
        tmp_path,
        max_records=2,
    )

    assert [record.name for record in records] == ["00001", "00002"]
    assert all(record.suffix == "" for record in records)


def test_discover_ptbxl_records_rejects_missing_dataset(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="dataset directory"):
        pretraining_pipeline.discover_ptbxl_records(
            tmp_path / "missing",
        )


def test_create_record_batches_preserves_every_record() -> None:
    records = tuple(Path(f"record_{index}") for index in range(5))

    batches = pretraining_pipeline._create_record_batches(
        records,
        batch_size=2,
    )

    flattened = [record for batch in batches for record in batch]

    assert flattened == list(records)
    assert all(len(batch) >= 2 for batch in batches)
    assert [len(batch) for batch in batches] == [2, 3]


def test_build_tensor_batch_preserves_positive_pair_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load_positive_pair(
        record_path: Path,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        del rng

        value = float(record_path.name.split("_")[-1])

        first = np.full((2500, 12), value, dtype=np.float32)
        second = np.full((2500, 12), value + 10, dtype=np.float32)

        return first, second

    monkeypatch.setattr(
        pretraining_pipeline,
        "_load_positive_pair",
        fake_load_positive_pair,
    )

    records = [
        Path("record_1"),
        Path("record_2"),
    ]

    first, second = pretraining_pipeline._build_tensor_batch(
        records,
        rng=np.random.default_rng(42),
    )

    assert first.shape == (2, 2500, 12)
    assert second.shape == first.shape

    assert first.dtype == torch.float32
    assert second.dtype == torch.float32

    assert first.device.type == "cpu"
    assert second.device.type == "cpu"

    assert first[:, 0, 0].tolist() == [1.0, 2.0]
    assert second[:, 0, 0].tolist() == [11.0, 12.0]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 1}, "batch_size"),
        ({"max_records": 1}, "max_records"),
        ({"learning_rate": float("nan")}, "learning_rate"),
        ({"weight_decay": -1.0}, "weight_decay"),
    ],
)
def test_run_config_rejects_invalid_values(
    tmp_path: Path,
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        pretraining_pipeline.ECGPretrainingRunConfig(
            dataset_root=tmp_path,
            checkpoint_path=tmp_path / "checkpoint.pt",
            **overrides,
        )


def test_run_pretraining_saves_loadable_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = (
        Path("record_1"),
        Path("record_2"),
    )

    monkeypatch.setattr(
        pretraining_pipeline,
        "discover_ptbxl_records",
        lambda dataset_root, *, max_records=None: records,
    )

    monkeypatch.setattr(
        pretraining_pipeline,
        "ECGW2VCMSCPretrainingModel",
        lambda config: nn.Linear(1, 1),
    )

    def fake_build_tensor_batch(
        record_batch: list[Path],
        *,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del rng

        batch_size = len(record_batch)

        first = torch.zeros(batch_size, 2500, 12)
        second = torch.ones(batch_size, 2500, 12)

        return first, second

    monkeypatch.setattr(
        pretraining_pipeline,
        "_build_tensor_batch",
        fake_build_tensor_batch,
    )

    train_steps: list[int] = []

    def fake_train_step(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        first_segments: torch.Tensor,
        second_segments: torch.Tensor,
        *,
        update_step: int,
    ) -> dict[str, float]:
        del model, optimizer

        assert first_segments.shape == second_segments.shape
        train_steps.append(update_step)

        return {
            "loss": 3.0,
            "local_loss": 2.0,
            "global_loss": 1.0,
            "masked_token_count": 10.0,
            "batch_size": 2.0,
            "quantizer_temperature": 2.0,
        }

    monkeypatch.setattr(
        pretraining_pipeline,
        "pretraining_train_step",
        fake_train_step,
    )

    checkpoint_path = tmp_path / "checkpoint.pt"

    run_config = pretraining_pipeline.ECGPretrainingRunConfig(
        dataset_root=tmp_path,
        checkpoint_path=checkpoint_path,
        epochs=1,
        batch_size=2,
        seed=42,
        max_records=2,
    )

    history = pretraining_pipeline.run_pretraining(
        run_config,
        model_config=ECGPretrainingConfig(),
    )

    assert len(history) == 1
    assert train_steps == [0]
    assert checkpoint_path.is_file()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["format_version"] == 1
    assert checkpoint["epoch"] == 1
    assert checkpoint["global_step"] == 1
    assert checkpoint["records_selected"] == 2

    assert checkpoint["metrics"]["loss"] == 3.0
    assert checkpoint["metrics"]["records_seen"] == 2.0
