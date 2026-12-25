from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from biomedical_time_series_agent.contrastive_pretraining import (
    ECG_LEAD_COUNT,
    ECGPretrainingConfig,
    ECGPretrainingDataError,
    ECGW2VCMSCPretrainingModel,
    prepare_contrastive_positive_pair,
    pretraining_train_step,
)
from biomedical_time_series_agent.ecg_signal_reader import read_ecg_record

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATASET_ROOT = (
    PROJECT_ROOT / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)

DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "artifacts" / "ecg_pretraining.pt"


@dataclass(frozen=True, slots=True)
class ECGPretrainingRunConfig:
    """Runtime configuration for CPU-based PTB-XL pretraining."""

    dataset_root: Path | str = DEFAULT_DATASET_ROOT
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH

    epochs: int = 1
    batch_size: int = 2

    learning_rate: float = 1e-4
    weight_decay: float = 0.01

    seed: int = 42
    max_records: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_root", Path(self.dataset_root))
        object.__setattr__(self, "checkpoint_path", Path(self.checkpoint_path))

        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int):
            raise ValueError("epochs must be an integer.")

        if self.epochs < 1:
            raise ValueError("epochs must be at least 1.")

        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise ValueError("batch_size must be an integer.")

        if self.batch_size < 2:
            raise ValueError("batch_size must be at least 2.")

        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")

        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative.")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer.")

        if self.seed < 0:
            raise ValueError("seed must be non-negative.")

        if self.max_records is not None:
            if isinstance(self.max_records, bool) or not isinstance(
                self.max_records, int
            ):
                raise ValueError("max_records must be an integer or None.")

            if self.max_records < 2:
                raise ValueError("max_records must be at least 2.")


def discover_ptbxl_records(
    dataset_root: Path | str,
    *,
    max_records: int | None = None,
) -> tuple[Path, ...]:
    """Discover PTB-XL WFDB records from the records500 directory."""

    root = Path(dataset_root)
    records_directory = root / "records500"

    if not root.is_dir():
        raise FileNotFoundError(f"PTB-XL dataset directory not found: {root}")

    if not records_directory.is_dir():
        raise FileNotFoundError(
            f"PTB-XL records500 directory not found: {records_directory}"
        )

    if max_records is not None:
        if isinstance(max_records, bool) or not isinstance(max_records, int):
            raise ValueError("max_records must be an integer or None.")

        if max_records < 2:
            raise ValueError("At least two records are required.")

    header_files = sorted(records_directory.rglob("*.hea"))

    if not header_files:
        raise FileNotFoundError(
            f"No WFDB header files found under: {records_directory}"
        )

    record_paths = tuple(header.with_suffix("") for header in header_files)

    if max_records is not None:
        record_paths = record_paths[:max_records]

    if len(record_paths) < 2:
        raise ECGPretrainingDataError(
            "At least two PTB-XL records are required for contrastive learning."
        )

    return record_paths


def _load_positive_pair(
    record_path: Path,
    *,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one real ECG record and create its CMSC/RLM positive pair."""

    try:
        ecg = read_ecg_record(record_path)

        if len(ecg.lead_names) != ECG_LEAD_COUNT:
            raise ECGPretrainingDataError(
                f"Expected {ECG_LEAD_COUNT} ECG leads; "
                f"received {len(ecg.lead_names)} in {record_path}."
            )

        pair = prepare_contrastive_positive_pair(
            signal=ecg.signal,
            sampling_frequency_hz=ecg.sampling_frequency,
            rng=rng,
        )

        return pair.first_segment, pair.second_segment

    except Exception as exc:
        raise RuntimeError(
            f"Failed to prepare ECG pretraining record: {record_path}"
        ) from exc


def _build_tensor_batch(
    record_paths: list[Path],
    *,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build aligned first/second segment batches from distinct records."""

    if len(record_paths) < 2:
        raise ECGPretrainingDataError(
            "A contrastive batch requires at least two ECG records."
        )

    pairs = [_load_positive_pair(record_path, rng=rng) for record_path in record_paths]

    first_batch = np.stack([pair[0] for pair in pairs], axis=0)
    second_batch = np.stack([pair[1] for pair in pairs], axis=0)

    first_tensor = torch.from_numpy(first_batch).to(
        device="cpu",
        dtype=torch.float32,
    )

    second_tensor = torch.from_numpy(second_batch).to(
        device="cpu",
        dtype=torch.float32,
    )

    return first_tensor, second_tensor


def _create_record_batches(
    record_paths: tuple[Path, ...],
    *,
    batch_size: int,
) -> list[list[Path]]:
    """Create batches without leaving a final single-record batch."""

    batches = [
        list(record_paths[start : start + batch_size])
        for start in range(0, len(record_paths), batch_size)
    ]

    if len(batches) > 1 and len(batches[-1]) == 1:
        final_record = batches.pop()
        batches[-1].extend(final_record)

    return batches


def _save_checkpoint(
    *,
    checkpoint_path: Path,
    model: ECGW2VCMSCPretrainingModel,
    optimizer: torch.optim.Optimizer,
    model_config: ECGPretrainingConfig,
    run_config: ECGPretrainingRunConfig,
    epoch: int,
    global_step: int,
    metrics: dict[str, float],
    records_selected: int,
) -> None:
    """Save a checkpoint atomically after a completed epoch."""

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = checkpoint_path.with_name(f".{checkpoint_path.name}.tmp")

    checkpoint = {
        "format_version": 1,
        "epoch": epoch,
        "global_step": global_step,
        "records_selected": records_selected,
        "model_config": asdict(model_config),
        "run_config": {
            "epochs": run_config.epochs,
            "batch_size": run_config.batch_size,
            "learning_rate": run_config.learning_rate,
            "weight_decay": run_config.weight_decay,
            "seed": run_config.seed,
            "max_records": run_config.max_records,
        },
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }

    try:
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(checkpoint_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def run_pretraining(
    run_config: ECGPretrainingRunConfig,
    *,
    model_config: ECGPretrainingConfig | None = None,
) -> list[dict[str, float]]:
    """Run bounded or full PTB-XL CMSC/RLM pretraining on CPU."""

    if not isinstance(run_config, ECGPretrainingRunConfig):
        raise TypeError("run_config must be an ECGPretrainingRunConfig.")

    torch.manual_seed(run_config.seed)
    rng = np.random.default_rng(run_config.seed)

    selected_model_config = model_config or ECGPretrainingConfig()

    record_paths = discover_ptbxl_records(
        run_config.dataset_root,
        max_records=run_config.max_records,
    )

    print(f"PTB-XL records selected: {len(record_paths)}")
    print("Training device: CPU")
    print(f"Batch size: {run_config.batch_size}")
    print(f"Epochs: {run_config.epochs}")

    model = ECGW2VCMSCPretrainingModel(selected_model_config).cpu()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=run_config.learning_rate,
        weight_decay=run_config.weight_decay,
    )

    checkpoint_path = Path(run_config.checkpoint_path)

    history: list[dict[str, float]] = []
    global_step = 0

    for epoch_index in range(run_config.epochs):
        model.train()

        shuffled_indices = rng.permutation(len(record_paths))
        shuffled_records = tuple(record_paths[int(index)] for index in shuffled_indices)

        batches = _create_record_batches(
            shuffled_records,
            batch_size=run_config.batch_size,
        )

        metric_totals: dict[str, float] = {}
        records_seen = 0

        for record_batch in batches:
            first_tensor, second_tensor = _build_tensor_batch(
                record_batch,
                rng=rng,
            )

            metrics = pretraining_train_step(
                model=model,
                optimizer=optimizer,
                first_segments=first_tensor,
                second_segments=second_tensor,
                update_step=global_step,
            )

            for metric_name, metric_value in metrics.items():
                metric_totals[metric_name] = (
                    metric_totals.get(metric_name, 0.0) + metric_value
                )

            records_seen += len(record_batch)
            global_step += 1

        if not batches:
            raise ECGPretrainingDataError("No valid training batches were produced.")

        epoch_metrics = {
            metric_name: total / len(batches)
            for metric_name, total in metric_totals.items()
        }

        epoch_metrics["epoch"] = float(epoch_index + 1)
        epoch_metrics["records_seen"] = float(records_seen)
        epoch_metrics["global_step"] = float(global_step)

        if not all(math.isfinite(value) for value in epoch_metrics.values()):
            raise ECGPretrainingDataError("Non-finite epoch metrics detected.")

        _save_checkpoint(
            checkpoint_path=checkpoint_path,
            model=model,
            optimizer=optimizer,
            model_config=selected_model_config,
            run_config=run_config,
            epoch=epoch_index + 1,
            global_step=global_step,
            metrics=epoch_metrics,
            records_selected=len(record_paths),
        )

        history.append(epoch_metrics)

        print(
            f"Epoch {epoch_index + 1}/{run_config.epochs} | "
            f"Loss: {epoch_metrics['loss']:.6f} | "
            f"Local: {epoch_metrics['local_loss']:.6f} | "
            f"Global: {epoch_metrics['global_loss']:.6f} | "
            f"Records: {records_seen} | "
            f"Steps: {global_step}"
        )

    print(f"Checkpoint saved: {checkpoint_path}")

    return history


def _build_smoke_model_config() -> ECGPretrainingConfig:
    """Return a small diagnostic model for pipeline integration checks only."""

    return ECGPretrainingConfig(
        feature_channels=32,
        convolution_blocks=4,
        transformer_dimension=96,
        transformer_layers=2,
        attention_heads=4,
        feedforward_dimension=192,
        positional_kernel_size=16,
        positional_groups=4,
        mask_probability=0.065,
        mask_span=10,
        quantizer_groups=2,
        codes_per_group=16,
        quantizer_dimension=32,
        dropout=0.1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run local CPU-based PTB-XL ECG pretraining."
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
    )

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--smoke-profile",
        action="store_true",
        help=(
            "Use a small diagnostic model for pipeline integration checks. "
            "This is not the full pretraining model."
        ),
    )

    args = parser.parse_args()

    run_config = ECGPretrainingRunConfig(
        dataset_root=args.dataset_root,
        checkpoint_path=args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        max_records=args.max_records,
    )

    selected_model_config = _build_smoke_model_config() if args.smoke_profile else None

    run_pretraining(
        run_config,
        model_config=selected_model_config,
    )


if __name__ == "__main__":
    main()
