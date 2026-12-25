from __future__ import annotations

import numpy as np
import pytest
import torch

from biomedical_time_series_agent.contrastive_pretraining import (
    SAMPLES_PER_SEGMENT,
    ECGPretrainingConfig,
    ECGPretrainingDataError,
    ECGW2VCMSCPretrainingModel,
    prepare_contrastive_positive_pair,
    pretraining_train_step,
)


@pytest.fixture
def valid_signal() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.normal(size=(5000, 12)).astype(np.float64)


@pytest.fixture
def small_config() -> ECGPretrainingConfig:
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


@pytest.fixture
def segment_batch() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(42)

    first = torch.randn(
        2,
        SAMPLES_PER_SEGMENT,
        12,
        generator=generator,
    )
    second = torch.randn(
        2,
        SAMPLES_PER_SEGMENT,
        12,
        generator=generator,
    )

    return first, second


def test_prepare_pair_creates_two_valid_segments(
    valid_signal: np.ndarray,
) -> None:
    pair = prepare_contrastive_positive_pair(
        valid_signal,
        500,
        rng=np.random.default_rng(7),
    )

    assert pair.first_segment.shape == (2500, 12)
    assert pair.second_segment.shape == (2500, 12)
    assert pair.sampling_frequency_hz == 500


def test_prepare_pair_does_not_modify_original_signal(
    valid_signal: np.ndarray,
) -> None:
    original = valid_signal.copy()

    prepare_contrastive_positive_pair(
        valid_signal,
        500,
        rng=np.random.default_rng(8),
    )

    np.testing.assert_array_equal(valid_signal, original)


def test_prepare_pair_masks_selected_leads_independently(
    valid_signal: np.ndarray,
) -> None:
    pair = prepare_contrastive_positive_pair(
        valid_signal,
        500,
        rng=np.random.default_rng(9),
    )

    for lead_index in pair.first_masked_lead_indices:
        assert np.all(pair.first_segment[:, lead_index] == 0.0)

    for lead_index in pair.second_masked_lead_indices:
        assert np.all(pair.second_segment[:, lead_index] == 0.0)

    assert len(set(pair.first_masked_lead_indices)) == len(
        pair.first_masked_lead_indices
    )
    assert len(set(pair.second_masked_lead_indices)) == len(
        pair.second_masked_lead_indices
    )

    assert all(0 <= index < 12 for index in pair.first_masked_lead_indices)
    assert all(0 <= index < 12 for index in pair.second_masked_lead_indices)


@pytest.mark.parametrize(
    "sampling_frequency",
    [100, 250, 1000, float("nan"), float("inf"), True],
)
def test_prepare_pair_rejects_invalid_sampling_frequency(
    valid_signal: np.ndarray,
    sampling_frequency: float,
) -> None:
    with pytest.raises(ECGPretrainingDataError):
        prepare_contrastive_positive_pair(
            valid_signal,
            sampling_frequency,
            rng=np.random.default_rng(10),
        )


@pytest.mark.parametrize(
    "invalid_signal",
    [
        np.zeros((5000, 11)),
        np.zeros((4999, 12)),
        np.zeros((5000,)),
    ],
)
def test_prepare_pair_rejects_invalid_signal_shape(
    invalid_signal: np.ndarray,
) -> None:
    with pytest.raises(ECGPretrainingDataError):
        prepare_contrastive_positive_pair(
            invalid_signal,
            500,
            rng=np.random.default_rng(11),
        )


def test_prepare_pair_rejects_non_finite_signal(
    valid_signal: np.ndarray,
) -> None:
    valid_signal[0, 0] = np.nan

    with pytest.raises(ECGPretrainingDataError):
        prepare_contrastive_positive_pair(
            valid_signal,
            500,
            rng=np.random.default_rng(12),
        )


def test_prepare_pair_rejects_invalid_rng(
    valid_signal: np.ndarray,
) -> None:
    with pytest.raises(ECGPretrainingDataError):
        prepare_contrastive_positive_pair(
            valid_signal,
            500,
            rng=42,  # type: ignore[arg-type]
        )


def test_config_temperature_schedule_respects_minimum() -> None:
    config = ECGPretrainingConfig()

    assert config.get_quantizer_temperature(0) == (config.quantizer_temperature_start)
    assert config.get_quantizer_temperature(10_000_000) == (
        config.quantizer_temperature_minimum
    )


def test_config_rejects_incompatible_transformer_dimensions() -> None:
    with pytest.raises(ValueError, match="divisible by attention heads"):
        ECGPretrainingConfig(
            transformer_dimension=100,
            attention_heads=12,
        )


def test_config_rejects_incompatible_quantizer_dimensions() -> None:
    with pytest.raises(ValueError, match="divisible by quantizer groups"):
        ECGPretrainingConfig(
            quantizer_dimension=31,
            quantizer_groups=2,
        )


def test_model_forward_returns_finite_losses(
    small_config: ECGPretrainingConfig,
    segment_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    torch.manual_seed(21)

    model = ECGW2VCMSCPretrainingModel(small_config).cpu()
    first, second = segment_batch

    output = model(first, second, update_step=0)

    assert output.loss.ndim == 0
    assert output.local_loss.ndim == 0
    assert output.global_loss.ndim == 0

    assert torch.isfinite(output.loss).item()
    assert torch.isfinite(output.local_loss).item()
    assert torch.isfinite(output.global_loss).item()

    assert output.loss.item() > 0
    assert output.local_loss.item() > 0
    assert output.global_loss.item() > 0

    assert output.masked_token_count > 0
    assert output.batch_size == 2
    assert output.quantizer_temperature == small_config.get_quantizer_temperature(0)

    assert next(model.parameters()).device.type == "cpu"


def test_model_backward_produces_finite_gradients(
    small_config: ECGPretrainingConfig,
    segment_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    torch.manual_seed(22)

    model = ECGW2VCMSCPretrainingModel(small_config).cpu()
    first, second = segment_batch

    output = model(first, second)
    output.loss.backward()

    gradients = [
        parameter.grad for parameter in model.parameters() if parameter.grad is not None
    ]

    assert gradients
    assert all(torch.isfinite(gradient).all().item() for gradient in gradients)


def test_train_step_updates_model_parameters(
    small_config: ECGPretrainingConfig,
    segment_batch: tuple[torch.Tensor, torch.Tensor],
) -> None:
    torch.manual_seed(23)

    model = ECGW2VCMSCPretrainingModel(small_config).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    first, second = segment_batch

    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]

    metrics = pretraining_train_step(
        model,
        optimizer,
        first,
        second,
        update_step=0,
    )

    parameters_updated = any(
        not torch.equal(before, after.detach())
        for before, after in zip(parameters_before, model.parameters(), strict=True)
    )

    assert parameters_updated
    assert metrics["loss"] > 0
    assert metrics["local_loss"] > 0
    assert metrics["global_loss"] > 0
    assert metrics["masked_token_count"] > 0
    assert metrics["batch_size"] == 2

    assert all(np.isfinite(value) for value in metrics.values())


def test_model_rejects_batch_with_fewer_than_two_records(
    small_config: ECGPretrainingConfig,
) -> None:
    model = ECGW2VCMSCPretrainingModel(small_config).cpu()

    first = torch.randn(1, SAMPLES_PER_SEGMENT, 12)
    second = torch.randn(1, SAMPLES_PER_SEGMENT, 12)

    with pytest.raises(
        ECGPretrainingDataError,
        match="At least two ECG records",
    ):
        model(first, second)
