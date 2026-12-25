from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ECG_LEAD_COUNT = 12
EXPECTED_SAMPLING_FREQUENCY_HZ = 500
PRETRAINING_WINDOW_SECONDS = 10
CMSC_SEGMENT_SECONDS = 5
RANDOM_LEAD_MASK_PROBABILITY = 0.5

SAMPLES_PER_WINDOW = EXPECTED_SAMPLING_FREQUENCY_HZ * PRETRAINING_WINDOW_SECONDS
SAMPLES_PER_SEGMENT = EXPECTED_SAMPLING_FREQUENCY_HZ * CMSC_SEGMENT_SECONDS


class ECGPretrainingDataError(ValueError):
    """Raised when an ECG record is incompatible with pretraining."""


@dataclass(frozen=True, slots=True)
class ECGContrastivePositivePair:
    """Adjacent CMSC segments after independent random lead masking."""

    first_segment: np.ndarray
    second_segment: np.ndarray
    first_masked_lead_indices: tuple[int, ...]
    second_masked_lead_indices: tuple[int, ...]
    sampling_frequency_hz: int


def prepare_contrastive_positive_pair(
    signal: np.ndarray,
    sampling_frequency_hz: float,
    *,
    rng: np.random.Generator,
) -> ECGContrastivePositivePair:
    """Create adjacent 5-second CMSC segments with independent RLM."""

    if not isinstance(rng, np.random.Generator):
        raise ECGPretrainingDataError("rng must be a numpy.random.Generator.")

    if isinstance(sampling_frequency_hz, bool):
        raise ECGPretrainingDataError("Sampling frequency must be 500 Hz.")

    try:
        sampling_frequency = float(sampling_frequency_hz)
    except (TypeError, ValueError) as exc:
        raise ECGPretrainingDataError("Sampling frequency must be 500 Hz.") from exc

    if (
        not np.isfinite(sampling_frequency)
        or sampling_frequency != EXPECTED_SAMPLING_FREQUENCY_HZ
    ):
        raise ECGPretrainingDataError(
            "The pretraining setup requires 500 Hz ECG signals."
        )

    try:
        values = np.asarray(signal, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ECGPretrainingDataError(
            "ECG signal must contain numeric values."
        ) from exc

    if values.ndim != 2:
        raise ECGPretrainingDataError(
            f"Expected a time-by-lead matrix; received shape {values.shape}."
        )

    if values.shape != (SAMPLES_PER_WINDOW, ECG_LEAD_COUNT):
        raise ECGPretrainingDataError(
            "Expected a 10-second, 12-lead ECG window with shape "
            f"({SAMPLES_PER_WINDOW}, {ECG_LEAD_COUNT}); "
            f"received {values.shape}."
        )

    if not np.isfinite(values).all():
        raise ECGPretrainingDataError("ECG signal contains NaN or infinite values.")

    first_segment = values[:SAMPLES_PER_SEGMENT].copy()
    second_segment = values[SAMPLES_PER_SEGMENT:].copy()

    first_mask = rng.random(ECG_LEAD_COUNT) < RANDOM_LEAD_MASK_PROBABILITY
    second_mask = rng.random(ECG_LEAD_COUNT) < RANDOM_LEAD_MASK_PROBABILITY

    first_segment[:, first_mask] = 0.0
    second_segment[:, second_mask] = 0.0

    return ECGContrastivePositivePair(
        first_segment=first_segment,
        second_segment=second_segment,
        first_masked_lead_indices=tuple(
            int(index) for index in np.flatnonzero(first_mask)
        ),
        second_masked_lead_indices=tuple(
            int(index) for index in np.flatnonzero(second_mask)
        ),
        sampling_frequency_hz=EXPECTED_SAMPLING_FREQUENCY_HZ,
    )


@dataclass(frozen=True, slots=True)
class ECGPretrainingConfig:
    """Configuration for the W2V + CMSC + RLM pretraining model."""

    feature_channels: int = 256
    convolution_blocks: int = 4

    transformer_dimension: int = 768
    transformer_layers: int = 12
    attention_heads: int = 12
    feedforward_dimension: int = 3072

    positional_kernel_size: int = 128
    positional_groups: int = 16

    mask_probability: float = 0.065
    mask_span: int = 10

    quantizer_groups: int = 2
    codes_per_group: int = 320
    quantizer_dimension: int = 256

    local_contrastive_temperature: float = 0.1
    global_contrastive_temperature: float = 0.1

    quantizer_temperature_start: float = 2.0
    quantizer_temperature_minimum: float = 0.5
    quantizer_temperature_decay: float = 0.999995

    dropout: float = 0.1

    def __post_init__(self) -> None:
        positive_values = (
            self.feature_channels,
            self.convolution_blocks,
            self.transformer_dimension,
            self.transformer_layers,
            self.attention_heads,
            self.feedforward_dimension,
            self.positional_kernel_size,
            self.positional_groups,
            self.mask_span,
            self.quantizer_groups,
            self.codes_per_group,
            self.quantizer_dimension,
        )

        if any(value <= 0 for value in positive_values):
            raise ValueError("Model dimensions and counts must be positive.")

        if self.transformer_dimension % self.attention_heads != 0:
            raise ValueError(
                "Transformer dimension must be divisible by attention heads."
            )

        if self.transformer_dimension % self.positional_groups != 0:
            raise ValueError(
                "Transformer dimension must be divisible by positional groups."
            )

        if self.quantizer_dimension % self.quantizer_groups != 0:
            raise ValueError(
                "Quantizer dimension must be divisible by quantizer groups."
            )

        if not 0.0 < self.mask_probability <= 1.0:
            raise ValueError("Mask probability must be in the range (0, 1].")

        if self.local_contrastive_temperature <= 0:
            raise ValueError("Local contrastive temperature must be positive.")

        if self.global_contrastive_temperature <= 0:
            raise ValueError("Global contrastive temperature must be positive.")

        if self.quantizer_temperature_start <= 0:
            raise ValueError("Initial quantizer temperature must be positive.")

        if self.quantizer_temperature_minimum <= 0:
            raise ValueError("Minimum quantizer temperature must be positive.")

        if self.quantizer_temperature_minimum > self.quantizer_temperature_start:
            raise ValueError(
                "Minimum quantizer temperature cannot exceed its initial value."
            )

        if not 0.0 < self.quantizer_temperature_decay <= 1.0:
            raise ValueError("Quantizer temperature decay must be in (0, 1].")

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("Dropout must be in the range [0, 1).")

    def get_quantizer_temperature(self, update_step: int) -> float:
        """Return the scheduled Gumbel-softmax temperature."""

        if isinstance(update_step, bool) or update_step < 0:
            raise ValueError("update_step must be a non-negative integer.")

        temperature = (
            self.quantizer_temperature_start
            * self.quantizer_temperature_decay**update_step
        )

        return max(self.quantizer_temperature_minimum, temperature)


@dataclass(frozen=True, slots=True)
class ECGPretrainingOutput:
    """Losses and diagnostics produced by one pretraining forward pass."""

    loss: torch.Tensor
    local_loss: torch.Tensor
    global_loss: torch.Tensor
    masked_token_count: int
    batch_size: int
    quantizer_temperature: float


class ECGConvFeatureBlock(nn.Module):
    """One convolution, layer normalization and GELU feature block."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
    ) -> None:
        super().__init__()

        self.convolution = nn.Conv1d(
            in_channels=input_channels,
            out_channels=output_channels,
            kernel_size=2,
            stride=2,
        )
        self.layer_norm = nn.LayerNorm(output_channels)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        features = self.convolution(signal)
        features = features.transpose(1, 2)
        features = self.layer_norm(features)
        features = F.gelu(features)
        return features.transpose(1, 2)


class ECGFeatureEncoder(nn.Module):
    """Four-block CNN feature encoder for 12-lead ECG signals."""

    def __init__(self, config: ECGPretrainingConfig) -> None:
        super().__init__()

        blocks: list[nn.Module] = []
        input_channels = ECG_LEAD_COUNT

        for _ in range(config.convolution_blocks):
            blocks.append(
                ECGConvFeatureBlock(
                    input_channels=input_channels,
                    output_channels=config.feature_channels,
                )
            )
            input_channels = config.feature_channels

        self.blocks = nn.Sequential(*blocks)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        # Input: (batch, time, leads)
        # Output: (batch, latent_time, feature_channels)
        signal = signal.transpose(1, 2)
        features = self.blocks(signal)
        return features.transpose(1, 2)


class ECGGroupedVectorQuantizer(nn.Module):
    """Product quantizer with grouped hard Gumbel-softmax assignments."""

    def __init__(self, config: ECGPretrainingConfig) -> None:
        super().__init__()

        self.groups = config.quantizer_groups
        self.codes_per_group = config.codes_per_group
        self.group_dimension = config.quantizer_dimension // config.quantizer_groups

        self.project_in = nn.Linear(
            config.feature_channels,
            self.groups * self.codes_per_group,
        )

        self.codebook = nn.Parameter(
            torch.empty(
                self.groups,
                self.codes_per_group,
                self.group_dimension,
            )
        )
        nn.init.normal_(self.codebook, mean=0.0, std=0.02)

        self.project_out = nn.Linear(
            config.quantizer_dimension,
            config.quantizer_dimension,
        )

    def forward(
        self,
        features: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("Gumbel-softmax temperature must be positive.")

        batch_size, time_steps, _ = features.shape

        logits = self.project_in(features)
        logits = logits.reshape(
            batch_size,
            time_steps,
            self.groups,
            self.codes_per_group,
        )

        assignments = F.gumbel_softmax(
            logits,
            tau=temperature,
            hard=True,
            dim=-1,
        )

        quantized_groups = torch.einsum(
            "btgv,gvd->btgd",
            assignments,
            self.codebook,
        )

        quantized = quantized_groups.flatten(start_dim=2)
        return self.project_out(quantized)


class ECGContextEncoder(nn.Module):
    """Transformer context encoder with convolutional positional embedding."""

    def __init__(self, config: ECGPretrainingConfig) -> None:
        super().__init__()

        dimension = config.transformer_dimension

        self.input_projection = nn.Linear(
            config.feature_channels,
            dimension,
        )

        self.positional_convolution = nn.Conv1d(
            in_channels=dimension,
            out_channels=dimension,
            kernel_size=config.positional_kernel_size,
            padding=config.positional_kernel_size // 2,
            groups=config.positional_groups,
        )

        self.layer_norm = nn.LayerNorm(dimension)
        self.input_dropout = nn.Dropout(config.dropout)

        transformer_layer = nn.TransformerEncoderLayer(
            d_model=dimension,
            nhead=config.attention_heads,
            dim_feedforward=config.feedforward_dimension,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=transformer_layer,
            num_layers=config.transformer_layers,
        )

    def forward(self, latent_features: torch.Tensor) -> torch.Tensor:
        hidden = self.input_projection(latent_features)

        sequence_length = hidden.shape[1]

        positional_features = self.positional_convolution(hidden.transpose(1, 2))
        positional_features = positional_features[:, :, :sequence_length]
        positional_features = positional_features.transpose(1, 2)

        hidden = self.layer_norm(hidden + F.gelu(positional_features))
        hidden = self.input_dropout(hidden)

        return self.transformer(hidden)


class ECGW2VCMSCPretrainingModel(nn.Module):
    """Joint local and global contrastive ECG representation learner."""

    def __init__(
        self,
        config: ECGPretrainingConfig | None = None,
    ) -> None:
        super().__init__()

        self.config = config or ECGPretrainingConfig()

        self.feature_encoder = ECGFeatureEncoder(self.config)
        self.feature_dropout = nn.Dropout(self.config.dropout)

        self.quantizer = ECGGroupedVectorQuantizer(self.config)
        self.context_encoder = ECGContextEncoder(self.config)

        self.mask_embedding = nn.Parameter(torch.empty(self.config.feature_channels))
        nn.init.normal_(self.mask_embedding, mean=0.0, std=0.02)

        self.context_projection = nn.Linear(
            self.config.transformer_dimension,
            self.config.quantizer_dimension,
        )

    def _create_mask(
        self,
        batch_size: int,
        time_steps: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Sample mask starts and expand each start over the configured span."""

        mask_starts = (
            torch.rand(batch_size, time_steps, device=device)
            < self.config.mask_probability
        )

        mask = torch.zeros(
            batch_size,
            time_steps,
            dtype=torch.bool,
            device=device,
        )

        for batch_index in range(batch_size):
            starts = torch.nonzero(
                mask_starts[batch_index],
                as_tuple=False,
            ).flatten()

            for start in starts.tolist():
                end = min(start + self.config.mask_span, time_steps)
                mask[batch_index, start:end] = True

        return mask

    def _encode_segment(
        self,
        signal: torch.Tensor,
        quantizer_temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent_features = self.feature_encoder(signal)

        mask = self._create_mask(
            batch_size=latent_features.shape[0],
            time_steps=latent_features.shape[1],
            device=latent_features.device,
        )

        # Quantization uses the original, unmasked latent features.
        quantized_features = self.quantizer(
            self.feature_dropout(latent_features),
            temperature=quantizer_temperature,
        )

        # Only the context encoder receives masked latent positions.
        masked_features = latent_features.clone()
        masked_features[mask] = self.mask_embedding

        contextualized_features = self.context_encoder(masked_features)

        return contextualized_features, quantized_features, mask

    def _validate_inputs(
        self,
        first_segments: torch.Tensor,
        second_segments: torch.Tensor,
    ) -> None:
        if not isinstance(first_segments, torch.Tensor):
            raise ECGPretrainingDataError("first_segments must be a torch.Tensor.")

        if not isinstance(second_segments, torch.Tensor):
            raise ECGPretrainingDataError("second_segments must be a torch.Tensor.")

        expected_shape = (
            first_segments.shape[0] if first_segments.ndim == 3 else -1,
            SAMPLES_PER_SEGMENT,
            ECG_LEAD_COUNT,
        )

        if first_segments.ndim != 3 or tuple(first_segments.shape) != expected_shape:
            raise ECGPretrainingDataError(
                "Expected first_segments with shape "
                f"(batch, {SAMPLES_PER_SEGMENT}, {ECG_LEAD_COUNT}); "
                f"received {tuple(first_segments.shape)}."
            )

        if second_segments.shape != first_segments.shape:
            raise ECGPretrainingDataError(
                "Both segment batches must have identical shapes."
            )

        if first_segments.shape[0] < 2:
            raise ECGPretrainingDataError(
                "At least two ECG records are required for global negatives."
            )

        if not first_segments.is_floating_point():
            raise ECGPretrainingDataError(
                "first_segments must contain floating-point values."
            )

        if not second_segments.is_floating_point():
            raise ECGPretrainingDataError(
                "second_segments must contain floating-point values."
            )

        if first_segments.device != second_segments.device:
            raise ECGPretrainingDataError(
                "Both segment batches must be on the same device."
            )

        if not torch.isfinite(first_segments).all().item():
            raise ECGPretrainingDataError(
                "first_segments contains NaN or infinite values."
            )

        if not torch.isfinite(second_segments).all().item():
            raise ECGPretrainingDataError(
                "second_segments contains NaN or infinite values."
            )

        model_device = next(self.parameters()).device

        if model_device.type != "cpu":
            raise ECGPretrainingDataError(
                "This project configuration is intended for CPU training."
            )

        if first_segments.device != model_device:
            raise ECGPretrainingDataError(
                "Input tensors and model parameters must use the same device."
            )

    def _calculate_local_loss(
        self,
        first_context: torch.Tensor,
        second_context: torch.Tensor,
        first_quantized: torch.Tensor,
        second_quantized: torch.Tensor,
        first_mask: torch.Tensor,
        second_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        contextualized = torch.cat(
            (
                first_context[first_mask],
                second_context[second_mask],
            ),
            dim=0,
        )

        quantized = torch.cat(
            (
                first_quantized[first_mask],
                second_quantized[second_mask],
            ),
            dim=0,
        )

        if contextualized.shape[0] < 2:
            raise ECGPretrainingDataError(
                "Insufficient masked tokens for local contrastive learning."
            )

        contextualized = self.context_projection(contextualized)

        contextualized = F.normalize(contextualized, dim=-1)
        quantized = F.normalize(quantized, dim=-1)

        # Each contextual token must identify its corresponding quantized token.
        logits = contextualized @ quantized.transpose(0, 1)
        logits = logits / self.config.local_contrastive_temperature

        targets = torch.arange(
            logits.shape[0],
            device=logits.device,
        )

        local_loss = F.cross_entropy(logits, targets)

        return local_loss, int(logits.shape[0])

    def _calculate_global_loss(
        self,
        first_context: torch.Tensor,
        second_context: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = first_context.shape[0]

        first_global = first_context.mean(dim=1)
        second_global = second_context.mean(dim=1)

        # Positive pairs occupy matching positions across the two batches.
        global_features = torch.cat(
            (first_global, second_global),
            dim=0,
        )

        global_features = F.normalize(global_features, dim=-1)

        logits = global_features @ global_features.transpose(0, 1)
        logits = logits / self.config.global_contrastive_temperature

        logits.fill_diagonal_(float("-inf"))

        targets = torch.cat(
            (
                torch.arange(
                    batch_size,
                    2 * batch_size,
                    device=logits.device,
                ),
                torch.arange(
                    0,
                    batch_size,
                    device=logits.device,
                ),
            )
        )

        return F.cross_entropy(logits, targets)

    def forward(
        self,
        first_segments: torch.Tensor,
        second_segments: torch.Tensor,
        *,
        update_step: int = 0,
    ) -> ECGPretrainingOutput:
        self._validate_inputs(first_segments, second_segments)

        first_segments = first_segments.to(dtype=torch.float32)
        second_segments = second_segments.to(dtype=torch.float32)

        quantizer_temperature = self.config.get_quantizer_temperature(update_step)

        first_context, first_quantized, first_mask = self._encode_segment(
            first_segments,
            quantizer_temperature,
        )

        second_context, second_quantized, second_mask = self._encode_segment(
            second_segments,
            quantizer_temperature,
        )

        local_loss, masked_token_count = self._calculate_local_loss(
            first_context,
            second_context,
            first_quantized,
            second_quantized,
            first_mask,
            second_mask,
        )

        global_loss = self._calculate_global_loss(
            first_context,
            second_context,
        )

        total_loss = local_loss + global_loss

        return ECGPretrainingOutput(
            loss=total_loss,
            local_loss=local_loss,
            global_loss=global_loss,
            masked_token_count=masked_token_count,
            batch_size=first_segments.shape[0],
            quantizer_temperature=quantizer_temperature,
        )


def pretraining_train_step(
    model: ECGW2VCMSCPretrainingModel,
    optimizer: torch.optim.Optimizer,
    first_segments: torch.Tensor,
    second_segments: torch.Tensor,
    *,
    update_step: int,
) -> dict[str, float]:
    """Execute one CPU training step and return scalar diagnostics."""

    model.train()
    optimizer.zero_grad(set_to_none=True)

    output = model(
        first_segments,
        second_segments,
        update_step=update_step,
    )

    if not torch.isfinite(output.loss).item():
        raise ECGPretrainingDataError("Pretraining loss is NaN or infinite.")

    output.loss.backward()

    for parameter in model.parameters():
        if parameter.grad is not None:
            if not torch.isfinite(parameter.grad).all().item():
                optimizer.zero_grad(set_to_none=True)
                raise ECGPretrainingDataError(
                    "Non-finite gradient detected during pretraining."
                )

    optimizer.step()

    return {
        "loss": float(output.loss.detach().item()),
        "local_loss": float(output.local_loss.detach().item()),
        "global_loss": float(output.global_loss.detach().item()),
        "masked_token_count": float(output.masked_token_count),
        "batch_size": float(output.batch_size),
        "quantizer_temperature": output.quantizer_temperature,
    }
