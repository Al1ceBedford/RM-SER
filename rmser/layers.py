"""Shared pooling, cross-attention, physical residual and prediction heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def masked_mean(
    hidden: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    if mask is None:
        return hidden.mean(dim=1)
    weights = mask.to(hidden.dtype).unsqueeze(-1)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class AttentiveStatisticsPooling(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Tanh(),
            nn.Linear(input_dim, 1),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        scores = self.attention(hidden).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(
                ~mask.bool(),
                torch.finfo(scores.dtype).min,
            )
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        mean = (hidden * weights).sum(dim=1)
        variance = ((hidden - mean.unsqueeze(1)).square() * weights).sum(dim=1)
        return torch.cat(
            [mean, variance.clamp_min(1e-6).sqrt()],
            dim=-1,
        )


class GatedFusion(nn.Module):
    """Joint softmax fusion of the projected modalities."""

    def __init__(
        self,
        input_dims: list[int],
        fusion_dim: int,
        dropout: float,
    ):
        super().__init__()
        if not input_dims:
            raise ValueError("At least one modality is required.")
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, fusion_dim),
                    nn.LayerNorm(fusion_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for input_dim in input_dims
            ]
        )
        self.gates = (
            None
            if len(input_dims) == 1
            else nn.Linear(
                fusion_dim * len(input_dims),
                len(input_dims),
            )
        )

    def forward(
        self,
        modalities: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(modalities) != len(self.projections):
            raise ValueError(
                f"Expected {len(self.projections)} modalities, received {len(modalities)}."
            )
        projected = [
            projection(modality)
            for projection, modality in zip(
                self.projections,
                modalities,
            )
        ]
        if self.gates is None:
            fused = projected[0]
            weights = torch.ones(
                (fused.shape[0], 1),
                dtype=fused.dtype,
                device=fused.device,
            )
            return fused, weights
        weights = torch.softmax(
            self.gates(torch.cat(projected, dim=-1)),
            dim=-1,
        )
        stacked = torch.stack(projected, dim=1)
        return (stacked * weights.unsqueeze(-1)).sum(dim=1), weights


def compress_sequence(
    hidden: torch.Tensor,
    mask: torch.Tensor | None,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask-aware adaptive sequence compression."""

    batch, length, _ = hidden.shape
    if mask is None:
        mask = torch.ones(
            (batch, length),
            dtype=torch.bool,
            device=hidden.device,
        )
    else:
        mask = mask.bool()
    if max_tokens <= 0 or length <= max_tokens:
        return hidden, mask

    weights = mask.to(hidden.dtype).unsqueeze(-1)
    pooled_values = F.adaptive_avg_pool1d(
        (hidden * weights).transpose(1, 2),
        max_tokens,
    ).transpose(1, 2)
    pooled_weights = F.adaptive_avg_pool1d(
        weights.transpose(1, 2),
        max_tokens,
    ).transpose(1, 2)
    pooled = pooled_values / pooled_weights.clamp_min(1e-6)
    pooled_mask = pooled_weights.squeeze(-1) > 0
    return pooled, pooled_mask


class CrossAttentionBlock(nn.Module):
    """One bidirectional sequence-level Cross-Attention layer.

    Audio queries attend to text keys/values, while text queries attend to
    audio keys/values. Each branch then applies the requested residual
    connection and LayerNorm:
        LayerNorm(input + CrossAttention(input, context))
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        dropout: float,
    ):
        super().__init__()
        self.audio_from_text = nn.MultiheadAttention(
            dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.text_from_audio = nn.MultiheadAttention(
            dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.audio_dropout = nn.Dropout(dropout)
        self.text_dropout = nn.Dropout(dropout)
        self.audio_norm = nn.LayerNorm(dim)
        self.text_norm = nn.LayerNorm(dim)

    def forward(
        self,
        audio: torch.Tensor,
        audio_mask: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Both directions use the same pre-update input sequences.
        audio_enhanced, _ = self.audio_from_text(
            query=audio,
            key=text,
            value=text,
            key_padding_mask=~text_mask,
            need_weights=False,
        )
        text_enhanced, _ = self.text_from_audio(
            query=text,
            key=audio,
            value=audio,
            key_padding_mask=~audio_mask,
            need_weights=False,
        )

        audio = self.audio_norm(audio + self.audio_dropout(audio_enhanced))
        text = self.text_norm(text + self.text_dropout(text_enhanced))

        # Keep padded positions neutral for the following layer/pooling.
        audio = audio.masked_fill(~audio_mask.unsqueeze(-1), 0.0)
        text = text.masked_fill(~text_mask.unsqueeze(-1), 0.0)
        return audio, text


class BidirectionalCrossAttention(nn.Module):
    """Sequence Cross-Attention before modality-specific pooling.

    Exact path:
      Audio (B,T,1024) -> Linear(1024,768)
      Text  (B,L,768)  -> Identity/Linear(...,768)
      Bidirectional Cross-Attention
      Residual + LayerNorm
      Audio -> ASP -> (B,1536) -> Linear(1536, output_dim)
      Text  -> Masked Mean -> (B,768) -> optional Linear(768, output_dim)

    ``dim`` is the common token dimension (768 by default).
    ``output_dim`` is the final per-modality embedding dimension.
    """

    def __init__(
        self,
        audio_dim: int,
        text_dim: int,
        dim: int,
        heads: int,
        layers: int,
        max_audio_tokens: int,
        dropout: float,
        output_dim: int | None = None,
    ):
        super().__init__()
        self.dim = int(dim)
        self.max_audio_tokens = int(max_audio_tokens)
        self.output_dim = int(dim if output_dim is None else output_dim)
        if self.dim <= 0:
            raise ValueError("Cross-Attention dim must be positive.")
        if self.output_dim <= 0:
            raise ValueError("Cross-Attention output_dim must be positive.")

        self.audio_projection = nn.Linear(audio_dim, self.dim)
        self.text_projection = (
            nn.Identity() if text_dim == self.dim else nn.Linear(text_dim, self.dim)
        )
        self.blocks = nn.ModuleList(
            [CrossAttentionBlock(self.dim, heads, dropout) for _ in range(layers)]
        )

        # Audio follows ASP: 768 mean + 768 std = 1536.
        self.audio_pool = AttentiveStatisticsPooling(self.dim)
        self.audio_output = nn.Linear(
            self.dim * 2,
            self.output_dim,
        )

        # Text follows masked mean pooling. Keep the exact 768-D path when
        # output_dim == dim; otherwise expose an adjustable output projection.
        self.text_output = (
            nn.Identity() if self.output_dim == self.dim else nn.Linear(self.dim, self.output_dim)
        )

    def forward(
        self,
        audio_hidden: torch.Tensor,
        audio_mask: torch.Tensor,
        text_hidden: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # max_audio_tokens <= 0 keeps every WavLM frame. A positive value
        # enables optional mask-aware compression for memory-constrained runs.
        audio, audio_mask = compress_sequence(
            audio_hidden,
            audio_mask,
            self.max_audio_tokens,
        )
        audio_mask = audio_mask.bool()
        text_mask = text_mask.bool()

        # Step 1: unify token dimensions before Cross-Attention.
        audio = self.audio_projection(audio)
        text = self.text_projection(text_hidden)

        # Steps 2-3: Audio->Text and Text->Audio Cross-Attention, followed
        # by residual connections and LayerNorm inside each block.
        for block in self.blocks:
            audio, text = block(
                audio,
                audio_mask,
                text,
                text_mask,
            )

        # Step 4: modality-specific pooling after sequence interaction.
        audio_stats = self.audio_pool(audio, audio_mask)
        text_mean = masked_mean(text, text_mask)

        # Default dim=768/output_dim=768:
        #   audio_stats: (B,1536) -> Linear(1536,768)
        #   text_mean:   (B,768)  -> Identity
        return (
            self.audio_output(audio_stats),
            self.text_output(text_mean),
        )


@dataclass
class PhysicalGateOutput:
    representation: torch.Tensor
    feature_gates: torch.Tensor
    valid_mask: torch.Tensor
    global_gate: torch.Tensor


class PhysicalOnlyEncoder(nn.Module):
    """Learn gates only from all physical values and their missing masks."""

    def __init__(
        self,
        physical_dim: int,
        token_dim: int,
        heads: int,
        layers: int,
        dropout: float,
        output_dim: int,
    ):
        super().__init__()
        if physical_dim <= 0 or physical_dim % 2:
            raise ValueError(
                "Physical input must contain values followed by equal-size missing masks."
            )
        self.feature_count = physical_dim // 2
        self.feature_embeddings = nn.Parameter(torch.empty(self.feature_count, token_dim))
        nn.init.normal_(self.feature_embeddings, std=0.02)
        self.value_state_projection = nn.Linear(2, token_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.gate_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, 1),
        )
        self.global_gate_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, 1),
        )
        self.output_projection = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, output_dim, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, physical: torch.Tensor) -> PhysicalGateOutput:
        values, missing = physical.chunk(2, dim=-1)
        missing = missing.clamp(0.0, 1.0)
        valid = 1.0 - missing
        state = torch.stack([values, missing], dim=-1)
        tokens = self.value_state_projection(state) + self.feature_embeddings.unsqueeze(0)
        encoded = self.encoder(tokens)
        learned = torch.sigmoid(self.gate_head(encoded).squeeze(-1))
        effective = learned * valid
        denominator = effective.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pooled = (encoded * effective.unsqueeze(-1)).sum(dim=1) / denominator
        global_gate = torch.sigmoid(self.global_gate_head(pooled))
        any_valid = (valid.sum(dim=1, keepdim=True) > 0).to(physical.dtype)
        representation = self.output_projection(pooled) * global_gate * any_valid
        return PhysicalGateOutput(
            representation=representation,
            feature_gates=effective,
            valid_mask=valid,
            global_gate=global_gate * any_valid,
        )


class PhysicalOnlyFusion(nn.Module):
    """Audio/text softmax fusion plus a learned physical-only residual."""

    def __init__(
        self,
        audio_dim: int,
        text_dim: int,
        physical_dim: int,
        fusion_dim: int,
        dropout: float,
        gate_config: dict,
    ):
        super().__init__()
        self.audio_text_fusion = GatedFusion(
            [audio_dim, text_dim],
            fusion_dim,
            dropout,
        )
        self.physical_encoder = PhysicalOnlyEncoder(
            physical_dim=physical_dim,
            token_dim=int(gate_config["token_dim"]),
            heads=int(gate_config["heads"]),
            layers=int(gate_config["layers"]),
            dropout=float(gate_config["dropout"]),
            output_dim=fusion_dim,
        )
        self.physical_scale = nn.Parameter(torch.tensor(0.1))
        self.ablate_physical = False

    def set_physical_ablation(self, enabled: bool) -> None:
        self.ablate_physical = bool(enabled)

    def forward(
        self,
        audio: torch.Tensor,
        text: torch.Tensor,
        physical: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        audio_text, audio_text_weights = self.audio_text_fusion([audio, text])
        physical_output = self.physical_encoder(physical)
        physical_residual = self.physical_scale * physical_output.representation
        if self.ablate_physical:
            physical_residual = torch.zeros_like(physical_residual)
        fused = audio_text + physical_residual
        residual_norm_ratio = (
            physical_residual.float().norm(dim=-1) / audio_text.float().norm(dim=-1).clamp_min(1e-6)
        ).detach()
        reported_weights = torch.cat(
            [audio_text_weights, physical_output.global_gate],
            dim=1,
        )
        return (
            fused,
            reported_weights,
            physical_output.feature_gates,
            physical_output.valid_mask,
            residual_norm_ratio,
        )


class BaselineHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.emotion = nn.Linear(hidden_dim, 8)
        self.vad = nn.Sequential(
            nn.Linear(hidden_dim, 3),
            nn.Sigmoid(),
        )

    def forward(
        self,
        fused: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shared = self.shared(fused)
        return self.emotion(shared), self.vad(shared)


class SwiGLU(nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        gate, content = value.chunk(2, dim=-1)
        return F.silu(gate) * content


class ResidualSwiGLUHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        expansion_dim: int,
        emotion_hidden_dim: int,
        vad_hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.expand = nn.Linear(input_dim, expansion_dim * 2)
        self.activation = SwiGLU()
        self.dropout = nn.Dropout(dropout)
        self.contract = nn.Linear(expansion_dim, input_dim)
        self.output_norm = nn.LayerNorm(input_dim)
        self.emotion = nn.Sequential(
            nn.Linear(input_dim, emotion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emotion_hidden_dim, 8),
        )
        self.vad = nn.Sequential(
            nn.Linear(input_dim, vad_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(vad_hidden_dim, 3),
            nn.Sigmoid(),
        )

    def forward(
        self,
        fused: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = self.contract(self.dropout(self.activation(self.expand(self.input_norm(fused)))))
        shared = self.output_norm(fused + self.dropout(residual))
        return self.emotion(shared), self.vad(shared)
