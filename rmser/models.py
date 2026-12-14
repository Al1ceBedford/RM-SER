from __future__ import annotations

import torch
from torch import nn

from .layers import (
    AttentiveStatisticsPooling,
    BaselineHead,
    BidirectionalCrossAttention,
    GatedFusion,
    PhysicalOnlyFusion,
    ResidualSwiGLUHead,
    masked_mean,
)


class MultimodalEmotionModel(nn.Module):
    def __init__(
        self,
        audio_model_name: str,
        text_model_name: str,
        text_enabled: bool,
        physical_dim: int,
        pooling: str,
        fusion_dim: int,
        head_hidden_dim: int,
        dropout: float,
        unfreeze_audio_last_n: int,
        gradient_checkpointing: bool,
    ):
        super().__init__()
        from transformers import AutoModel

        self.audio = AutoModel.from_pretrained(audio_model_name)
        self.text_enabled = bool(text_enabled)
        self.physical_dim = int(physical_dim)
        self.pooling_name = pooling
        audio_dim = int(self.audio.config.hidden_size)
        if pooling == "attentive_stats":
            self.audio_pool = AttentiveStatisticsPooling(audio_dim)
            audio_output_dim = audio_dim * 2
        elif pooling == "mean":
            self.audio_pool = None
            audio_output_dim = audio_dim
        else:
            raise ValueError(f"Unknown pooling: {pooling}")

        if gradient_checkpointing and hasattr(self.audio, "gradient_checkpointing_enable"):
            self.audio.gradient_checkpointing_enable()
        self._configure_audio_trainability(unfreeze_audio_last_n)

        input_dims = [audio_output_dim]
        if self.text_enabled:
            self.text = AutoModel.from_pretrained(text_model_name)
            self.text.requires_grad_(False)
            input_dims.append(int(self.text.config.hidden_size))
        else:
            self.text = None
        if self.physical_dim > 0:
            input_dims.append(self.physical_dim)

        # Always project every enabled modality into the same fusion space.
        # This keeps audio-only and multimodal ablations structurally comparable:
        # the only intended difference is which modality inputs are enabled.
        self.fusion = GatedFusion(input_dims, fusion_dim, dropout)
        shared_input_dim = fusion_dim
        self.shared_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(shared_input_dim, head_hidden_dim),
            nn.LayerNorm(head_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.emotion_head = nn.Linear(head_hidden_dim, 8)
        self.vad_head = nn.Sequential(nn.Linear(head_hidden_dim, 3), nn.Sigmoid())

    def _configure_audio_trainability(self, last_n: int) -> None:
        # The convolutional feature extractor stays frozen in every experiment.
        self.audio.requires_grad_(last_n == -1)
        if hasattr(self.audio, "freeze_feature_encoder"):
            self.audio.freeze_feature_encoder()
        elif hasattr(self.audio, "feature_extractor"):
            self.audio.feature_extractor.requires_grad_(False)
        if last_n == 0 or last_n == -1:
            return
        self.audio.requires_grad_(False)
        # Keep feature projection frozen. Otherwise gradients would
        # traverse every frozen encoder layer and consume full-model memory.
        encoder = getattr(self.audio, "encoder", None)
        layers = getattr(encoder, "layers", None)
        if layers is None:
            raise AttributeError("Audio model does not expose encoder.layers.")
        for layer in layers[-last_n:]:
            layer.requires_grad_(True)
        if hasattr(encoder, "layer_norm"):
            encoder.layer_norm.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        # The text encoder is deliberately a fixed feature extractor.
        if self.text is not None:
            self.text.eval()
        return self

    def _audio_feature_mask(
        self,
        feature_length: int,
        sample_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if sample_mask is None:
            return None
        helper = getattr(self.audio, "_get_feature_vector_attention_mask", None)
        if helper is not None:
            return helper(feature_length, sample_mask)
        lengths = sample_mask.sum(dim=1)
        scaled = torch.ceil(lengths.to(torch.float32) * feature_length / sample_mask.shape[1]).to(
            torch.long
        )
        indices = torch.arange(feature_length, device=sample_mask.device)
        return indices.unsqueeze(0) < scaled.unsqueeze(1)

    def forward(
        self,
        waveform: torch.Tensor,
        audio_attention_mask: torch.Tensor | None,
        text_tokens: dict[str, torch.Tensor] | None,
        physical: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        audio_output = self.audio(
            input_values=waveform,
            attention_mask=audio_attention_mask,
        ).last_hidden_state
        feature_mask = self._audio_feature_mask(
            audio_output.shape[1],
            audio_attention_mask,
        )
        if self.audio_pool is None:
            audio_embedding = masked_mean(audio_output, feature_mask)
        else:
            audio_embedding = self.audio_pool(audio_output, feature_mask)

        modalities = [audio_embedding]
        if self.text is not None:
            if text_tokens is None:
                raise ValueError("Text tokens are required when text is enabled.")
            with torch.no_grad():
                text_hidden = self.text(**text_tokens).last_hidden_state
                text_embedding = masked_mean(
                    text_hidden,
                    text_tokens.get("attention_mask"),
                )
            modalities.append(text_embedding)
        if self.physical_dim > 0:
            modalities.append(physical)

        fused, gate_weights = self.fusion(modalities)
        shared = self.shared_head(fused)
        return {
            "emotion_logits": self.emotion_head(shared),
            "vad": self.vad_head(shared),
            "gate_weights": gate_weights,
        }

    def trainable_parameter_summary(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel() for parameter in self.parameters() if parameter.requires_grad
        )
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
        }


class ResidualEmotionModel(nn.Module):
    def __init__(
        self,
        config: dict,
        physical_dim: int,
    ):
        super().__init__()
        from transformers import AutoModel

        variant = str(config["experiment"]["variant"])
        if variant not in ("e1_cross_attention", "e123_fused"):
            raise ValueError(f"Unknown controlled variant: {variant}")
        self.variant = variant
        model_config = config["model"]
        experiment_config = config["experiment"]
        self.audio = AutoModel.from_pretrained(model_config["audio_model_name"])
        self.text = AutoModel.from_pretrained(model_config["text_model_name"])
        self.text.requires_grad_(False)
        self.text_enabled = True
        self.physical_dim = int(physical_dim)
        self.pooling_name = str(model_config["pooling"])
        audio_dim = int(self.audio.config.hidden_size)
        text_dim = int(self.text.config.hidden_size)
        self.audio_pool: AttentiveStatisticsPooling | None = None
        audio_embedding_dim = audio_dim
        text_embedding_dim = text_dim

        if model_config["gradient_checkpointing"] and hasattr(
            self.audio, "gradient_checkpointing_enable"
        ):
            self.audio.gradient_checkpointing_enable()
        self._configure_audio_trainability(int(model_config["unfreeze_audio_last_n"]))

        fusion_dim = int(model_config["fusion_dim"])
        dropout = float(model_config["dropout"])
        cross_config = experiment_config["cross_attention"]
        cross_output_dim = int(cross_config.get("output_dim", fusion_dim))
        self.cross_attention = BidirectionalCrossAttention(
            audio_dim=audio_dim,
            text_dim=text_dim,
            dim=int(cross_config["dim"]),
            heads=int(cross_config["heads"]),
            layers=int(cross_config["layers"]),
            max_audio_tokens=int(cross_config["max_audio_tokens"]),
            dropout=float(cross_config["dropout"]),
            output_dim=cross_output_dim,
        )
        audio_embedding_dim = cross_output_dim
        text_embedding_dim = cross_output_dim

        if variant == "e123_fused":
            self.physical_fusion = PhysicalOnlyFusion(
                audio_dim=audio_embedding_dim,
                text_dim=text_embedding_dim,
                physical_dim=physical_dim,
                fusion_dim=fusion_dim,
                dropout=dropout,
                gate_config=experiment_config["physical_gate"],
            )
            self.fusion = None
        else:
            self.physical_fusion = None
            self.fusion = GatedFusion(
                [audio_embedding_dim, text_embedding_dim, physical_dim],
                fusion_dim,
                dropout,
            )

        if variant == "e123_fused":
            head_config = experiment_config["swiglu_head"]
            self.head = ResidualSwiGLUHead(
                input_dim=fusion_dim,
                expansion_dim=int(head_config["expansion_dim"]),
                emotion_hidden_dim=int(head_config["emotion_hidden_dim"]),
                vad_hidden_dim=int(head_config["vad_hidden_dim"]),
                dropout=float(head_config["dropout"]),
            )
        else:
            self.head = BaselineHead(
                input_dim=fusion_dim,
                hidden_dim=int(model_config["head_hidden_dim"]),
                dropout=dropout,
            )

    def _configure_audio_trainability(self, last_n: int) -> None:
        self.audio.requires_grad_(last_n == -1)
        if hasattr(self.audio, "freeze_feature_encoder"):
            self.audio.freeze_feature_encoder()
        elif hasattr(self.audio, "feature_extractor"):
            self.audio.feature_extractor.requires_grad_(False)
        if last_n == 0 or last_n == -1:
            return
        self.audio.requires_grad_(False)
        encoder = getattr(self.audio, "encoder", None)
        layers = getattr(encoder, "layers", None)
        if layers is None:
            raise AttributeError("Audio model does not expose encoder.layers.")
        for layer in layers[-last_n:]:
            layer.requires_grad_(True)
        if hasattr(encoder, "layer_norm"):
            encoder.layer_norm.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        self.text.eval()
        return self

    def _audio_feature_mask(
        self,
        feature_length: int,
        sample_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if sample_mask is None:
            return None
        helper = getattr(
            self.audio,
            "_get_feature_vector_attention_mask",
            None,
        )
        if helper is not None:
            return helper(feature_length, sample_mask)
        lengths = sample_mask.sum(dim=1)
        scaled = torch.ceil(lengths.to(torch.float32) * feature_length / sample_mask.shape[1]).to(
            torch.long
        )
        indices = torch.arange(
            feature_length,
            device=sample_mask.device,
        )
        return indices.unsqueeze(0) < scaled.unsqueeze(1)

    def forward(
        self,
        waveform: torch.Tensor,
        audio_attention_mask: torch.Tensor | None,
        text_tokens: dict[str, torch.Tensor] | None,
        physical: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        audio_hidden = self.audio(
            input_values=waveform,
            attention_mask=audio_attention_mask,
        ).last_hidden_state
        audio_mask = self._audio_feature_mask(
            audio_hidden.shape[1],
            audio_attention_mask,
        )
        if audio_mask is None:
            audio_mask = torch.ones(
                audio_hidden.shape[:2],
                dtype=torch.bool,
                device=audio_hidden.device,
            )
        if text_tokens is None:
            raise ValueError("Text tokens are required for cross-attention.")
        with torch.no_grad():
            text_hidden = self.text(**text_tokens).last_hidden_state
        text_mask = text_tokens.get("attention_mask")
        if text_mask is None:
            text_mask = torch.ones(
                text_hidden.shape[:2],
                dtype=torch.bool,
                device=text_hidden.device,
            )
        audio_embedding, text_embedding = self.cross_attention(
            audio_hidden,
            audio_mask,
            text_hidden,
            text_mask,
        )

        output: dict[str, torch.Tensor]
        if self.physical_fusion is not None:
            (
                fused,
                fusion_gates,
                feature_gates,
                valid_mask,
                residual_norm_ratio,
            ) = self.physical_fusion(
                audio_embedding,
                text_embedding,
                physical,
            )
            output = {
                "gate_weights": fusion_gates,
                "physical_feature_gates": feature_gates,
                "physical_valid_mask": valid_mask,
                "physical_residual_norm_ratio": residual_norm_ratio,
            }
        else:
            fused, fusion_gates = self.fusion([audio_embedding, text_embedding, physical])
            output = {"gate_weights": fusion_gates}

        emotion_logits, vad = self.head(fused)
        output["emotion_logits"] = emotion_logits
        output["vad"] = vad
        return output

    def set_physical_ablation(self, enabled: bool) -> None:
        if self.physical_fusion is None:
            raise RuntimeError("The model has no learned physical branch.")
        self.physical_fusion.set_physical_ablation(enabled)

    def trainable_parameter_summary(self) -> dict[str, int | str]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel() for parameter in self.parameters() if parameter.requires_grad
        )
        return {
            "variant": self.variant,
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
        }
