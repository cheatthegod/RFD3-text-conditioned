import os

import hydra
import torch
from omegaconf import DictConfig
from rfd3.model.cfg_utils import (
    strip_f,
)
from rfd3.model.inference_sampler import ConditionalDiffusionSampler
from rfd3.model.layers.encoders import TokenInitializer
from torch import nn

from foundry.utils.ddp import RankedLogger

ranked_logger = RankedLogger(__name__, rank_zero_only=True)


class RFD3(nn.Module):
    """
    Simplified model for generation
    This module level serves to wrap the diffusion module of AF3
    to be roughly equivalent to the AF3 model w/o trunk processing.

    Allows the same sampler to be used
    """

    def __init__(
        self,
        *,
        # Channel dimensions ('global' features)
        c_s: int,
        c_z: int,
        c_atom: int,
        c_atompair: int,
        # Arguments for modules that will be instantiated
        token_initializer: DictConfig | dict,
        diffusion_module: DictConfig | dict,
        inference_sampler: DictConfig | dict,
        # Optional Path A text conditioning (v1 minimal: frozen encoder + zero-init projection).
        # When provided, this adds text_pool to input["f"] so the projection inside
        # TokenInitializer injects the text signal into S_I.
        text_conditioning: DictConfig | dict | None = None,
        # Optional LoRA fine-tuning of RFD3 backbone (v1.2).
        # When provided, wraps matching nn.Linear modules with LoRALinear, then
        # freezes everything except LoRA adapters and an allow-list of modules
        # (text_projection / text_encoder handled separately below).
        lora: DictConfig | dict | None = None,
        **_,
    ):
        super().__init__()
        # Check for chunked P_LL mode via environment variable
        use_chunked_pll = os.environ.get("RFD3_LOW_MEMORY_MODE", None) == "1"
        ranked_logger.info(f"RFD3 initialized with chunked_pll={use_chunked_pll}")

        # Build text conditioning modules first so we can pass the projection
        # into TokenInitializer (where it is applied to S_I).
        self.text_encoder = None
        text_projection_module = None
        text_hidden_projection_module = None
        self.text_v2_enabled = False
        if text_conditioning is not None:
            self.text_encoder = hydra.utils.instantiate(text_conditioning["encoder"])
            text_projection_module = hydra.utils.instantiate(
                text_conditioning["projection"], c_s=c_s
            )
            # v2.0: optional per-token text hidden projection for cross-attn K/V.
            # Cross-attention runs on A_I (the diffusion_module token feature track)
            # whose dim is `c_token`, NOT `c_s`. Read it from the diffusion_module config.
            c_token = int(diffusion_module.get("c_token", 768)) if hasattr(diffusion_module, "get") else int(getattr(diffusion_module, "c_token", 768))
            if text_conditioning.get("hidden_projection", None) is not None:
                text_hidden_projection_module = hydra.utils.instantiate(
                    text_conditioning["hidden_projection"], c_s=c_token
                )
                # Force text encoder to also return per-token hidden + mask.
                self.text_encoder.return_hidden = True
                self.text_v2_enabled = True
            ranked_logger.info(
                f"RFD3 text conditioning: encoder={self.text_encoder.model_name} "
                f"hidden={self.text_encoder.hidden_dim} -> c_s={c_s} c_token={c_token} "
                f"(v2_cross_attn={self.text_v2_enabled})"
            )

        # Simple constant-feature initializer
        self.token_initializer = TokenInitializer(
            c_s=c_s,
            c_z=c_z,
            c_atom=c_atom,
            c_atompair=c_atompair,
            use_chunked_pll=use_chunked_pll,
            text_projection=text_projection_module,
            text_hidden_projection=text_hidden_projection_module,
            **token_initializer,
        )

        # Diffusion module instantiated to allow for config scripting.
        # If v2.0 cross-attn is enabled, the user passes a text_cross_attn dict in
        # the diffusion_module config (under net.diffusion_transformer) that gets
        # forwarded into LocalTokenTransformer.__init__.
        self.diffusion_module = hydra.utils.instantiate(
            diffusion_module, c_atom=c_atom, c_atompair=c_atompair, c_s=c_s, c_z=c_z
        )

        self.use_classifier_free_guidance = (
            inference_sampler["use_classifier_free_guidance"]
            and inference_sampler["cfg_scale"] != 1.0
        )
        self.cfg_features = list(inference_sampler.pop("cfg_features", []))
        # Register text_pool as a CFG feature when text conditioning is enabled so
        # strip_f zeros it out on the unconditional branch.
        if self.text_encoder is not None and "text_pool" not in self.cfg_features:
            self.cfg_features.append("text_pool")
        # v2.0: also register the per-token text features so they get zeroed for the
        # unconditional CFG branch (and skip shape-based cropping inside strip_f).
        if self.text_v2_enabled:
            for k in ("text_hidden", "text_hidden_proj", "text_mask"):
                if k not in self.cfg_features:
                    self.cfg_features.append(k)

        # ... initialize the inference sampler, which performs a full diffusion rollout during inference
        self.inference_sampler = ConditionalDiffusionSampler(**inference_sampler)

        # v1.2 LoRA fine-tuning: wrap targeted Linear modules, then freeze all
        # non-LoRA / non-text-projection params.
        if lora is not None:
            from rfd3.model.text_conditioning.lora import (
                apply_lora,
                freeze_all_but_lora_and_modules,
            )

            n_replaced = apply_lora(
                self,
                target_suffixes=tuple(lora.get("target_suffixes", ["to_q", "to_k", "to_v", "to_o"])),
                r=int(lora.get("r", 16)),
                alpha=float(lora.get("alpha", lora.get("r", 16))),
                dropout=float(lora.get("dropout", 0.0)),
                exclude_prefixes=tuple(lora.get("exclude_prefixes", ["text_encoder"])),
            )
            # Keep text_projection trainable. text_encoder params stay frozen because
            # FrozenBiomedBERT sets requires_grad=False and it's in exclude_prefixes
            # so it never got LoRA-wrapped.  For v2.0 we also keep
            # text_hidden_projection and the GatedCrossAttention modules trainable.
            default_prefixes = ["token_initializer.text_projection"]
            if self.text_v2_enabled:
                default_prefixes += [
                    "token_initializer.text_hidden_projection",
                    "diffusion_module.diffusion_transformer.text_cross_attn_blocks",
                ]
            trainable_prefixes = list(lora.get("trainable_prefixes", default_prefixes))
            n_trainable, n_total = freeze_all_but_lora_and_modules(
                self, trainable_prefixes=trainable_prefixes
            )
            ranked_logger.info(
                f"RFD3 LoRA applied: wrapped {n_replaced} Linear modules "
                f"(targets={list(lora.get('target_suffixes', ['to_q','to_k','to_v','to_o']))}, r={int(lora.get('r', 16))}). "
                f"Trainable params: {n_trainable:,} / {n_total:,}"
            )

    def _maybe_encode_text(self, input: dict) -> None:
        """If `function_text` is present and text features absent, encode in-place.

        Mutates input["f"] to add `text_pool` (v1.3) and, when v2.0 cross-attn is
        enabled, `text_hidden` + `text_mask` as well. No-op if text conditioning
        is disabled or if the caller (trainer / dataset) has pre-cached features.
        """
        if self.text_encoder is None:
            return
        f = input["f"]
        # If pool already cached:
        #   - v1.3 path: nothing to do.
        #   - v2.0 path: also need text_hidden + text_mask. If they are also
        #     cached we are done; else we have to re-encode (the encoder lookup
        #     gives us all three in one call).
        pool_cached = "text_pool" in f
        v2_cached = ("text_hidden" in f) and ("text_mask" in f)
        if pool_cached and (not self.text_v2_enabled or v2_cached):
            return
        texts = input.get("function_text", None)
        if texts is None:
            return  # caller did not request text conditioning
        if isinstance(texts, str):
            texts = [texts]
        device = f["restype"].device
        out = self.text_encoder(texts, device=device)
        # FrozenBiomedBERT returns batched tensors [1, ...]. RFD3 operates on a
        # single example (no batch dim on f's tensors), so we squeeze the leading
        # batch dim to match the rest of `f`.
        if isinstance(out, dict):
            for k, v in out.items():
                if v.ndim >= 1 and v.shape[0] == 1:
                    out[k] = v.squeeze(0)
            f["text_pool"] = out["text_pool"]
            f["text_hidden"] = out["text_hidden"]
            f["text_mask"] = out["text_mask"]
        else:
            if out.ndim == 2 and out.shape[0] == 1:
                out = out.squeeze(0)
            f["text_pool"] = out  # legacy path

    def _maybe_project_text_hidden(self, input: dict) -> None:
        """v2.0: project cached/online text_hidden -> text_hidden_proj before TokenInitializer.

        We project here (rather than inside TokenInitializer) so that strip_f for
        the CFG unconditional branch can zero `text_hidden_proj` directly without
        having to re-run a projection on the zeroed text_hidden.
        """
        if not self.text_v2_enabled:
            return
        f = input["f"]
        if "text_hidden_proj" in f:
            return
        if "text_hidden" not in f:
            return
        proj = self.token_initializer.text_hidden_projection
        if proj is None:
            return
        # Cast to module weight dtype to avoid bf16/fp32 mismatches.
        weight = proj.proj.weight
        text_hidden = f["text_hidden"].to(dtype=weight.dtype)
        f["text_hidden_proj"] = proj(text_hidden)

    def forward(
        self,
        input: dict,
        coord_atom_lvl_to_be_noised: torch.Tensor = None,
        n_cycle=None,
        **_,
    ) -> dict:
        # Text conditioning: optionally populate input["f"]["text_pool"] (v1.3)
        # and text_hidden/text_mask (v2.0) before the initializer. Then project
        # text_hidden -> text_hidden_proj so it is available in `f` for the
        # downstream LocalTokenTransformer cross-attn blocks.
        self._maybe_encode_text(input)
        self._maybe_project_text_hidden(input)
        initializer_outputs = self.token_initializer(input["f"])

        if self.training:
            # Single denoising step
            return self.diffusion_module(
                X_noisy_L=input["X_noisy_L"],
                t=input["t"],
                f=input["f"],
                n_recycle=n_cycle,
                **initializer_outputs,
            )  # [D, L, 3]
        else:
            if self.use_classifier_free_guidance:
                f_ref = strip_f(input["f"], self.cfg_features)
                ref_initializer_outputs = self.token_initializer(f_ref)
            else:
                f_ref = None
                ref_initializer_outputs = None

            return self.inference_sampler.sample_diffusion_like_af3(
                f=input["f"],
                f_ref=f_ref,  # for cfg
                diffusion_module=self.diffusion_module,
                diffusion_batch_size=coord_atom_lvl_to_be_noised.shape[0],
                coord_atom_lvl_to_be_noised=coord_atom_lvl_to_be_noised,
                # Forwarded as **kwargs:
                initializer_outputs=initializer_outputs,
                ref_initializer_outputs=ref_initializer_outputs,  # for cfg
            )
