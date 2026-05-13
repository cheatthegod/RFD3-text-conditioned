"""Frozen biomedical-text encoder for RFD3 text-conditioned fine-tuning (Path A).

Design notes (see RFD3_Text_Conditioned_FineTuning_Plan.md §6):
- Encoder is frozen at all times (no gradient, eval mode).
- Returns the raw [CLS] vector from `last_hidden_state[:, 0, :]`, which empirically
  outperforms the tanh-pooled `pooler_output` for downstream probes.
- Stateless wrt training -- safe to call inside training_step / inference.
"""

from __future__ import annotations

import torch
import torch.nn as nn

DEFAULT_MODEL = (
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
)
# v2.0 default: PubMedBERT-large (1024-dim, 340M, frozen)
DEFAULT_MODEL_V2 = (
    "microsoft/BiomedNLP-PubMedBERT-large-uncased-abstract"
)


class FrozenBiomedBERT(nn.Module):
    """Text encoder producing pooled + per-token features per sample.

    Parameters
    ----------
    model_name : str
        HuggingFace model id. Default is BiomedBERT-base (110M, 768-dim);
        v2.0 swaps to PubMedBERT-large (1024-dim) via the config.
    max_length : int
        Tokenizer truncation / padding length. Prot2Text p99 word count = 163,
        subword expansion ~1.5x; 256 covers the vast majority.
    dtype : torch.dtype
        Precision used for the encoder forward. fp16 is safe for inference.
    return_hidden : bool
        v2.0 cross-attention path: return both pool and per-token hidden states.
        Default False keeps v1.3 contract (return [B, hidden] only).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_length: int = 256,
        dtype: torch.dtype = torch.float16,
        return_hidden: bool = False,
        trust_remote_code: bool = False,
    ):
        super().__init__()
        # Lazy import keeps import-time light when this module is loaded but unused.
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.max_length = int(max_length)
        self._encoder_dtype = dtype
        self.return_hidden = bool(return_hidden)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        encoder = AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote_code, add_pooling_layer=False)
        for p in encoder.parameters():
            p.requires_grad = False
        encoder = encoder.to(dtype=dtype).eval()
        self.encoder = encoder
        self.hidden_dim = int(encoder.config.hidden_size)

    # Ensure encoder stays in eval regardless of outer module.train() calls.
    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def forward(
        self,
        texts: list[str],
        device: torch.device | str,
    ):
        """Encode a list of natural-language strings.

        Returns
        -------
        If return_hidden=False (v1.3 contract):
            text_pool : Tensor [B, hidden_dim] fp32.
        If return_hidden=True (v2.0):
            dict with:
              text_pool   : [B, hidden_dim] fp32
              text_hidden : [B, max_length, hidden_dim] fp32
              text_mask   : [B, max_length] bool (True == valid token)
        """
        tok = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)
        out = self.encoder(**tok)
        pool = out.last_hidden_state[:, 0, :].float()
        if not self.return_hidden:
            # raw [CLS] -- see design notes above.
            return pool
        return {
            "text_pool": pool,
            "text_hidden": out.last_hidden_state.float(),
            "text_mask": tok["attention_mask"].bool(),
        }

    @torch.no_grad()
    def tokenize(self, texts: list[str]) -> dict:
        """Expose tokenizer output for callers that want to cache input_ids.

        Returns a dict with `input_ids`, `attention_mask` as CPU tensors.
        """
        tok = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return dict(tok)
