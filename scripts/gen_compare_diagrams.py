#!/usr/bin/env python
"""Generate two comparison diagrams via OpenRouter:
1. BioReason-Pro architecture (Multimodal LLaVA-style + explicit text CoT)
2. Our Phase 2 (Protein-RIDE: latent thought bridge to RFD3 + structure generation)

Both diagrams should be in matched style for direct visual comparison.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path

import requests

API_KEY = os.environ["OPENROUTER_API_KEY"]
BASE = "https://openrouter.ai/api/v1"

BIOREASON_PROMPT = """\
A clean professional ML system architecture diagram in NeurIPS/ICML paper style.

TITLE at top in bold:
"BioReason-Pro: Multimodal LLM for Protein Function PREDICTION"
"(Explicit Text CoT, no latent reasoning, no structure generation)"

LAYOUT — horizontal flow,5 columns,white background,1792x1024:

[Column 1 — INPUT, top-left]
- A box "User Input"
- Items inside:
  - "Protein sequence"
  - "Organism: Homo sapiens"
  - "(optional) InterPro domains, GO context"

[Column 2 — ENCODERS (parallel branches), wide]
- 3 boxes stacked vertically, all colored gray (FROZEN):
  - "ESM3 protein encoder (frozen)"
    Output: protein embedding [L_protein, 4096-d]
  - "GO graph encoder (frozen)"
    Output: GO embedding [N_go, 4096-d]
  - "Text tokenizer (no encoder, just IDs)"
    Output: text token IDs

[Column 3 — TOKEN ASSEMBLY]
- A box titled "Embedding Injection (LLaVA-style)"
- Visual: a sequence of token boxes stacked horizontally:
  [text_emb_1] [text_emb_2] ... [<|protein_pad|>] x N → REPLACED → [ESM3 emb] x N ...
  ... [<|go_graph_pad|>] x M → REPLACED → [GO emb] x M ... [text_emb_K]
- Highlight in RED:
  "Special tokens <|protein_pad|> + <|go_graph_pad|> are POSITION HOLDERS, replaced
   by ESM3 / GO embeddings BEFORE going into LLM"
- Crucial: NO learnable thought tokens, NO latent reasoning bridge

[Column 4 — LLM, central, big rounded box, GREEN border (TRAINABLE LoRA)]
- "Qwen3-4B (LLM, LoRA fine-tune)"
- Inside the box, show autoregressive token generation:
   "<think>"
   "The protein contains a Rossmann-fold domain..."
   "Based on InterPro IPR036291, it likely binds NAD..."
   "GO terms predicted: GO:0005524 (ATP binding)..."
   "</think>"
   ""
   "<answer>"
   "{...GO terms...}"
   "</answer>"
- Highlight: "All reasoning is EXPLICIT TEXT — readable by user, supervised by NTP cross-entropy loss"

[Column 5 — OUTPUT, top-right]
- "Generated text response (TEXT ONLY)"
- Items:
  "✓ <think> reasoning paragraph (visible to user)"
  "✓ <answer> structured GO terms"
  "❌ NO 3D structure generated"
  "❌ NO latent thought bridge"

[Bottom strip — TRAINING]
A horizontal bar showing:
"Training: SFT on 130K proteins with synthetic reasoning traces from GPT-5"
"Loss: standard next-token-prediction on reasoning + answer"
"Then: RL (GRPO) for accuracy"

LEGEND at bottom-left:
- Green border = Trainable (LLM LoRA + GO graph encoder, projection layer)
- Gray border = Frozen (ESM3, partial GO model)
- Solid arrows = forward dataflow

KEY DIFFERENCE callout (red box, prominent):
"🔑 BioReason-Pro: TEXT-ONLY OUTPUT.
 Multimodal embedding injection (LLaVA-style), but reasoning is plain
 explicit natural language CoT inside <think>...</think>.
 NO structure generation. NO latent bridge."

Use exactly the same visual style (boxes, colors, arrows) as a typical
NeurIPS architecture diagram. No human figures, no decorations.
"""


PHASE2_PROMPT = """\
A clean professional ML system architecture diagram in NeurIPS/ICML paper style,
EXACTLY MATCHING the visual style (rounded boxes, color coding, fonts) of the
companion BioReason-Pro figure for direct comparison.

TITLE at top in bold:
"Our Phase 2 (Protein-RIDE): Multi-step Reasoning + Structure GENERATION"
"(Explicit text CoT + latent thought bridge → diffusion editor)"

LAYOUT — horizontal flow,5 columns,white background,1792x1024:

[Column 1 — INPUT, top-left]
- A box "User Request"
- Items inside:
  - "Function description: 'Design enzyme that oxidizes myo-inositol...'"
  - "Target length: 280 AA"
  - "(loop) Step k-1 PDB structure (encoded by ESM3 → 64 visual tokens)"

[Column 2 — MLLM, central-left, BIG rounded box, GREEN border (TRAINABLE LoRA)]
- "Qwen2.5-7B + LoRA r=64"
- Inside: show two-part autoregressive emission:
   ""## step 3""
   "<reason>"
   "Based on the extracted pocket.pdb, the pocket adopts a bowl-like cavity..."
   "Polar inner core surrounded by hydrophobic outer shell..."
   "</reason>"
   ""
   "<thought_for_diffusion_1>  <-- special token, hidden state extracted"
   "<thought_for_diffusion_2>  <-- 4096-d hidden"
   "..."
   "<thought_for_diffusion_8>"
   "</step>"

- Highlight (orange callout):
  "DUAL OUTPUT:
    (a) reasoning TEXT — readable by user, NTP loss supervised
    (b) 8 thought tokens whose HIDDEN STATES (4096-d each) bridge to diffusion"

[Column 3 — BRIDGE, narrow center]
- An arrow from the 8 thought hidden states (drawn as 8 colored bars)
  labeled "[8, 4096]"
- Yellow box: "ThoughtProjector"
  - "Linear(4096 → 768) zero-init"
  - "+ LayerNorm"
- Output: "[8, 768]" labeled "K/V for cross-attention"

[Column 4 — RFD3 Diffusion, central-right, BIG rounded box, GREEN border (TRAINABLE LoRA r=32)]
- "v2.0 RFD3 (LoRA r=32, hot-start from epoch-571 ckpt)"
- Inside: show 18 LocalTokenTransformer blocks; mark blocks 6, 12, 18 in RED:
  "Cross-Attention with thought tokens (K/V from MLLM hidden state)"
- Below: visualize "Diffusion denoising t=T → t=0" — show transition from noise (Gaussian dots) to clean structure (ribbon protein)
- Annotation: "PubMedBERT replaced by MLLM thought hidden state"

[Column 5 — OUTPUT, right]
- "Multi-step trajectory (TEXT + STRUCTURE)"
- 5 stacked rows:
   "Step 1: text reasoning only"
   "Step 2: text + step2.pdb (motif residues)"
   "Step 3: text + step3.pdb (pocket)"
   "Step 4: text + step4.pdb (backbone)"
   "Step 5: text + step5.pdb (full enzyme + ligand)"
- Beside each: a small protein structure thumbnail
- Loop arrow back to Column 1: "Step k PDB → ESM3 encoder → 64 visual tokens fed back to MLLM for step k+1"

[Bottom strip — TRAINING]
"Training: Phase 1 SFT on 1500 MCSA trajectories (Claude-synthesized reasoning)"
"+ Phase 2 joint LoRA: MLLM + RFD3 with combined loss"
"L_total = L_NTP(reasoning) + L_NTP(thought tokens) + λ·L_diffusion + λ·L_consistency"

LEGEND at bottom-left:
- Green border = Trainable (Qwen2.5 LoRA r=64 + RFD3 LoRA r=32 + ThoughtProjector + 8 special token embeddings)
- Gray border = Frozen base weights (Qwen and RFD3 backbone)
- Solid black arrow = forward
- Dashed arrow = multi-step feedback loop

KEY DIFFERENCE callout (prominent red box):
"🔑 Phase 2: TEXT + STRUCTURE OUTPUT.
 Latent thought bridge (8 hidden states) directly drives diffusion cross-attn,
 bypassing text bottleneck for 3D geometric precision.
 Multi-step trajectory (motif → pocket → backbone → complex)."

Use the SAME visual conventions as the BioReason-Pro figure for one-to-one comparison.
"""


COMPARISON_PROMPT = """\
A clean side-by-side comparison figure in ML paper style, white background, 1792x1024.

LEFT HALF — "BioReason-Pro (function PREDICTION)":
- Compact mini-architecture showing:
  Input(seq + organism) → ESM3+GO embeddings injected into <|*_pad|> → Qwen LLM →
  Output: <think>text reasoning</think> + <answer>GO terms</answer>
- Key tag: "Explicit text CoT, multimodal embedding injection (LLaVA-style)"
- Output color: BLUE for text-only

RIGHT HALF — "Phase 2 / Protein-RIDE (function-conditioned GENERATION)":
- Compact mini-architecture:
  Input(function text + step history) → MLLM → reasoning text + 8 thought tokens →
  ThoughtProjector → RFD3 cross-attention → Diffusion → Step k structure
  + feedback loop to next step
- Key tag: "Latent thought bridge to diffusion, multi-step generation"
- Output color: GREEN for text + structure

CENTER VERTICAL DIVIDER — labeled "vs"

BOTTOM STRIP — comparison table 4 columns:

| Aspect              | BioReason-Pro      | Phase 2 (RIDE)     |
|---------------------|--------------------|--------------------|
| Task direction      | seq → function     | function → seq+structure |
| Reasoning form      | explicit text only | text + latent thought    |
| Multi-step?         | single-pass        | 5-step trajectory  |
| Output structure?   | ❌ no              | ✅ 5 PDBs          |
| Down-stream driver  | LLM token decoder  | Diffusion (RFD3)   |
| Latent bridge?      | ❌ pure text       | ✅ 8 hidden states |
| Faithfulness        | text CoT(may drift)| latent (by-design)|
| Training data       | 130K SFT + RL      | 1500 MCSA SFT + Phase2 joint LoRA |

TITLE at top: "BioReason-Pro vs Phase 2 (Protein-RIDE) — Architecture Comparison"

Show clear visual separation; use matching color coding across both halves
(green for trainable modules, gray for frozen, red for the KEY DIFFERENCE).

No human figures. NeurIPS paper style.
"""


def call_chat_image(prompt: str, model: str = "openai/gpt-5.4-image-2") -> dict:
    url = f"{BASE}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["image", "text"],
    }
    resp = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=600,
    )
    return {"status": resp.status_code, "body": resp.text}


def save_image_from_response(resp_body: str, output_path: Path) -> bool:
    try:
        data = json.loads(resp_body)
    except Exception:
        return False
    if "choices" in data:
        for choice in data["choices"]:
            msg = choice.get("message", {})
            for img in msg.get("images", []):
                u = img.get("image_url", {}).get("url")
                if u and u.startswith("data:image"):
                    b64 = u.split(",", 1)[1]
                    output_path.write_bytes(base64.b64decode(b64))
                    return True
                if u and u.startswith("http"):
                    output_path.write_bytes(requests.get(u, timeout=120).content)
                    return True
    if "data" in data and isinstance(data["data"], list):
        for item in data["data"]:
            if "b64_json" in item:
                output_path.write_bytes(base64.b64decode(item["b64_json"]))
                return True
            if "url" in item:
                output_path.write_bytes(requests.get(item["url"], timeout=120).content)
                return True
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out_dir",
        type=Path,
        default=Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/diagrams"),
    )
    p.add_argument("--model", default="openai/gpt-5.4-image-2")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    diagrams = [
        ("bioreason_pro_arch", BIOREASON_PROMPT),
        ("our_phase2_protein_ride_arch", PHASE2_PROMPT),
        ("bioreason_vs_phase2_comparison", COMPARISON_PROMPT),
    ]

    for name, prompt in diagrams:
        out = args.out_dir / f"{name}.png"
        print(f"\n=== Generating {name} ===")
        r = call_chat_image(prompt, model=args.model)
        print(f"  status={r['status']}")
        if r["status"] == 200 and save_image_from_response(r["body"], out):
            print(f"  saved → {out}")
        else:
            print(f"  ❌ failed; body[:300]={r['body'][:300]}")


if __name__ == "__main__":
    main()
