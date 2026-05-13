#!/usr/bin/env python
"""Generate architecture diagrams for the two protein-agent designs via OpenRouter.

Phase 1: MIRA-style (Qwen2.5 agent + tool dispatcher + RFD3/MPNN/Boltz)
Phase 2: End2end Diffusion Agent (latent thought tokens injected into RFD3)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

import requests

API_KEY = os.environ["OPENROUTER_API_KEY"]
BASE = "https://openrouter.ai/api/v1"

PHASE1_PROMPT = """\
A clean, professional, technical architecture diagram for an AI system named
"Phase 1: Protein-MIRA — Tool-orchestrating Multimodal Reasoning Agent for
Multi-step Enzyme Design".

The diagram should be horizontally arranged, in 4 columns, with clear arrows
showing data flow. White background, 1792x1024 wide-format. Use distinct
boxes with rounded corners, color-coded by role.

LAYOUT (left to right):

[Column 1 — INPUT, top-left]
- A box titled "User Request" containing the example text:
  '"Design an enzyme catalyzing myo-inositol oxidation, ~280 AA monomer,
  using a non-heme diiron center"'

[Column 2 — AGENT, center-left, BIG box]
- A large rounded box titled "Qwen2.5-7B-Instruct Agent (LoRA r=64)"
  - Subtitle: "Protein-MIRA reasoning controller"
  - Internal: shows the agent looping 5 times (steps 1-5)
  - Each step output is a card showing two parts side by side:
       <reason> 200-400 word reasoning </reason>
       <action> JSON tool call </action>
  - Show 5 such cards stacked: step1 (planning, no struct), step2 (motif),
    step3 (pocket), step4 (backbone), step5 (complex)

[Column 3 — TOOL DISPATCHER, center-right]
- A diamond decision node "Action Parser & Tool Dispatcher"
- Branches into 5 tool boxes vertically arranged, each with name and input:
  1. "rfd3_motif_scaffold": motif residues + length → step2.pdb
  2. "rfd3_elaborate": prev.pdb + new constraints → step3.pdb / step4.pdb
  3. "proteinmpnn_design": pdb → sequence
  4. "boltz_dock": sequence + ligand SMILES → step5.pdb
  5. "v2.0 RFD3 single-shot fallback": function text + length → full pdb
  Color these tool boxes blue.

[Column 4 — OUTPUT TRAJECTORY, right]
- A vertical timeline showing 5 step outputs:
  step1: text-only (no PDB, light gray box)
  step2: text + step2.pdb thumbnail (motif residues)
  step3: text + step3.pdb thumbnail (pocket)
  step4: text + step4.pdb thumbnail (full backbone scaffold)
  step5: text + step5.pdb thumbnail (full enzyme + bound ligand)
  Each labeled with reasoning + structure on the same row.

ARROWS:
- User Request → Agent
- Agent step k <action> → Tool Dispatcher → corresponding tool
- Tool output PDB → "PDB → Text Summary" small box → back into Agent for step k+1
  (this is the FEEDBACK LOOP, draw with a curved dashed arrow going back left)
- Each step's PDB also routed right into Output Trajectory column

LEGEND at bottom-left, small font:
- Solid arrow = forward data flow
- Dashed arrow = feedback loop
- Trainable (LoRA): Qwen2.5 agent only (highlighted with green border)
- Frozen: all RFD3 / MPNN / Boltz tools (gray border)
- Communication interface: TEXT + JSON (key MIRA characteristic)

TITLE at top: "Phase 1: Protein-MIRA — Modular agent orchestrating diffusion tools via text/JSON interface"

SUBTITLE: "1500 MCSA-derived trajectories · Qwen2.5-7B + LoRA SFT · 5-step protocol (motif → pocket → backbone → complex)"

Use professional technical style, similar to ML system architecture diagrams
in NeurIPS/ICML papers. Crisp typography, no decorations, no human figures.
"""


PHASE2_PROMPT = """\
A clean, professional, technical architecture diagram for an AI system named
"Phase 2: Protein-RIDE — End-to-End Reasoning-Integrated Diffusion Editing for
Enzyme Design (Latent Thought Injection)".

The diagram should be horizontally arranged, white background, 1792x1024,
showing how reasoning hidden states bypass the text bottleneck and directly
condition the RFD3 diffusion process.

LAYOUT (left to right):

[Column 1 — INPUT, top-left]
- A box "User Request + Step History"
- Below it a small box "Step k-1 PDB" with an arrow into a small "Structure
  Encoder (ESM3 / Pifold)" labeled "→ structure embeddings"

[Column 2 — MLLM, large central-left box]
- A big rounded box: "Qwen2.5-7B-Instruct (Joint LoRA r=64)"
- Inside: token stream showing
    [reasoning_text_tokens (visible English text, e.g. "the diiron motif requires...")]
    followed by 8 SPECIAL TOKENS shown as colored squares with labels:
    <thought_for_diffusion_1>, <thought_2>, ... <thought_8>
- Highlight each special token's "last hidden state" (4096-d) extracted, drawn
  as 8 small vertical bars stacked.
- Above this MLLM box write "Trainable: LoRA + 8 special token embeddings"
  in green text.

[Column 3 — BRIDGE, center, narrow]
- An arrow from the 8 hidden-state bars labeled "[B, 8, 4096]"
- Into a yellow box: "ThoughtProjector"
  - "Linear(4096 → 768) zero-init"
  - "+ LayerNorm"
  - "+ pool over 8 → 768"
- Output: "[B, 8, 768] thought tokens" labeled as "K/V for cross-attn"

[Column 4 — RFD3, large central-right box]
- A big rounded box: "v2.0 RFD3 (LoRA r=32, hot-start from epoch-573 ckpt)"
- Inside, show the 18 LocalTokenTransformer blocks as 18 small horizontal bars
- Mark blocks 6, 12, 18 in red as "Cross-Attention with thought tokens
  (replaces PubMedBERT pool/hidden)"
- Show: "Q from protein S_I" and "K/V from thought tokens" arrows
- Below: "Diffusion denoising t=T → t=0" with a noise-to-clean visual progression
- Highlight: "PubMedBERT-large NO LONGER USED" (with strikethrough or "removed" tag)

[Column 5 — OUTPUT, right]
- "Step k Structure (PDB)"
- An arrow back left curving to feed into Structure Encoder for step k+1
  (feedback loop drawn as DASHED bold arrow)

[Bottom strip — JOINT LOSS]
A horizontal joint loss bar at the bottom showing:
   L_total = L_NTP(reasoning text) + λ_diff·L_diffusion(structure)
            + λ_cons·L_consistency(step k vs step k-1) + λ_pool_reg·||·||²
- All loss arrows connect to both MLLM and RFD3 boxes (joint optimization)

LEGEND at bottom-left:
- Green border = Trainable (LoRA r=64 on Qwen, LoRA r=32 on RFD3,
  ThoughtProjector full, special token embeddings full)
- Gray border = Frozen base weights
- Solid black arrow = forward
- Dashed arrow = feedback / multi-step loop
- KEY DIFFERENCE FROM PHASE 1: NO TEXT INTERFACE between agent and diffusion;
  reasoning enters diffusion as 768-d hidden states directly.

TITLE at top: "Phase 2: Protein-RIDE — Latent thought injection for end-to-end reasoning-conditioned protein diffusion"

SUBTITLE: "5000+ trajectories · Joint LoRA (Qwen2.5 + v2.0 RFD3) · 8 latent
thought tokens replace PubMedBERT-large as cross-attention K/V source"

Use the same crisp NeurIPS/ICML paper style as Phase 1. Show the ESSENTIAL
INNOVATION: the dashed bridge between MLLM hidden states and RFD3 cross-attn
that replaces text. No human figures.
"""


def call_openrouter_image(prompt: str, model: str = "openai/gpt-5.4-image-2") -> dict:
    """Call OpenRouter image-generation endpoint."""
    url = f"{BASE}/images/generations"
    payload = {
        "model": model,
        "prompt": prompt,
        "n": 1,
        "size": "1792x1024",
    }
    resp = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=300,
    )
    return {"status": resp.status_code, "body": resp.text}


def call_openrouter_chat_image(prompt: str, model: str = "openai/gpt-5.4-image-2") -> dict:
    """Some OpenRouter image models are accessed via /chat/completions with
    multimodal output. Fall back here if /images/generations fails."""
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
        timeout=300,
    )
    return {"status": resp.status_code, "body": resp.text}


def list_models():
    url = f"{BASE}/models"
    resp = requests.get(url, headers={"Authorization": f"Bearer {API_KEY}"}, timeout=60)
    return resp.json()


def save_image_from_response(resp_body: str, output_path: Path) -> bool:
    """Try to extract image (b64 or url) from response body."""
    try:
        data = json.loads(resp_body)
    except Exception:
        return False

    # OpenAI-style images endpoint: {"data": [{"b64_json": "..."}]}
    if "data" in data and isinstance(data["data"], list):
        for item in data["data"]:
            if "b64_json" in item:
                output_path.write_bytes(base64.b64decode(item["b64_json"]))
                return True
            if "url" in item:
                img = requests.get(item["url"], timeout=120).content
                output_path.write_bytes(img)
                return True

    # Chat completions style: choices[0].message.images[].image_url.url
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
                    img_bytes = requests.get(u, timeout=120).content
                    output_path.write_bytes(img_bytes)
                    return True
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=Path,
                   default=Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/diagrams"))
    p.add_argument("--model", default="openai/gpt-5.4-image-2")
    p.add_argument("--list", action="store_true", help="just list available models")
    args = p.parse_args()

    if args.list:
        models = list_models()
        # Filter image-capable
        ids = []
        for m in models.get("data", []):
            mid = m.get("id", "")
            modes = m.get("supported_modalities", []) or m.get("output_modalities", [])
            if "image" in str(modes).lower() or "image" in mid.lower():
                ids.append(mid)
        for i in ids:
            print(i)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for name, prompt in [("phase1_protein_mira", PHASE1_PROMPT),
                          ("phase2_protein_ride_latent", PHASE2_PROMPT)]:
        print(f"\n=== Generating {name} ===")
        out_path = args.out_dir / f"{name}.png"

        # Try /images/generations first
        print("  trying /images/generations ...")
        r = call_openrouter_image(prompt, model=args.model)
        print(f"  status={r['status']}")
        if r["status"] == 200 and save_image_from_response(r["body"], out_path):
            print(f"  saved → {out_path}")
            continue
        else:
            print(f"  body[:300]={r['body'][:300]}")

        # Fall back to chat completions
        print("  fallback /chat/completions ...")
        r = call_openrouter_chat_image(prompt, model=args.model)
        print(f"  status={r['status']}")
        if r["status"] == 200 and save_image_from_response(r["body"], out_path):
            print(f"  saved → {out_path}")
            continue
        else:
            print(f"  body[:500]={r['body'][:500]}")

        print(f"  ❌ both endpoints failed for {name}")


if __name__ == "__main__":
    main()
