#!/usr/bin/env python
"""Build a ProteinChat-style dataset directly from RCSB PDB.

Output: a parquet with the following columns
  example_id          : str   {['rcsb_pdb']}{PDBID}{CHAIN}{[]} -- atomworks 4-bracket format
  pdb_id              : str   4-letter code, lowercase
  chain               : str   author chain id
  entity_id           : str   numeric polymer entity id within entry
  sequence            : str   one-letter AA
  sequence_length     : int
  function_text       : str   concatenation of best-quality text fields available
  text_source         : str   which fields contributed (csv-style "title;abstract;desc")
  paper_pubmed_id     : int|null
  resolution          : float|null

Filters applied:
  1. RCSB Search API: protein-only entry, single polymer-entity, length [64, 1024], experimental
  2. Sequence is 100% standard 20 AA
  3. function_text length >= 30 chars (drop near-empty entries)

Run on lthpc (where RCSB is reachable):
  python build_rcsb_proteinchat_dataset.py \
      --out_dir /data/workspace/caiqingran/protein_design_v2/data_proteinchat \
      --batch_size 80 \
      --max_workers 6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
DATA_URL = "https://data.rcsb.org/graphql"

STD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# GraphQL query for one batch of polymer_entity ids.
# Polymer entity ids are like "101M_1" -> entry 101M, entity 1.
GQL_QUERY = """
query Batch($ids: [String!]!) {
  polymer_entities(entity_ids: $ids) {
    rcsb_id
    entity_poly { pdbx_seq_one_letter_code_can rcsb_sample_sequence_length }
    rcsb_polymer_entity {
      pdbx_description
      rcsb_macromolecular_names_combined { name }
    }
    rcsb_polymer_entity_container_identifiers { auth_asym_ids }
    entry {
      rcsb_id
      struct { title pdbx_descriptor }
      struct_keywords { pdbx_keywords text }
      rcsb_primary_citation { title pdbx_database_id_PubMed }
      pubmed { rcsb_pubmed_abstract_text }
      rcsb_entry_info { resolution_combined }
      exptl { method }
    }
  }
}
""".strip()


def search_all_polymer_entity_ids(min_len: int, max_len: int) -> list[str]:
    """Page through the RCSB Search API for all qualifying polymer_entity ids."""
    ids: list[str] = []
    page = 10000
    start = 0
    while True:
        body = {
            "query": {
                "type": "group",
                "logical_operator": "and",
                "nodes": [
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.selected_polymer_entity_types", "operator": "exact_match", "value": "Protein (only)"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "entity_poly.rcsb_sample_sequence_length", "operator": "range", "value": {"from": min_len, "to": max_len}}},
                ],
            },
            "return_type": "polymer_entity",
            "request_options": {"paginate": {"start": start, "rows": page}, "results_content_type": ["experimental"]},
        }
        r = requests.post(SEARCH_URL, json=body, timeout=60)
        r.raise_for_status()
        data = r.json()
        total = data["total_count"]
        rs = data.get("result_set") or []
        if not rs:
            break
        ids.extend(x["identifier"] for x in rs)
        print(f"[search] {len(ids)}/{total}", file=sys.stderr)
        if len(ids) >= total:
            break
        start += page
    return ids


def gql_batch(ids: list[str], session: requests.Session, retry: int = 3) -> list[dict]:
    """Run one GraphQL batch. Returns the polymer_entities list from the response."""
    payload = {"query": GQL_QUERY, "variables": {"ids": ids}}
    last_err = None
    for attempt in range(retry):
        try:
            r = session.post(DATA_URL, json=payload, timeout=60)
            if r.status_code == 200:
                data = r.json()
                if data.get("errors"):
                    last_err = data["errors"]
                else:
                    return data["data"]["polymer_entities"] or []
            else:
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:  # noqa: BLE001
            last_err = repr(e)
        time.sleep(2 ** attempt)
    print(f"[gql] FAILED batch {ids[:3]}... err={last_err}", file=sys.stderr)
    return []


def extract_row(pe: dict) -> dict | None:
    """Convert a single polymer_entity GraphQL response to a flat dict."""
    if not pe:
        return None
    rcsb_id = pe.get("rcsb_id")  # like "101M_1"
    if not rcsb_id or "_" not in rcsb_id:
        return None
    pdb_id, entity_id = rcsb_id.split("_", 1)
    pdb_id = pdb_id.lower()

    poly = pe.get("entity_poly") or {}
    seq = (poly.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").replace(" ", "").upper()
    seq_len = poly.get("rcsb_sample_sequence_length") or len(seq)

    if not seq or not (64 <= len(seq) <= 1024):
        return None
    # Standard 20 AA only (drop X, B, Z, U, O etc.)
    if not set(seq).issubset(STD_AA):
        return None

    poly_ent = pe.get("rcsb_polymer_entity") or {}
    desc_field = poly_ent.get("pdbx_description") or ""
    macro_names = poly_ent.get("rcsb_macromolecular_names_combined") or []
    macro_text = "; ".join(n.get("name", "") for n in macro_names if n.get("name"))

    auth_ids = (pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("auth_asym_ids") or []
    chain = auth_ids[0] if auth_ids else "A"

    entry = pe.get("entry") or {}
    struct = entry.get("struct") or {}
    title = struct.get("title") or ""
    descriptor = struct.get("pdbx_descriptor") or ""
    sk = entry.get("struct_keywords") or {}
    keywords = sk.get("pdbx_keywords") or sk.get("text") or ""

    citation = entry.get("rcsb_primary_citation") or {}
    paper_title = citation.get("title") or ""
    pubmed_id_raw = citation.get("pdbx_database_id_PubMed")
    try:
        pubmed_id = int(pubmed_id_raw) if pubmed_id_raw else None
    except (TypeError, ValueError):
        pubmed_id = None

    pubmed = entry.get("pubmed") or {}
    abstract = pubmed.get("rcsb_pubmed_abstract_text") or ""

    info = entry.get("rcsb_entry_info") or {}
    res_list = info.get("resolution_combined") or []
    resolution = float(res_list[0]) if res_list else None

    # Build text in priority order: pubmed abstract > paper title > polymer entity desc > entry title.
    pieces: list[str] = []
    sources: list[str] = []
    if abstract and len(abstract) > 30:
        pieces.append(abstract.strip())
        sources.append("abstract")
    if paper_title and paper_title.strip():
        pieces.append(paper_title.strip())
        sources.append("paper_title")
    if desc_field and len(desc_field) > 5:
        pieces.append(desc_field.strip())
        sources.append("polymer_entity_desc")
    if macro_text and macro_text not in pieces:
        pieces.append(macro_text)
        sources.append("macro_names")
    if title and title.strip() and title.strip() not in pieces:
        pieces.append(title.strip())
        sources.append("entry_title")

    function_text = ". ".join(p.rstrip(".") for p in pieces if p)
    if len(function_text) < 30:
        return None

    return {
        "example_id": f"{{['rcsb_pdb']}}{{{pdb_id}}}{{{chain}}}{{[]}}",
        "pdb_id": pdb_id,
        "chain": chain,
        "entity_id": entity_id,
        "sequence": seq,
        "sequence_length": int(seq_len),
        "function_text": function_text,
        "text_source": ";".join(sources),
        "paper_pubmed_id": pubmed_id,
        "resolution": resolution,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", required=True, type=Path)
    p.add_argument("--batch_size", type=int, default=80)
    p.add_argument("--max_workers", type=int, default=6)
    p.add_argument("--min_len", type=int, default=64)
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--max_entries", type=int, default=None,
                   help="Optional cap for testing.")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[step 1] enumerate polymer_entity ids", file=sys.stderr)
    t0 = time.time()
    ids = search_all_polymer_entity_ids(args.min_len, args.max_len)
    print(f"  {len(ids):,} ids ({time.time()-t0:.1f}s)", file=sys.stderr)
    if args.max_entries:
        ids = ids[: args.max_entries]
        print(f"  capped at {len(ids):,} (--max_entries)", file=sys.stderr)

    # Save raw id list as a simple checkpoint.
    (args.out_dir / "polymer_entity_ids.txt").write_text("\n".join(ids))

    print("[step 2] GraphQL batch fetch", file=sys.stderr)
    batches = [ids[i : i + args.batch_size] for i in range(0, len(ids), args.batch_size)]
    print(f"  {len(batches):,} batches of <= {args.batch_size}", file=sys.stderr)

    rows: list[dict] = []
    n_done = 0
    n_kept = 0
    t0 = time.time()
    session = requests.Session()
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futs = {ex.submit(gql_batch, b, session): i for i, b in enumerate(batches)}
        for fut in as_completed(futs):
            pes = fut.result()
            for pe in pes:
                row = extract_row(pe)
                if row is not None:
                    rows.append(row)
                    n_kept += 1
            n_done += 1
            if n_done % 50 == 0 or n_done == len(batches):
                dt = time.time() - t0
                print(
                    f"  batch {n_done}/{len(batches)}  kept={n_kept:,}  "
                    f"{dt:6.1f}s  {n_done/max(dt,1):.1f} batches/s",
                    file=sys.stderr,
                )

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["pdb_id", "chain"])
    out_pq = args.out_dir / "rcsb_proteinchat_full.parquet"
    df.to_parquet(out_pq, index=False)
    print(f"[OUT] {out_pq}  rows={len(df):,}", file=sys.stderr)


if __name__ == "__main__":
    main()
