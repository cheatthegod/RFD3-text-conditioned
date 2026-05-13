#!/usr/bin/env python
"""Parse uniprot_sprot.dat.gz into a parquet with accession + function + EC + length + sequence.

Used by build_v2_full_dataset.py to extend the Prot2Text 244K to ~500K SwissProt-full.

Output schema:
  accession         : str      primary UniProt accession
  organism          : str      OS line (genus/species)
  sequence_length   : int      from SQ line
  sequence          : str      protein AA sequence
  ec_number         : str      semicolon-joined EC numbers, '' if none
  function_text     : str      concatenated CC FUNCTION lines, cleaned

Run:
  python parse_uniprot_sprot.py \\
      --input /data/workspace/caiqingran/protein_design_v2/data/uniprot_sprot.dat.gz \\
      --output /data/workspace/caiqingran/protein_design_v2/data/uniprot_sprot.parquet
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
import time
from pathlib import Path

import pandas as pd

FUNCTION_RE = re.compile(r"CC\s+-!- FUNCTION: ?")
CONT_RE = re.compile(r"^CC\s{7}(.*)$")
EC_RE = re.compile(r"^DE\s+(?:Rec|Sub|Alt)Name: EC=([\w\.\-]+)")
PUB_RE = re.compile(r"\{[A-Za-z0-9:|,\s\.\-]+\}")  # {ECO:...} reference markers
AC_RE = re.compile(r"^AC\s+(.+)$")
OS_RE = re.compile(r"^OS\s+(.+?)(?:\s*\.)?$")
SQ_RE = re.compile(r"^SQ\s+SEQUENCE\s+(\d+)\s+AA;")


def clean_function(text: str) -> str:
    """Strip ECO references and trailing whitespace; collapse multiple spaces."""
    text = PUB_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text.endswith("."):
        return text
    return text + "." if text else ""


def parse(input_path: Path, output_path: Path, max_entries: int | None = None):
    """Iterate entries by their flatfile structure (// terminator) and emit rows."""
    rows = []
    n_in = 0
    n_with_func = 0
    t0 = time.time()
    cur = []  # collected lines for current entry
    opener = gzip.open if str(input_path).endswith(".gz") else open
    with opener(input_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("//"):
                if cur:
                    row = _parse_entry(cur)
                    if row is not None:
                        n_in += 1
                        if row["function_text"]:
                            n_with_func += 1
                        rows.append(row)
                    cur = []
                if max_entries is not None and n_in >= max_entries:
                    break
                if n_in and n_in % 50000 == 0:
                    dt = time.time() - t0
                    print(
                        f"[parse] {n_in:>7d} entries  (with FUNCTION={n_with_func})  "
                        f"{dt:6.1f}s  {n_in/max(dt,1):.0f} ent/s",
                        file=sys.stderr,
                    )
                continue
            cur.append(line.rstrip("\n"))
    print(
        f"[parse] DONE  {n_in} entries  with_function={n_with_func}  "
        f"({time.time()-t0:.1f}s)",
        file=sys.stderr,
    )
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"[parse] wrote {output_path}  rows={len(df)}", file=sys.stderr)


def _parse_entry(lines: list[str]) -> dict | None:
    accession = ""
    organism_lines: list[str] = []
    seq_len = 0
    ec_numbers: list[str] = []
    function_buffer: list[str] = []
    in_function = False
    seq_lines: list[str] = []
    in_sequence = False
    for ln in lines:
        if not accession and ln.startswith("AC"):
            m = AC_RE.match(ln)
            if m:
                first_ac = m.group(1).split(";")[0].strip()
                accession = first_ac
        elif ln.startswith("OS"):
            m = OS_RE.match(ln)
            if m:
                organism_lines.append(m.group(1))
        elif ln.startswith("DE"):
            m = EC_RE.match(ln)
            if m:
                ec_numbers.append(m.group(1))
        elif ln.startswith("CC"):
            if FUNCTION_RE.match(ln):
                # Begin a FUNCTION block
                in_function = True
                tail = FUNCTION_RE.sub("", ln, count=1)
                function_buffer.append(tail.strip())
            elif in_function:
                m = CONT_RE.match(ln)
                if m:
                    function_buffer.append(m.group(1).strip())
                else:
                    in_function = False
        elif ln.startswith("SQ"):
            m = SQ_RE.match(ln)
            if m:
                seq_len = int(m.group(1))
            in_sequence = True
        elif in_sequence and ln.startswith("     "):
            seq_lines.append(ln.replace(" ", "").strip())

    if not accession:
        return None
    return {
        "accession": accession,
        "organism": " ".join(organism_lines).strip().rstrip("."),
        "sequence_length": seq_len,
        "sequence": "".join(seq_lines),
        "ec_number": ";".join(ec_numbers),
        "function_text": clean_function(" ".join(function_buffer)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--max-entries", type=int, default=None)
    args = p.parse_args()
    parse(args.input, args.output, max_entries=args.max_entries)


if __name__ == "__main__":
    main()
