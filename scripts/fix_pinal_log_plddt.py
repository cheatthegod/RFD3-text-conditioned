"""Extract pLDDT from b-factor column of existing PDBs and fill into log."""
import json
import os
from pathlib import Path

LOG = "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/metrics/pinal_inference_log.json"
PDB_DIR = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3/sanity_pinal_clean")


def parse_plddt_from_pdb(pdb_path: Path) -> float:
    """ESMFold writes per-residue pLDDT into the B-factor column.
    We extract CA atom B-factors and average.
    """
    vals = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                try:
                    b = float(line[60:66])
                    vals.append(b)
                except ValueError:
                    continue
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


with open(LOG) as f:
    log = json.load(f)

updated = 0
for acc, v in log.items():
    if v.get("plddt_mean") is not None:
        continue
    pdb = PDB_DIR / f"{acc}.pdb"
    if not pdb.exists():
        continue
    pl = parse_plddt_from_pdb(pdb)
    # Normalize to 0-100 scale (matches other entries that already use 0-100)
    if pl <= 1.0:
        pl = pl * 100.0
    v["plddt_mean"] = round(pl, 2)
    v["pdb_path"] = str(pdb)
    v["seq_len_folded"] = v.get("seq_len_folded") or v.get("seq_len")
    v["plddt_source"] = "parsed_from_pdb_bfactor"
    updated += 1
    print(f"{acc}: pLDDT={pl:.2f}")

with open(LOG, "w") as f:
    json.dump(log, f, indent=2)
print(f"\nUpdated {updated} entries in {LOG}")
