#!/usr/bin/env python3
"""
Screen all 211 lead molecules from fragment_lead_pairs_with_PDB.csv against the
Enamine Hit Locator Library ROSHAMBO3 corpus (460,144 molecules, 4.6M conformers)
to find the 10 most similar distinct compounds per lead molecule, and export:
  1. lead_roshambo3_top10_hits.csv (summary table of 2,110 hits)
  2. lead_roshambo3_results.json (full data including 2D Kekulé SVGs and 3D
     aligned SDF blocks for the interactive HTML visualizer)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import roshambo3 as r3
from rdkit import Chem
from rdkit.Chem import Conformer, Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from roshambo3 import ScreenConfig
from roshambo3.backend import ColorPlacement
from roshambo3.engine.query import snap_to_wire_grid
from roshambo3.prep import prep_conformer
from roshambo3.prep.conformer import strip_hydrogens


def render_kekule_svg(smiles: str, width: int = 280, height: int = 200) -> str:
    """Render an RDKit 2D Kekulé SVG depiction (strictly no aromatic circles/dashed lines)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    mol = strip_hydrogens(mol)
    prep = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.prepareMolsBeforeDrawing = True
    opts.addStereoAnnotation = True
    opts.clearBackground = False
    drawer.DrawMolecule(prep)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    # Strip XML header for clean inline HTML embedding
    if "<?xml" in svg:
        svg = svg[svg.find("<svg") :]
    return svg


def mol_with_coords_to_sdf(mol: Chem.Mol, coords: np.ndarray, name: str) -> str:
    """Attach 3D coordinates [n_heavy, 3] to a heavy-atom RDKit Mol and return V2000 SDF block."""
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    conf = Conformer(m.GetNumAtoms())
    coords_f = np.asarray(coords, dtype=np.float64)
    for idx in range(m.GetNumAtoms()):
        x, y, z = coords_f[idx]
        conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
    m.AddConformer(conf, assignId=True)
    m.SetProp("_Name", str(name))
    return Chem.MolToMolBlock(m)


def prepare_query_in_roshambo_frame(mol: Chem.Mol, name: str) -> tuple[str, dict]:
    """Place query heavy atoms in ROSHAMBO3's prepared wire-grid frame so hit aligned_poses() overlay directly."""
    heavy = strip_hydrogens(mol)
    raw = np.asarray(heavy.GetConformer().GetPositions(), dtype=np.float64)
    prepared = prep_conformer(raw)
    snapped = snap_to_wire_grid(prepared)
    sdf_block = mol_with_coords_to_sdf(heavy, snapped, name)
    props = {
        "mw": round(float(Descriptors.MolWt(heavy)), 2),
        "clogp": round(float(Descriptors.MolLogP(heavy)), 2),
        "tpsa": round(float(rdMolDescriptors.CalcTPSA(heavy)), 1),
        "hac": int(heavy.GetNumAtoms()),
        "rotb": int(rdMolDescriptors.CalcNumRotatableBonds(heavy)),
    }
    return sdf_block, props


def main():
    parser = argparse.ArgumentParser(description="Screen lead queries with ROSHAMBO3 and export 2D/3D results.")
    parser.add_argument("--queries-sdf", type=Path, default=Path("lead_queries.sdf"))
    parser.add_argument("--queries-csv", type=Path, default=Path("lead_queries_protonated.csv"))
    parser.add_argument("--corpus", type=Path, default=Path("enamine_hll_corpus"))
    parser.add_argument("--backend", type=str, default="cuda")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out-csv", type=Path, default=Path("lead_roshambo3_top10_hits.csv"))
    parser.add_argument("--out-json", type=Path, default=Path("lead_roshambo3_results.json"))
    args = parser.parse_args()

    t0 = time.time()
    q_df = pd.read_csv(args.queries_csv)
    supplier = Chem.SDMolSupplier(str(args.queries_sdf), removeHs=False)
    query_mols = [m for m in supplier if m is not None]
    print(f"Loaded {len(query_mols)} query conformers from {args.queries_sdf}.")

    config = ScreenConfig(
        color=True,
        mixing=0.5,
        color_placement=ColorPlacement.IN_GRADIENT,
    )

    print(f"Screening {len(query_mols)} lead queries against {args.corpus} (backend={args.backend}, mode=combo, level=molecule, k={args.k})...")
    t_screen = time.time()
    res = r3.screen(
        str(args.queries_sdf),
        str(args.corpus),
        backend=args.backend,
        config=config,
        k=args.k,
        level="molecule",
    )
    screen_time = time.time() - t_screen
    print(f"ROSHAMBO3 screening completed in {screen_time:.2f}s!")

    # Export flat CSV table and rich JSON payload with 2D Kekulé SVGs and 3D aligned poses
    svg_cache: dict[str, str] = {}

    def get_svg(smi: str, w: int = 260, h: int = 185) -> str:
        key = f"{smi}_{w}_{h}"
        if key not in svg_cache:
            svg_cache[key] = render_kekule_svg(smi, w, h)
        return svg_cache[key]

    csv_rows = []
    queries_payload = []

    for q_idx, q_mol in enumerate(query_mols):
        row_meta = q_df.iloc[q_idx]
        q_id = str(row_meta["query_id"])
        q_hit_obj = res[q_idx]
        assert q_hit_obj.query_name == q_id, f"Mismatch {q_hit_obj.query_name} != {q_id}"

        q_sdf_block, q_props = prepare_query_in_roshambo_frame(q_mol, q_id)
        hit_meta = res.molecules(query=q_idx, n=args.k)
        aligned_xyz_list = res.aligned_poses(query=q_idx, n=args.k)

        t_combo = q_hit_obj.tanimoto_combination
        t_shape = q_hit_obj.tanimoto_shape
        t_color = q_hit_obj.tanimoto_color

        lead_smi = str(row_meta["Lead_SMILES"])
        prot_lead_smi = str(row_meta["Protonated_Lead_SMILES"])
        frag_smi = str(row_meta["Frag_SMILES"])
        year = int(row_meta["Year"])
        table_entry = int(row_meta["Table_Entry"])
        frag_pdb = "" if pd.isna(row_meta["Frag_PDB"]) else str(row_meta["Frag_PDB"])
        lead_pdb = "" if pd.isna(row_meta["Lead_PDB"]) else str(row_meta["Lead_PDB"])

        hits_list = []
        for rank_idx in range(len(q_hit_obj)):
            ext_id = str(hit_meta["ext_id"][rank_idx])
            hit_smi = str(hit_meta["smiles"][rank_idx])
            hit_hac = int(hit_meta["hac"][rank_idx])
            hit_mw = round(float(hit_meta["mw"][rank_idx]), 2)
            hit_rotors = int(hit_meta["rotors"][rank_idx])
            conf_idx = int(hit_meta["conf_idx"][rank_idx])
            gid = int(hit_meta["gid"][rank_idx])

            tc = round(float(t_combo[rank_idx]), 4)
            ts = round(float(t_shape[rank_idx]), 4)
            tcol = round(float(t_color[rank_idx]), 4)

            # Build aligned 3D SDF block for this hit
            # Remember: slot i of aligned_xyz_list[rank_idx] is atom i of Chem.MolFromSmiles(hit_smi)!
            hit_parsed = Chem.MolFromSmiles(hit_smi)
            hit_sdf_block = mol_with_coords_to_sdf(hit_parsed, aligned_xyz_list[rank_idx], ext_id)
            hit_clogp = round(float(Descriptors.MolLogP(hit_parsed)), 2)

            csv_rows.append(
                {
                    "Query_ID": q_id,
                    "Year": year,
                    "Table_Entry": table_entry,
                    "Frag_PDB": frag_pdb,
                    "Lead_PDB": lead_pdb,
                    "Frag_SMILES": frag_smi,
                    "Lead_SMILES": lead_smi,
                    "Protonated_Lead_SMILES": prot_lead_smi,
                    "Rank": rank_idx + 1,
                    "Hit_Catalog_ID": ext_id,
                    "Hit_SMILES": hit_smi,
                    "Tanimoto_Combo": tc,
                    "Tanimoto_Shape": ts,
                    "Tanimoto_Color": tcol,
                    "Hit_HAC": hit_hac,
                    "Hit_MW": hit_mw,
                    "Hit_cLogP": hit_clogp,
                    "Hit_RotBonds": hit_rotors,
                    "Winning_Conformer_Idx": conf_idx,
                    "Corpus_GID": gid,
                }
            )

            hits_list.append(
                {
                    "rank": rank_idx + 1,
                    "catalog_id": ext_id,
                    "smiles": hit_smi,
                    "t_combo": tc,
                    "t_shape": ts,
                    "t_color": tcol,
                    "hac": hit_hac,
                    "mw": hit_mw,
                    "clogp": hit_clogp,
                    "rotors": hit_rotors,
                    "conf_idx": conf_idx,
                    "svg": get_svg(hit_smi, 250, 175),
                    "sdf": hit_sdf_block,
                }
            )

        queries_payload.append(
            {
                "query_index": q_idx,
                "query_id": q_id,
                "year": year,
                "table_entry": table_entry,
                "frag_pdb": frag_pdb,
                "lead_pdb": lead_pdb,
                "frag_smiles": frag_smi,
                "lead_smiles": lead_smi,
                "protonated_lead_smiles": prot_lead_smi,
                "props": q_props,
                "lead_svg": get_svg(prot_lead_smi, 280, 195),
                "frag_svg": get_svg(frag_smi, 220, 155),
                "lead_sdf": q_sdf_block,
                "top1_combo": hits_list[0]["t_combo"] if hits_list else 0.0,
                "top1_shape": hits_list[0]["t_shape"] if hits_list else 0.0,
                "top1_color": hits_list[0]["t_color"] if hits_list else 0.0,
                "top1_id": hits_list[0]["catalog_id"] if hits_list else "",
                "hits": hits_list,
            }
        )

    out_df = pd.DataFrame(csv_rows)
    out_df.to_csv(args.out_csv, index=False)
    print(f"Saved {len(out_df):,} hit rows to {args.out_csv}.")

    summary = {
        "n_queries": len(queries_payload),
        "n_unique_lead_smiles": int(q_df["Lead_SMILES"].nunique()),
        "corpus_molecules": 460144,
        "corpus_conformers": 4601440,
        "backend": args.backend,
        "screen_time_s": round(screen_time, 2),
        "total_time_s": round(time.time() - t0, 2),
        "mean_top1_combo": round(float(np.mean([q["top1_combo"] for q in queries_payload])), 4),
        "max_top1_combo": round(float(np.max([q["top1_combo"] for q in queries_payload])), 4),
        "mean_top1_shape": round(float(np.mean([q["top1_shape"] for q in queries_payload])), 4),
        "mean_top1_color": round(float(np.mean([q["top1_color"] for q in queries_payload])), 4),
        "queries": queries_payload,
    }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f)
    print(f"Saved full visualization payload to {args.out_json} ({args.out_json.stat().st_size / (1024*1024):.1f} MB).")


if __name__ == "__main__":
    main()
