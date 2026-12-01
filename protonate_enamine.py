#!/usr/bin/env python3
"""
Assign protonation states for all compounds in the Enamine Hit Locator Library
using MolSanitizer (https://github.com/Carlssonlab/MolSanitizer) across all
available CPUs.
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from msani.api import Msani

_WORKER_PROC = None


def _init_worker(
    pH: int,
    pH_range: int,
    removesalts: bool,
    neutralize: bool,
    tautomers: bool,
    single_state: bool,
):
    """Initialize a persistent single-core Msani instance per worker process."""
    global _WORKER_PROC
    _WORKER_PROC = Msani(
        removesalts=removesalts,
        neutralize=neutralize,
        tautomers=tautomers,
        protonation=True,
        pH=pH,
        pH_range=pH_range,
        numcores=1,
    )
    # Pre-compile SMARTS rules once per worker at startup
    _WORKER_PROC._prepare_transformers()
    if single_state:
        ionizer = _WORKER_PROC._transformers["ionizer"]
        ionizer.pH_values = (float(pH),)
        ionizer.rules_across_pH = {float(pH): ionizer.extract_necessary_rules(float(pH))}
        ionizer.enumerating_rules = []


def _process_chunk(chunk_df: pd.DataFrame) -> pd.DataFrame:
    """Process a DataFrame chunk of ['smiles', 'ids'] using the worker's Msani instance."""
    out = _WORKER_PROC.run(chunk_df.copy())
    return out[["smiles", "ids"]]


def read_enamine_csv(input_path: Path) -> pd.DataFrame:
    """Read Enamine CSV (handling optional 'sep=,' first line)."""
    with open(input_path, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline().strip()
    skiprows = 1 if first_line.lower().startswith("sep=") else 0
    df = pd.read_csv(
        input_path,
        skiprows=skiprows,
        usecols=["SMILES", "Catalog ID"],
        dtype={"SMILES": str, "Catalog ID": str},
    )
    df = df.rename(columns={"SMILES": "smiles", "Catalog ID": "ids"})
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Assign protonation states to a CSV of compounds using MolSanitizer in parallel."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Input CSV file path",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output CSV file path",
    )
    parser.add_argument(
        "--pH",
        type=int,
        default=7,
        help="Target pH for protonation (default: 7)",
    )
    parser.add_argument(
        "--pH_range",
        type=int,
        default=0,
        help="pH range around target pH (default: 0)",
    )
    parser.add_argument(
        "--enumerate",
        action="store_true",
        help="Allow enumerating multiple protonation states per compound (default: single state at target pH)",
    )
    parser.add_argument(
        "--no-removesalts",
        action="store_true",
        help="Disable salt removal prior to protonation (enabled by default)",
    )
    parser.add_argument(
        "--no-neutralize",
        action="store_true",
        help="Disable neutralization prior to protonation (enabled by default)",
    )
    parser.add_argument(
        "--tautomers",
        action="store_true",
        help="Also enumerate tautomers prior to protonation (disabled by default)",
    )
    parser.add_argument(
        "-j",
        "--numcores",
        type=int,
        default=os.cpu_count() or 32,
        help="Number of CPU cores to use (default: all available CPUs)",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=2500,
        help="Number of molecules per task chunk (default: 2500)",
    )
    args = parser.parse_args()

    t0 = time.time()
    print(f"Reading input CSV: {args.input}")
    df = read_enamine_csv(args.input)
    n_input = len(df)
    print(f"Loaded {n_input:,} compounds in {time.time() - t0:.2f}s.")

    removesalts = not args.no_removesalts
    neutralize = not args.no_neutralize
    single_state = not args.enumerate
    numcores = args.numcores

    print(
        f"Running MolSanitizer protonation on {numcores} CPUs "
        f"(pH={args.pH}, pH_range={args.pH_range}, single_state={single_state}, "
        f"removesalts={removesalts}, neutralize={neutralize}, "
        f"tautomers={args.tautomers}, chunksize={args.chunksize})..."
    )

    chunks = [
        df.iloc[i : i + args.chunksize]
        for i in range(0, n_input, args.chunksize)
    ]
    n_chunks = len(chunks)

    t_proc = time.time()
    results = []
    with ProcessPoolExecutor(
        max_workers=numcores,
        initializer=_init_worker,
        initargs=(
            args.pH,
            args.pH_range,
            removesalts,
            neutralize,
            args.tautomers,
            single_state,
        ),
    ) as executor:
        for idx, res_chunk in enumerate(executor.map(_process_chunk, chunks), start=1):
            results.append(res_chunk)
            if idx % 20 == 0 or idx == n_chunks:
                elapsed = time.time() - t_proc
                done_mols = min(idx * args.chunksize, n_input)
                rate = done_mols / elapsed if elapsed > 0 else 0
                print(
                    f"  Processed {idx}/{n_chunks} chunks ({done_mols:,}/{n_input:,} input cmpds, "
                    f"{rate:,.0f} cmpds/s, elapsed {elapsed:.1f}s)"
                )

    out_df = pd.concat(results, ignore_index=True)
    if single_state and len(out_df) > n_input:
        out_df["ids"] = out_df["ids"].str.replace(r"_\d+$", "", regex=True)
        out_df = out_df.drop_duplicates(subset=["ids"], keep="first").reset_index(drop=True)
    out_df = out_df.rename(columns={"smiles": "SMILES", "ids": "Catalog ID"})

    print(f"Writing {len(out_df):,} protonated states to {args.output}...")
    out_df.to_csv(args.output, index=False)

    total_time = time.time() - t0
    print(
        f"Done! {n_input:,} input compounds -> {len(out_df):,} protonated rows "
        f"in {total_time:.2f}s ({n_input / total_time:,.0f} input cmpds/s)."
    )


if __name__ == "__main__":
    main()
