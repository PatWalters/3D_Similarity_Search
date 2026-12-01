#!/usr/bin/env python3
"""
Generate 3D conformers on the GPU using NVIDIA nvMolKit (ETKDGv3) for all
protonated Enamine compounds and write them in ROSHAMBO3's native high-speed
input format (`rdkit-binary-zstd`, `.bin.zst`), where each record is a
little-endian uint32 length prefix followed by `Mol.ToBinary(AllProps)` bytes
(including explicit hydrogens, 10 conformers, and `_Name` set to `Catalog ID`)
compressed in a solid multi-threaded zstandard stream.

Can be passed directly to ROSHAMBO3 via:
    roshambo3 prepare Enamine_Hit_Locator_Library_plated_460160cmpds_20260301_confs10.bin.zst \\
        --input-format rdkit-binary-zstd --color --workers 0 -o enamine_corpus
"""

import argparse
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import zstandard
from nvmolkit.embedMolecules import EmbedMolecules
from nvmolkit.types import HardwareOptions
from rdkit import Chem, RDLogger
from rdkit.Chem.rdDistGeom import ETKDGv3

RDLogger.DisableLog("rdApp.*")


def _prep_mol(item: tuple[str, str]):
    """Parse SMILES, add explicit hydrogens, and set _Name to Catalog ID."""
    smi, cid = item
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    mol.SetProp("_Name", str(cid))
    return mol


def _serialize_mol(mol) -> bytes:
    """Serialize multi-conformer RDKit Mol into length-prefixed binary record."""
    if mol is None or mol.GetNumConformers() == 0:
        return b""
    blob = mol.ToBinary(Chem.PropertyPickleOptions.AllProps)
    return struct.pack("<I", len(blob)) + blob


def main():
    parser = argparse.ArgumentParser(
        description="GPU conformer generation with nvMolKit for ROSHAMBO3 (rdkit-binary-zstd)."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Input protonated CSV file (columns: SMILES, Catalog ID)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output .bin.zst file (ROSHAMBO3 rdkit-binary-zstd format)",
    )
    parser.add_argument(
        "-n",
        "--num-confs",
        type=int,
        default=10,
        help="Number of conformers per molecule (default: 10)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=25000,
        help="Molecules per GPU embedding batch (default: 25000)",
    )
    parser.add_argument(
        "-j",
        "--threads",
        type=int,
        default=os.cpu_count() or 32,
        help="CPU threads for preprocessing and serialization (default: all CPUs)",
    )
    parser.add_argument(
        "--zstd-level",
        type=int,
        default=3,
        help="Zstandard compression level (default: 3)",
    )
    args = parser.parse_args()

    t0 = time.time()
    print(f"Reading protonated CSV: {args.input}", flush=True)
    df = pd.read_csv(args.input, dtype={"SMILES": str, "Catalog ID": str})
    n_total = len(df)
    print(f"Loaded {n_total:,} molecules in {time.time() - t0:.2f}s.", flush=True)

    params = ETKDGv3()
    params.useRandomCoords = True
    hw = HardwareOptions(
        preprocessingThreads=args.threads,
        batchSize=-1,
        batchesPerGpu=-1,
    )

    cctx = zstandard.ZstdCompressor(level=args.zstd_level, threads=args.threads)
    total_written_mols = 0
    total_written_confs = 0
    total_failed_mols = 0

    n_chunks = (n_total + args.chunk_size - 1) // args.chunk_size
    print(
        f"Generating {args.num_confs} conformers/molecule on GPU with nvMolKit "
        f"(chunk_size={args.chunk_size:,}, threads={args.threads}) -> {args.output}",
        flush=True,
    )

    with open(args.output, "wb") as raw_fh:
        with cctx.stream_writer(raw_fh) as zstd_writer:
            with ThreadPoolExecutor(max_workers=args.threads) as pool:
                for chunk_idx, start in enumerate(range(0, n_total, args.chunk_size), start=1):
                    t_chunk = time.time()
                    end = min(start + args.chunk_size, n_total)
                    sub = df.iloc[start:end]

                    # 1. Parse SMILES & AddHs across CPU threads
                    items = list(zip(sub["SMILES"], sub["Catalog ID"]))
                    mols = [m for m in pool.map(_prep_mol, items) if m is not None]

                    # 2. GPU ETKDGv3 conformer generation via nvMolKit
                    EmbedMolecules(
                        mols,
                        params,
                        confsPerMolecule=args.num_confs,
                        maxIterations=-1,
                        hardwareOptions=hw,
                    )

                    # 3. Serialize to length-prefixed RDKit binary blobs & stream to zstd
                    records = list(pool.map(_serialize_mol, mols))
                    chunk_confs = sum(m.GetNumConformers() for m in mols)
                    chunk_written = sum(1 for r in records if r)
                    chunk_failed = (end - start) - chunk_written

                    zstd_writer.write(b"".join(records))
                    zstd_writer.flush(zstandard.FLUSH_FRAME)

                    total_written_mols += chunk_written
                    total_written_confs += chunk_confs
                    total_failed_mols += chunk_failed

                    elapsed = time.time() - t0
                    chunk_s = time.time() - t_chunk
                    mol_rate = end / elapsed if elapsed > 0 else 0
                    conf_rate = total_written_confs / elapsed if elapsed > 0 else 0
                    print(
                        f"  [{chunk_idx:2d}/{n_chunks}] {end:7,}/{n_total:,} mols | "
                        f"confs: {total_written_confs:9,} | failed: {total_failed_mols} | "
                        f"chunk: {chunk_s:5.1f}s | avg: {mol_rate:,.0f} mols/s ({conf_rate:,.0f} confs/s) | "
                        f"elapsed: {elapsed:5.1f}s",
                        flush=True,
                    )

    total_time = time.time() - t0
    out_size_mb = args.output.stat().st_size / (1024 * 1024)
    print(
        f"\nCompleted in {total_time:.2f}s ({total_time/60:.2f} min)!\n"
        f"  Molecules embedded : {total_written_mols:,} / {n_total:,} (failed: {total_failed_mols:,})\n"
        f"  Total conformers   : {total_written_confs:,}\n"
        f"  Throughput         : {total_written_mols / total_time:,.0f} mols/s ({total_written_confs / total_time:,.0f} confs/s)\n"
        f"  Output file        : {args.output} ({out_size_mb:,.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
