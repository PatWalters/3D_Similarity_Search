# End-to-End GPU-Accelerated 3D Shape & Pharmacophore Virtual Screening of the Enamine Hit Locator Library (`460,160` Compounds · `4.6M` Conformers)

This document summarizes the complete computational workflow executed on a workstation (32-core CPU + **NVIDIA RTX PRO 5000 Blackwell** 48 GB GPU, CUDA 13.2/13.5) to prepare the **Enamine Hit Locator Library** (`460,160` plated compounds) and screen **211 fragment-to-lead benchmark queries** in 3D using **MolSanitizer**, **NVIDIA nvMolKit**, and **ROSHAMBO3**.

---

## 1. End-to-End Pipeline & Timing Summary

| Step | Stage Description | Tool / Engine | Hardware Used | Input Size | Output Size | Wall-Clock Time | Throughput |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **1** | Library Protonation State Assignment (pH 7.0, single state, salt stripping & neutralization) | [MolSanitizer](https://github.com/Carlssonlab/MolSanitizer) `v0.8.0` ([protonate_enamine.py](protonate_enamine.py)) | 32 CPU cores (`ProcessPoolExecutor`) | `460,160` compounds (`66.7 MB` CSV) | `460,160` protonated SMILES (`24.0 MB` CSV) | **79.97 s** *(1.33 min)* | **5,754 cmpds/s** |
| **2** | GPU 3D Conformer Generation (`10` ETKDGv3 conformers/mol, explicit Hs, `rdkit-binary-zstd`) | [NVIDIA nvMolKit](https://github.com/NVIDIA-BioNeMo/nvMolKit) `v0.7.0` ([generate_conformers_nvmolkit.py](generate_conformers_nvmolkit.py)) | RTX PRO 5000 Blackwell GPU + 32 CPU threads | `460,160` protonated SMILES | `460,144` mols / `4,601,440` conformers (`2.24 GB` `.bin.zst`) | **1,413.90 s** *(23.57 min)* | **325 mols/s** (**3,254 confs/s**) |
| **3** | ROSHAMBO3 Format-3 Shape + Pharmacophore (`--color`) Corpus Build | [ROSHAMBO3](https://github.com/kimiatx-oss/roshambo3) `v1.0.0` (`roshambo3 prepare`) | 32 CPU cores (`--workers 0`) | `4,601,440` conformers (`2.24 GB` `.bin.zst`) | 5 size-bucketed `.r3g` groups (`134.3 B/conf`, `~618 MB`) | **149.60 s** *(2.49 min)* | **3,076 mols/s** (**30,758 confs/s**) |
| **4** | Query Preparation (Protonation at pH 7.0 + `1` ETKDGv3 conformer/lead) | `MolSanitizer` + `nvMolKit` | RTX PRO 5000 Blackwell GPU + CPU | `211` lead molecules (`fragment_lead_pairs_with_PDB.csv`) | `211` 3D query conformers ([lead_queries.sdf](lead_queries.sdf)) | **6.10 s** | **34.6 queries/s** |
| **5** | 3D Shape + Color Combo Virtual Screen (`211` queries × `4,601,440` conformers, molecule Top-10) | `ROSHAMBO3` `v1.0.0` CUDA Backend ([screen_leads_roshambo3.py](screen_leads_roshambo3.py)) | RTX PRO 5000 Blackwell GPU (`backend="cuda"`) | `970,903,840` query–conformer 3D pairs | `2,110` distinct top-10 molecule hits + aligned 3D poses | **44.79 s** *(0.75 min)* | **21.68M 3D alignments/s** |
| **6** | 2D RDKit Kekulé SVG Rendering, Pose Extraction & Interactive HTML Visualizer Build | RDKit `MolDraw2DSVG` + `3Dmol.js` ([build_roshambo3_visualizer.py](build_roshambo3_visualizer.py)) | CPU | `211` queries + `2,110` aligned 3D hits | [roshambo3_lead_hits_visualizer.html](roshambo3_lead_hits_visualizer.html) (`40.04 MB`) | **11.40 s** | — |
| **Total** | **Full End-to-End Pipeline** | **MolSanitizer → nvMolKit → ROSHAMBO3** | **32 CPUs + 1 Blackwell GPU** | **`460,160` Library + `211` Queries** | **`4.6M` Confs + `2,110` 3D Hits** | **1,705.76 s** *(28.43 min)* | — |

---

## 2. Detailed Step-by-Step Methodology & Timings

### Step 1: Library Protonation State Assignment (`MolSanitizer`)
- **Input**: `Enamine_Hit_Locator_Library_plated_460160cmpds_20260301.csv` (`460,160` compounds, `6,379` of which contained salt counterions such as `.Cl`).
- **Implementation**: [protonate_enamine.py](protonate_enamine.py) using [MolSanitizer](https://github.com/Carlssonlab/MolSanitizer) (`v0.8.0`, `RDKit 2026.09.2`).
  - Rather than relying on `Msani.run()`'s default internal multiprocessing—which performs initial SMILES parsing (`Chem.MolFromSmiles`), salt stripping (`Filters.saltstripping`), and neutralization (`Neutralizer.neutralize_df`) serially on a single core before fanning out to an ionization pool—we partitioned the 460,160-row DataFrame into 185 chunks of 2,500 compounds across a 32-worker `ProcessPoolExecutor`. Each worker initialized a persistent `Msani` instance once at startup so SMARTS reaction rules (`ionizations_v3.txt`) were compiled only once per CPU core.
  - Configured with `removesalts=True`, `neutralize=True`, `protonation=True`, `pH=7`, `pH_range=0`, and `single_state=True` (evaluating strictly at `pH = 7.0` with microstate enumeration disabled) to guarantee a 1-to-1 mapping between input compounds and protonated SMILES.
- **Timing & Output**:
  - **Initial run with `pH_range=1` (spanning pH 6–8)**: Processed `460,160` compounds into `526,667` protomers in **119.31 seconds** (**3,857 input cmpds/s**).
  - **Final run with strict single protonation state at `pH=7.0`**: Processed all `460,160` compounds into exactly `460,160` protonated rows in **79.97 seconds** (**5,754 cmpds/s**) with 100% coverage and zero failures.
  - Saved to [Enamine_Hit_Locator_Library_plated_460160cmpds_20260301_protonated.csv](Enamine_Hit_Locator_Library_plated_460160cmpds_20260301_protonated.csv).

---

### Step 2: GPU 3D Conformer Generation (`NVIDIA nvMolKit`)
- **Input**: [Enamine_Hit_Locator_Library_plated_460160cmpds_20260301_protonated.csv](Enamine_Hit_Locator_Library_plated_460160cmpds_20260301_protonated.csv) (`460,160` protonated compounds).
- **Format Selection for ROSHAMBO3**:
  - Inspected the [ROSHAMBO3](https://github.com/kimiatx-oss/roshambo3) codebase (`src/roshambo3/prep/sources.py`) and selected its native high-throughput **`rdkit-binary-zstd`** (`.bin.zst`) format rather than SDF.
  - Each record in `.bin.zst` is a 4-byte little-endian unsigned integer (`uint32`) length prefix followed by `mol.ToBinary(Chem.PropertyPickleOptions.AllProps)`, carrying all 10 3D conformers, explicit hydrogens (required for ROSHAMBO3's pharmacophore/color perception), and `_Name` set to the Enamine `Catalog ID`, compressed in a multi-threaded `zstandard` stream.
  - Unlike SDF (which caps `roshambo3 prepare` at 8 workers, requires a whole-file title-grouping pass across 4.6M records, and rounds coordinates to V2000 `F10.4` precision), `rdkit-binary-zstd` preserves full floating-point precision and allows `roshambo3 prepare --workers 0` to scale across all 32 CPU cores.
- **Implementation**: [generate_conformers_nvmolkit.py](generate_conformers_nvmolkit.py) using [nvMolKit](https://github.com/NVIDIA-BioNeMo/nvMolKit) (`v0.7.0`, `EmbedMolecules` with `ETKDGv3`, `useRandomCoords=True`, `confsPerMolecule=10`, `maxIterations=-1`, and `HardwareOptions(preprocessingThreads=32, batchSize=-1, batchesPerGpu=-1)`).
  - Processed in 19 batches of 25,000 molecules (`250,000` target conformers per GPU call), overlapping 32-thread CPU SMILES parsing (`Chem.AddHs`) and binary serialization (`ToBinary` + multi-threaded `zstd` level-3 streaming) with 100% GPU compute utilization on the RTX PRO 5000 Blackwell.
- **Timing & Output**:
  - **Total Wall-Clock Time**: **1,413.90 seconds** (**23.57 minutes**, ~74–80 seconds per 25,000-molecule batch).
  - **Throughput**: **325 molecules/sec** (**3,254 conformers/sec**).
  - **Success Rate**: `460,144` / `460,160` molecules embedded (**99.9965%**; only 16 highly strained/bridged structures failed distance-geometry embedding), yielding **4,601,440 3D conformers** in a `2,236.9 MB` (`2.24 GB`) archive (`Enamine_Hit_Locator_Library_plated_460160cmpds_20260301_confs10.bin.zst`).

---

### Step 3: ROSHAMBO3 Format-3 Shape & Color Corpus Preparation
- **Input**: `Enamine_Hit_Locator_Library_plated_460160cmpds_20260301_confs10.bin.zst` (`460,144` molecules, `4,601,440` conformers).
- **Command**:
  ```bash
  roshambo3 prepare Enamine_Hit_Locator_Library_plated_460160cmpds_20260301_confs10.bin.zst \
    --input-format rdkit-binary-zstd \
    --color \
    --workers 0 \
    -o enamine_hll_corpus
  ```
- **What `roshambo3 prepare` Performs**:
  - Canonicalizes heavy-atom ordering (`canonical_heavy`), perceives RDKit pharmacophore features (`--color`, SHA-256 `766f9790...`) on the full hydrogen-bearing molecular graph, centers and aligns every conformer to its right-handed principal-axis inertia frame (`prep_conformer`), quantizes coordinates at $2^{-8}\text{ \AA}$ (`0.00390625 Å`) resolution, precomputes analytic Gaussian shape and color self-overlaps ($V_{AA}$), and buckets conformers by heavy-atom count into 5 `.r3g` group files (`block_rows=4096`, `134.3 bytes/conformer`).
- **Timing Breakdown**:
  - **Scatter phase (32 CPU workers)**: **137.1 s**
  - **Gather & bit-packing phase**: **11.9 s**
  - **Scan-tier corpus validation**: **0.6 s**
  - **Total Corpus Preparation Time**: **149.6 s** (**2.49 minutes**, **30,758 conformers/sec**).

---

### Step 4: Lead Query Preparation (`211` Fragment-to-Lead Queries)
- **Input**: `fragment_lead_pairs_with_PDB.csv` (`211` fragment-to-lead pairs spanning 2015–2023 literature benchmarks).
- **Methodology**:
  1. Assigned single protonation states at **pH 7.0** using **MolSanitizer** (`pH=7`, `pH_range=0`, `metal='off'` so the dirhodium complex in entry `2019 #15` was preserved intact) -> [lead_queries_protonated.csv](lead_queries_protonated.csv).
  2. Added explicit hydrogens (`Chem.AddHs`) and generated **1 ETKDGv3 3D conformer** per lead molecule on the GPU with **nvMolKit** (with an automatic RDKit `enforceChirality=False` fallback for one bridged polycyclic cage, `Lead_095_2019_13`) -> [lead_queries.sdf](lead_queries.sdf).
- **Timing**: **6.10 seconds** total for both protonation and 3D conformer generation across all 211 lead molecules (**100% coverage**, 211/211 conformers generated).

---

### Step 5: GPU-Accelerated 3D Shape + Color Virtual Screening (`ROSHAMBO3`)
- **Compilation**: Built `roshambo3 v1.0.0` with CUDA enabled (`ROSHAMBO3_CUDA=ON`, `ROSHAMBO3_ARCH_NATIVE=ON` using `nvcc 13.5.37`) targeting the NVIDIA RTX PRO 5000 Blackwell GPU.
- **Screening Configuration** ([screen_leads_roshambo3.py](screen_leads_roshambo3.py)):
  - **Mode**: `combo` (`ScreenConfig(color=True, mixing=0.5, color_placement=ColorPlacement.IN_GRADIENT)`), optimizing rigid 3D pose alignments over the combined shape and pharmacophore Tanimoto objective:
    $$T_{\text{combo}} = 0.5 \, T_{\text{shape}} + 0.5 \, T_{\text{color}}$$
  - **Ranking Level**: `level="molecule"`, `k=10` (retaining the top 10 **distinct** Enamine molecules per lead query, scored by each molecule's best-matching conformer on the GPU).
- **Timing & Throughput**:
  - Screened **211 lead queries × 4,601,440 library conformers = 970,903,840 3D alignments** in **44.79 seconds** on a single RTX PRO 5000 Blackwell GPU.
  - **Throughput**: **21.68 million 3D shape + pharmacophore alignments/second** (**0.212 seconds per query** across 4.6M conformers).
  - Extracted all **2,110 top-10 hit records** (`211 queries × 10 hits`) along with their optimal 3D rigid-body transformation quaternions and translations (`res.aligned_poses()`) in [lead_roshambo3_top10_hits.csv](lead_roshambo3_top10_hits.csv).

---

### Step 6: 2D Kekulé Depiction, 3D Pose Reconstruction & Interactive HTML Visualizer
- **Implementation**: [screen_leads_roshambo3.py](screen_leads_roshambo3.py) and [build_roshambo3_visualizer.py](build_roshambo3_visualizer.py).
  - Pre-rendered **RDKit 2D Kekulé SVGs** (`rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True)` + `MolDraw2DSVG`) for all starting fragments, protonated lead queries, and top-10 Enamine hits.
  - Transformed each query conformer into ROSHAMBO3's canonical wire-grid coordinate frame (`prep_conformer` + `snap_to_wire_grid`) and paired it with the exact 3D coordinates of each winning Enamine conformer from `res.aligned_poses()` (leveraging ROSHAMBO3's invariant that coordinate slot $i$ corresponds to atom $i$ of `Chem.MolFromSmiles(hit_smiles)`).
  - Packaged into a self-contained interactive dashboard ([roshambo3_lead_hits_visualizer.html](roshambo3_lead_hits_visualizer.html)) with search/filtering, sortable metrics, 2D Kekulé structure cards, and a drag-resizable **3Dmol.js** pose overlay viewer.
- **Timing**: **11.40 seconds** to render all unique 2D Kekulé SVGs, reconstruct 2,321 3D V2000 SDF blocks, and write the `40.04 MB` HTML file.

---

## 3. Screening Results Overview

Across all **211 fragment-to-lead queries**, the Rank #1 Enamine Hit Locator compounds achieved:
- **Mean Top-1 $T_{\text{combo}}$**: `0.7082 ± 0.0909` (Median: `0.7040`, IQR: `0.6462 – 0.7724`, Range: `0.3630 – 0.9464`)
- **Mean Top-1 $T_{\text{shape}}$**: `0.7875 ± 0.0952` (Median: `0.7953`, IQR: `0.7322 – 0.8650`, Range: `0.3865 – 0.9506`)
- **Mean Top-1 $T_{\text{color}}$**: `0.6290 ± 0.1113` (Median: `0.6202`, IQR: `0.5492 – 0.6954`, Range: `0.3394 – 0.9648`)

### Top 10 Highest-Scoring Lead–Enamine Matches

| Query ID | Year | Entry | Lead PDB | Top-1 Enamine ID | Winning Conf | $T_{\text{combo}}$ | $T_{\text{shape}}$ | $T_{\text{color}}$ | Hit MW | Hit cLogP |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Lead_150_2017_23` | 2017 | 23 | `5T4V` | `Z2234647784` | `#5` | **0.9464** | 0.9279 | 0.9648 | 341.39 | 2.66 |
| `Lead_090_2019_8` | 2019 | 8 | `6R8Q` | `Z70908955` | `#2` | **0.8946** | 0.9295 | 0.8596 | 309.37 | 3.31 |
| `Lead_047_2021_14` | 2021 | 14 | `7BHV` | `Z339407390` | `#2` | **0.8906** | 0.8791 | 0.9020 | 301.73 | 2.81 |
| `Lead_059_2021_26` | 2021 | 26 | — | `Z1698212721` | `#4` | **0.8903** | 0.9156 | 0.8651 | 323.22 | 3.99 |
| `Lead_077_2020_16` | 2020 | 16 | `6TPZ` | `Z238930584` | `#4` | **0.8900** | 0.9109 | 0.8691 | 334.35 | 1.98 |
| `Lead_016_2023_15` | 2023 | 15 | — | `Z356373732` | `#0` | **0.8877** | 0.8960 | 0.8793 | 296.13 | 2.83 |
| `Lead_079_2020_18` | 2020 | 18 | `6KEE` | `Z1333175616` | `#1` | **0.8833** | 0.9089 | 0.8578 | 290.69 | 2.13 |
| `Lead_073_2020_12` | 2020 | 12 | `6KZZ` | `Z45634172` | `#7` | **0.8832** | 0.9354 | 0.8311 | 366.89 | 3.43 |
| `Lead_125_2018_23` | 2018 | 23 | — | `Z323076316` | `#4` | **0.8791** | 0.8965 | 0.8617 | 330.22 | 4.35 |
| `Lead_088_2019_6` | 2019 | 6 | — | `Z4512877589` | `#6` | **0.8776** | 0.9506 | 0.8045 | 310.14 | 3.16 |

---

## 4. Deliverables & File Manifest

- **Interactive HTML Visualizer**:
  - Artifact Preview: [roshambo3_lead_hits_visualizer.html](roshambo3_lead_hits_visualizer.html)
  - Workspace Copy: [roshambo3_lead_hits_visualizer.html](roshambo3_lead_hits_visualizer.html)
- **Datasets & Results**:
  - [Enamine_Hit_Locator_Library_plated_460160cmpds_20260301_protonated.csv](Enamine_Hit_Locator_Library_plated_460160cmpds_20260301_protonated.csv) — All `460,160` pH 7.0 protonated Enamine compounds
  - [lead_roshambo3_top10_hits.csv](lead_roshambo3_top10_hits.csv) — All `2,110` top-10 hit rows with shape, color, and combo Tanimoto scores
  - [lead_queries_protonated.csv](lead_queries_protonated.csv) & [lead_queries.sdf](lead_queries.sdf) — Protonated lead queries and 3D query conformers
  - [lead_roshambo3_results.json](lead_roshambo3_results.json) — Complete JSON payload containing 2D Kekulé SVGs and 3D aligned V2000 SDF blocks
  - Not included (too large to host): `Enamine_Hit_Locator_Library_plated_460160cmpds_20260301_confs10.bin.zst` (`2.24 GB`) and `enamine_hll_corpus/` (Format-3 ROSHAMBO3 corpus)
- **Pipeline Scripts**:
  - [protonate_enamine.py](protonate_enamine.py) — 32-core parallel `MolSanitizer` protonation script
  - [generate_conformers_nvmolkit.py](generate_conformers_nvmolkit.py) — GPU `nvMolKit` conformer generator streaming directly to `rdkit-binary-zstd`
  - [screen_leads_roshambo3.py](screen_leads_roshambo3.py) — `ROSHAMBO3` CUDA screening, 3D pose extractor, and RDKit Kekulé SVG renderer
  - [build_roshambo3_visualizer.py](build_roshambo3_visualizer.py) — Self-contained interactive HTML visualizer builder
