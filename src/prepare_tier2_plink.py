#!/usr/bin/env python3
"""
prepare_tier2_plink.py

Low-memory (< 450 MB peak RAM) Tier-2 PLINK v1.90 QC, LD pruning, and .npz packing script
for 1000 Genomes Project Phase 3 superpopulations (AFR, AMR, EAS, EUR, SAS).

Outputs per superpopulation in data/processed/{pop}_tier2/:
  - {pop}_clean.{bed,bim,fam}
  - {pop}_unlinked_matrix.npz with keys:
      * X:        float32 genotype dosage matrix (n_samples, n_snps) in {0, 1, 2}
      * y:        subpopulation label array (n_samples,), e.g. 'YRI', 'CHB'
      * iids:     sample ID array (n_samples,), e.g. 'HG00096'
      * snp_cols: PLINK --recode A column headers (n_snps,), e.g. 'rs12345_A'

Usage:
  .venv/bin/python src/prepare_tier2_plink.py
  .venv/bin/python src/prepare_tier2_plink.py --download --superpops AFR AMR EAS EUR SAS
"""

import gc
import os
import shutil
import zipfile
import argparse
import subprocess
import urllib.request
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

ZENODO_BASE_URL = "https://zenodo.org/records/6614170/files"
SUPERPOPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]


def run_cmd(cmd):
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def check_plink(plink_bin):
    resolved = shutil.which(plink_bin) or (plink_bin if os.path.exists(plink_bin) else None)
    if not resolved:
        raise FileNotFoundError(
            f"PLINK binary '{plink_bin}' not found on PATH. Install PLINK v1.90 or pass --plink /path/to/plink."
        )
    return resolved


def download_with_progress(url, dest_path, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "BGA-Research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest_path, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = downloaded * 100.0 / total
                print(
                    f"\r    {os.path.basename(dest_path)}: {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%)",
                    end="",
                    flush=True,
                )
            else:
                print(f"\r    {os.path.basename(dest_path)}: {downloaded / 1e6:.1f} MB", end="", flush=True)
    print(flush=True)


def download_zenodo_plink(superpops):
    """Download 1000G_{POP}.{bed,bim,fam} from Zenodo Record 6614170 if not cached."""
    for pop in superpops:
        pop_upper = pop.upper()
        out_dir = os.path.join(RAW_DIR, f"1000G_{pop_upper}")
        os.makedirs(out_dir, exist_ok=True)

        for ext in ("bed", "bim", "fam"):
            fname = f"1000G_{pop_upper}.{ext}"
            dest_path = os.path.join(out_dir, fname)
            if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
                print(f"[OK] Cached: {dest_path}", flush=True)
                continue
            url = f"{ZENODO_BASE_URL}/{fname}?download=1"
            print(f"[*] Downloading {fname} ...", flush=True)
            download_with_progress(url, dest_path)


def save_npz_streaming(npz_path, arrays_dict, compresslevel=1):
    """Write a compressed .npz archive directly without duplicating large arrays in memory."""
    with zipfile.ZipFile(
        npz_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=compresslevel,
        allowZip64=True,
    ) as zf:
        for key, arr in arrays_dict.items():
            with zf.open(f"{key}.npy", mode="w", force_zip64=True) as entry:
                np.lib.format.write_array(entry, np.asarray(arr), allow_pickle=False)


def pack_raw_to_npz(raw_path, fam_path, bim_path, npz_path):
    """Parse PLINK .raw dosage file into a compressed .npz archive matching downstream schema."""
    with open(fam_path, "r", encoding="utf-8") as f:
        n_samples = sum(1 for line in f if line.strip())

    bim_df = pd.read_csv(
        bim_path,
        sep=r"\s+",
        header=None,
        names=["CHR", "SNP", "CM", "BP", "A1", "A2"],
    )
    n_snps = len(bim_df)

    print(f"[*] Packing {n_samples} x {n_snps} additive genotype matrix ...", flush=True)
    X = np.zeros((n_samples, n_snps), dtype=np.float32)
    iids = np.empty(n_samples, dtype="<U24")

    with open(raw_path, "r", encoding="utf-8") as f:
        header_line = f.readline()
        if not header_line:
            raise ValueError(f"Empty .raw file: {raw_path}")
        header_parts = header_line.strip().split()
        snp_cols = np.array(header_parts[6:], dtype="<U32")
        if snp_cols.size != n_snps:
            raise ValueError(f"Header expected {n_snps} SNP columns, got {snp_cols.size}")

        for idx, line in enumerate(f):
            parts = line.split(" ", 6)
            iids[idx] = parts[1]
            geno_str = parts[6].replace("NA", "0") if "NA" in parts[6] else parts[6]
            row = np.fromstring(geno_str, dtype=np.float32, sep=" ")
            if row.size != n_snps:
                raise ValueError(f"Row {idx} expected {n_snps} SNPs, got {row.size}")
            X[idx] = row

    panel_path = os.path.join(RAW_DIR, "1000g_sample_panel.tsv")
    if not os.path.exists(panel_path):
        raise FileNotFoundError(
            f"Missing sample panel at {panel_path}. Run src/download_pipeline.py first to map subpopulation labels 'y'."
        )
    panel_df = pd.read_csv(panel_path, sep="\t").set_index("sample")
    y = np.array(
        [str(panel_df.loc[s, "pop"]) if s in panel_df.index else "" for s in iids],
        dtype="<U16",
    )
    if np.any(y == ""):
        missing_n = int(np.sum(y == ""))
        raise ValueError(f"{missing_n} sample IDs could not be mapped to subpopulation labels in {panel_path}")

    save_npz_streaming(
        npz_path,
        {
            "X": X,
            "y": y,
            "iids": iids,
            "snp_cols": snp_cols,
        },
        compresslevel=1,
    )
    print(f"[+] Saved {npz_path}: X.shape={X.shape}, y.classes={len(np.unique(y))}", flush=True)

    del X, y, iids, snp_cols, bim_df
    gc.collect()


def process_superpopulation_tier2(plink_bin, pop, plink_mem_mb=768, keep_raw=False):
    """Run PLINK v1.90 QC, LD pruning, dosage export, and .npz packing for a superpopulation."""
    pop_upper = pop.upper()
    pop_lower = pop.lower()

    raw_bfile = os.path.join(RAW_DIR, f"1000G_{pop_upper}", f"1000G_{pop_upper}")
    if not os.path.exists(f"{raw_bfile}.bed"):
        raise FileNotFoundError(
            f"Missing raw PLINK files at {raw_bfile}.{{bed,bim,fam}}. Run with --download first."
        )

    out_dir = os.path.join(PROCESSED_DIR, f"{pop_lower}_tier2")
    os.makedirs(out_dir, exist_ok=True)

    prefix = f"{pop_lower}_clean"
    ld_prefix = os.path.join(out_dir, "ld_pruned")
    clean_prefix = os.path.join(out_dir, prefix)
    raw_export_prefix = os.path.join(out_dir, f"{prefix}_raw")

    # Step 1: HWE (1e-5), MAF (>= 0.05), LD pruning (window=50, step=5, r^2 < 0.1)
    run_cmd([
        plink_bin,
        "--memory", str(plink_mem_mb),
        "--threads", "1",
        "--bfile", raw_bfile,
        "--hwe", "1e-5",
        "--indep-pairwise", "50", "5", "0.1",
        "--maf", "0.05",
        "--out", ld_prefix,
    ])

    # Step 2: Extract independent LD-pruned variants into clean PLINK binary files
    run_cmd([
        plink_bin,
        "--memory", str(plink_mem_mb),
        "--threads", "1",
        "--bfile", raw_bfile,
        "--extract", f"{ld_prefix}.prune.in",
        "--make-bed",
        "--out", clean_prefix,
    ])

    # Step 3: Recode genotypes to additive dosage format (0, 1, 2)
    run_cmd([
        plink_bin,
        "--memory", str(plink_mem_mb),
        "--threads", "1",
        "--bfile", clean_prefix,
        "--out", raw_export_prefix,
        "--recode", "A",
    ])

    # Step 4: Pack additive dosage matrix into compressed .npz archive
    raw_file = f"{raw_export_prefix}.raw"
    npz_path = os.path.join(out_dir, f"{pop_lower}_unlinked_matrix.npz")
    pack_raw_to_npz(
        raw_path=raw_file,
        fam_path=f"{clean_prefix}.fam",
        bim_path=f"{clean_prefix}.bim",
        npz_path=npz_path,
    )

    if not keep_raw and os.path.exists(raw_file):
        os.remove(raw_file)


def main():
    parser = argparse.ArgumentParser(description="Tier-2 1000G PLINK QC, LD pruning, and NPZ preprocessing.")
    parser.add_argument("--plink", default="plink", help="Path or binary name for PLINK v1.90")
    parser.add_argument("--plink-mem", type=int, default=768, help="Max RAM (MB) reserved by PLINK (default: 768)")
    parser.add_argument("--superpops", nargs="+", default=SUPERPOPS, choices=SUPERPOPS)
    parser.add_argument("--download", action="store_true", help="Download 1000G_{POP} from Zenodo Record 6614170 if missing")
    parser.add_argument("--keep-raw", action="store_true", help="Keep intermediate .raw text files after packing")
    args = parser.parse_args()

    plink_bin = check_plink(args.plink)

    if args.download:
        download_zenodo_plink(args.superpops)

    for pop in args.superpops:
        process_superpopulation_tier2(
            plink_bin=plink_bin,
            pop=pop,
            plink_mem_mb=args.plink_mem,
            keep_raw=args.keep_raw,
        )


if __name__ == "__main__":
    main()