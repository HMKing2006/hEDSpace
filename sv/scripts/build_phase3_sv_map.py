"""Phase 3: Merge all 474 Phase 2B Manta + CNVpytor case calls into an unbiased n >= 3 WGS SV/CNV signature map.

Steps:
  1. Download all completed Phase 2B Manta VCFs (*.diploidSV.vcf.gz) and CNVpytor 1kb call tables
     (*.calls_1kb.tsv) from GCS.
  2. Filter to PASS Manta SVs (>= 50 bp or BND/INV) and high-confidence CNVpytor 1kb CNVs
     (length >= 1000, eval1 < 0.01, q0 < 0.5) on primary chromosomes chr1..chr22 and chrX.
  3. Cluster matching SVs across pure hEDS cases by (chrom, svtype) with ±500 bp breakpoint tolerance
     or >= 50% reciprocal overlap; deduplicate CNVpytor clusters already represented in Manta.
  4. Keep 100% of consensus SVs/CNVs with n_cases >= 3 (unbiased: zero candidate-gene filtering;
     excludes n=1 singletons and n=2 doubletons for statistical power).
  5. Assign left/right flanking diploid windows and CRAM genotyping feature type ('ratio' for >= 1 kb
     DEL/DUP, 'sr' for 50 bp - 1 kb SVs and INS/INV/BND), writing:
       - data_pure_heds_sv/phase3_sv_windows.bed
       - data_pure_heds_sv/phase3_sv_signature_map.tsv
       - sv/results/phase3_sv_map_summary.csv (AoU >= 20 compliant aggregate summary)
"""

from __future__ import annotations

import argparse
import collections
import gzip
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.constants import AOU_MIN_CELL_SIZE, DEFAULT_GCP_PROJECT

PRIMARY_CHROMS = tuple(f"chr{i}" for i in range(1, 23)) + ("chrX",)
PRIMARY_SET = set(PRIMARY_CHROMS)
DEFAULT_PHASE2B_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase2b"
DEFAULT_REF_FAI = "/tmp/ref_hg38/Homo_sapiens_assembly38.fasta.fai"


def safe_count(n: int, min_cell: int = AOU_MIN_CELL_SIZE) -> int | str:
    n_int = int(n)
    if n_int == 0:
        return 0
    return n_int if n_int >= min_cell else f"<{min_cell}"


def parse_info(info_str: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in info_str.split(";"):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
        elif tok:
            out[tok] = "1"
    return out


def reciprocal_overlap(s1: int, e1: int, s2: int, e2: int) -> float:
    l1 = max(1, e1 - s1)
    l2 = max(1, e2 - s2)
    ov = max(0, min(e1, e2) - max(s1, s2))
    return min(ov / l1, ov / l2)


def load_chrom_lengths(fai_path: Path) -> dict[str, int]:
    lens: dict[str, int] = {}
    if fai_path.exists():
        for ln in fai_path.read_text().splitlines():
            p = ln.split("\t")
            if len(p) >= 2 and p[0] in PRIMARY_SET:
                lens[p[0]] = int(p[1])
    return lens


def parse_manta_vcf(vcf_gz: Path, sample_tag: str) -> list[tuple[str, str, int, int, int, str, str]]:
    """Return list of (chrom, svtype, start, end, svlen, sample_tag, caller)."""
    rows: list[tuple[str, str, int, int, int, str, str]] = []
    with gzip.open(vcf_gz, "rt") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 8:
                continue
            chrom, pos_s, _vid, _ref, _alt, _qual, flt, info_s = parts[:8]
            if flt != "PASS" or chrom not in PRIMARY_SET:
                continue
            info = parse_info(info_s)
            svtype = info.get("SVTYPE", "")
            if svtype not in ("DEL", "DUP", "INS", "INV", "BND"):
                continue
            pos = int(pos_s)
            end = int(info.get("END", pos_s)) if info.get("END", "").isdigit() else pos
            svlen_raw = info.get("SVLEN", "0").split(",")[0]
            try:
                svlen = abs(int(float(svlen_raw)))
            except ValueError:
                svlen = abs(end - pos)
            if svtype in ("DEL", "DUP", "INS") and svlen < 50:
                continue
            if svtype == "INS" or end < pos:
                end = pos + max(1, min(svlen, 1)) if svtype == "INS" else pos + max(1, svlen)
            rows.append((chrom, svtype, pos, max(pos + 1, end), max(svlen, end - pos), sample_tag, "manta"))
    return rows


def parse_cnvpytor_tsv(tsv_path: Path, sample_tag: str, max_eval1: float = 0.01, max_q0: float = 0.5) -> list[tuple[str, str, int, int, int, str, str]]:
    """Parse CNVpytor calls_1kb.tsv into (chrom, svtype, start, end, svlen, sample_tag, caller)."""
    rows: list[tuple[str, str, int, int, int, str, str]] = []
    with tsv_path.open() as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            ctype = parts[0].strip().lower()
            svtype = "DEL" if ctype == "deletion" else ("DUP" if ctype == "duplication" else "")
            if not svtype or ":" not in parts[1] or "-" not in parts[1]:
                continue
            chrom, span = parts[1].split(":", 1)
            if chrom not in PRIMARY_SET:
                continue
            s_s, e_s = span.split("-", 1)
            start, end = int(s_s), int(e_s)
            svlen = end - start
            if svlen < 1000 or svlen > 10_000_000:
                continue
            try:
                eval1 = float(parts[4])
                q0 = float(parts[8])
            except ValueError:
                continue
            if eval1 > max_eval1 or q0 > max_q0:
                continue
            rows.append((chrom, svtype, start, end, svlen, sample_tag, "cnvpytor"))
    return rows


def cluster_calls(
    calls: list[tuple[str, str, int, int, int, str, str]],
    bp_tol: int = 500,
    min_ro: float = 0.50,
    min_cases: int = 3,
) -> list[dict[str, Any]]:
    """Cluster calls by (chrom, svtype) using breakpoint tolerance or reciprocal overlap."""
    by_key: dict[tuple[str, str], list[tuple[int, int, int, str, str]]] = collections.defaultdict(list)
    for chrom, svtype, start, end, svlen, stag, caller in calls:
        by_key[(chrom, svtype)].append((start, end, svlen, stag, caller))

    clusters_out: list[dict[str, Any]] = []
    for (chrom, svtype), items in sorted(by_key.items()):
        items.sort(key=lambda x: (x[0], x[1]))
        active: list[dict[str, Any]] = []
        finished: list[dict[str, Any]] = []

        for start, end, svlen, stag, caller in items:
            # Flush clusters that can no longer overlap or be within bp_tol
            still_active = []
            best_c = None
            best_score = -1.0
            for cl in active:
                if start > cl["max_end"] + max(bp_tol, cl["med_len"]):
                    finished.append(cl)
                    continue
                still_active.append(cl)
                # Match check
                if svtype in ("INS", "BND"):
                    if abs(start - cl["rep_start"]) <= bp_tol:
                        sc = 1.0 - abs(start - cl["rep_start"]) / float(bp_tol + 1)
                        if sc > best_score:
                            best_score = sc
                            best_c = cl
                else:
                    ro = reciprocal_overlap(start, end, cl["rep_start"], cl["rep_end"])
                    bp_ok = abs(start - cl["rep_start"]) <= bp_tol and abs(end - cl["rep_end"]) <= bp_tol
                    if ro >= min_ro or bp_ok:
                        sc = ro + (0.2 if bp_ok else 0.0)
                        if sc > best_score:
                            best_score = sc
                            best_c = cl
            active = still_active

            if best_c is not None:
                best_c["starts"].append(start)
                best_c["ends"].append(end)
                best_c["lens"].append(svlen)
                best_c["samples"].add(stag)
                best_c["callers"].add(caller)
                best_c["max_end"] = max(best_c["max_end"], end)
                # Keep representative coordinates updated with median on small clusters
                if len(best_c["starts"]) <= 15:
                    best_c["rep_start"] = int(np.median(best_c["starts"]))
                    best_c["rep_end"] = int(np.median(best_c["ends"]))
                    best_c["med_len"] = int(np.median(best_c["lens"]))
            else:
                active.append(
                    {
                        "chrom": chrom,
                        "svtype": svtype,
                        "rep_start": start,
                        "rep_end": end,
                        "med_len": svlen,
                        "max_end": end,
                        "starts": [start],
                        "ends": [end],
                        "lens": [svlen],
                        "samples": {stag},
                        "callers": {caller},
                    }
                )
        finished.extend(active)

        for cl in finished:
            n_cases = len(cl["samples"])
            if n_cases < min_cases:
                continue
            med_s = int(np.median(cl["starts"]))
            med_e = int(np.median(cl["ends"]))
            med_l = int(np.median(cl["lens"]))
            clusters_out.append(
                {
                    "chrom": chrom,
                    "start": med_s,
                    "end": max(med_s + 1, med_e),
                    "svtype": svtype,
                    "svlen": max(1, med_l),
                    "n_cases_disc": n_cases,
                    "callers": ",".join(sorted(cl["callers"])),
                }
            )
    return clusters_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3: Merge Phase 2B Manta + CNVpytor calls into n >= 3 SV signature map.")
    parser.add_argument("--phase2b-gcs", default=DEFAULT_PHASE2B_GCS)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--min-cases", type=int, default=3)
    parser.add_argument("--ref-fai", default=DEFAULT_REF_FAI)
    parser.add_argument("--work-dir", default="/tmp/phase3_merge_work")
    parser.add_argument("--data-out-dir", default="data_pure_heds_sv")
    parser.add_argument("--summary-out-csv", default="sv/results/phase3_sv_map_summary.csv")
    args = parser.parse_args()

    import pandas as pd

    t0 = time.time()
    work_dir = Path(args.work_dir)
    manta_dir = work_dir / "manta"
    pytor_dir = work_dir / "cnvpytor"
    manta_dir.mkdir(parents=True, exist_ok=True)
    pytor_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_out_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_out_csv)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Download Phase 2B Manta VCFs and CNVpytor 1kb call files from GCS
    print("[Phase 3] Downloading Phase 2B Manta VCFs and CNVpytor 1kb tables from GCS...", flush=True)
    subprocess.run(
        ["gsutil", "-u", args.gcp_project, "-m", "cp", f"{args.phase2b_gcs}/manta/*.diploidSV.vcf.gz", str(manta_dir) + "/"],
        check=True,
    )
    subprocess.run(
        ["gsutil", "-u", args.gcp_project, "-m", "cp", f"{args.phase2b_gcs}/cnvpytor/*.calls_1kb.tsv", str(pytor_dir) + "/"],
        check=True,
    )

    manta_files = sorted(manta_dir.glob("*.diploidSV.vcf.gz"))
    pytor_files = sorted(pytor_dir.glob("*.calls_1kb.tsv"))
    print(f"[Phase 3] Loaded {len(manta_files)} Manta VCFs and {len(pytor_files)} CNVpytor 1kb tables in {time.time() - t0:.1f}s", flush=True)

    # 2. Parse all calls
    all_calls: list[tuple[str, str, int, int, int, str, str]] = []
    for vf in manta_files:
        stag = vf.name.split(".")[0]
        all_calls.extend(parse_manta_vcf(vf, stag))
    n_manta_raw = len(all_calls)
    for pf in pytor_files:
        stag = pf.name.split(".")[0]
        all_calls.extend(parse_cnvpytor_tsv(pf, stag))
    n_pytor_raw = len(all_calls) - n_manta_raw
    print(f"[Phase 3] Parsed {n_manta_raw:,} Manta PASS calls + {n_pytor_raw:,} CNVpytor 1kb calls", flush=True)

    # 3. Cluster across pure hEDS cases (n >= min_cases)
    clusters = cluster_calls(all_calls, bp_tol=500, min_ro=0.50, min_cases=args.min_cases)
    print(f"[Phase 3] Consensus clusters with n >= {args.min_cases} cases: {len(clusters):,}", flush=True)

    # 4. Assign IDs, flanking diploid windows, and CRAM genotyping feature
    chrom_lens = load_chrom_lengths(Path(args.ref_fai))
    map_rows: list[dict[str, Any]] = []
    bed_lines: list[str] = []

    for idx, cl in enumerate(clusters, start=1):
        chrom = cl["chrom"]
        s = cl["start"]
        e = cl["end"]
        svtype = cl["svtype"]
        svlen = cl["svlen"]
        clen = chrom_lens.get(chrom, 250_000_000)

        sv_id = f"HEDS_SV_{idx:05d}_{chrom}_{svtype}"
        # Feature rule: read-depth ratio for DEL/DUP >= 1 kb; breakpoint split-reads for short SVs & INS/INV/BND
        feature = "ratio" if (svtype in ("DEL", "DUP") and svlen >= 1000) else "sr"

        # Flanking diploid windows: 5 kb for small SVs, 10-15 kb for large CNVs, 2 kb gap outside breakpoints
        flank_len = 15000 if svlen >= 10000 else (10000 if svlen >= 1000 else 5000)
        gap = 2000 if svlen >= 1000 else 1000
        fl_e = max(1, s - gap)
        fl_s = max(0, fl_e - flank_len)
        fr_s = min(clen - 1, e + gap)
        fr_e = min(clen, fr_s + flank_len)

        map_rows.append(
            {
                "sv_id": sv_id,
                "chrom": chrom,
                "start": s,
                "end": e,
                "svtype": svtype,
                "svlen": svlen,
                "n_cases_disc": cl["n_cases_disc"],
                "callers": cl["callers"],
                "feature": feature,
                "flank_l_start": fl_s,
                "flank_l_end": fl_e,
                "flank_r_start": fr_s,
                "flank_r_end": fr_e,
            }
        )
        if feature == "ratio":
            bed_lines.append(f"{chrom}\t{fl_s}\t{fl_e}\t{sv_id}__flank_l\n")
            bed_lines.append(f"{chrom}\t{max(0, s - 1)}\t{e}\t{sv_id}__sv\n")
            bed_lines.append(f"{chrom}\t{fr_s}\t{fr_e}\t{sv_id}__flank_r\n")

    map_df = pd.DataFrame(map_rows)
    map_tsv = data_dir / "phase3_sv_signature_map.tsv"
    bed_path = data_dir / "phase3_sv_windows.bed"
    map_df.to_csv(map_tsv, sep="\t", index=False)
    bed_path.write_text("".join(bed_lines))

    # 5. Export AoU-compliant aggregate summary CSV
    by_type = map_df["svtype"].value_counts().to_dict()
    by_feat = map_df["feature"].value_counts().to_dict()
    by_caller = map_df["callers"].value_counts().to_dict()
    n_chrx = int((map_df["chrom"] == "chrX").sum())

    sum_rows: list[dict[str, Any]] = [
        {"metric": "manta_case_vcfs_merged", "value": safe_count(len(manta_files))},
        {"metric": "cnvpytor_case_tables_merged", "value": safe_count(len(pytor_files))},
        {"metric": "total_consensus_svs_ge3_cases", "value": len(map_df)},
        {"metric": "chrx_consensus_svs_ge3_cases", "value": n_chrx},
        {"metric": "feature_ratio_large_cnvs", "value": int(by_feat.get("ratio", 0))},
        {"metric": "feature_sr_short_or_ins_inv_bnd", "value": int(by_feat.get("sr", 0))},
    ]
    for st in ("DEL", "DUP", "INS", "INV", "BND"):
        sum_rows.append({"metric": f"svtype_{st}", "value": int(by_type.get(st, 0))})
    for cl_k, cl_v in sorted(by_caller.items()):
        sum_rows.append({"metric": f"caller_{cl_k.replace(',', '_')}", "value": int(cl_v)})

    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(summary_path, index=False)
    print("\n=== PHASE 3: UNBIASED n >= 3 SV/CNV SIGNATURE MAP SUMMARY ===", flush=True)
    print(sum_df.to_string(index=False), flush=True)

    # Upload Phase 3 map to GCS
    out_gcs = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase3"
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", str(map_tsv), f"{out_gcs}/phase3_sv_signature_map.tsv"], check=True)
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", str(bed_path), f"{out_gcs}/phase3_sv_windows.bed"], check=True)
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", str(summary_path), f"{out_gcs}/phase3_sv_map_summary.csv"], check=True)

    # Clean tmp
    subprocess.run(["rm", "-rf", str(work_dir)], check=False)
    print(f"\n[Done] Phase 3 completed in {time.time() - t0:.1f}s -> {map_tsv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
