#!/usr/bin/env python3
"""Annotate SV results CSVs with GRCh38 overlapping and nearest genes via Ensembl REST."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ENSEMBL_OVERLAP_URL = (
    "https://rest.ensembl.org/overlap/region/human/"
    "{chrom}:{start}-{end}?{query};content-type=application/json"
)
ANNOTATION_COLS = [
    "nearest_gene",
    "nearest_gene_biotype",
    "gene_relation",
    "nearest_gene_dist_bp",
    "overlapping_genes",
    "nearest_protein_coding_gene",
    "nearest_protein_coding_dist_bp",
]


def fetch_ensembl_json(url: str, max_retries: int = 4) -> list[dict]:
    """Fetch JSON array from Ensembl REST API with 429/5xx backoff."""
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "hEDSpace-SV-Annotator/1.0",
        },
    )
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                time.sleep(0.08)
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if retry_after else 1.5 * (attempt + 1)
                time.sleep(wait_s)
                continue
            raise
        except urllib.error.URLError:
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    return []


def interval_distance(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Return 0 if [a_start, a_end] overlaps [b_start, b_end], else bp gap."""
    return max(0, b_start - a_end, a_start - b_end)


def gene_label(gene: dict) -> str:
    """Return HGNC/external symbol if present, falling back to Ensembl gene ID."""
    ext = (gene.get("external_name") or "").strip()
    return ext if ext else str(gene.get("id") or gene.get("gene_id") or "")


def gene_sort_key(gene: dict, locus_start: int, locus_end: int) -> tuple:
    """Rank genes by distance, protein_coding preference, named symbol, and length."""
    g_start = int(gene["start"])
    g_end = int(gene["end"])
    dist = interval_distance(locus_start, locus_end, g_start, g_end)
    biotype = gene.get("biotype") or ""
    has_ext = 0 if (gene.get("external_name") or "").strip() else 1
    return (dist, 0 if biotype == "protein_coding" else 1, has_ext, g_end - g_start)


def query_locus_annotations(chrom: str, start: int, end: int) -> dict[str, str]:
    """Query Ensembl GRCh38 for overlapping and nearest genes around a genomic locus."""
    ens_chrom = chrom[3:] if chrom.lower().startswith("chr") else chrom
    lo, hi = min(start, end), max(start, end)

    direct_url = ENSEMBL_OVERLAP_URL.format(
        chrom=ens_chrom, start=lo, end=hi, query="feature=gene;feature=exon"
    )
    direct_items = fetch_ensembl_json(direct_url)
    has_exon_overlap = any(item.get("feature_type") == "exon" for item in direct_items)

    genes_by_id: dict[str, dict] = {}
    for item in direct_items:
        if item.get("feature_type") == "gene":
            gid = str(item.get("id") or item.get("gene_id") or "")
            if gid:
                genes_by_id[gid] = item

    # Fetch surrounding window (500 kb; expand to 2.4 Mb if no protein-coding gene found)
    for pad in (500_000, 2_400_000):
        w_start = max(1, lo - pad)
        w_end = hi + pad
        win_url = ENSEMBL_OVERLAP_URL.format(
            chrom=ens_chrom, start=w_start, end=w_end, query="feature=gene"
        )
        for item in fetch_ensembl_json(win_url):
            if item.get("feature_type") == "gene":
                gid = str(item.get("id") or item.get("gene_id") or "")
                if gid:
                    genes_by_id[gid] = item
        if any((g.get("biotype") == "protein_coding") for g in genes_by_id.values()):
            break

    ranked = sorted(genes_by_id.values(), key=lambda g: gene_sort_key(g, lo, hi))
    overlapping = [
        g for g in ranked if interval_distance(lo, hi, int(g["start"]), int(g["end"])) == 0
    ]

    if overlapping:
        relation = "exonic" if has_exon_overlap else "intronic"
        overlap_names = list(dict.fromkeys(gene_label(g) for g in overlapping))
        overlap_str = ";".join(overlap_names)
    else:
        relation = "intergenic"
        overlap_str = "none"

    if ranked:
        best = ranked[0]
        nearest_name = gene_label(best)
        nearest_biotype = str(best.get("biotype") or "unknown")
        nearest_dist = str(interval_distance(lo, hi, int(best["start"]), int(best["end"])))
    else:
        nearest_name = "NA"
        nearest_biotype = "NA"
        nearest_dist = "NA"

    coding = [g for g in ranked if g.get("biotype") == "protein_coding"]
    if coding:
        best_coding = coding[0]
        coding_name = gene_label(best_coding)
        coding_dist = str(
            interval_distance(lo, hi, int(best_coding["start"]), int(best_coding["end"]))
        )
    else:
        coding_name = "NA"
        coding_dist = "NA"

    return {
        "nearest_gene": nearest_name,
        "nearest_gene_biotype": nearest_biotype,
        "gene_relation": relation,
        "nearest_gene_dist_bp": nearest_dist,
        "overlapping_genes": overlap_str,
        "nearest_protein_coding_gene": coding_name,
        "nearest_protein_coding_dist_bp": coding_dist,
    }


def annotate_csv(in_csv: Path, out_csv: Path) -> None:
    """Read SV CSV, query unique coordinates, and write CSV with gene columns."""
    with in_csv.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
        if not rows:
            raise ValueError(f"No data rows found in {in_csv}")
        orig_fields = list(rows[0].keys())

    # Strip any prior annotation columns so re-running replaces them cleanly
    base_fields = [c for c in orig_fields if c not in ANNOTATION_COLS]
    insert_at = base_fields.index("feature") + 1 if "feature" in base_fields else len(base_fields)
    out_fields = base_fields[:insert_at] + ANNOTATION_COLS + base_fields[insert_at:]

    cache: dict[tuple[str, int, int], dict[str, str]] = {}
    unique_loci = list(
        dict.fromkeys((r["chrom"], int(r["start"]), int(r["end"])) for r in rows)
    )
    print(f"[Annotate] Querying Ensembl GRCh38 for {len(unique_loci)} unique loci...", flush=True)

    for idx, key in enumerate(unique_loci, start=1):
        cache[key] = query_locus_annotations(*key)
        if idx % 10 == 0 or idx == len(unique_loci):
            print(f"[Annotate]   {idx}/{len(unique_loci)} loci annotated", flush=True)

    tmp_out = out_csv.with_suffix(out_csv.suffix + ".tmp")
    with tmp_out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fields)
        writer.writeheader()
        for row in rows:
            ann = cache[(row["chrom"], int(row["start"]), int(row["end"]))]
            merged = {c: row[c] for c in base_fields}
            merged.update(ann)
            writer.writerow(merged)
    tmp_out.replace(out_csv)
    print(f"[Annotate] Wrote {len(rows)} annotated rows -> {out_csv}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Annotate SV hits CSV with GRCh38 genes.")
    parser.add_argument("--in-csv", required=True, type=Path, help="Input SV CSV path")
    parser.add_argument("--out-csv", required=True, type=Path, help="Output annotated CSV path")
    args = parser.parse_args()
    annotate_csv(args.in_csv, args.out_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
