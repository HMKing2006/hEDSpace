"""Build expanded GRCh38 VNTR catalog combining coding, GTEx eVNTR, and polymorphic regulatory VNTRs.

Merges three peer-reviewed GRCh38 catalogs in strict priority order (skipping overlaps within +/-50 bp):
  1. Mukamel et al. (Science 2021): 734 coding VNTRs (sv/resources/coding_vntrs_grch38_734.tsv).
  2. Lu, Chaisson et al. (Nat Commun 2021): RPGG GTEx eVNTRs (MOESM7/MOESM8) + unstable disease VNTRs (MOESM6).
  3. Bakhtiari, Gymrek, Bafna et al. (Nat Commun 2021): adVNTR-NN GTEx-tested polymorphic Promoter/UTR/genic VNTRs (MOESM3).
"""

from __future__ import annotations

import argparse
import collections
import io
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

LU_MOESM6_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-021-24378-0/"
    "MediaObjects/41467_2021_24378_MOESM6_ESM.xlsx"
)
LU_MOESM7_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-021-24378-0/"
    "MediaObjects/41467_2021_24378_MOESM7_ESM.xlsx"
)
LU_MOESM8_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-021-24378-0/"
    "MediaObjects/41467_2021_24378_MOESM8_ESM.xlsx"
)
BAKHTIARI_MOESM3_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-021-22206-z/"
    "MediaObjects/41467_2021_22206_MOESM3_ESM.xlsx"
)

PRIMARY_CHROMS: dict[str, int] = {
    **{str(i): i for i in range(1, 23)},
    "X": 23,
}
XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def normalize_chrom(raw: str) -> str | None:
    """Normalize chromosome label to '1'..'22' or 'X', returning None for non-primary contigs."""
    c = str(raw or "").strip()
    if c.lower().startswith("chr"):
        c = c[3:]
    if c in PRIMARY_CHROMS:
        return c
    return None


def _col_ref_to_idx(ref: str) -> int:
    idx = 0
    for ch in ref:
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
        elif "a" <= ch <= "z":
            idx = idx * 26 + (ord(ch) - ord("a") + 1)
        else:
            break
    return max(0, idx - 1)


def read_xlsx_sheet1_rows(url: str) -> list[list[str]]:
    """Download an .xlsx file in memory and return dense row string lists from sheet1."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=45).read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            ss = ["".join(t.text or "" for t in si.findall(".//m:t", XLSX_NS)) for si in sst.findall("m:si", XLSX_NS)]
        s1 = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        out: list[list[str]] = []
        for row_el in s1.findall(".//m:sheetData/m:row", XLSX_NS):
            cells = row_el.findall("m:c", XLSX_NS)
            if not cells:
                continue
            row_map: dict[int, str] = {}
            max_idx = -1
            for fallback_i, c in enumerate(cells):
                ref = c.attrib.get("r", "")
                ci = _col_ref_to_idx(ref) if ref else fallback_i
                max_idx = max(max_idx, ci)
                t = c.attrib.get("t")
                if t == "inlineStr":
                    val = "".join(x.text or "" for x in c.findall(".//m:t", XLSX_NS))
                else:
                    v = c.find("m:v", XLSX_NS)
                    if v is None or v.text is None:
                        val = ""
                    elif t == "s":
                        val = ss[int(v.text)]
                    else:
                        val = v.text
                row_map[ci] = val
            out.append([row_map.get(k, "") for k in range(max_idx + 1)])
        return out


def _clean_gene_list(genes: set[str], fallback: str = "intergenic") -> str:
    cleaned = sorted({g.strip() for g in genes if g and g.strip() not in ("", "-", "NA", "nan", ".")})
    if not cleaned:
        return fallback
    return ",".join(cleaned[:3])


def load_mukamel_coding(path: Path) -> list[dict[str, str]]:
    """Load the baseline 734 Mukamel et al. coding VNTRs verbatim."""
    rows: list[dict[str, str]] = []
    with path.open() as fh:
        hdr = fh.readline().rstrip("\r\n").split("\t")
        idx = {c.strip(): i for i, c in enumerate(hdr)}
        for line in fh:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 7:
                continue
            chrom = normalize_chrom(p[idx["CHR"]])
            if chrom is None:
                continue
            bp_s = int(p[idx["BP_START_HG38"]])
            bp_e = int(p[idx["BP_END_HG38"]])
            sam_s = int(p[idx["SAMTOOLS_START_HG38"]])
            sam_e = int(p[idx["SAMTOOLS_END_HG38"]])
            if not (0 <= bp_s < bp_e and 1000 <= sam_s < sam_e):
                continue
            rows.append(
                {
                    "CHR": chrom,
                    "BP_START_HG38": str(bp_s),
                    "BP_END_HG38": str(bp_e),
                    "SAMTOOLS_START_HG38": str(sam_s),
                    "SAMTOOLS_END_HG38": str(sam_e),
                    "IBD2R": p[idx["IBD2R"]].strip(),
                    "GENE": p[idx["GENE"]].strip() or "UNKNOWN",
                    "CATEGORY": "coding",
                    "SOURCE": "Mukamel2021_Science",
                }
            )
    return rows


def load_lu_evntr_and_disease() -> list[dict[str, str]]:
    """Load Lu et al. (Nat Commun 2021) GTEx eVNTRs (MOESM7/8) and unstable disease VNTRs (MOESM6)."""
    evntr_agg: dict[tuple[str, int, int], set[str]] = collections.defaultdict(set)
    for url in (LU_MOESM7_URL, LU_MOESM8_URL):
        rows = read_xlsx_sheet1_rows(url)
        hdr = rows[0]
        c_i = hdr.index("TR_chr")
        s_i = hdr.index("TR_start")
        e_i = hdr.index("TR_end")
        g_i = hdr.index("gene_name")
        # MOESM8 has an unnamed leading index col in data rows (offset=+1), whereas MOESM7 includes '' in hdr (offset=0)
        off = 1 if (hdr[0] != "" and len(rows) > 1 and len(rows[1]) > len(hdr)) else 0
        for r in rows[1:]:
            if len(r) <= e_i + off:
                continue
            chrom = normalize_chrom(r[c_i + off])
            if chrom is None:
                continue
            s = int(float(r[s_i + off]))
            e = int(float(r[e_i + off]))
            if not (1000 <= s < e):
                continue
            evntr_agg[(chrom, s, e)].add(r[g_i + off].strip())

    out: list[dict[str, str]] = []
    for (chrom, s, e), genes in sorted(evntr_agg.items(), key=lambda kv: (PRIMARY_CHROMS[kv[0][0]], kv[0][1], kv[0][2])):
        out.append(
            {
                "CHR": chrom,
                "BP_START_HG38": str(s),
                "BP_END_HG38": str(e),
                "SAMTOOLS_START_HG38": str(s),
                "SAMTOOLS_END_HG38": str(e),
                "IBD2R": "NA",
                "GENE": _clean_gene_list(genes),
                "CATEGORY": "eVNTR",
                "SOURCE": "Lu2021_NatCommun",
            }
        )

    # Also include Lu et al. unstable/disease-associated VNTRs (MOESM6)
    m6_rows = read_xlsx_sheet1_rows(LU_MOESM6_URL)
    m6_hdr = m6_rows[1]
    mc_i = m6_hdr.index("VNTR chr")
    ms_i = m6_hdr.index("VNTR start")
    me_i = m6_hdr.index("VNTR end")
    mg_i = m6_hdr.index("gene name")
    m6_agg: dict[tuple[str, int, int], set[str]] = collections.defaultdict(set)
    for r in m6_rows[2:]:
        if len(r) <= mg_i:
            continue
        chrom = normalize_chrom(r[mc_i])
        if chrom is None:
            continue
        s = int(float(r[ms_i]))
        e = int(float(r[me_i]))
        if not (1000 <= s < e):
            continue
        m6_agg[(chrom, s, e)].add(r[mg_i].strip())

    for (chrom, s, e), genes in sorted(m6_agg.items(), key=lambda kv: (PRIMARY_CHROMS[kv[0][0]], kv[0][1], kv[0][2])):
        out.append(
            {
                "CHR": chrom,
                "BP_START_HG38": str(s),
                "BP_END_HG38": str(e),
                "SAMTOOLS_START_HG38": str(s),
                "SAMTOOLS_END_HG38": str(e),
                "IBD2R": "NA",
                "GENE": _clean_gene_list(genes),
                "CATEGORY": "unstable_disease",
                "SOURCE": "Lu2021_NatCommun",
            }
        )
    return out


def load_bakhtiari_gtex_vntrs() -> list[dict[str, str]]:
    """Load Bakhtiari et al. (Nat Commun 2021) GTEx-tested polymorphic VNTRs (MOESM3)."""
    rows = read_xlsx_sheet1_rows(BAKHTIARI_MOESM3_URL)
    hdr = rows[0]
    coord_i = hdr.index("VNTR Coordinates (GRCh38)")
    gene_i = hdr.index("Nearest Gene")
    ann_i = hdr.index("VNTR Region Annotation")
    tested_i = hdr.index("Tested for eQTL")
    eqtl_i = hdr.index("eQTL")

    coord_re = re.compile(r"^(chr[0-9XYM]+):(\d+)-(\d+)$")
    out: list[dict[str, str]] = []
    for r in rows[1:]:
        if len(r) <= eqtl_i:
            continue
        if r[tested_i].strip() != "Yes":
            continue
        m = coord_re.match(r[coord_i].strip())
        if not m:
            continue
        chrom = normalize_chrom(m.group(1))
        if chrom is None:
            continue
        s, e = int(m.group(2)), int(m.group(3))
        if not (1000 <= s < e):
            continue
        ann = re.sub(r"[^A-Za-z0-9]+", "_", r[ann_i].strip()).strip("_") or "Genic"
        is_eqtl = r[eqtl_i].strip() == "Yes"
        cat = f"eVNTR_{ann}" if is_eqtl else f"{ann}_poly"
        out.append(
            {
                "CHR": chrom,
                "BP_START_HG38": str(s),
                "BP_END_HG38": str(e),
                "SAMTOOLS_START_HG38": str(s),
                "SAMTOOLS_END_HG38": str(e),
                "IBD2R": "NA",
                "GENE": r[gene_i].strip() or "intergenic",
                "CATEGORY": cat,
                "SOURCE": "Bakhtiari2021_NatCommun",
            }
        )
    return out


def merge_non_overlapping(
    prioritized_lists: list[list[dict[str, str]]],
    pad_bp: int = 50,
) -> list[dict[str, str]]:
    """Keep all entries from earlier tiers and append later-tier entries outside +/-pad_bp of any kept locus."""
    accepted: list[dict[str, str]] = []
    intervals_by_chr: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    for tier in prioritized_lists:
        tier_added: list[dict[str, str]] = []
        for row in tier:
            c = row["CHR"]
            s = int(row["BP_START_HG38"])
            e = int(row["BP_END_HG38"])
            if any(not (e + pad_bp <= ks or s - pad_bp >= ke) for ks, ke in intervals_by_chr[c]):
                continue
            tier_added.append(row)
        # Update collision index after scanning the tier (preserves overlapping coding pairs like HRNR/TCHH in tier 1)
        for row in tier_added:
            intervals_by_chr[row["CHR"]].append((int(row["BP_START_HG38"]), int(row["BP_END_HG38"])))
            accepted.append(row)

    accepted.sort(key=lambda r: (PRIMARY_CHROMS[r["CHR"]], int(r["BP_START_HG38"]), int(r["BP_END_HG38"])))
    return accepted


def main() -> int:
    parser = argparse.ArgumentParser(description="Build expanded GRCh38 VNTR catalog for Phase 3-5.")
    parser.add_argument("--coding-tsv", default="sv/resources/coding_vntrs_grch38_734.tsv")
    parser.add_argument("--out-tsv", default="sv/resources/vntrs_grch38_expanded.tsv")
    parser.add_argument("--overlap-pad-bp", type=int, default=50)
    args = parser.parse_args()

    coding = load_mukamel_coding(Path(args.coding_tsv))
    lu_rows = load_lu_evntr_and_disease()
    bakh_rows = load_bakhtiari_gtex_vntrs()
    merged = merge_non_overlapping([coding, lu_rows, bakh_rows], pad_bp=args.overlap_pad_bp)

    out_path = Path(args.out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "CHR", "BP_START_HG38", "BP_END_HG38",
        "SAMTOOLS_START_HG38", "SAMTOOLS_END_HG38",
        "IBD2R", "GENE", "CATEGORY", "SOURCE",
    ]
    with out_path.open("w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in merged:
            fh.write("\t".join(r[c] for c in cols) + "\n")

    by_src = collections.Counter(r["SOURCE"] for r in merged)
    by_cat = collections.Counter(r["CATEGORY"] for r in merged)
    print(f"[ExpandedVNTR] Wrote {len(merged):,} GRCh38 VNTR loci -> {out_path}", flush=True)
    print(f"[ExpandedVNTR] By source: {dict(by_src)}", flush=True)
    print(f"[ExpandedVNTR] By category: {dict(by_cat)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
