"""Unit tests for Parascopy output parsing, ancestry model routing, --modify-ref BEDs, and AoU suppression."""

from __future__ import annotations

import gzip
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SV_SCRIPTS_DIR = REPO_ROOT / "sv" / "scripts"
if str(SV_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SV_SCRIPTS_DIR))

from analyze_parascopy_cn import summarize_cn_binary_counts
from parascopy_worker import (
    CTD_IMMUNE_PANEL,
    build_homology_slice_bed,
    parse_parascopy_res_samples,
    route_ancestry_model,
    write_cohort_modify_ref_bed,
    write_modify_ref_bed,
)


class TestParascopyHelpers(unittest.TestCase):
    def test_parse_parascopy_res_samples_bed_gz(self) -> None:
        rows = [
            "#chrom\tstart\tend\tlocus\tsample\tagCN_filter\tagCN\tagCN_qual\tpsCN_filter\tpsCN\tpsCN_qual\tinfo\thomologous_regions",
            # Clean PASS 2-copy duplication with high quality: TPSB2=3, TPSAB1=2 -> agCN=5
            "chr16\t1225688\t1231184\tTPSB2\ts1\tPASS\t5\t42.5\tPASS\t3,2\t38.0,35.2\tgroup=02-01\tchr16:1239822-1245200:-",
            # Longer passing block for RCCX_TNXB overrides shorter block with low qual
            "chr6\t32038000\t32038500\tRCCX_TNXB\ts1\tPASS\t4\t12.0\tLowQual\t2,2\t10.0,10.0\tgroup=01\tchr6:31970000-31970500:-",
            "chr6\t32038500\t32046500\tRCCX_TNXB\ts1\tPASS\t3\t55.0\tPASS\t1,2\t48.0,44.0\tgroup=01\tchr6:31970500-31978500:-",
            # Unreliable psCN (partial '?' / NoReliable) still preserves clean PASS agCN
            "chr6\t31980532\t32006219\tC4A\ts1\tPASS\t6\t31.0\tNoReliable\t3,?\t25.0,*\tgroup=02-01\tchr6:32013270-32038950:+",
            # HighCN / wildcard agCN -> NaN
            "chr17\t44000000\t44010000\tNSF\ts1\tHighCN\t>8\t50.0\tHighCN\t?,?\t*,*\tgroup=03\tchr17:44100000-44110000:+",
            # Unknown '*' agCN -> NaN
            "chr5\t70220768\t70249769\tSMN1\ts1\tFAIL\t*\t0\tNoPSVs\t*,*\t*,*\tgroup=01\tchr5:69345350-69374349:+",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            bed_gz = Path(tmp) / "res.samples.bed.gz"
            with gzip.open(bed_gz, "wt") as fh:
                fh.write("\n".join(rows) + "\n")
            parsed = parse_parascopy_res_samples(bed_gz, min_qual=20.0)

        self.assertEqual(parsed["TPSB2"]["agcn"], 5.0)
        self.assertEqual(parsed["TPSB2"]["pscn_main"], 3.0)
        self.assertEqual(parsed["TPSB2"]["pscn_paralog"], 2.0)
        self.assertEqual(parsed["TPSB2"]["qual_pass"], 3)

        self.assertEqual(parsed["RCCX_TNXB"]["agcn"], 3.0)
        self.assertEqual(parsed["RCCX_TNXB"]["pscn_main"], 1.0)
        self.assertEqual(parsed["RCCX_TNXB"]["pscn_paralog"], 2.0)
        self.assertEqual(parsed["RCCX_TNXB"]["qual_pass"], 3)

        self.assertEqual(parsed["C4A"]["agcn"], 6.0)
        self.assertTrue(np.isnan(parsed["C4A"]["pscn_main"]))
        self.assertEqual(parsed["C4A"]["qual_pass"], 1)

        self.assertTrue(np.isnan(parsed["NSF"]["agcn"]))
        self.assertEqual(parsed["NSF"]["qual_pass"], 0)
        self.assertTrue(np.isnan(parsed["SMN1"]["agcn"]))

    def test_ancestry_model_routing_and_panel(self) -> None:
        self.assertEqual(len(CTD_IMMUNE_PANEL), 18)
        self.assertIn("TPSB2", CTD_IMMUNE_PANEL)
        self.assertIn("RCCX_TNXB", CTD_IMMUNE_PANEL)
        for pop in ("eur", "AFR", " amr ", "EAS", "SAS"):
            self.assertEqual(route_ancestry_model(pop), pop.strip().upper())
        self.assertEqual(route_ancestry_model("OTH"), "EUR")
        self.assertEqual(route_ancestry_model(""), "EUR")

    def test_write_modify_ref_bed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f_bed = write_modify_ref_bed(Path(tmp) / "f.bed", "S1", sex_binary=1, alt_contigs=["chr6_GL000251v2_alt"])
            m_bed = write_modify_ref_bed(Path(tmp) / "m.bed", "S2", sex_binary=0, alt_contigs=["chr6_GL000251v2_alt"])
            f_lines = f_bed.read_text().splitlines()
            m_lines = m_bed.read_text().splitlines()

        self.assertIn("chrY\t0\tinf\tS1\t0", f_lines)
        self.assertNotIn("chrX\t0\tinf\tS1\t1", f_lines)
        self.assertIn("chr6_GL000251v2_alt\t0\tinf\t*\t0", f_lines)
        self.assertIn("chrX\t0\tinf\tS2\t1", m_lines)
        self.assertIn("chrY\t0\tinf\tS2\t1", m_lines)

    def test_aou_cell_suppression_in_parascopy_export(self) -> None:
        case_mask = np.array([True] * 50 + [False] * 200)
        ctrl_mask = ~case_mask
        # Case count = 5 (< 20 -> masked), Ctrl count = 25 (>= 20 -> shown)
        call_mask = np.zeros(250, dtype=bool)
        call_mask[:5] = True
        call_mask[50:75] = True
        res = summarize_cn_binary_counts(case_mask, ctrl_mask, call_mask)
        self.assertEqual(res["case_calls"], "<20")
        self.assertEqual(res["case_call_pct"], "<20")
        self.assertEqual(res["ctrl_calls"], 25)
        self.assertEqual(res["ctrl_call_pct"], 12.5)

    def test_build_homology_slice_bed_and_cohort_modify_ref(self) -> None:
        hom_rows = [
            "#chrom1\tstart1\tend1\tstrand\tchrom2\tstart2\tend2\tinfo",
            # Primary overlap -> keeps chr6 primary, chr6 mate (merged), and chr6_alt mate
            "chr6\t32039000\t32045000\t+\tchr6\t31972000\t31978000\tid=1",
            "chr6\t32040000\t32046000\t-\tchr6_GL000251v2_alt\t3300000\t3308000\tid=2",
            # TangledRegion ('*') near target should not emit region2
            "chr6\t32041000\t32042000\t+\t*\t0\t0\t*",
            # Far-away non-overlapping chr6 record & other chrom must be excluded
            "chr6\t100000\t105000\t+\tchr6\t200000\t205000\tid=3",
            "chr16\t1225000\t1230000\t+\tchr16\t1240000\t1245000\tid=4",
        ]
        fai_rows = [
            "chr6\t170805979\t0\t60\t61",
            "chr6_GL000251v2_alt\t3312000\t0\t60\t61",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            hom_gz = tdir / "hom.bed.gz"
            with gzip.open(hom_gz, "wt") as fh:
                fh.write("\n".join(hom_rows) + "\n")
            fai = tdir / "ref.fai"
            fai.write_text("\n".join(fai_rows) + "\n")
            out_bed = build_homology_slice_bed(
                homology_table=hom_gz,
                chrom="chr6",
                start=32038000,
                end=32046500,
                out_bed=tdir / "slice.bed",
                fai_path=fai,
                pad_bp=10000,
            )
            bed_lines = out_bed.read_text().splitlines()

            mod_bed = write_cohort_modify_ref_bed(
                out_path=tdir / "cohort_mod.bed",
                sample_sex_pairs=[("F1", 1), ("M1", 0), ("F2", 1), ("M2", 0)],
                alt_contigs=["chr6_GL000251v2_alt"],
            )
            mod_lines = mod_bed.read_text().splitlines()

        self.assertEqual(
            bed_lines,
            [
                "chr6\t31962000\t31988000",
                "chr6\t32028000\t32056500",
                "chr6_GL000251v2_alt\t3290000\t3312000",
            ],
        )
        self.assertIn("chrY\t0\tinf\tF1,F2\t0", mod_lines)
        self.assertIn("chrX\t0\tinf\tM1,M2\t1", mod_lines)
        self.assertIn("chrY\t0\tinf\tM1,M2\t1", mod_lines)
        self.assertIn("chr6_GL000251v2_alt\t0\tinf\t*\t0", mod_lines)


if __name__ == "__main__":
    unittest.main()
