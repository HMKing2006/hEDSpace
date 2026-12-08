"""Unit tests for Dysgu VCF parsing, Phase 3 dual-feature emission, and Phase 4 adaptive/chrX genotyping."""

from __future__ import annotations

import collections
import gzip
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SV_SCRIPTS_DIR = REPO_ROOT / "sv" / "scripts"
if str(SV_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SV_SCRIPTS_DIR))

from analyze_phase4_discovery import (
    call_sv_genotypes,
    compute_adaptive_ratio_threshold,
    compute_bootstrap_shrunk_ors,
    deduplicate_phase5_targets,
    fit_logistic_irls,
    standardize_continuous_predictor,
)
from analyze_phase5_463k import truncated_binomial_ascertainment_pvalue
from build_phase3_sv_map import assign_features_for_cluster, parse_coding_vntr_tsv, parse_dysgu_vcf
from run_phase4_1to20_dsub import stratified_control_subsample


class TestDysguAndPhase3Map(unittest.TestCase):
    def test_parse_dysgu_vcf_filters_and_normalizes(self) -> None:
        vcf_lines = [
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE1",
            "chr5\t100000\td1\tN\t<DUP>\t50\tPASS\tSVTYPE=DUP;END=100351;SVLEN=351;PROB=0.82\tGT\t0/1",
            "chr2\t200000\td2\tN\t<DEL>\t50\tPASS\tSVTYPE=DEL;END=200030;SVLEN=-30;PROB=0.90\tGT\t0/1",
            "chr3\t300000\td3\tN\t<INS>\t50\tPASS\tSVTYPE=INS;END=300000;SVLEN=120\tGT:PROB\t0/1:0.20",
            "chr4\t400000\td4\tN\tN[chr7:500000[\t50\tPASS\tSVTYPE=TRA;PROB=0.75\tGT\t0/1",
            "chr6\t500000\td5\tN\t<INV>\t50\tlowQual\tSVTYPE=INV;END=502000;SVLEN=2000;PROB=0.95\tGT\t0/1",
            "chrX\t600000\td6\tN\t<INV>\t50\tPASS\tSVTYPE=INV;END=602000;SVLEN=2000;PROB=0.60\tGT\t0/1",
            "chrM\t100\td7\tN\t<DEL>\t50\tPASS\tSVTYPE=DEL;END=300;SVLEN=200;PROB=0.99\tGT\t0/1",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            vcf_gz = Path(tmp) / "case_001.dysgu.vcf.gz"
            with gzip.open(vcf_gz, "wt") as fh:
                fh.write("\n".join(vcf_lines) + "\n")
            parsed = parse_dysgu_vcf(vcf_gz, "case_001", min_prob=0.35)

        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0], ("chr5", "DUP", 100000, 100351, 351, "case_001", "dysgu"))
        self.assertEqual(parsed[1][0:2], ("chr4", "BND"))
        self.assertEqual(parsed[1][6], "dysgu")
        self.assertEqual(parsed[2], ("chrX", "INV", 600000, 602000, 2000, "case_001", "dysgu"))

    def test_assign_features_for_cluster(self) -> None:
        chrom_lens = {"chr5": 181538259, "chr16": 90338345, "chr20": 64444167}

        # 200-999 bp DEL/DUP -> dual emission (sr + ratio) sharing locus_id
        cl_mid = {
            "chrom": "chr5",
            "start": 181272737,
            "end": 181273087,
            "svtype": "DUP",
            "svlen": 351,
            "n_cases_disc": 5,
            "callers": "dysgu,manta",
        }
        rows_mid = assign_features_for_cluster(cl_mid, 1, chrom_lens)
        self.assertEqual(len(rows_mid), 2)
        self.assertEqual(rows_mid[0]["locus_id"], rows_mid[1]["locus_id"])
        self.assertEqual(rows_mid[0]["sv_id"], "HEDS_SV_00001_chr5_DUP_sr")
        self.assertEqual(rows_mid[0]["feature"], "sr")
        self.assertEqual(rows_mid[1]["sv_id"], "HEDS_SV_00001_chr5_DUP_ratio")
        self.assertEqual(rows_mid[1]["feature"], "ratio")

        # >= 1000 bp DEL/DUP -> ratio only
        cl_lg = {
            "chrom": "chr16",
            "start": 1224738,
            "end": 1270363,
            "svtype": "DUP",
            "svlen": 45625,
            "n_cases_disc": 4,
            "callers": "cnvpytor,manta",
        }
        rows_lg = assign_features_for_cluster(cl_lg, 2, chrom_lens)
        self.assertEqual(len(rows_lg), 1)
        self.assertEqual(rows_lg[0]["feature"], "ratio")
        self.assertEqual(rows_lg[0]["sv_id"], "HEDS_SV_00002_chr16_DUP")

        # < 200 bp DEL/DUP or INS -> sr only
        cl_ins = {
            "chrom": "chr20",
            "start": 8594431,
            "end": 8594432,
            "svtype": "INS",
            "svlen": 450,
            "n_cases_disc": 3,
            "callers": "dysgu",
        }
        rows_ins = assign_features_for_cluster(cl_ins, 3, chrom_lens)
        self.assertEqual(len(rows_ins), 1)
        self.assertEqual(rows_ins[0]["feature"], "sr")


class TestAdaptiveAndSexStratifiedCalling(unittest.TestCase):
    def test_compute_adaptive_ratio_threshold(self) -> None:
        # TPSAB1-like compressed DUP baseline (median ~1.03, MAD ~0.03)
        rng = np.random.default_rng(7)
        tps_ctrl = rng.normal(loc=1.03, scale=0.044, size=500)
        thr_dup, med_dup, _ = compute_adaptive_ratio_threshold(tps_ctrl, "DUP")
        self.assertTrue(np.isfinite(thr_dup))
        self.assertAlmostEqual(med_dup, 1.03, delta=0.02)
        self.assertGreaterEqual(thr_dup, 1.15)
        self.assertLess(thr_dup, 1.28)

        # Clean DEL around 1.00
        del_ctrl = rng.normal(loc=1.00, scale=0.055, size=500)
        thr_del, _, _ = compute_adaptive_ratio_threshold(del_ctrl, "DEL")
        self.assertTrue(np.isfinite(thr_del))
        self.assertGreaterEqual(thr_del, 0.72)
        self.assertLessEqual(thr_del, 0.84)

        # Collapsed dark window (median ~0.206, like BRD1 Phase 4 ratio window) -> NaN
        dark_ctrl = rng.normal(loc=0.206, scale=0.03, size=200)
        thr_dark, _, _ = compute_adaptive_ratio_threshold(dark_ctrl, "DEL")
        self.assertTrue(np.isnan(thr_dark))

    def test_chrx_sex_stratified_calling_eliminates_ploidy_artifact(self) -> None:
        # 200 females (XX, baseline ~1.0) and 200 males (XY, baseline ~0.5); no true CNV excess in cases
        rng = np.random.default_rng(42)
        n = 400
        # Cases are 90% female, controls are 40% female (mirrors hEDS female predominance)
        sex_bin = np.array([1] * 90 + [0] * 10 + [1] * 120 + [0] * 180, dtype=int)
        ctrl_mask = np.array([False] * 100 + [True] * 300, dtype=bool)
        col = np.where(sex_bin == 1, rng.normal(1.0, 0.05, n), rng.normal(0.5, 0.04, n))
        # Inject one true XX carrier deletion (~0.50) and one true XY hemizygous deletion (~0.05) in cases
        col[0] = 0.50
        col[90] = 0.05

        call, _thr_all, thr_f, thr_m = call_sv_genotypes(col, "chrX", "ratio", "DEL", ctrl_mask, sex_bin)
        self.assertAlmostEqual(thr_f, 0.825, delta=0.05)
        self.assertAlmostEqual(thr_m, 0.340, delta=0.05)
        self.assertEqual(call[0], 1.0)
        self.assertEqual(call[90], 1.0)

        # Under sex-stratified thresholds, background false DEL calls stay near 0 despite XX/XY sex skew
        bg_case_rate = float(np.nanmean(np.delete(call[~ctrl_mask], [0, 90])))
        ctrl_rate = float(np.nanmean(call[ctrl_mask]))
        self.assertLess(bg_case_rate, 0.02)
        self.assertLess(ctrl_rate, 0.02)

    def test_parse_coding_vntr_catalog_and_continuous_dosage(self) -> None:
        vntr_path = REPO_ROOT / "sv" / "resources" / "coding_vntrs_grch38_734.tsv"
        rows = parse_coding_vntr_tsv(vntr_path, {})
        self.assertGreaterEqual(len(rows), 700)
        by_id = {r["sv_id"]: r for r in rows}
        # Confirm key connective-tissue / Mukamel coding VNTRs are present with clean non-overlapping flanks
        genes_seen = {r["sv_id"].split("_", 2)[2].rsplit("_chr", 1)[0] for r in rows}
        for g in ("ACAN", "MUC1", "LPA", "TENT5A", "ELN", "COL6A3"):
            self.assertIn(g, genes_seen)
        for r in rows[:25]:
            self.assertEqual(r["svtype"], "VNTR")
            self.assertEqual(r["feature"], "ratio")
            self.assertLess(r["flank_l_end"], r["start"])
            self.assertGreater(r["flank_r_start"], r["end"])
        self.assertTrue(len(by_id) == len(rows))

        # Synthetic continuous VNTR length dosage test (e.g., ACAN length shift in cases)
        rng = np.random.default_rng(123)
        y = np.array([1.0] * 100 + [0.0] * 400)
        raw_ratio = np.concatenate([rng.normal(1.22, 0.15, 100), rng.normal(1.00, 0.15, 400)])
        raw_ratio[10] = np.nan
        z, fin = standardize_continuous_predictor(raw_ratio)
        self.assertEqual(int((~fin).sum()), 1)
        X = np.column_stack([np.ones(len(y)), z])
        beta, _se, pval = fit_logistic_irls(X[fin], y[fin])
        self.assertGreater(beta, 0.8)
        self.assertLess(pval, 1e-10)

    def test_expanded_vntr_catalog_parsing_and_categories(self) -> None:
        exp_path = REPO_ROOT / "sv" / "resources" / "vntrs_grch38_expanded.tsv"
        rows = parse_coding_vntr_tsv(exp_path, {})
        self.assertGreaterEqual(len(rows), 3500)
        self.assertEqual(len({r["sv_id"] for r in rows}), len(rows))
        self.assertEqual(len({r["locus_id"] for r in rows}), len(rows))

        genes_seen = {r["sv_id"].split("_", 2)[2].rsplit("_chr", 1)[0] for r in rows}
        for g in ("ACAN", "MUC1", "LPA", "TENT5A", "ELN", "COL6A3"):
            self.assertIn(g, genes_seen)

        callers_seen = {r["callers"] for r in rows}
        for tag in ("vntr_coding", "vntr_eVNTR", "vntr_Promoter_poly", "vntr_UTR_poly"):
            self.assertIn(tag, callers_seen)

        for r in rows:
            self.assertEqual(r["svtype"], "VNTR")
            self.assertEqual(r["feature"], "ratio")
            self.assertTrue(r["flank_l_start"] < r["flank_l_end"] < r["start"] < r["end"] < r["flank_r_start"] < r["flank_r_end"])

    def test_phase5_dedup_stratified_match_and_ascertainment_pvalue(self) -> None:
        # 1. Cross-SVTYPE DUP/INS deduplication + locus_id deduplication
        p4_hits = [
            {"sv_id": "CTNND2_DUP", "locus_id": "L1", "chrom": "chr5", "start": 10984536, "svtype": "DUP"},
            {"sv_id": "CTNND2_INS", "locus_id": "L2", "chrom": "chr5", "start": 10984536, "svtype": "INS"},
            {"sv_id": "MID_SR", "locus_id": "L3", "chrom": "chr2", "start": 5000000, "svtype": "DEL"},
            {"sv_id": "MID_RATIO", "locus_id": "L3", "chrom": "chr2", "start": 5000000, "svtype": "DEL"},
            {"sv_id": "DISTANT_INS", "locus_id": "L4", "chrom": "chr5", "start": 10985500, "svtype": "INS"},
        ]
        deduped = deduplicate_phase5_targets(p4_hits, bp_tol=250)
        self.assertEqual([r["sv_id"] for r in deduped], ["CTNND2_DUP", "MID_SR", "DISTANT_INS"])

        # 2. Exact site_id stratified 1:5 subsampling
        cases_rows = [{"person_id": f"c{i}", "site_id": s} for i, s in enumerate(["bcm", "bcm", "bi", "bi", "bi", "uw"])]
        ctrls_rows = [{"person_id": f"u{i}", "site_id": s} for i, s in enumerate(["bcm"] * 20 + ["bi"] * 50 + ["uw"] * 20)]
        matched = stratified_control_subsample(cases_rows, ctrls_rows, match_ratio=5, seed=42)
        vc = dict(collections.Counter(r["site_id"] for r in matched))
        self.assertEqual(vc, {"bcm": 10, "bi": 15, "uw": 5})

        # 3. Conditional truncated binomial ascertainment p-value (k >= 3 conditioning)
        # Bare minimum k=3 ascertainment yields p_asc == 1.0 despite low naive p when p_ctrl is rare
        self.assertAlmostEqual(truncated_binomial_ascertainment_pvalue(3, 400, 0.002, min_k=3), 1.0, places=12)
        p_raw = float(stats.binom.sf(9, 400, 0.002))
        p_asc_modest = truncated_binomial_ascertainment_pvalue(10, 400, 0.002, min_k=3)
        self.assertGreater(p_asc_modest, p_raw)
        self.assertLess(truncated_binomial_ascertainment_pvalue(15, 400, 0.002, min_k=3), 1e-4)

    def test_bootstrap_winners_curse_shrinkage(self) -> None:
        rng = np.random.default_rng(123)
        n_loci = 2000
        ses = rng.uniform(0.15, 0.45, size=n_loci)
        betas = rng.normal(0.0, ses)

        # 0: strong genuine risk signal (large |Z|)
        betas[0], ses[0] = math.log(9.5), 0.25
        # 1: borderline rare noisy spike (high OR due to huge SE, moderate |Z|)
        betas[1], ses[1] = 2.45, 0.65
        # 2: borderline protective hit (OR < 1)
        betas[2], ses[2] = -1.10, 0.30
        # 3 & 4: invalid / non-finite entries must remain NaN
        betas[3], ses[3] = float("nan"), 0.20
        betas[4], ses[4] = 0.80, 0.0

        shrunk = compute_bootstrap_shrunk_ors(betas, ses, top_k=500, n_boot=200, seed=42)
        shrunk_repeat = compute_bootstrap_shrunk_ors(betas, ses, top_k=500, n_boot=200, seed=42)

        self.assertTrue(np.array_equal(shrunk, shrunk_repeat, equal_nan=True))
        self.assertTrue(math.isnan(shrunk[3]))
        self.assertTrue(math.isnan(shrunk[4]))

        # Genuine high-|Z| signal experiences minimal bias while borderline spikes shrink hard toward OR=1.0
        self.assertGreater(shrunk[0], 8.5)
        self.assertLessEqual(shrunk[0], math.exp(betas[0]) + 1e-12)
        self.assertGreaterEqual(shrunk[1], 1.0)
        self.assertLess(shrunk[1], math.exp(betas[1]))
        # Large-SE borderline spike shrinks proportionally harder toward null than strong hit
        self.assertLess(shrunk[1] / math.exp(betas[1]), shrunk[0] / math.exp(betas[0]))
        # Protective OR (<1) shrinks upward toward 1.0
        self.assertGreater(shrunk[2], math.exp(betas[2]))
        self.assertLessEqual(shrunk[2], 1.0)


if __name__ == "__main__":
    unittest.main()
