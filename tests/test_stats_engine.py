"""Tests for the round statistics module (stats_engine)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stats_engine as se  # noqa: E402

HAS_MPL = importlib.util.find_spec("matplotlib") is not None


class TestIds(unittest.TestCase):
    def test_parse_raw_id(self) -> None:
        self.assertEqual(se.parse_raw_id("B7_ujra"), ("B7", "ujra"))
        self.assertEqual(se.parse_raw_id("4 egér"), ("4", "egér"))
        self.assertEqual(se.parse_raw_id("b2_elso"), ("B2", "elso"))
        self.assertEqual(se.parse_raw_id("5_folyt"), ("5", "folyt"))
        self.assertEqual(se.parse_raw_id("13_2"), ("13", "2"))
        self.assertEqual(se.parse_raw_id("9-es"), ("9", None))
        self.assertEqual(se.parse_raw_id("4_felulrol"), ("4", "felulrol"))
        self.assertEqual(se.parse_raw_id("a 3. egér, valójában a 2."), (None, None))

    def test_hotpad_keeps_first_exposure(self) -> None:
        used, dec = se.select_measurements(["B7", "B7_ujra", "1_megegy", "1", "B2", "B2_elso", "4", "4 egér", "egy pótlólagos állat"], "hotpad")
        self.assertEqual(used["B7"], ["B7"])
        self.assertEqual(used["1"], ["1"])
        self.assertEqual(used["B2"], ["B2_elso"])
        self.assertEqual(used["4"], ["4"])
        left_out = {d["nyers_id"] for d in dec}
        self.assertEqual(left_out, {"B7_ujra", "1_megegy", "B2", "4 egér", "egy pótlólagos állat"})

    def test_ladder_merges_continuation(self) -> None:
        used, dec = se.select_measurements(["5", "5_folyt", "8_1", "8_2"], "ladder")
        self.assertEqual(used["5"], ["5", "5_folyt"])
        self.assertEqual(used["8"], ["8_1"])
        self.assertEqual({d["dontes"] for d in dec}, {"összevonva", "kihagyva"})


class TestHotpadCensoring(unittest.TestCase):
    def test_one_rule_for_source_and_cap(self) -> None:
        self.assertTrue(se.hotpad_censored("Max (20 s)", 5.0, 20.0))
        self.assertTrue(se.hotpad_censored("Videó vége (≥, nincs kivétel)", 7.0, 20.0))
        self.assertTrue(se.hotpad_censored("HANG_CSIPPANAS", 30.0, 30.0))
        self.assertFalse(se.hotpad_censored("HANG_CSIPPANAS", 20.0, 30.0))  # 20 s is no cap when the row was scored to 30 s
        self.assertFalse(se.hotpad_censored(float("nan"), 3.0, 20.0))
        self.assertEqual(se.hotpad_cap("30"), 30.0)
        self.assertEqual(se.hotpad_cap(float("nan")), se.HOTPAD_CAP_S)
        self.assertEqual(se.hotpad_cap(""), se.HOTPAD_CAP_S)

    def _cfg(self, root: Path, include: bool) -> "se.RoundConfig":
        pd.DataFrame({"Egyed_ID": ["1", "2", "3"], "Allat_Ideje_mp": [4.0, 9.0, 6.0],
                      "Allat_Ideje_Forras": ["ATNEZES_VEGPONT", "Kivétel (reakció nem detektálva)", "Videó vége (≥, nincs kivétel)"],
                      "Pontozasi_Plafon_mp": [30, 30, 30]}).to_csv(root / "h.csv", sep=";", index=False, encoding="utf-8-sig")
        return se.RoundConfig(name="t", root=root, times=["a"], hotpad_sources=[{"time": "a", "csv": "h.csv"}], include_undecided_hotpad=include)

    def test_undecided_trial_is_left_out_unless_asked_for(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            hp, dec = se.load_hotpad(self._cfg(Path(d), False))
            self.assertEqual(sorted(hp["Egyed_ID"]), ["1", "3"])
            self.assertEqual(list(hp.set_index("Egyed_ID")["Esemeny"]), [1, 0])
            self.assertEqual([x["dontes"] for x in dec if x["nyers_id"] == "2"], ["kihagyva"])
            hp, dec = se.load_hotpad(self._cfg(Path(d), True))
            self.assertEqual(sorted(hp["Egyed_ID"]), ["1", "2", "3"])
            self.assertEqual(hp.set_index("Egyed_ID").loc["2", "Esemeny"], 1)
            self.assertEqual([x["dontes"] for x in dec if x["nyers_id"] == "2"], ["bent hagyva"])

    def test_a_manual_endpoint_brings_the_trial_back(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = self._cfg(Path(d), False)
            df = pd.read_csv(Path(d) / "h.csv", sep=";", encoding="utf-8-sig", dtype={"Egyed_ID": str})
            df.loc[df["Egyed_ID"] == "2", "Allat_Ideje_Forras"] = "ATNEZES_VEGPONT"
            df.to_csv(Path(d) / "h.csv", sep=";", index=False, encoding="utf-8-sig")
            hp, _ = se.load_hotpad(cfg)
            self.assertEqual(sorted(hp["Egyed_ID"]), ["1", "2", "3"])


class TestNonConvergence(unittest.TestCase):
    def test_a_glmm_that_did_not_converge_is_a_visible_fallback_not_a_finding(self) -> None:
        from unittest import mock

        d = _count_data(np.random.default_rng(11), rr=2.5, n_per=14)
        d["Ido"] = d["ti"].map({0: "a", 1: "b"})
        d["Csoport"] = d["f"]
        metric = {"col": "Mancs_Labhiba_Db", "label": "x", "family": "nb", "offset_col": "Lepesek_Db", "transform": "sqrt"}
        comp = {"name": "Csoport", "factor": "Csoport", "type": "categorical"}
        real = se.glmm_interaction_test
        with mock.patch.object(se, "glmm_interaction_test", lambda *a, **k: {**real(*a, **k), "converged": False}):
            res = se.ladder_comparison(d, metric, comp, ["a", "b"])
        self.assertTrue(res.get("visszaeses"))
        self.assertIn("VISSZAESÉS", res["modszer"])
        self.assertIn("nem konvergált", res["modszer"])


class TestStats(unittest.TestCase):
    def test_bh_fdr(self) -> None:
        q = se.bh_fdr([0.01, 0.04, 0.03, 0.2, float("nan")])
        np.testing.assert_allclose(q[:4], [0.04, 0.0533333, 0.0533333, 0.2], rtol=1e-5)
        self.assertTrue(np.isnan(q[4]))

    def test_logrank_matches_reference(self) -> None:
        # reference: lifelines.multivariate_logrank_test -> chi2 0.582248, p 0.747423
        t = np.array([5, 8, 12, 20, 20, 3, 9, 15, 20, 7, 11, 20, 14, 20, 6], float)
        e = np.array([1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1])
        g = np.array(list("AAAAABBBBBCCCCC"))
        chi, p, df = se.logrank(t, e, g)
        self.assertAlmostEqual(chi, 0.5822476548, places=6)
        self.assertAlmostEqual(p, 0.7474231208, places=6)
        self.assertEqual(df, 2)
        tt, s = se.kaplan_meier(t, e)
        self.assertAlmostEqual(s[-1], 1 / 3, places=6)

    def test_logrank_trend_detects_dose_effect(self) -> None:
        rng = np.random.default_rng(1)
        t, e, g = [], [], []
        for dose in range(4):
            x = rng.exponential(6 + 6 * dose, 12)
            t += list(np.minimum(x, 20.0))
            e += list((x < 20).astype(int))
            g += [dose] * 12
        _, p, df = se.logrank(np.array(t), np.array(e), np.array(g), weights={d: float(d) for d in range(4)})
        self.assertEqual(df, 1)
        self.assertLess(p, 0.05)

    def test_agreement(self) -> None:
        a = np.array([10.0, 12.0, 8.0, 15.0, 20.0])
        r = se.agreement(a, a + 1.0)
        self.assertAlmostEqual(r["bias"], -1.0)
        self.assertGreater(r["icc"], 0.9)


def _count_data(rng: np.random.Generator, rr: float, n_per: int = 10, runs: int = 3, sigma: float = 0.3, steps: bool = True) -> pd.DataFrame:
    rows = []
    for i in range(2 * n_per):
        grp = "A" if i < n_per else "B"
        u = rng.normal(0, sigma)
        for ti in (0, 1):
            for _r in range(runs):
                st = int(rng.integers(12, 30))
                rate = 0.15 * (rr if (grp == "B" and ti == 1) else 1.0)
                mu = rate * st * np.exp(u)
                y = rng.poisson(rng.gamma(4.0, mu / 4.0))
                rows.append({"Egyed_ID": f"a{i}", "ti": ti, "f": grp, "Mancs_Labhiba_Db": y, "Lepesek_Db": st})
    d = pd.DataFrame(rows)
    return d if steps else d.drop(columns="Lepesek_Db")


class TestCountGlmm(unittest.TestCase):
    metric = {"col": "Mancs_Labhiba_Db", "family": "nb", "offset_col": "Lepesek_Db"}

    def test_recovers_rate_ratio_with_offset(self) -> None:
        d = _count_data(np.random.default_rng(11), rr=2.5, n_per=14)
        g = se.glmm_interaction_test(d, self.metric, False)
        self.assertTrue(g["converged"])
        self.assertLess(g["p"], 0.01)
        self.assertTrue(g["offset"])
        self.assertLess(g["ci95_also"], 2.5 * 1.6)
        self.assertGreater(g["ci95_felso"], 2.5 / 1.6)
        self.assertGreater(g["hatasmeret"], 1.4)
        self.assertIn("offset", g["modszer_resz"])

    def test_null_effect_is_not_significant_and_no_steps_means_no_offset(self) -> None:
        d = _count_data(np.random.default_rng(5), rr=1.0, n_per=12, steps=False)
        g = se.glmm_interaction_test(d, self.metric, False)
        self.assertFalse(g["offset"])
        self.assertGreater(g["p"], 0.05)
        self.assertLessEqual(g["ci95_also"], g["hatasmeret"])
        self.assertGreaterEqual(g["ci95_felso"], g["hatasmeret"])
        self.assertIn("lépésszám nélkül", g["modszer_resz"])

    def test_poisson_without_random_effect_matches_glm(self) -> None:
        rng = np.random.default_rng(2)
        x = rng.normal(size=120)
        y = rng.poisson(np.exp(0.4 + 0.5 * x)).astype(float)
        X = np.column_stack([np.ones(120), x])
        fit = se.fit_glmm(y, X, np.arange(120) // 1, "poisson")  # one row per animal: the random effect is not identifiable but small
        beta_glm = np.array([0.4, 0.5])
        np.testing.assert_allclose(fit["beta"], beta_glm, atol=0.25)

    def test_binomial_family(self) -> None:
        rng = np.random.default_rng(8)
        rows = []
        for i in range(20):
            grp = "A" if i < 10 else "B"
            u = rng.normal(0, 0.3)
            for ti in (0, 1):
                for _ in range(3):
                    n = int(rng.integers(15, 25))
                    p = 1 / (1 + np.exp(-(-2.0 + u + (1.5 if grp == "B" and ti == 1 else 0))))
                    rows.append({"Egyed_ID": f"a{i}", "ti": ti, "f": grp, "k": rng.binomial(n, p), "n": n})
        m = {"col": "k", "family": "binomial", "trials_col": "n"}
        g = se.glmm_interaction_test(pd.DataFrame(rows), m, False)
        self.assertLess(g["p"], 0.01)
        self.assertGreater(g["hatasmeret"], 1.5)
        self.assertIn("esély", g["hatasmeret_szoveg"])

    def test_type_one_error_with_animal_specific_time_effects(self) -> None:
        """Animals that change differently from time point to time point, no group effect: the animal x time rows
        (not the single runs) are the units, so the rejection rate stays near 5% (it was about 47% with run-level rows)."""
        rng = np.random.default_rng(1)
        n_sim, rej = 250, 0
        for _ in range(n_sim):
            rows = []
            for grp in (0, 1):
                for a in range(8):
                    ia = rng.normal(0, 0.4)
                    for ti in range(3):
                        at = rng.normal(0, 0.6)
                        for _r in range(5):
                            st = int(rng.integers(20, 35))
                            rows.append({"Egyed_ID": f"{grp}-{a}", "ti": ti, "f": grp, "Hib": rng.poisson(rng.gamma(4.0, st * 0.1 * np.exp(ia + at) / 4.0)), "Lep": st})
            g = se.glmm_interaction_test(pd.DataFrame(rows), {"col": "Hib", "family": "nb", "offset_col": "Lep"}, False)
            rej += g["p"] < 0.05
        self.assertLessEqual(rej / n_sim, 0.10)
        self.assertIn("állat×időpont", g["modszer_resz"])

    def test_aggregation_gives_one_row_per_animal_and_time(self) -> None:
        d = _count_data(np.random.default_rng(3), rr=1.0, n_per=6, runs=4)
        g = se.glmm_interaction_test(d, self.metric, False)
        self.assertEqual(g["n_cells"], 12 * 2)

    def test_bootstrap_p_is_reported(self) -> None:
        d = _count_data(np.random.default_rng(4), rr=3.0, n_per=8, runs=2)
        g = se.glmm_interaction_test(d, self.metric, False, n_boot=25, seed=1)
        self.assertIn("p_boot", g)
        self.assertLess(g["p_boot"], 0.1)

    def test_runs_without_steps_are_left_out_of_the_rate_model(self) -> None:
        d = _count_data(np.random.default_rng(11), rr=2.5, n_per=14)
        d.loc[d.index[::25], "Lepesek_Db"] = 0
        g = se.glmm_interaction_test(d, self.metric, False)
        self.assertTrue(g["offset"])
        self.assertIn("lépésszám nélkül kihagyva", g["modszer_resz"])
        self.assertLess(g["p"], 0.01)

    def test_fault_rate_is_the_primary_ladder_metric(self) -> None:
        first = se.LADDER_METRICS[0]
        self.assertEqual(first["col"], "Hibas_Lepes_Db")
        self.assertTrue(first.get("primary"))
        self.assertEqual((first["family"], first["offset_col"]), ("nb", "Lepesek_Db"))
        self.assertEqual([m["col"] for m in se.LADDER_METRICS if m.get("primary")], ["Hibas_Lepes_Db"])

    def test_ladder_comparison_uses_glmm_for_counts(self) -> None:
        d = _count_data(np.random.default_rng(11), rr=2.5, n_per=14).rename(columns={"ti": "_ti"})
        d["Ido"] = d["_ti"].map({0: "t0", 1: "t1"})
        d["Csoport"] = d["f"]
        r = se.ladder_comparison(d, {**self.metric, "label": "Lábhibák", "transform": "sqrt"}, {"name": "A vs B", "factor": "Csoport"}, ["t0", "t1"])
        self.assertIn("negatív binomiális GLMM", r["modszer"])
        self.assertLess(r["p"], 0.01)
        self.assertGreater(r["hatasmeret"], 1.4)
        self.assertIn("×", r["hatasmeret_szoveg"])
        self.assertIn("B vs A", r["hatasmeret_szoveg"])  # which group against which reference, not the internal column name
        self.assertNotIn("f[", r["hatasmeret_szoveg"])


def _lmm_data(rng: np.random.Generator, effect: float, n_per: int = 10, n_times: int = 3, slope_sd: float = 0.0) -> pd.DataFrame:
    rows = []
    for i in range(2 * n_per):
        grp = "A" if i < n_per else "B"
        u0, u1 = rng.normal(0, 0.3), rng.normal(0, slope_sd)
        for ti in range(n_times):
            for _r in range(3):
                y = 2.0 + u0 + (u1 + (effect if grp == "B" else 0.0)) * ti + rng.normal(0, 0.25)
                rows.append({"Egyed_ID": f"a{i}", "ti": ti, "f": grp, "y": y})
    return pd.DataFrame(rows)


@unittest.skipUnless(importlib.util.find_spec("statsmodels") is not None, "statsmodels needed for the mixed model")
class TestGlmmReference(unittest.TestCase):
    """fit_glmm against glmmTMB results (tests/glmm_reference.json; simulated data sets, small/large animal SD, many zeros)."""

    REF = json.loads((Path(__file__).with_name("glmm_reference.json")).read_text(encoding="utf-8"))["sets"]

    def _fit(self, name: str) -> tuple[dict, dict]:
        r = self.REF[name]
        d = r["data"]
        X = np.column_stack([np.ones(len(d["y"])), d["x1"], d["x2"]])
        fam = r["family"]
        fit = se.fit_glmm(np.array(d["y"], float), X, np.array(d["g"]), fam,
                          None if fam == "binomial" else np.log(np.array(d["steps"], float)),
                          np.array(d["n"], float) if fam == "binomial" else None)
        return fit, r["reference"]

    def test_all_reference_sets(self) -> None:
        for name in self.REF:
            with self.subTest(name):
                fit, ref = self._fit(name)
                self.assertTrue(fit["converged"])
                np.testing.assert_allclose(fit["beta"], ref["beta"], rtol=0.02, atol=0.01)
                np.testing.assert_allclose(np.sqrt(np.diag(fit["cov"])), ref["se"], rtol=0.05)
                self.assertAlmostEqual(fit["sigma"], ref["sigma"], delta=max(0.03 * ref["sigma"], 0.01))
                if ref["alpha"] is not None:
                    self.assertAlmostEqual(fit["alpha"], ref["alpha"], delta=0.03 * ref["alpha"])
                # glmmTMB uses the Laplace approximation, this code adaptive quadrature: close, not identical
                self.assertAlmostEqual(fit["llf"], ref["loglik"], delta=0.15)

    def test_the_quadrature_is_adaptive_for_a_large_animal_sd(self) -> None:
        # with 15 fixed nodes the group SEs of this set came out at 0.15 / 0.15 instead of 0.37 / 0.51
        fit, ref = self._fit("nb_large_sd_many_obs")
        self.assertGreater(float(np.sqrt(fit["cov"][1, 1])), 0.4)


class TestGlmmInteractionReference(unittest.TestCase):
    """The time x group test against glmmTMB's LRT and parametric bootstrap (tests/glmm_interaction_reference.json)."""

    REF = json.loads((Path(__file__).with_name("glmm_interaction_reference.json")).read_text(encoding="utf-8"))["sets"]
    METRIC = {"col": "y", "family": "nb", "offset_col": "steps"}

    def test_lr_and_chi2_p_match_glmmtmb(self) -> None:
        for name, r in self.REF.items():
            with self.subTest(name):
                g = se.glmm_interaction_test(pd.DataFrame(r["data"]), self.METRIC, False)
                ref = r["reference"]
                self.assertTrue(g["converged"])
                self.assertAlmostEqual(g["lr"], ref["lr"], delta=0.05 + 0.005 * ref["lr"])
                self.assertEqual(g["df"], ref["df"])
                self.assertAlmostEqual(g["p_chi2"], ref["p_chi2"], delta=0.03 * ref["p_chi2"] + 0.005)

    def test_small_sample_p_is_between_chi2_and_the_bootstrap_and_keeps_the_decision(self) -> None:
        for name, r in self.REF.items():
            with self.subTest(name):
                g = se.glmm_interaction_test(pd.DataFrame(r["data"]), self.METRIC, False)
                ref = r["reference"]
                self.assertGreaterEqual(g["p"], g["p_chi2"])  # the correction only makes the test more careful
                self.assertEqual(g["p"] < 0.05, ref["p_boot"] < 0.05)  # same decision as glmmTMB's bootstrap
                if ref["p_boot"] < 0.05:
                    self.assertLess(g["p"], 0.01)  # and not much power is lost against it

    def test_own_bootstrap_agrees_with_the_glmmtmb_bootstrap(self) -> None:
        r = self.REF["null_small_sd"]
        g = se.glmm_interaction_test(pd.DataFrame(r["data"]), self.METRIC, False, n_boot=60, seed=3)
        self.assertAlmostEqual(g["p_boot"], r["reference"]["p_boot"], delta=0.2)


class TestLinearMixed(unittest.TestCase):
    def test_random_slope_used_when_the_data_bear_it(self) -> None:
        d = _lmm_data(np.random.default_rng(3), effect=0.3, n_per=14, slope_sd=0.4)
        r = se.lmm_interaction_test(d, "C(f)", False, "log")
        self.assertEqual(r["random_effects"], "intercept + időmeredekség")
        self.assertLess(r["p"], 0.05)

    def test_random_slope_dropped_with_reason(self) -> None:
        d = _lmm_data(np.random.default_rng(3), effect=0.3, n_per=10, n_times=2)
        r = se.lmm_interaction_test(d, "C(f)", False, "log")
        self.assertEqual(r["random_effects"], "intercept")
        self.assertIn("meredekség elhagyva", r["modszer_resz"])

    def test_effect_size_is_a_ratio_with_ci_on_log_scale(self) -> None:
        d = _lmm_data(np.random.default_rng(9), effect=0.35, n_per=14, n_times=2)
        r = se.lmm_interaction_test(d, "C(f)", False, "log")
        self.assertAlmostEqual(np.log(r["hatasmeret"]), 0.35, delta=0.2)
        self.assertLess(r["ci95_also"], r["hatasmeret"])
        self.assertGreater(r["ci95_felso"], r["hatasmeret"])
        self.assertEqual(r["hatasmeret_tipus"], "arány-hányados")
        self.assertIn("B vs A", r["hatasmeret_szoveg"])

    def test_difference_on_untransformed_scale(self) -> None:
        d = _lmm_data(np.random.default_rng(9), effect=0.5, n_per=14, n_times=2)
        r = se.lmm_interaction_test(d, "C(f)", False, "none")
        self.assertEqual(r["hatasmeret_tipus"], "különbségek különbsége")
        self.assertAlmostEqual(r["hatasmeret"], 0.5, delta=0.25)

    def test_bootstrap_p_and_null_not_significant(self) -> None:
        d = _lmm_data(np.random.default_rng(21), effect=0.0, n_per=8, n_times=2)
        r = se.lmm_interaction_test(d, "C(f)", False, "log", n_boot=30, seed=2)
        self.assertGreater(r["p_boot"], 0.05)
        self.assertEqual(r["n_boot"], 30)

    def test_bootstrap_only_automatic_for_primary_in_small_samples(self) -> None:
        d = _lmm_data(np.random.default_rng(1), effect=0.0, n_per=8)
        self.assertEqual(se._boot_n({}, {"primary": True}, d), se.SMALL_SAMPLE_BOOT)
        self.assertEqual(se._boot_n({}, {}, d), 0)
        self.assertEqual(se._boot_n({"bootstrap": 0}, {"primary": True}, d), 0)
        self.assertEqual(se._boot_n({"bootstrap": 50}, {}, d), 50)


def _baseline_data(rng: np.random.Generator, effect: float, n_per: int = 8) -> pd.DataFrame:
    rows = []
    for i in range(2 * n_per):
        grp = "A" if i < n_per else "B"
        u = rng.normal(0, 0.6)  # large between-animal spread that the baseline absorbs
        for ido, shift in (("t0", 0.0), ("t1", effect if grp == "B" else 0.0)):
            for _r in range(3):
                rows.append({"Egyed_ID": f"a{i}", "Ido": ido, "Csoport": grp, "Teljes_Athaladasi_Ido_mp": float(np.exp(2.0 + u + shift + rng.normal(0, 0.1)))})
    return pd.DataFrame(rows)


class TestAncova(unittest.TestCase):
    metric = {"col": "Teljes_Athaladasi_Ido_mp", "label": "Idő", "transform": "log"}
    comp = {"name": "A vs B", "factor": "Csoport"}

    def test_adjusted_effect_and_power_over_the_interaction(self) -> None:
        d = _baseline_data(np.random.default_rng(6), effect=0.25)
        rows = se.ladder_ancova(d, self.metric, self.comp, ["t0", "t1"])
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertIn("ANCOVA", r["modszer"])
        self.assertIn("alap: t0", r["mutato"])
        self.assertAlmostEqual(np.log(r["hatasmeret"]), 0.25, delta=0.12)
        self.assertLess(r["ci95_also"], r["hatasmeret"])
        self.assertLess(r["hatasmeret"], r["ci95_felso"])
        self.assertLess(r["p"], 0.01)

    def test_null_and_matches_manual_regression(self) -> None:
        d = _baseline_data(np.random.default_rng(2), effect=0.0)
        r = se.ladder_ancova(d, self.metric, self.comp, ["t0", "t1"])[0]
        self.assertGreater(r["p"], 0.05)
        # same F test with scipy: post ~ base + group
        am = d.assign(y=np.log(d["Teljes_Athaladasi_Ido_mp"])).groupby(["Egyed_ID", "Ido", "Csoport"], as_index=False)["y"].mean()
        w = am[am.Ido == "t0"].merge(am[am.Ido == "t1"], on=["Egyed_ID", "Csoport"], suffixes=("_b", "_p"))
        X = np.column_stack([np.ones(len(w)), w["y_b"], (w["Csoport"] == "B").astype(float)])
        beta, *_ = np.linalg.lstsq(X, w["y_p"], rcond=None)
        n = len(w)
        t_stat = beta[2] / np.sqrt(((w["y_p"] - X @ beta) ** 2).sum() / (n - 3) * np.linalg.inv(X.T @ X)[2, 2])
        self.assertAlmostEqual(r["p"], 2 * stats_t_sf(abs(t_stat), n - 3), places=6)

    def test_labels_name_the_reference_and_constant_data_gives_no_rows(self) -> None:
        d = _baseline_data(np.random.default_rng(6), effect=0.25)
        r = se.ladder_ancova(d, self.metric, self.comp, ["t0", "t1"])[0]
        self.assertIn("B vs A", r["hatasmeret_szoveg"])
        const = d.assign(Teljes_Athaladasi_Ido_mp=5.0)
        self.assertEqual(se.ladder_ancova(const, self.metric, self.comp, ["t0", "t1"]), [])

    def test_no_baseline_no_rows(self) -> None:
        d = _baseline_data(np.random.default_rng(2), effect=0.0)
        self.assertEqual(se.ladder_ancova(d[d.Ido == "t1"], self.metric, self.comp, ["t0", "t1"]), [])

    def test_numeric_factor(self) -> None:
        d = _baseline_data(np.random.default_rng(6), effect=0.4)
        d["Dozis"] = d["Csoport"].map({"A": 0, "B": 5})
        r = se.ladder_ancova(d, self.metric, {"name": "dózis", "factor": "Dozis", "type": "numeric"}, ["t0", "t1"])[0]
        self.assertLess(r["p"], 0.01)
        self.assertIn("dózisegység", r["hatasmeret_szoveg"])


def stats_t_sf(x: float, df: int) -> float:
    from scipy import stats as sps

    return float(sps.t.sf(x, df))


def _hotpad_data(rng: np.random.Generator, hr_by_time: dict[str, float], n_per: int = 14, cap: float = 20.0) -> pd.DataFrame:
    """Exponential latencies (baseline rate 0.1/s), group B has the given hazard ratio per exposure; animals repeat across times."""
    rows = []
    for i in range(2 * n_per):
        grp = "A" if i < n_per else "B"
        frailty = rng.gamma(4.0, 0.25)  # animal-level propensity shared by its exposures
        for tm, hr in hr_by_time.items():
            x = rng.exponential(1.0 / (0.1 * frailty * (hr if grp == "B" else 1.0)))
            rows.append({"Egyed_ID": f"a{i}", "Ido": tm, "Csoport": grp, "Ido_s": min(x, cap), "Plafon_s": cap, "Esemeny": int(x < cap)})
    return pd.DataFrame(rows)


@unittest.skipUnless(importlib.util.find_spec("statsmodels") is not None, "statsmodels needed for the Cox model")
class TestCox(unittest.TestCase):
    def test_hazard_ratio_with_ci(self) -> None:
        d = _hotpad_data(np.random.default_rng(1), {"t0": 3.0}, n_per=40)
        r = se.cox_hazard_ratios(d, "Csoport")
        self.assertIsNotNone(r)
        self.assertAlmostEqual(np.log(r["hatasmeret"]), np.log(3.0), delta=0.5)
        self.assertLess(r["ci95_also"], r["hatasmeret"])
        self.assertLess(r["hatasmeret"], r["ci95_felso"])
        self.assertGreater(r["ci95_also"], 1.0)
        self.assertEqual(r["hatasmeret_tipus"], "hazárdhányados")

    def test_per_time_comparison_carries_the_hazard_ratio(self) -> None:
        d = _hotpad_data(np.random.default_rng(1), {"t0": 3.0}, n_per=40)
        r = se.hotpad_comparison(d, {"name": "A vs B", "factor": "Csoport"}, "t0")
        self.assertLess(r["p"], 0.05)
        self.assertIn("hazárdhányados", r["hatasmeret_szoveg"])

    def test_interaction_detects_a_change_over_exposures(self) -> None:
        d = _hotpad_data(np.random.default_rng(5), {"t0": 1.0, "t1": 4.0}, n_per=30)
        r = se.hotpad_time_interaction(d, {"name": "A vs B", "factor": "Csoport"}, ["t0", "t1"])
        self.assertLess(r["p"], 0.05)
        self.assertIn("klaszter-robusztus", r["modszer"])
        self.assertGreater(r["hatasmeret"], 1.5)

    def test_interaction_null(self) -> None:
        d = _hotpad_data(np.random.default_rng(8), {"t0": 1.0, "t1": 1.0}, n_per=30)
        r = se.hotpad_time_interaction(d, {"name": "A vs B", "factor": "Csoport"}, ["t0", "t1"])
        self.assertGreater(r["p"], 0.05)

    def test_one_time_only_gives_no_interaction_and_mixed_caps_are_refused(self) -> None:
        d = _hotpad_data(np.random.default_rng(5), {"t0": 1.0}, n_per=10)
        self.assertIsNone(se.hotpad_time_interaction(d, {"name": "x", "factor": "Csoport"}, ["t0"]))
        d2 = _hotpad_data(np.random.default_rng(5), {"t0": 1.0, "t1": 2.0}, n_per=10)
        d2.loc[d2["Ido"] == "t1", "Plafon_s"] = 30.0
        r = se.hotpad_time_interaction(d2, {"name": "x", "factor": "Csoport"}, ["t0", "t1"])
        self.assertIn("eltérő pontozási plafonok", r["modszer"])


@unittest.skipUnless(HAS_MPL, "matplotlib needed for the report")
class TestRound(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="stats_round_"))
        rng = np.random.default_rng(3)
        animals = []
        for i in range(1, 13):
            grp = "A" if i <= 6 else "B"
            animals.append({"Egyed_ID": str(i), "Csoport": grp, "Allapot": "X", "Bevon": "igen"})
        pd.DataFrame(animals).to_csv(self.tmp / "allatok.csv", sep=";", index=False)
        hot = []
        for tm, folder in [("t0", "nap0"), ("t1", "het5")]:
            for a in animals:
                d = self.tmp / folder / f"Egyed_{a['Egyed_ID']}_eredmenyek"
                d.mkdir(parents=True)
                slow = 1.0 if (a["Csoport"] == "B" and tm == "t1") else 0.0
                rows = [{"Egyed_ID": a["Egyed_ID"], "Video_Fajl": f"{a['Egyed_ID']}.MOV", "Futas_Sorszam": r + 1,
                         "Teljes_Athaladasi_Ido_mp": float(np.exp(2.3 + slow + rng.normal(0, 0.2))),
                         "Mancs_Labhiba_Db": int(rng.poisson(1 + 2 * slow))} for r in range(3)]
                pd.DataFrame(rows).to_csv(d / f"egyed_{a['Egyed_ID']}_meresi_adatok.csv", sep=";", index=False)
                if tm == "t0":
                    x = float(rng.uniform(5, 25))
                    hot.append({"Egyed_ID": a["Egyed_ID"], "Allat_Ideje_mp": min(x, 20.0),
                                "Allat_Ideje_Forras": "Max 20 s (Kivétel: 22 s)" if x >= 20 else "Kivétel"})
        (self.tmp / "hp").mkdir()
        pd.DataFrame(hot + [{"Egyed_ID": "3_megegy", "Allat_Ideje_mp": 4.0, "Allat_Ideje_Forras": "Kivétel"}]).to_csv(
            self.tmp / "hp" / "Hotpad_Osszesito.csv", sep=";", index=False)
        cfg = {"name": "teszt kör", "times": ["t0", "t1"],
               "ladder_sources": [{"time": "t0", "glob": "nap0/Egyed_*_eredmenyek"}, {"time": "t1", "glob": "het5/Egyed_*_eredmenyek"}],
               "hotpad_sources": [{"time": "t0", "csv": "hp/Hotpad_Osszesito.csv"}],
               "facet": "Allapot", "color": "Csoport", "color_order": ["A", "B"],
               "comparisons": [{"name": "A vs B", "factor": "Csoport"}]}
        (self.tmp / "statisztika_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_primary_endpoint_has_its_own_family_and_a_report_section(self) -> None:
        cfg = se.RoundConfig.load(self.tmp / "statisztika_config.json")
        cfg.primary = "Teljes_Athaladasi_Ido_mp"
        cfg.comparisons = [{**cfg.comparisons[0], "bootstrap": 20}]
        out = self.tmp / "ki_primer"
        metrics = [m for m in se.LADDER_METRICS if m["col"] in ("Teljes_Athaladasi_Ido_mp", "Mancs_Labhiba_Db")]
        summ = se.run_round(cfg, out, metrics=metrics)
        self.assertEqual(summ["primary"], "Teljes_Athaladasi_Ido_mp")
        res = pd.read_csv(out / "statisztika.csv", sep=";")
        prim = res[res["elsodleges"]]
        self.assertEqual(len(prim), 1)
        self.assertTrue(prim["mutato"].str.startswith("Teljes").all())
        self.assertEqual(set(prim["q_csalad"]), {"elsődleges"})
        self.assertNotIn("elsődleges", set(res.loc[~res["elsodleges"], "q_csalad"]))
        self.assertAlmostEqual(float(prim["q"].iloc[0]), float(prim["p"].iloc[0]))  # a single primary test: q = p
        self.assertIn("bootstrap", prim["modszer"].iloc[0])

    def test_no_chosen_primary_means_nothing_is_confirmatory(self) -> None:
        cfg = se.RoundConfig.load(self.tmp / "statisztika_config.json")
        out = self.tmp / "ki_nincs"
        se.run_round(cfg, out, metrics=[m for m in se.LADDER_METRICS if m["col"] == "Teljes_Athaladasi_Ido_mp"])
        res = pd.read_csv(out / "statisztika.csv", sep=";")
        self.assertFalse(res["elsodleges"].any())
        self.assertNotIn("elsődleges", set(res["q_csalad"]))

    def test_hotpad_primary_marks_the_hotpad_rows(self) -> None:
        res = pd.DataFrame([{"teszt": "létra", "mutato_kod": "x", "elemzes": None}, {"teszt": "hotpad", "mutato_kod": None, "elemzes": None},
                            {"teszt": "hotpad", "mutato_kod": None, "elemzes": "Cox"}])
        self.assertEqual(se._primary_rows(res, "hotpad").tolist(), [False, False, True])  # the repeated-exposure test when there is one
        self.assertEqual(se._primary_rows(res.iloc[:2], "hotpad").tolist(), [False, True])
        self.assertEqual(se._primary_rows(res, "x").tolist(), [True, False, False])
        self.assertEqual(se._primary_rows(res, "").tolist(), [False, False, False])

    def test_round_report(self) -> None:
        cfg = se.RoundConfig.load(self.tmp / "statisztika_config.json")
        out = self.tmp / "ki"
        summ = se.run_round(cfg, out, metrics=[m for m in se.LADDER_METRICS if m["col"] in ("Teljes_Athaladasi_Ido_mp", "Mancs_Labhiba_Db")])
        self.assertEqual(summ["runs"], 72)
        self.assertEqual(summ["hotpad"], 12)
        res = pd.read_csv(out / "statisztika.csv", sep=";")
        t = res[res["mutato"].str.startswith("Teljes")].iloc[0]
        self.assertLess(t["p"], 0.01)  # group B got slower at t1: strong time x group interaction
        self.assertIn("q", res.columns)
        self.assertTrue((out / "jelentes_teszt_kör.pdf").is_file())
        self.assertTrue((out / "validacios_pontozolap.csv").is_file())
        dec = pd.read_csv(out / "azonositas_dontesek.csv", sep=";")
        self.assertIn("3_megegy", set(dec["nyers_id"]))


if __name__ == "__main__":
    unittest.main()
