"""Group statistics and report for MouseAnalyzer results (ladder + hotpad, one experimental round).

A round is described by a small JSON config (``statisztika_config.json`` in the round folder) and an
animal table (``allatok.csv``: one row per animal with its group factors). From the per-video result
files the module builds tidy tables, runs the group comparisons and writes figures, a validation
sample and a multi-page PDF report.

Statistics
- Ladder: every run is a row; ``metric ~ time * factor + (1 | animal)`` linear mixed model, the
  time x factor interaction (did the groups change differently?) tested by a likelihood-ratio test.
  Times are log-transformed. Fallback when the model cannot be fitted: change of the animal means
  (last - first time) tested with Kruskal-Wallis (categorical factor) or Spearman (numeric factor).
- Ladder counts (foot faults, nose dips): negative-binomial GLMM with a random animal intercept (own
  Gauss-Hermite maximum likelihood, numpy/scipy only), ``offset = log(steps)`` when the step count is in
  the data; likelihood-ratio test, optional parametric-bootstrap p, effect = ratio of rate ratios with 95% CI.
- Hotpad: the 20 s scored time is right-censored (cap reached, or the video ended before the mouse
  was removed). Kaplan-Meier curves per group and a log-rank test (trend test for a numeric factor)
  instead of means of capped values.
- All p values of a round are corrected together (Benjamini-Hochberg FDR, column ``q``).

Only numpy / pandas / scipy / matplotlib are required; statsmodels is used when installed.
"""

from __future__ import annotations

import glob
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

STATS_ENGINE_VERSION = "1.2"
SMALL_SAMPLE_ANIMALS = 60  # below this many animals the likelihood-ratio chi-square is replaced by a parametric bootstrap
SMALL_SAMPLE_BOOT = 199

LADDER_METRICS: list[dict[str, Any]] = [
    # primary ladder measure: faulty steps per step (the studio's pose track writes both counts); a run's exposure is its step count
    {"col": "Hibas_Lepes_Db", "label": "Hibaarány: hibás lépések / lépés", "transform": "sqrt", "family": "nb", "offset_col": "Lepesek_Db", "primary": True},
    {"col": "Teljes_Athaladasi_Ido_mp", "label": "Teljes áthaladási idő (s)", "transform": "log"},
    {"col": "Netto_Mozgasi_Ido_mp", "label": "Nettó mozgási idő (s)", "transform": "log"},
    {"col": "Megallasok_OsszIdeje_mp", "label": "Megállások össz. ideje (s)", "transform": "log1p"},
    # counts: negative-binomial GLMM; the step count (when the analysis writes one) is the exposure (offset)
    {"col": "Mancs_Labhiba_Db", "label": "Lábhibák / futás (db)", "transform": "sqrt", "family": "nb", "offset_col": "Lepesek_Db"},
    {"col": "Orr_Lenezes_Db", "label": "Orr-lenézések / futás (db)", "transform": "sqrt", "family": "nb"},
    {"col": "Atlagsebesseg_cm_mp", "label": "Átlagsebesség (cm/s)", "transform": "none"},
]

HOTPAD_CAP_S = 20.0  # only the default for results that do not say which cap they were scored with
CAP_COL = "Pontozasi_Plafon_mp"  # the analysis writes its score cap (s) into each hot plate row
HOTPAD_NO_REACTION = "reakció nem detektálva"  # source text of a latency the engine could not tie to a reaction: needs a manual decision


def hotpad_cap(value: Any) -> float:
    """The score cap (s) of one hot plate row: its own ``Pontozasi_Plafon_mp``, else ``HOTPAD_CAP_S``."""
    try:
        cap = float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return HOTPAD_CAP_S
    return HOTPAD_CAP_S if not np.isfinite(cap) or cap <= 0 else cap


def hotpad_censored(source: Any, t: float, cap: float) -> bool:
    """The one censoring rule of the hot plate latency, shared by every place that analyses it.

    A latency is censored (the animal had not reacted yet) when its source is a maximum ("Max ..."), the video ended
    before the removal ("Videó vége") or the value reached the row's own score cap."""
    txt = "" if source is None or (isinstance(source, float) and np.isnan(source)) else str(source)
    return txt.startswith("Max") or "Videó vége" in txt or float(t) >= float(cap) - 1e-6


def hotpad_undecided(source: Any) -> bool:
    """True when the engine found no nociceptive reaction before the removal: the value is the removal time, not an observed reaction."""
    return HOTPAD_NO_REACTION in ("" if source is None else str(source))

# Suffixes in raw IDs (file / folder names). Retests are left out: the first exposure is the
# measurement (a repeated hot plate exposure is no longer naive).
_ID_RE = re.compile(
    r"^(?P<base>[A-Za-z]?\d+)(?:-?(?:as|es|os|ös|ás|és))?"  # "13-as", "17-es": Hungarian suffix of a plain number
    r"(?:[ _.-]*(?P<tag>ujra|újra|megegy|elso|első|folyt|egér|eger|felulrol|felülről|\d))?$",
    re.I,
)
_TAG_RANK = {"elso": 0, "első": 0, None: 1, "egér": 2, "eger": 2, "1": 2, "folyt": 9}
_RETEST_TAGS = {"ujra", "újra", "megegy"}
_OTHER_VIEW_TAGS = {"felulrol", "felülről"}  # top-view recording: a different measurement geometry


# --------------------------------------------------------------------------------------------- IDs
def parse_raw_id(raw: Any) -> tuple[Optional[str], Optional[str]]:
    """'B7_ujra' -> ('B7', 'ujra'); '4 egér' -> ('4', 'egér'); free text -> (None, None)."""
    s = str(raw).strip()
    m = _ID_RE.match(s)
    if not m:
        return None, None
    base = m.group("base").upper()
    tag = m.group("tag").lower() if m.group("tag") else None
    return base, tag


def select_measurements(raw_ids: list[str], kind: str) -> tuple[dict[str, list[str]], list[dict[str, str]]]:
    """Decide which raw files belong to which animal.

    Returns ({animal: [raw ids used]}, decisions) — every raw id that was left out or merged gets a
    decision row, so the report can list it.
    kind == 'hotpad': one measurement per animal (first exposure; retests dropped).
    kind == 'ladder': '_folyt' continuation files are merged with the base; of '_1' / '_2' only '_1'.
    """
    groups: dict[str, list[tuple[str, Optional[str]]]] = {}
    decisions: list[dict[str, str]] = []
    for raw in raw_ids:
        base, tag = parse_raw_id(raw)
        if base is None:
            decisions.append({"nyers_id": str(raw), "dontes": "kihagyva", "ok": "nem egyértelmű azonosító"})
            continue
        if tag in _RETEST_TAGS:
            decisions.append({"nyers_id": str(raw), "dontes": "kihagyva", "ok": "ismételt mérés (az első számít)"})
            continue
        if tag in _OTHER_VIEW_TAGS:
            decisions.append({"nyers_id": str(raw), "dontes": "kihagyva", "ok": "felülnézeti felvétel (más geometria)"})
            continue
        groups.setdefault(base, []).append((str(raw), tag))

    used: dict[str, list[str]] = {}
    for base, items in groups.items():
        if kind == "ladder":
            cont = [r for r, t in items if t == "folyt"]
            main = sorted([(r, t) for r, t in items if t != "folyt"], key=lambda x: (_TAG_RANK.get(x[1], 5), x[0]))
            if not main:
                main, cont = [(cont[0], None)], cont[1:]
            keep = [main[0][0]] + cont
            for r, _ in main[1:]:
                decisions.append({"nyers_id": r, "dontes": "kihagyva", "ok": f"ugyanaz az állat: {main[0][0]} használva"})
            for r in cont:
                decisions.append({"nyers_id": r, "dontes": "összevonva", "ok": f"folytatás, a futások {main[0][0]} után számozva"})
            used[base] = keep
        else:
            items = sorted(items, key=lambda x: (_TAG_RANK.get(x[1], 5), x[0]))
            used[base] = [items[0][0]]
            for r, _ in items[1:]:
                decisions.append({"nyers_id": r, "dontes": "kihagyva", "ok": f"ugyanaz az állat: {items[0][0]} használva"})
    return used, decisions


# ------------------------------------------------------------------------------------------ config
@dataclass
class RoundConfig:
    name: str
    root: Path
    times: list[str]
    ladder_sources: list[dict[str, str]] = field(default_factory=list)  # {"time", "glob"}
    hotpad_sources: list[dict[str, str]] = field(default_factory=list)  # {"time", "csv"}
    animals_csv: str = "allatok.csv"
    facet: Optional[str] = None  # column of the animal table used for panels (e.g. "Allapot")
    color: Optional[str] = None  # column used for colours / KM groups (e.g. "Csoport")
    color_order: list[str] = field(default_factory=list)  # e.g. dose groups low -> high (sequential colours)
    comparisons: list[dict[str, Any]] = field(default_factory=list)
    covariate_cols: dict[str, str] = field(default_factory=dict)  # time -> numeric column of the animal table
    seed: int = 2026
    include_undecided_hotpad: bool = False  # keep hot plate trials whose reaction was not detected and nobody decided (default: left out)
    primary: str = ""  # pre-chosen primary endpoint: a ladder measure column (e.g. "Hibas_Lepes_Db") or "hotpad"; empty = none chosen

    @classmethod
    def load(cls, path: Path) -> "RoundConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        root = Path(raw.pop("root", Path(path).parent))
        if not root.is_absolute():
            root = (Path(path).parent / root).resolve()
        return cls(root=root, **raw)


def load_animals(cfg: RoundConfig) -> pd.DataFrame:
    p = cfg.root / cfg.animals_csv
    df = pd.read_csv(p, sep=None, engine="python", encoding="utf-8-sig", dtype={"Egyed_ID": str})
    df["Egyed_ID"] = df["Egyed_ID"].astype(str).str.strip().str.upper()
    if "Bevon" in df.columns:
        df = df[df["Bevon"].astype(str).str.lower().isin(["igen", "1", "true", "i", "yes"])]
    return df.reset_index(drop=True)


# ------------------------------------------------------------------------------------------- data
def _raw_id_from_folder(folder: str) -> str:
    name = Path(folder).name
    name = re.sub(r"^Egyed_", "", name)
    name = re.sub(r"_eredmenyek$", "", name)
    return name.split("__")[-1]


def load_ladder(cfg: RoundConfig) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, str]]]:
    """Run-level ladder table (+ slip events if present) for every time point of the round."""
    rows: list[pd.DataFrame] = []
    events: list[pd.DataFrame] = []
    decisions: list[dict[str, str]] = []
    for src in cfg.ladder_sources:
        folders = {_raw_id_from_folder(f): f for f in sorted(glob.glob(str(cfg.root / src["glob"]))) if Path(f).is_dir()}
        used, dec = select_measurements(list(folders), "ladder")
        for d in dec:
            d.update({"teszt": "létra", "ido": src["time"]})
        decisions += dec
        for animal, raws in used.items():
            run_offset = 0
            for raw in raws:
                folder = Path(folders[raw])
                csvs = sorted(p for p in folder.glob("*meresi_adatok.csv") if not p.name.startswith("._"))
                if not csvs:
                    continue
                d = pd.read_csv(csvs[0], sep=";", encoding="utf-8-sig")
                if d.empty:
                    continue
                d = d.copy()
                d["Futas"] = pd.to_numeric(d["Futas_Sorszam"], errors="coerce") + run_offset
                run_offset = int(d["Futas"].max())
                d["Egyed_ID"] = animal
                d["Ido"] = src["time"]
                d["Forras"] = raw
                rows.append(d)
                hib = sorted(p for p in folder.glob("*letra_hibak.csv") if not p.name.startswith("._"))
                if hib:
                    e = pd.read_csv(hib[0], sep=";", encoding="utf-8-sig")
                    if not e.empty:
                        e = e.copy()
                        e["Egyed_ID"] = animal
                        e["Ido"] = src["time"]
                        events.append(e)
    runs = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    ev = pd.concat(events, ignore_index=True) if events else pd.DataFrame()
    return runs, ev, decisions


def load_hotpad(cfg: RoundConfig) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    out: list[dict[str, Any]] = []
    decisions: list[dict[str, str]] = []
    for src in cfg.hotpad_sources:
        p = cfg.root / src["csv"]
        if not p.is_file():
            continue
        d = pd.read_csv(p, sep=";", encoding="utf-8-sig", dtype={"Egyed_ID": str})
        by_raw = {str(r["Egyed_ID"]).strip(): r for _, r in d.iterrows()}
        used, dec = select_measurements(list(by_raw), "hotpad")
        for x in dec:
            x.update({"teszt": "hotpad", "ido": src["time"]})
        decisions += dec
        for animal, raws in used.items():
            r = by_raw[raws[0]]
            t = pd.to_numeric(r.get("Allat_Ideje_mp"), errors="coerce")
            if pd.isna(t):
                continue
            src_txt = str(r.get("Allat_Ideje_Forras", ""))
            cap = hotpad_cap(r.get(CAP_COL))
            if hotpad_undecided(src_txt):
                kept = bool(cfg.include_undecided_hotpad)
                decisions.append({"nyers_id": raws[0], "teszt": "hotpad", "ido": src["time"],
                                  "dontes": "bent hagyva" if kept else "kihagyva",
                                  "ok": "reakció nem detektálva, kézi döntés nélkül" + (" (kifejezett beállítás: eseményként számít)" if kept else " (nincs végpont)")})
                if not kept:
                    continue
            censored = hotpad_censored(src_txt, float(t), cap)
            out.append({
                "Egyed_ID": animal, "Ido": src["time"], "Ido_s": min(float(t), cap), "Plafon_s": cap,
                "Esemeny": 0 if censored else 1, "Forras": raws[0], "Megjegyzes": src_txt,
            })
    return pd.DataFrame(out), decisions


def attach_animals(df: pd.DataFrame, animals: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if df.empty:
        return df, []
    known = set(animals["Egyed_ID"])
    missing = sorted(set(df["Egyed_ID"]) - known)
    merged = df[df["Egyed_ID"].isin(known)].merge(animals, on="Egyed_ID", how="left")
    return merged, missing


def animal_means(runs: pd.DataFrame, metrics: list[dict[str, Any]]) -> pd.DataFrame:
    cols = [m["col"] for m in metrics if m["col"] in runs.columns]
    num = runs[["Egyed_ID", "Ido"] + cols].copy()
    for c in cols:
        num[c] = pd.to_numeric(num[c], errors="coerce")
    g = num.groupby(["Egyed_ID", "Ido"], as_index=False)[cols].mean()
    g["Futasok_Szama"] = num.groupby(["Egyed_ID", "Ido"]).size().values
    return g


# ------------------------------------------------------------------------------------------ stats
def bh_fdr(p: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p values (NaN kept)."""
    arr = np.asarray(p, dtype=float)
    out = np.full(arr.shape, np.nan)
    ok = ~np.isnan(arr)
    if not ok.any():
        return out.tolist()
    pv = arr[ok]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out.tolist()


def _transform(y: pd.Series, how: str) -> pd.Series:
    y = pd.to_numeric(y, errors="coerce")
    if how == "log":
        return np.log(y.where(y > 0))
    if how == "log1p":
        return np.log1p(y.clip(lower=0))
    if how == "sqrt":
        return np.sqrt(y.clip(lower=0))
    return y


def _subset(df: pd.DataFrame, where: dict[str, Any]) -> pd.DataFrame:
    for k, v in (where or {}).items():
        vals = v if isinstance(v, list) else [v]
        df = df[df[k].astype(str).isin([str(x) for x in vals])]
    return df


def ladder_comparison(runs: pd.DataFrame, metric: dict[str, Any], comp: dict[str, Any], times: list[str]) -> dict[str, Any]:
    """Time x factor interaction for one metric (mixed model, fallback on animal-mean changes)."""
    factor, ftype = comp["factor"], comp.get("type", "categorical")
    d = _subset(runs, comp.get("where", {})).copy()
    d = d[d["Ido"].isin(times)]
    d["y"] = _transform(d[metric["col"]], metric.get("transform", "none"))
    d = d.dropna(subset=["y", factor])
    res: dict[str, Any] = {"teszt": "létra", "osszehasonlitas": comp["name"], "mutato": metric["label"],
                           "mutato_kod": metric["col"], "n_allat": int(d["Egyed_ID"].nunique()), "n_futas": int(len(d)), "modszer": "kevés adat", "p": np.nan}
    # only time points where every group was measured (e.g. one group not filmed at baseline)
    n_lv = d[factor].nunique()
    present_times = [t for t in times if d.loc[d["Ido"] == t, factor].nunique() == n_lv]
    d = d[d["Ido"].isin(present_times)]
    if len(present_times) < 2 or n_lv < 2 or d["Egyed_ID"].nunique() < 4:
        res["modszer"] = "kevés adat"
        return res
    if d["y"].nunique() < 3:
        res["modszer"] = "nincs szórás az adatban"
        return res
    res["n_allat"] = int(d["Egyed_ID"].nunique())
    res["idopontok"] = " → ".join(present_times)
    d["ti"] = d["Ido"].map({t: i for i, t in enumerate(present_times)})
    if ftype == "numeric":
        d["f"] = pd.to_numeric(d[factor], errors="coerce")
        fterm = "f"
    else:
        d["f"] = d[factor].astype(str)
        fterm = "C(f)"
    # effect summary on the raw scale: median change of animal means, per factor level
    am = d.groupby(["Egyed_ID", "ti"], as_index=False).agg(v=(metric["col"], "mean"), f=("f", "first"))
    wide = am.pivot(index="Egyed_ID", columns="ti", values="v")
    first, last = 0, len(present_times) - 1
    if first in wide and last in wide:
        chg = (wide[last] - wide[first]).dropna()
        lev = am.drop_duplicates("Egyed_ID").set_index("Egyed_ID")["f"]
        summ = chg.groupby(lev.reindex(chg.index)).median()
        res["valtozas_median"] = "; ".join(f"{k}: {v:+.2f}" for k, v in summ.items())
    if metric.get("family") in GLMM_FAMILIES:
        try:
            g = glmm_interaction_test(d, metric, ftype == "numeric", n_boot=_boot_n(comp, metric, d))
            if not g["converged"]:
                raise RuntimeError("az illesztés nem konvergált")
            res["p"] = g["p_boot"] if g.get("p_boot") is not None else g["p"]
            boot = f", a közölt p: parametrikus bootstrap ({g['n_boot']} minta)" if g.get("p_boot") is not None else ", a közölt p: kis mintás F-korrigált LRT"
            res["modszer"] = f"{g['modszer_resz']}, idő×{factor} (LRT, kis mintás F-korrekcióval, df={g['df']}{boot})"
            for k in ("hatasmeret_tipus", "hatasmeret", "ci95_also", "ci95_felso", "hatasmeret_szoveg"):
                res[k] = g[k]
            res["p_lrt_chi2"] = g["p_chi2"]
            return res
        except Exception as exc:  # noqa: BLE001 - fall back to the linear model on the transformed counts, visibly
            res["modell_megjegyzes"] = f"GLMM nem futott ({type(exc).__name__}: {str(exc)[:80]}), gyök-transzformált LMM"
            # a count model that did not converge (or failed) is never presented as a normal result: the row is marked as a
            # fallback, so the method text says so and it is not listed among the significant findings
            res["visszaeses"] = True
            res["visszaeses_ok"] = f"a GLMM nem konvergált vagy nem futott ({str(exc)[:60]})"
    try:
        import warnings  # noqa: PLC0415

        import statsmodels.formula.api  # noqa: F401, PLC0415  - the mixed model needs statsmodels; ImportError -> visible fallback

        with warnings.catch_warnings():
            # a near-zero animal variance (singular random effect) is common with few runs per animal
            warnings.simplefilter("ignore")
            lm = lmm_interaction_test(d, fterm, ftype == "numeric", metric.get("transform", "none"), n_boot=_boot_n(comp, metric, d))
        res["p"] = lm["p"] if lm.get("p_boot") is None else lm["p_boot"]
        boot = f", parametrikus bootstrap p ({lm['n_boot']} minta)" if lm.get("p_boot") is not None else ""
        res["modszer"] = f"{lm['modszer_resz']}, idő×{factor} (LRT, df={lm['df']}{boot})"
        if res.get("visszaeses"):
            res["modszer"] = f"VISSZAESÉS ({res['visszaeses_ok']}; helyette): " + res["modszer"]
        res["p_lrt_chi2"] = lm["p"]
        for k in ("hatasmeret_tipus", "hatasmeret", "ci95_also", "ci95_felso", "hatasmeret_szoveg"):
            if k in lm:
                res[k] = lm[k]
        return res
    except Exception as exc:  # noqa: BLE001  - fall back to a simple test below, but never silently
        fail = f"{type(exc).__name__}: {exc}".strip()[:120]
        res["visszaeses"] = True
        res["visszaeses_ok"] = fail
    if first not in wide or last not in wide:
        res["modszer"] = "kevés adat"
        return res
    chg = (wide[last] - wide[first]).dropna()
    lev = am.drop_duplicates("Egyed_ID").set_index("Egyed_ID")["f"].reindex(chg.index)
    if ftype == "numeric":
        rho, p = stats.spearmanr(lev.astype(float), chg)
        res.update({"p": float(p), "modszer": f"VISSZAESÉS (a kevert modell nem futott: {res.get('visszaeses_ok', '')}): változás vs {factor}, Spearman ρ={rho:+.2f}"})
    else:
        groups = [chg[lev == k].values for k in lev.unique() if (lev == k).sum() >= 2]
        if len(groups) >= 2:
            res.update({"p": float(stats.kruskal(*groups).pvalue),
                        "modszer": f"VISSZAESÉS (a kevert modell nem futott: {res.get('visszaeses_ok', '')}): változás, Kruskal–Wallis"})
    return res


def _fit_mixed(smf: Any, formula: str, d: pd.DataFrame, reml: bool = False, slope: bool = False) -> Any:
    """Fit of a random-intercept (optionally + random time slope) model; Powell when the gradient optimisers hit a singular matrix."""
    kw: dict[str, Any] = {"re_formula": "~ti"} if slope else {}
    model = smf.mixedlm(formula, d, groups=d["Egyed_ID"], **kw)
    try:
        return model.fit(reml=reml)
    except (np.linalg.LinAlgError, ValueError):
        return model.fit(reml=reml, method="powell")


def _boot_n(comp: dict[str, Any], metric: dict[str, Any], d: pd.DataFrame) -> int:
    """Bootstrap replicates for the interaction test. ``bootstrap`` in the comparison wins (0 = off); otherwise the
    primary measure of a small experiment (< SMALL_SAMPLE_ANIMALS animals) gets one, since the chi-square LRT is too liberal there."""
    n = comp.get("bootstrap")
    if n is not None:
        return int(n or 0)
    return SMALL_SAMPLE_BOOT if metric.get("primary") and d["Egyed_ID"].nunique() < SMALL_SAMPLE_ANIMALS else 0


def _slope_ok(fit: Any) -> bool:
    """A random-slope fit is kept only when it converged and its covariance is not (near) singular."""
    try:
        cov = np.asarray(fit.cov_re, float)
        ev = np.linalg.eigvalsh(cov)
        scale = max(float(np.trace(cov)), 1e-12)
        return bool(getattr(fit, "converged", True)) and bool(np.all(np.isfinite(ev))) and float(ev.min()) > 1e-4 * scale and float(fit.scale) > 0
    except Exception:  # noqa: BLE001
        return False


def _simulate_lmm(fit: Any, d: pd.DataFrame, slope: bool, rng: np.random.Generator) -> np.ndarray:
    """New response from a fitted LMM (fresh animal effects): fixed part + random effects + residual."""
    mean = np.asarray(fit.model.exog @ fit.fe_params.to_numpy(), float)
    g = d["Egyed_ID"].to_numpy()
    uniq, inv = np.unique(g, return_inverse=True)
    cov = np.atleast_2d(np.asarray(fit.cov_re, float))
    b = rng.multivariate_normal(np.zeros(cov.shape[0]), cov, size=len(uniq), check_valid="ignore")
    z = d["ti"].to_numpy(float)
    re = b[inv, 0] + (b[inv, 1] * z if slope else 0.0)
    return mean + re + rng.normal(0.0, np.sqrt(float(fit.scale)), len(d))


def lmm_interaction_test(d: pd.DataFrame, fterm: str, numeric_factor: bool, transform: str, n_boot: int = 0,
                         seed: int = 2026) -> dict[str, Any]:
    """Time x factor interaction of a continuous measure (``d['y']`` already transformed).

    Random effects: animal intercept, plus a random slope for time when there are >= 3 time points and the
    data bear it (else dropped, with the reason). The test is the likelihood ratio of two ML fits, with the
    asymptotic chi-square p or (``n_boot`` > 0) a parametric-bootstrap p; the effect (last vs first time point)
    comes from the REML fit of the full model with its Wald 95% CI.
    """
    import warnings  # noqa: PLC0415

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # boundary / singular fits are common with few runs and are handled below
        return _lmm_interaction_test(d, fterm, numeric_factor, transform, n_boot, seed)


def _lmm_interaction_test(d: pd.DataFrame, fterm: str, numeric_factor: bool, transform: str, n_boot: int, seed: int) -> dict[str, Any]:
    import statsmodels.formula.api as smf  # noqa: PLC0415

    d = d.copy()
    times = sorted(d["ti"].unique())
    last_t = times[-1]
    re_note = "intercept"
    slope = False
    slope_why = ""
    f_full, f_red = f"y ~ C(ti) * {fterm}", f"y ~ C(ti) + {fterm}"
    full = None
    if len(times) >= 3 and d.groupby("Egyed_ID").size().min() >= 3:
        try:
            cand = _fit_mixed(smf, f_full, d, slope=True)
            if _slope_ok(cand):
                slope, full, re_note = True, cand, "intercept + időmeredekség"
            else:
                slope_why = "a meredekség varianciája nem becsülhető (szinguláris)"
        except Exception as exc:  # noqa: BLE001
            slope_why = f"{type(exc).__name__}"
    elif len(times) < 3:
        slope_why = "2 időpontnál nem becsülhető"
    else:
        slope_why = "túl kevés futás állatonként"
    if full is None:
        full = _fit_mixed(smf, f_full, d)
    red = _fit_mixed(smf, f_red, d, slope=slope)
    lr = max(2.0 * (full.llf - red.llf), 0.0)
    dfd = len(full.fe_params) - len(red.fe_params)
    if not np.isfinite(lr) or dfd <= 0:
        raise ValueError("degenerate model")
    out: dict[str, Any] = {"p": float(stats.chi2.sf(lr, dfd)), "df": dfd, "lr": lr, "random_effects": re_note,
                           "modszer_resz": f"kevert modell (véletlen hatás: {re_note}" + (f"; meredekség elhagyva: {slope_why}" if slope_why else "") + ")"}
    if n_boot and n_boot > 0:
        rng = np.random.default_rng(seed)
        ge = done = 0
        for _ in range(int(n_boot)):
            db = d.assign(y=_simulate_lmm(red, d, slope, rng))
            try:
                f1 = _fit_mixed(smf, f_full, db, slope=slope)
                f0 = _fit_mixed(smf, f_red, db, slope=slope)
            except Exception:  # noqa: BLE001 - a failed replicate is skipped
                continue
            done += 1
            if 2.0 * (f1.llf - f0.llf) >= lr - 1e-9:
                ge += 1
        if done >= max(20, int(0.8 * n_boot)):
            out["p_boot"] = (ge + 1.0) / (done + 1.0)
            out["n_boot"] = done
    # effect: REML fit of the full model, last time point vs first, with Wald CI
    try:
        reml = _fit_mixed(smf, f_full, d, reml=True, slope=slope)
        out.update(_lmm_effect(reml, last_t, transform, numeric_factor, "" if numeric_factor else str(sorted(d["f"].astype(str).unique())[0])))
    except Exception:  # noqa: BLE001 - the test stands without the REML effect
        pass
    return out


def _lmm_effect(fit: Any, last_t: Any, transform: str, numeric_factor: bool, ref: str = "") -> dict[str, Any]:
    z = 1.959964
    items = []
    for k in fit.fe_params.index:
        if ":" in k and f"C(ti)[T.{last_t}]" in k:
            b, se = float(fit.fe_params[k]), float(fit.bse_fe[k])
            lab = k.split(":", 1)[1]
            lab = "dózisegység" if lab == "f" else lab.replace("C(f)[T.", "").rstrip("]") + (f" vs {ref}" if ref else "")
            items.append((lab, b, se))
    if not items:
        return {}
    ratio = transform in ("log", "log1p")
    if ratio:
        txt = "; ".join(f"{lab}: ×{np.exp(b):.2f} [{np.exp(b - z * se):.2f}–{np.exp(b + z * se):.2f}]" for lab, b, se in items)
        kind, what = "arány-hányados", "időarányok hányadosa (utolsó vs első időpont)"
    else:
        txt = "; ".join(f"{lab}: {b:+.2f} [{b - z * se:+.2f}–{b + z * se:+.2f}]" for lab, b, se in items)
        kind, what = "különbségek különbsége", "különbségek különbsége, transzformált skála (utolsó vs első időpont)"
    out: dict[str, Any] = {"hatasmeret_szoveg": f"{what}: {txt}"}
    if len(items) == 1:
        lab, b, se = items[0]
        f = np.exp if ratio else (lambda v: v)
        out.update({"hatasmeret_tipus": kind, "hatasmeret": float(f(b)), "ci95_also": float(f(b - z * se)), "ci95_felso": float(f(b + z * se))})
    return out


# ----------------------------------------------------------------------------------------- count GLMM
GLMM_FAMILIES = ("poisson", "nb", "binomial")
_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(15)


def _log_pmf(family: str, y: np.ndarray, eta: np.ndarray, alpha: float, trials: Optional[np.ndarray]) -> np.ndarray:
    """log P(y | linear predictor eta); ``eta`` may have a trailing quadrature axis."""
    from scipy.special import gammaln  # noqa: PLC0415

    if family == "binomial":
        n = trials if eta.ndim == 1 else trials[:, None]
        yy = y if eta.ndim == 1 else y[:, None]
        return gammaln(n + 1) - gammaln(yy + 1) - gammaln(n - yy + 1) - yy * np.logaddexp(0.0, -eta) - (n - yy) * np.logaddexp(0.0, eta)
    yy = y if eta.ndim == 1 else y[:, None]
    eta = np.clip(eta, -30.0, 30.0)
    if family == "poisson":
        return yy * eta - np.exp(eta) - gammaln(yy + 1)
    r = 1.0 / alpha  # negative binomial (NB2): var = mu + alpha * mu^2
    log_mu = eta
    log_r_mu = np.logaddexp(np.log(r), log_mu)
    return gammaln(yy + r) - gammaln(r) - gammaln(yy + 1) + r * (np.log(r) - log_r_mu) + yy * (log_mu - log_r_mu)


def _eta_derivs(family: str, y: np.ndarray, eta: np.ndarray, alpha: float, trials: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """First and second derivative of log P(y | eta) with respect to the linear predictor (the second is always negative)."""
    if family == "binomial":
        pi = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
        return y - trials * pi, -trials * np.maximum(pi * (1.0 - pi), 1e-12)
    mu = np.exp(np.clip(eta, -30.0, 30.0))
    if family == "poisson":
        return y - mu, -mu
    return (y - mu) / (1.0 + alpha * mu), -mu * (1.0 + alpha * y) / (1.0 + alpha * mu) ** 2


def _group_modes(family: str, y: np.ndarray, eta0: np.ndarray, starts: np.ndarray, gidx: np.ndarray, sigma: float, alpha: float,
                 trials: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mode of every animal's random intercept and the SD of its Laplace approximation (Newton, concave)."""
    u = np.zeros(len(starts))
    prec0 = 1.0 / (sigma * sigma)
    for _ in range(40):
        d1, d2 = _eta_derivs(family, y, eta0 + u[gidx], alpha, trials)
        grad = np.add.reduceat(d1, starts) - u * prec0
        hess = np.add.reduceat(d2, starts) - prec0
        step = np.clip(grad / hess, -3.0, 3.0)
        u = u - step
        if float(np.max(np.abs(step))) < 1e-9:
            break
    d1, d2 = _eta_derivs(family, y, eta0 + u[gidx], alpha, trials)
    hess = np.add.reduceat(d2, starts) - prec0
    return u, 1.0 / np.sqrt(-hess)


def _glmm_negll(theta: np.ndarray, family: str, y: np.ndarray, X: np.ndarray, starts: np.ndarray, offset: np.ndarray,
                trials: Optional[np.ndarray]) -> float:
    """Marginal log-likelihood with *adaptive* Gauss-Hermite quadrature: the nodes are centred on each animal's posterior
    mode and scaled by its curvature, so a large animal SD or many observations per animal stay accurate."""
    p = X.shape[1]
    beta, sigma = theta[:p], float(np.exp(theta[p]))
    alpha = float(np.exp(theta[p + 1])) if family == "nb" else 0.0
    eta0 = X @ beta + offset
    gidx = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(y)]))
    mode, sd = _group_modes(family, y, eta0, starts, gidx, sigma, alpha, trials)
    u = mode[:, None] + np.sqrt(2.0) * sd[:, None] * _GH_NODES[None, :]  # (animals, nodes)
    lp = _log_pmf(family, y, eta0[:, None] + u[gidx], alpha, trials)
    per_group = np.add.reduceat(lp, starts, axis=0)
    log_prior = -0.5 * (u / sigma) ** 2 - np.log(sigma * np.sqrt(2.0 * np.pi))
    m = per_group + log_prior + np.log(_GH_WEIGHTS)[None, :] + (_GH_NODES ** 2)[None, :] + np.log(np.sqrt(2.0) * sd)[:, None]
    mx = m.max(axis=1)
    ll = float(np.sum(mx + np.log(np.exp(m - mx[:, None]).sum(axis=1))))
    return -ll if np.isfinite(ll) else 1e12


def fit_glmm(y: np.ndarray, X: np.ndarray, groups: np.ndarray, family: str = "nb", offset: Optional[np.ndarray] = None,
             trials: Optional[np.ndarray] = None, start: Optional[np.ndarray] = None) -> dict[str, Any]:
    """Random-intercept GLMM by maximum likelihood (adaptive Gauss-Hermite quadrature, 15 nodes per animal).

    ``family``: ``poisson``, ``nb`` (negative binomial with log link) or ``binomial`` (logit link, ``trials`` needed).
    ``offset`` is added to the linear predictor (log exposure). Returns the fixed effects with their covariance,
    the animal SD (``sigma``), the NB dispersion (``alpha``), the log-likelihood and whether the optimiser converged.
    """
    from scipy.optimize import minimize  # noqa: PLC0415

    if family not in GLMM_FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, p = X.shape
    order = np.argsort(np.asarray(groups).astype(str), kind="stable")
    y, X = y[order], X[order]
    off = np.zeros(n) if offset is None else np.asarray(offset, float)[order]
    tr = None if trials is None else np.asarray(trials, float)[order]
    g = np.asarray(groups).astype(str)[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    if start is None:
        if family == "binomial":
            z = np.log((y + 0.5) / (tr - y + 0.5))
        else:
            z = np.log(y + 0.5) - off
        b0 = np.linalg.lstsq(X, z, rcond=None)[0]
        start = np.r_[b0, np.log(0.5), np.log(0.3) if family == "nb" else []]
    args = (family, y, X, starts, off, tr)
    npar = p + 1 + (1 if family == "nb" else 0)
    bounds = [(None, None)] * p + [(-7.0, 2.5)] + ([(-7.0, 4.0)] if family == "nb" else [])
    best = None
    for st in (start, np.r_[start[:p], -3.0, np.log(1.0) if family == "nb" else []][:npar]):
        res = minimize(_glmm_negll, st, args=args, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    theta = best.x
    hess = _num_hessian(lambda t: _glmm_negll(t, *args), theta)
    try:
        cov_all = np.linalg.inv(hess)
        if not np.all(np.isfinite(cov_all)) or np.any(np.diag(cov_all)[:p] < 0):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        cov_all = np.linalg.pinv(hess)
    return {"beta": theta[:p], "cov": cov_all[:p, :p], "sigma": float(np.exp(theta[p])),
            "alpha": float(np.exp(theta[p + 1])) if family == "nb" else float("nan"),
            "llf": float(-best.fun), "converged": bool(best.success), "n_par": npar, "family": family}


def _num_hessian(f: Any, x: np.ndarray, h: float = 1e-3) -> np.ndarray:
    k = len(x)
    H = np.zeros((k, k))
    f0 = f(x)
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = h
        H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / h**2
        for j in range(i + 1, k):
            ej = np.zeros(k)
            ej[j] = h
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return H


def simulate_glmm(fit: dict[str, Any], X: np.ndarray, groups: np.ndarray, offset: Optional[np.ndarray],
                  trials: Optional[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Draw a response vector from a fitted GLMM (new animal effects each time): parametric bootstrap."""
    X = np.asarray(X, float)
    g = np.asarray(groups).astype(str)
    uniq, inv = np.unique(g, return_inverse=True)
    eta = X @ fit["beta"] + (0.0 if offset is None else np.asarray(offset, float)) + rng.normal(0, fit["sigma"], len(uniq))[inv]
    if fit["family"] == "binomial":
        return rng.binomial(np.asarray(trials, int), 1.0 / (1.0 + np.exp(-eta))).astype(float)
    mu = np.exp(np.clip(eta, -30, 30))
    if fit["family"] == "poisson":
        return rng.poisson(mu).astype(float)
    r = 1.0 / fit["alpha"]
    return rng.poisson(rng.gamma(r, mu / r)).astype(float)


def _glmm_design(d: pd.DataFrame, numeric_factor: bool, interaction: bool) -> tuple[np.ndarray, list[str]]:
    """Intercept + time dummies + factor (dummies or numeric) [+ time x factor]. Reference: first time / first sorted level."""
    n = len(d)
    cols, names = [np.ones(n)], ["const"]
    t_levels = sorted(d["ti"].unique())
    tdum = {t: (d["ti"].to_numpy() == t).astype(float) for t in t_levels[1:]}
    for t, v in tdum.items():
        cols.append(v)
        names.append(f"t{t}")
    if numeric_factor:
        fdum = {"f": d["f"].to_numpy(float)}
    else:
        fl = sorted(d["f"].unique())
        fdum = {f"f[{lv}]": (d["f"].to_numpy() == lv).astype(float) for lv in fl[1:]}
    for k, v in fdum.items():
        cols.append(v)
        names.append(k)
    if interaction:
        for tk, tv in tdum.items():
            for fk, fv in fdum.items():
                cols.append(tv * fv)
                names.append(f"t{tk}:{fk}")
    return np.column_stack(cols), names


def _contrast_text(names: list[str], beta: np.ndarray, cov: np.ndarray, last_t: Any, numeric_factor: bool,
                   what: str, ref: str = "") -> tuple[str, Optional[float], Optional[float], Optional[float]]:
    """Ratio effects (exp of the time x factor terms at the last time point) with Wald 95% CI."""
    items = []
    for i, nm in enumerate(names):
        if nm.startswith(f"t{last_t}:"):
            se = float(np.sqrt(max(cov[i, i], 0.0)))
            lab = nm.split(":", 1)[1]
            if lab.startswith("f[") and lab.endswith("]"):
                lab = lab[2:-1] + (f" vs {ref}" if ref else "")
            items.append((lab, float(beta[i]), se))
    if not items:
        return "", None, None, None
    z = 1.959964
    txt = "; ".join(f"{lab if lab != 'f' else 'dózisegység'}: ×{np.exp(b):.2f} [{np.exp(b - z * se):.2f}–{np.exp(b + z * se):.2f}]" for lab, b, se in items)
    if len(items) == 1:
        _, b, se = items[0]
        return f"{what}: {txt}", float(np.exp(b)), float(np.exp(b - z * se)), float(np.exp(b + z * se))
    return f"{what}: {txt}", None, None, None


def glmm_interaction_test(d: pd.DataFrame, metric: dict[str, Any], numeric_factor: bool, n_boot: int = 0,
                          seed: int = 2026) -> dict[str, Any]:
    """Time x factor interaction of a count metric: GLMM (random animal intercept), LRT, optional bootstrap p.

    ``d`` needs ``Egyed_ID``, ``ti`` (time index), ``f`` (factor) and the raw count in ``metric['col']``.
    A step count (``offset_col``) turns the count into a rate per step; without it the count per run is modelled.
    """
    fam = metric.get("family", "nb")
    y = pd.to_numeric(d[metric["col"]], errors="coerce")
    off_col = metric.get("offset_col")
    use_offset = False
    n_no_steps = 0
    if off_col and off_col in d.columns:
        pos = pd.to_numeric(d[off_col], errors="coerce").gt(0)
        if pos.mean() >= 0.8:  # runs without a step count carry no exposure: left out of the rate model, and counted
            n_no_steps = int((~pos).sum())
            d = d[pos]
            y = y[pos]
            use_offset = True
    trials = None
    offset = None
    if fam == "binomial":
        trials = pd.to_numeric(d[metric["trials_col"]], errors="coerce").to_numpy(float)
        ok = trials > 0
    else:
        if use_offset:
            steps = pd.to_numeric(d[off_col], errors="coerce").to_numpy(float)
            offset = np.log(steps)
        ok = np.ones(len(d), bool)
    ok &= y.notna().to_numpy() & (y.to_numpy() >= 0)
    d = d[ok]
    y = y[ok].round().to_numpy(float)
    if trials is not None:
        trials = trials[ok]
    if offset is not None:
        offset = offset[ok]
    # The runs of one animal at one time point are not independent of each other (the animal changes from time point to
    # time point), and a random intercept per animal does not capture that. Summing the runs of every animal x time point
    # into one row (counts, steps / trials) removes this pseudo-replication; the model keeps the animal intercept and the
    # offset (log of the summed steps, or of the number of runs when there is no step count).
    n_runs_in = len(d)
    cell = pd.DataFrame({"Egyed_ID": d["Egyed_ID"].to_numpy(), "ti": d["ti"].to_numpy(), "f": d["f"].to_numpy(), "y": y,
                         "exposure": np.exp(offset) if offset is not None else np.ones(len(d))})
    if trials is not None:
        cell["trials"] = trials
    agg = cell.groupby(["Egyed_ID", "ti"], as_index=False, sort=True).agg(
        f=("f", "first"), y=("y", "sum"), exposure=("exposure", "sum"), n_runs=("y", "size"),
        **({"trials": ("trials", "sum")} if trials is not None else {}))
    d = agg
    y = agg["y"].to_numpy(float)
    if trials is not None:
        trials = agg["trials"].to_numpy(float)
        offset = None
    else:
        offset = np.log(agg["exposure"].to_numpy(float))
    Xf, names = _glmm_design(d, numeric_factor, True)
    Xr, _ = _glmm_design(d, numeric_factor, False)
    g = d["Egyed_ID"].to_numpy()
    full = fit_glmm(y, Xf, g, fam, offset, trials)
    red = fit_glmm(y, Xr, g, fam, offset, trials)
    dfd = Xf.shape[1] - Xr.shape[1]
    lr = max(2.0 * (full["llf"] - red["llf"]), 0.0)
    # The plain chi-square LRT is liberal with few animal x time rows (the mean LR was about 25% above its df in the
    # simulation of tests/test_stats_engine.py); LR / df against an F distribution with (rows - fixed effects) residual df
    # is the small-sample version (residual df = rows − animals − fixed time/interaction terms) that keeps the type I error near 5% and equals the chi-square test for many rows.
    # the interaction is a within-animal contrast: the animal intercepts use up one df per animal
    dfr = len(agg) - agg["Egyed_ID"].nunique() - dfd - (agg["ti"].nunique() - 1)
    p_f = float(stats.f.sf(lr / dfd, dfd, dfr)) if dfr > 0 else float(stats.chi2.sf(lr, dfd))
    out: dict[str, Any] = {"lr": lr, "df": dfd, "p": p_f, "p_chi2": float(stats.chi2.sf(lr, dfd)), "fit": full,
                           "converged": full["converged"] and red["converged"],
                           "offset": use_offset, "family": fam}
    method = {"nb": "negatív binomiális", "poisson": "Poisson", "binomial": "logit-binomiális"}[fam]
    out["modszer_resz"] = f"{method} GLMM" + (", offset: log(lépésszám)" if use_offset else ("" if fam == "binomial" else ", lépésszám nélkül (db/futás)"))
    out["modszer_resz"] += f", állat×időpont szintű összegzés ({n_runs_in} futás → {len(agg)} sor)"
    out["n_cells"] = int(len(agg))
    if n_no_steps:
        out["modszer_resz"] += f", {n_no_steps} futás lépésszám nélkül kihagyva"
    if n_boot and n_boot > 0:
        rng = np.random.default_rng(seed)
        ge, done = 0, 0
        for _ in range(int(n_boot)):
            ys = simulate_glmm(red, Xr, g, offset, trials, rng)
            try:
                f1 = fit_glmm(ys, Xf, g, fam, offset, trials)
                f0 = fit_glmm(ys, Xr, g, fam, offset, trials)
            except Exception:  # noqa: BLE001 - a failed bootstrap replicate is skipped
                continue
            done += 1
            if 2.0 * (f1["llf"] - f0["llf"]) >= lr - 1e-9:
                ge += 1
        if done >= max(20, int(0.8 * n_boot)):
            out["p_boot"] = (ge + 1.0) / (done + 1.0)
            out["n_boot"] = done
    last_t = sorted(d["ti"].unique())[-1]
    what = "arányok hányadosa (utolsó vs első időpont)" if use_offset or fam == "binomial" else "gyakoriság-hányados (utolsó vs első időpont)"
    if fam == "binomial":
        what = "esélyhányados-hányados (utolsó vs első időpont)"
    ref = "" if numeric_factor else str(sorted(d["f"].unique())[0])
    txt, est, lo, hi = _contrast_text(names, full["beta"], full["cov"], last_t, numeric_factor, what, ref)
    out.update({"hatasmeret_szoveg": txt, "hatasmeret": est, "ci95_also": lo, "ci95_felso": hi,
                "hatasmeret_tipus": "arány-hányados" if est is not None else ""})
    return out


# ------------------------------------------------------------------------------------------- ANCOVA
def _ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Least squares: coefficients, their covariance, residual sum of squares, residual df."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rss = float(resid @ resid)
    dfr = len(y) - np.linalg.matrix_rank(X)
    s2 = rss / dfr if dfr > 0 else float("nan")
    return beta, s2 * np.linalg.pinv(X.T @ X), rss, dfr


def _ancova_response(d: pd.DataFrame, metric: dict[str, Any]) -> pd.Series:
    """Per-run response on the analysis scale (counts: log rate per step when the exposure is known)."""
    raw = pd.to_numeric(d[metric["col"]], errors="coerce")
    if metric.get("family") in ("nb", "poisson"):
        off = metric.get("offset_col")
        if off and off in d.columns:
            steps = pd.to_numeric(d[off], errors="coerce")
            return np.log((raw + 0.5) / steps.where(steps > 0))
        return np.log(raw + 0.5)
    return _transform(raw, metric.get("transform", "none"))


def ladder_ancova(runs: pd.DataFrame, metric: dict[str, Any], comp: dict[str, Any], times: list[str]) -> list[dict[str, Any]]:
    """Post-measurement ~ baseline + group, on animal means, for every time point after the baseline.

    Usually more powerful than the time x group interaction when a baseline exists, because the baseline
    absorbs the between-animal variation. One row per later time point (secondary analysis, own FDR family).
    Effect: adjusted group difference (ratio for log-scale responses) with a t-based 95% CI.
    """
    factor, ftype = comp["factor"], comp.get("type", "categorical")
    d = _subset(runs, comp.get("where", {})).copy()
    d = d[d["Ido"].isin(times)]
    d["y"] = _ancova_response(d, metric)
    d = d.dropna(subset=["y", factor])
    if d.empty or d["y"].nunique() < 3:  # no spread in the data: nothing to adjust or test
        return []
    am = d.groupby(["Egyed_ID", "Ido"], as_index=False).agg(y=("y", "mean"), f=(factor, "first"))
    present = [t for t in times if t in set(am["Ido"])]
    if len(present) < 2:
        return []
    base_t = comp.get("baseline") if comp.get("baseline") in present else present[0]
    ratio = metric.get("family") in ("nb", "poisson") or metric.get("transform") in ("log", "log1p")
    out: list[dict[str, Any]] = []
    for t in [x for x in present if x != base_t]:
        w = am[am["Ido"] == base_t][["Egyed_ID", "y", "f"]].rename(columns={"y": "base"}).merge(
            am[am["Ido"] == t][["Egyed_ID", "y"]].rename(columns={"y": "post"}), on="Egyed_ID").dropna()
        res: dict[str, Any] = {"teszt": "létra", "osszehasonlitas": comp["name"], "mutato": f"{metric['label']} — ANCOVA ({t}, alap: {base_t})", "mutato_kod": metric["col"],
                               "n_allat": int(len(w)), "n_futas": int(len(w)), "modszer": "kevés adat", "p": np.nan, "elemzes": "ANCOVA"}
        if ftype == "numeric":
            fv = pd.to_numeric(w["f"], errors="coerce")
            cols_f, names = [fv.to_numpy(float)], ["f"]
        else:
            lv = sorted(w["f"].astype(str).unique())
            cols_f = [(w["f"].astype(str) == v).to_numpy(float) for v in lv[1:]]
            names = [f"{v} vs {lv[0]}" for v in lv[1:]]
        if not cols_f or len(w) < 4 + len(cols_f) or w["f"].astype(str).nunique() < 2:
            out.append(res)
            continue
        X = np.column_stack([np.ones(len(w)), w["base"].to_numpy(float), *cols_f])
        Xr = X[:, :2]
        yv = w["post"].to_numpy(float)
        beta, cov, rss_f, dfr = _ols(X, yv)
        _, _, rss_r, _ = _ols(Xr, yv)
        k = len(cols_f)
        if dfr <= 0 or rss_f <= 0:
            out.append(res)
            continue
        fstat = ((rss_r - rss_f) / k) / (rss_f / dfr)
        res["p"] = float(stats.f.sf(max(fstat, 0.0), k, dfr))
        res["modszer"] = f"ANCOVA: utó ~ alap + {factor} (F({k},{dfr}))"
        tcrit = float(stats.t.ppf(0.975, dfr))
        items = []
        for i, nm in enumerate(names):
            b, se_b = float(beta[2 + i]), float(np.sqrt(max(cov[2 + i, 2 + i], 0.0)))
            items.append(("dózisegység" if nm == "f" else nm, b, se_b))
        f = np.exp if ratio else (lambda v: v)
        fmt = (lambda v: f"{v:.2f}") if ratio else (lambda v: f"{v:+.2f}")
        what = "korrigált arány" if ratio else "korrigált különbség (transzformált skála)"
        mult = "×" if ratio else ""
        res["hatasmeret_szoveg"] = f"{what}: " + "; ".join(
            f"{lab}: {mult}{fmt(f(b))} [{fmt(f(b - tcrit * sb))}–{fmt(f(b + tcrit * sb))}]" for lab, b, sb in items)
        if len(items) == 1:
            _, b, sb = items[0]
            res.update({"hatasmeret_tipus": "korrigált arány" if ratio else "korrigált különbség", "hatasmeret": float(f(b)),
                        "ci95_also": float(f(b - tcrit * sb)), "ci95_felso": float(f(b + tcrit * sb))})
        out.append(res)
    return out


def kaplan_meier(t: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Step function of the share of mice still on the plate. Returns (times, survival)."""
    t = np.asarray(t, float)
    e = np.asarray(e, int)
    times = np.unique(t[e == 1])
    s, surv = 1.0, []
    for u in times:
        at_risk = np.sum(t >= u)
        d = np.sum((t == u) & (e == 1))
        s *= 1.0 - d / at_risk if at_risk else 1.0
        surv.append(s)
    return np.concatenate([[0.0], times]), np.concatenate([[1.0], surv])


def logrank(t: np.ndarray, e: np.ndarray, g: np.ndarray, weights: Optional[dict[Any, float]] = None) -> tuple[float, float, int]:
    """K-sample log-rank test; with ``weights`` (numeric level per group) the 1-df trend test.

    Returns (chi2, p, df).
    """
    t = np.asarray(t, float)
    e = np.asarray(e, int)
    g = np.asarray(g)
    levels = list(pd.unique(g))
    k = len(levels)
    if k < 2:
        return float("nan"), float("nan"), 0
    o_e = np.zeros(k)
    v = np.zeros((k, k))
    for u in np.unique(t[e == 1]):
        risk = t >= u
        n = risk.sum()
        d = ((t == u) & (e == 1)).sum()
        if n < 2:
            continue
        nj = np.array([(risk & (g == lv)).sum() for lv in levels], float)
        dj = np.array([((t == u) & (e == 1) & (g == lv)).sum() for lv in levels], float)
        o_e += dj - d * nj / n
        f = d * (n - d) / (n - 1) / n
        v += f * (np.diag(nj) - np.outer(nj, nj) / n)
    if weights is not None:
        w = np.array([float(weights[lv]) for lv in levels])
        den = float(w @ v @ w)
        if den <= 0:
            return float("nan"), float("nan"), 1
        chi = float((w @ o_e) ** 2 / den)
        return chi, float(stats.chi2.sf(chi, 1)), 1
    oe, vv = o_e[:-1], v[:-1, :-1]
    try:
        chi = float(oe @ np.linalg.solve(vv, oe))
    except np.linalg.LinAlgError:
        chi = float(oe @ np.linalg.pinv(vv) @ oe)
    return chi, float(stats.chi2.sf(chi, k - 1)), k - 1


def hotpad_comparison(hp: pd.DataFrame, comp: dict[str, Any], time: str) -> dict[str, Any]:
    factor, ftype = comp["factor"], comp.get("type", "categorical")
    d = _subset(hp[hp["Ido"] == time], comp.get("where", {})).dropna(subset=[factor])
    res: dict[str, Any] = {"teszt": "hotpad", "osszehasonlitas": comp["name"], "mutato": f"Lapon töltött idő ({time})",
                           "n_allat": int(len(d)), "n_futas": int(len(d)), "modszer": "", "p": np.nan}
    if d[factor].nunique() < 2 or len(d) < 4:
        res["modszer"] = "kevés adat"
        return res
    caps = sorted({round(float(c), 3) for c in d["Plafon_s"]}) if "Plafon_s" in d else [HOTPAD_CAP_S]
    if len(caps) > 1:  # different caps censor differently: the comparison would be silently wrong
        res["modszer"] = "hiba: eltérő pontozási plafonok az összehasonlításban (" + ", ".join(format(c, "g") + " s" for c in caps) + ")"
        res["hiba"] = res["modszer"]
        return res
    cap = caps[0]
    med = d.groupby(factor).apply(lambda x: _km_median(x["Ido_s"].values, x["Esemeny"].values), include_groups=False)
    res["valtozas_median"] = "medián: " + "; ".join(f"{k}: {('>' + format(cap, '.0f')) if np.isnan(v) else format(v, '.1f')} s" for k, v in med.items())
    if ftype == "numeric":
        w = {lv: float(lv) for lv in d[factor].unique()}
        chi, p, df = logrank(d["Ido_s"].values, d["Esemeny"].values, d[factor].values, weights=w)
        res["modszer"] = f"log-rank trend (df={df})"
    else:
        chi, p, df = logrank(d["Ido_s"].values, d["Esemeny"].values, d[factor].astype(str).values)
        res["modszer"] = f"log-rank (df={df})"
    res["p"] = p
    eff = cox_hazard_ratios(d, factor, ftype == "numeric")
    if eff:
        res.update(eff)
    return res


# --------------------------------------------------------------------------------------------- Cox
def _cox_design(d: pd.DataFrame, factor: str, numeric: bool) -> tuple[pd.DataFrame, list[str]]:
    """Factor columns for the Cox model: one dummy per non-reference level, or the numeric value (per dose unit)."""
    if numeric:
        return pd.DataFrame({"f": pd.to_numeric(d[factor], errors="coerce").to_numpy(float)}, index=d.index), ["dózisegység"]
    lv = sorted(d[factor].astype(str).unique())
    cols = {f"f[{v}]": (d[factor].astype(str) == v).astype(float).to_numpy() for v in lv[1:]}
    return pd.DataFrame(cols, index=d.index), [f"{v} vs {lv[0]}" for v in lv[1:]]


def cox_hazard_ratios(d: pd.DataFrame, factor: str, numeric: bool = False) -> Optional[dict[str, Any]]:
    """Hazard ratio of each group (vs the first level) or per dose unit, with a Wald 95% CI.

    ``d``: ``Ido_s`` (time on the plate), ``Esemeny`` (1 = reaction, 0 = censored). HR > 1: the reaction comes sooner.
    Returns None when the model cannot be fitted (too few events, perfect separation, no statsmodels).
    """
    try:
        import warnings  # noqa: PLC0415

        from statsmodels.duration.hazard_regression import PHReg  # noqa: PLC0415

        X, labels = _cox_design(d, factor, numeric)
        if X.shape[1] == 0 or int(d["Esemeny"].sum()) < 3:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = PHReg(d["Ido_s"].to_numpy(float), X.to_numpy(float), status=d["Esemeny"].to_numpy(int), ties="efron").fit()
        b, se = np.asarray(fit.params, float), np.asarray(fit.bse, float)
        if not np.all(np.isfinite(b)) or not np.all(np.isfinite(se)) or np.any(se > 20):
            return None
    except Exception:  # noqa: BLE001 - the log-rank p stands without the effect size
        return None
    z = 1.959964
    items = [(lab, float(np.exp(bi)), float(np.exp(bi - z * si)), float(np.exp(bi + z * si))) for lab, bi, si in zip(labels, b, se, strict=True)]
    out: dict[str, Any] = {"hatasmeret_szoveg": "hazárdhányados: " + "; ".join(f"{lab}: {hr:.2f} [{lo:.2f}–{hi:.2f}]" for lab, hr, lo, hi in items)}
    if len(items) == 1:
        _, hr, lo, hi = items[0]
        out.update({"hatasmeret_tipus": "hazárdhányados", "hatasmeret": hr, "ci95_also": lo, "ci95_felso": hi})
    return out


def hotpad_time_interaction(hp: pd.DataFrame, comp: dict[str, Any], times: list[str]) -> Optional[dict[str, Any]]:
    """Time x factor interaction for repeated hot plate exposures: stratified Cox model, cluster-robust SE per animal.

    Every exposure time has its own baseline hazard (strata), so learning / tolerance that shifts all groups alike is
    not a treatment effect; the group effect and its change over exposures are estimated and the interaction block is
    tested with a robust Wald chi-square. Returns None with fewer than two exposure times that have every group.
    """
    factor, ftype = comp["factor"], comp.get("type", "categorical")
    d = _subset(hp[hp["Ido"].isin(times)], comp.get("where", {})).dropna(subset=[factor, "Ido_s", "Esemeny"])
    n_lv = d[factor].nunique()
    present = [t for t in times if d.loc[d["Ido"] == t, factor].nunique() == n_lv and (d["Ido"] == t).sum() >= 4]
    d = d[d["Ido"].isin(present)]
    res: dict[str, Any] = {"teszt": "hotpad", "osszehasonlitas": comp["name"], "mutato": f"Lapon töltött idő — idő×{factor}",
                           "n_allat": int(d["Egyed_ID"].nunique()), "n_futas": int(len(d)), "modszer": "kevés adat", "p": np.nan, "elemzes": "Cox"}
    if len(present) < 2 or n_lv < 2 or d["Egyed_ID"].nunique() < 4:
        return None
    caps = sorted({round(float(c), 3) for c in d["Plafon_s"]}) if "Plafon_s" in d else [HOTPAD_CAP_S]
    if len(caps) > 1:
        res["modszer"] = res["hiba"] = "hiba: eltérő pontozási plafonok az összehasonlításban (" + ", ".join(format(c, "g") + " s" for c in caps) + ")"
        return res
    try:
        import warnings  # noqa: PLC0415

        from statsmodels.duration.hazard_regression import PHReg  # noqa: PLC0415

        F, _labels = _cox_design(d, factor, ftype == "numeric")
        main = [F[c].to_numpy(float) for c in F.columns]
        cols = list(main)
        inter_idx = []
        for t in present[1:]:
            tv = (d["Ido"] == t).to_numpy(float)
            for c in main:
                cols.append(c * tv)
                inter_idx.append(len(cols) - 1)
        X = np.column_stack(cols)
        strata = d["Ido"].map({t: i for i, t in enumerate(present)}).to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = PHReg(d["Ido_s"].to_numpy(float), X, status=d["Esemeny"].to_numpy(int), strata=strata, ties="efron")
            fit = model.fit(groups=d["Egyed_ID"].astype(str).to_numpy())
        b = np.asarray(fit.params, float)
        cov = np.asarray(fit.cov_params(), float)
        if not (np.all(np.isfinite(b)) and np.all(np.isfinite(cov))) or np.any(np.sqrt(np.diag(cov)) > 20):
            raise ValueError("a modell nem stabil (kevés esemény vagy teljes szeparáció)")
        bi, ci = b[inter_idx], cov[np.ix_(inter_idx, inter_idx)]
        chi = float(bi @ np.linalg.solve(ci, bi))
        res["p"] = float(stats.chi2.sf(max(chi, 0.0), len(inter_idx)))
        res["modszer"] = f"Cox-modell időpontonként saját alapkockázattal, idő×{factor} (klaszter-robusztus Wald, df={len(inter_idx)}, klaszter: állat)"
        res["idopontok"] = " → ".join(present)
        # group effect at the last exposure = main + interaction with the last time
        z = 1.959964
        k = F.shape[1]
        items = []
        for j in range(k):
            idx = [j, k * (len(present) - 1) + j]
            lin = b[idx].sum()
            se_l = float(np.sqrt(max(cov[np.ix_(idx, idx)].sum(), 0.0)))
            items.append((_labels[j], float(np.exp(lin)), float(np.exp(lin - z * se_l)), float(np.exp(lin + z * se_l))))
        res["hatasmeret_szoveg"] = f"hazárdhányados az utolsó időponton ({present[-1]}): " + "; ".join(f"{lab}: {hr:.2f} [{lo:.2f}–{hi:.2f}]" for lab, hr, lo, hi in items)
        if len(items) == 1:
            _, hr, lo, hi = items[0]
            res.update({"hatasmeret_tipus": "hazárdhányados", "hatasmeret": hr, "ci95_also": lo, "ci95_felso": hi})
    except Exception as exc:  # noqa: BLE001 - reported, never silent
        res["modszer"] = f"Cox-modell nem futott ({type(exc).__name__}: {str(exc)[:80]})"
        res["hiba"] = res["modszer"]
    return res


def _plot_cap(hp: pd.DataFrame) -> float:
    return float(hp["Plafon_s"].max()) if "Plafon_s" in hp and len(hp) else HOTPAD_CAP_S


def _km_median(t: np.ndarray, e: np.ndarray) -> float:
    tt, s = kaplan_meier(t, e)
    below = np.where(s <= 0.5)[0]
    return float(tt[below[0]]) if len(below) else float("nan")


# ------------------------------------------------------------------------------------ validation
def validation_sample(runs: pd.DataFrame, hp: pd.DataFrame, strata: list[str], frac: float = 0.12, seed: int = 2026) -> pd.DataFrame:
    """Blinded stratified sample of videos for manual scoring (≥ 1 per stratum)."""
    rng = np.random.default_rng(seed)
    items = []
    if not runs.empty:
        vids = runs.drop_duplicates(["Egyed_ID", "Ido", "Forras"])[["Egyed_ID", "Ido", "Forras", "Video_Fajl"] + strata]
        vids = vids.assign(Teszt="létra")
        items.append(vids)
    if not hp.empty:
        items.append(hp[["Egyed_ID", "Ido", "Forras"] + strata].assign(Teszt="hotpad", Video_Fajl=hp["Forras"]))
    if not items:
        return pd.DataFrame()
    allv = pd.concat(items, ignore_index=True)
    picks = []
    for _, grp in allv.groupby(["Teszt", "Ido"] + strata, dropna=False):
        n = max(1, int(round(len(grp) * frac)))
        picks.append(grp.iloc[rng.choice(len(grp), size=min(n, len(grp)), replace=False)])
    s = pd.concat(picks).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    s.insert(0, "Kod", [f"V{i + 1:03d}" for i in range(len(s))])
    return s


def agreement(auto: np.ndarray, manual: np.ndarray) -> dict[str, float]:
    """ICC(2,1) absolute agreement + Bland-Altman bias and 95% limits."""
    a = np.asarray(auto, float)
    m = np.asarray(manual, float)
    ok = ~(np.isnan(a) | np.isnan(m))
    a, m = a[ok], m[ok]
    n = len(a)
    if n < 3:
        return {"n": n, "icc": float("nan"), "bias": float("nan"), "loa_lo": float("nan"), "loa_hi": float("nan")}
    x = np.column_stack([a, m])
    gm = x.mean()
    ssr = 2 * ((x.mean(axis=1) - gm) ** 2).sum()
    ssc = n * ((x.mean(axis=0) - gm) ** 2).sum()
    sse = ((x - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / 1, sse / (n - 1)
    icc = (msr - mse) / (msr + mse + 2 * (msc - mse) / n)
    diff = a - m
    bias, sd = diff.mean(), diff.std(ddof=1)
    return {"n": n, "icc": float(icc), "bias": float(bias), "loa_lo": float(bias - 1.96 * sd), "loa_hi": float(bias + 1.96 * sd)}


# --------------------------------------------------------------------------------------- figures
_PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]


def _colors(levels: list[Any], ordered: bool = False) -> dict[Any, str]:
    if ordered and len(levels) > 1:
        import matplotlib  # noqa: PLC0415

        cmap = matplotlib.colormaps["viridis"]
        return {lv: matplotlib.colors.to_hex(cmap(0.88 * i / (len(levels) - 1))) for i, lv in enumerate(levels)}
    return {lv: _PALETTE[i % len(_PALETTE)] for i, lv in enumerate(levels)}


def _levels(df: pd.DataFrame, cfg: RoundConfig) -> list[Any]:
    if not cfg.color:
        return [None]
    present = [x for x in df[cfg.color].dropna().unique()]
    if cfg.color_order:
        order = [x for x in cfg.color_order if x in present]
        return order + sorted([x for x in present if x not in order], key=str)
    return sorted(present, key=str)


def _facet_colors(df: pd.DataFrame, cfg: RoundConfig) -> dict[Any, str]:
    """Colours per group; with ``color_order`` a sequential scale restarting in every facet (dose low → high)."""
    levels = _levels(df, cfg)
    if not cfg.color_order or not cfg.facet:
        return _colors(levels, ordered=bool(cfg.color_order))
    out: dict[Any, str] = {}
    for fv in df[cfg.facet].dropna().unique():
        lv = [x for x in levels if x in set(df.loc[df[cfg.facet] == fv, cfg.color])]
        out.update(_colors(lv, ordered=True))
    return out


def fig_ladder_metric(means: pd.DataFrame, metric: dict[str, Any], cfg: RoundConfig):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    facets = sorted(means[cfg.facet].dropna().unique()) if cfg.facet else [None]
    levels = _levels(means, cfg)
    col = _facet_colors(means, cfg)
    fig, axes = plt.subplots(1, len(facets), figsize=(5.2 * len(facets), 4.2), sharey=True, squeeze=False)
    xi = {t: i for i, t in enumerate(cfg.times)}
    for ax, fv in zip(axes[0], facets, strict=False):
        sub = means if fv is None else means[means[cfg.facet] == fv]
        lv_here = [lv for lv in levels if lv is None or lv in set(sub[cfg.color])]
        nlv = max(1, len(lv_here))
        for j, lv in enumerate(lv_here):
            s = sub if lv is None else sub[sub[cfg.color] == lv]
            off = (j - (nlv - 1) / 2) * 0.09
            for _, a in s.groupby("Egyed_ID"):
                a = a[a["Ido"].isin(xi)].sort_values("Ido", key=lambda c: c.map(xi))
                ax.plot(a["Ido"].map(xi) + off, a[metric["col"]], "-o", color=col[lv], alpha=0.35, lw=1, ms=3.5)
            med = s.groupby("Ido")[metric["col"]].median().reindex(cfg.times)
            ax.plot(np.arange(len(cfg.times)) + off, med.values, "-", color=col[lv], lw=3,
                    label=f"{lv} (n={s['Egyed_ID'].nunique()})" if lv is not None else None)
        ax.set_xticks(range(len(cfg.times)), cfg.times)
        ax.set_title(str(fv) if fv is not None else "")
        ax.grid(axis="y", alpha=0.3)
        if lv_here and lv_here[0] is not None:
            ax.legend(fontsize=8, frameon=False)
    axes[0][0].set_ylabel(metric["label"])
    fig.suptitle(f"{metric['label']} — állatonkénti átlag (vékony vonal) és csoportmedián (vastag)", fontsize=10)
    fig.tight_layout()
    return fig


def fig_hotpad_km(hp: pd.DataFrame, cfg: RoundConfig):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    times = [t for t in cfg.times if t in set(hp["Ido"])]
    facets = sorted(hp[cfg.facet].dropna().unique()) if cfg.facet else [None]
    levels = _levels(hp, cfg)
    col = _facet_colors(hp, cfg)
    fig, axes = plt.subplots(len(times), len(facets), figsize=(5.0 * len(facets), 3.6 * len(times)), squeeze=False, sharex=True, sharey=True)
    for i, tm in enumerate(times):
        for j, fv in enumerate(facets):
            ax = axes[i][j]
            sub = hp[hp["Ido"] == tm]
            if fv is not None:
                sub = sub[sub[cfg.facet] == fv]
            for lv in levels:
                s = sub if lv is None else sub[sub[cfg.color] == lv]
                if s.empty:
                    continue
                tt, sv = kaplan_meier(s["Ido_s"].values, s["Esemeny"].values)
                tt = np.append(tt, _plot_cap(hp))
                sv = np.append(sv, sv[-1])
                ax.step(tt, sv, where="post", color=col[lv], lw=2, label=f"{lv} (n={len(s)})" if lv is not None else f"n={len(s)}")
                cen = s[s["Esemeny"] == 0]
                if len(cen):
                    yv = [sv[np.searchsorted(tt, c, side="right") - 1] for c in cen["Ido_s"]]
                    ax.plot(cen["Ido_s"], yv, "|", color=col[lv], ms=9)
            if sub.empty:
                ax.text(0.5, 0.5, "nincs adat", transform=ax.transAxes, ha="center", color="0.5")
            ax.set_title(f"{tm}" + (f" · {fv}" if fv is not None else ""), fontsize=10)
            ax.set_xlim(0, _plot_cap(hp) + 0.5)
            ax.set_ylim(-0.02, 1.05)
            ax.grid(alpha=0.3)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7, frameon=False, loc="lower left")
    for ax in axes[-1]:
        ax.set_xlabel("idő a lapon (s)")
    for row in axes:
        row[0].set_ylabel("lapon maradt egerek aránya")
    fig.suptitle("Hotpad — Kaplan–Meier (| = lecenzúrázott: 20 s elérve vagy a videó előbb véget ért)", fontsize=10)
    fig.tight_layout()
    return fig


def fig_slip_heatmap(events: pd.DataFrame, runs: pd.DataFrame, cfg: RoundConfig):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    if events.empty or "Letrafok_ID" not in events.columns:
        return None
    ev = events[pd.to_numeric(events["Letrafok_ID"], errors="coerce").notna()].copy()
    if ev.empty:
        return None
    ev["fok"] = pd.to_numeric(ev["Letrafok_ID"]).astype(int)
    key = cfg.color or cfg.facet
    if key is None or key not in ev.columns:
        ev["_g"] = "mind"
        key = "_g"
    n_runs = runs.groupby([key, "Ido"]).size() if key in runs.columns else runs.groupby(["Ido"]).size()
    rows, labels = [], []
    maxf = int(ev["fok"].max())
    for (g, tm), s in ev.groupby([key, "Ido"]):
        cnt = np.bincount(s["fok"], minlength=maxf + 1).astype(float)
        nr = n_runs.get((g, tm), np.nan) if key in runs.columns else n_runs.get(tm, np.nan)
        rows.append(cnt / nr if nr and nr == nr else cnt)
        labels.append(f"{g} · {tm}")
    m = np.vstack(rows)
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 1.6))
    im = ax.imshow(m, aspect="auto", cmap="magma_r")
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("létrafok sorszáma (start → cél)")
    fig.colorbar(im, ax=ax, label="hibaesemény / futás")
    ax.set_title("Hol hibáznak a létrán? (csoport × időpont)", fontsize=10)
    fig.tight_layout()
    return fig


def fig_covariate(means: pd.DataFrame, animals: pd.DataFrame, cfg: RoundConfig, metric: dict[str, Any]):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    if not cfg.covariate_cols or len(cfg.times) < 2:
        return None
    last = cfg.times[-1]
    gcol = cfg.covariate_cols.get(last)
    if not gcol or gcol not in animals.columns:
        return None
    w = means.pivot(index="Egyed_ID", columns="Ido", values=metric["col"])
    if cfg.times[0] not in w or last not in w:
        return None
    chg = (w[last] - w[cfg.times[0]]).rename("chg").reset_index()
    d = chg.merge(animals, on="Egyed_ID").dropna(subset=["chg", gcol])
    d[gcol] = pd.to_numeric(d[gcol], errors="coerce")
    d = d.dropna(subset=[gcol])
    if len(d) < 5:
        return None
    levels = _levels(d, cfg)
    col = _colors(levels)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for lv in levels:
        s = d if lv is None else d[d[cfg.color] == lv]
        ax.scatter(s[gcol], s["chg"], color=col[lv], label=str(lv), s=30)
    rho, p = stats.spearmanr(d[gcol], d["chg"])
    ax.set_xlabel(f"{gcol} ({last})")
    ax.set_ylabel(f"változás: {metric['label']}")
    ax.set_title(f"Kovariáns vs. változás (Spearman ρ={rho:+.2f}, p={p:.3f}, n={len(d)})", fontsize=9)
    ax.axhline(0, color="k", lw=0.6)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------- report
def _text_page(title: str, lines: list[str]):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.95, title, fontsize=15, weight="bold", va="top")
    y = 0.91
    for ln in lines:
        bold = ln.startswith("## ")
        txt = ln[3:] if bold else ln
        fig.text(0.07, y, txt, fontsize=10.5 if bold else 8.6, weight="bold" if bold else "normal", va="top", family="DejaVu Sans")
        y -= 0.024 if bold else 0.0175
        if y < 0.04:
            break
    return fig


def _table_pages(df: pd.DataFrame, title: str, per_page: int = 34):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    figs = []
    cols = ["teszt", "osszehasonlitas", "mutato", "n_allat", "valtozas_median", "hatasmeret_szoveg", "p", "q", "modszer"]
    show = df.reindex(columns=cols).copy()
    if "idopontok" in df.columns:
        show["modszer"] = [f"{m} [{t}]" if isinstance(t, str) and t else m for m, t in zip(show["modszer"], df["idopontok"], strict=False)]
    show["p"] = show["p"].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    show["q"] = show["q"].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    show = show.fillna("")
    heads = ["Teszt", "Összehasonlítás", "Mutató", "n", "Változás / medián", "Hatásméret [95% CI]", "p", "q (FDR)", "Módszer"]
    for start in range(0, max(1, len(show)), per_page):
        part = show.iloc[start:start + per_page]
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.03, 0.96, title + (f" ({start // per_page + 1}.)" if len(show) > per_page else ""), fontsize=13, weight="bold", va="top")
        ax = fig.add_axes([0.02, 0.04, 0.96, 0.88])
        ax.axis("off")
        cells = [[str(v)[:70] for v in r] for r in part.values.tolist()] or [[""] * len(heads)]
        tb = ax.table(cellText=cells, colLabels=heads, loc="upper left", cellLoc="left",
                      colWidths=[0.05, 0.12, 0.12, 0.03, 0.16, 0.22, 0.05, 0.05, 0.16])
        tb.auto_set_font_size(False)
        tb.set_fontsize(6.6)
        tb.scale(1, 1.25)
        for (r, _c), cell in tb.get_celld().items():
            if r == 0:
                cell.set_facecolor("#e8edf3")
                cell.set_text_props(weight="bold")
            elif r - 1 < len(part):
                q = part.iloc[r - 1]["q"]
                if q not in ("", None) and float(q) < 0.05:
                    cell.set_facecolor("#e3f2e1")
        figs.append(fig)
    return figs


def _primary_rows(res: pd.DataFrame, primary: str) -> pd.Series:
    """Rows of the pre-chosen primary endpoint: its time x group test (not the ANCOVA companion).

    Hot plate: the repeated-exposure Cox interaction when there is one, else the per-time comparisons."""
    mark = pd.Series(False, index=res.index)
    if not primary:
        return mark
    if primary == "hotpad":
        hp = res["teszt"].eq("hotpad")
        inter = hp & (res["elemzes"].eq("Cox") if "elemzes" in res.columns else False)
        return inter if inter.any() else hp
    code = res["mutato_kod"] if "mutato_kod" in res.columns else pd.Series("", index=res.index)
    anc = res["elemzes"].eq("ANCOVA") if "elemzes" in res.columns else pd.Series(False, index=res.index)
    return res["teszt"].eq("létra") & code.eq(primary) & ~anc


def _primary_report_lines(res: pd.DataFrame, primary: str, metrics: list[dict[str, Any]]) -> list[str]:
    if not primary:
        return ["## Elsődleges végpont", "Nincs előre rögzített elsődleges végpont: minden eredmény feltáró jellegű.", ""]
    label = "Hotpad: lapon töltött idő" if primary == "hotpad" else next((m["label"] for m in metrics if m["col"] == primary), primary)
    lines = ["## Elsődleges végpont (a futtatás előtt rögzítve)", f"{label}. Saját FDR-család; a többi mutató külön családban, feltáró jellegű."]
    if not res.empty and "elsodleges" in res.columns:
        for _, r in res[res["elsodleges"]].iterrows():
            eff = f"; {r['hatasmeret_szoveg']}" if isinstance(r.get("hatasmeret_szoveg"), str) and r.get("hatasmeret_szoveg") else ""
            p = "–" if pd.isna(r["p"]) else f"{r['p']:.3f}"
            q = "–" if pd.isna(r["q"]) else f"{r['q']:.3f}"
            lines.append(f"  • {r['osszehasonlitas']}: p={p}, q={q}{eff}")
    return [*lines, ""]


def run_round(cfg: RoundConfig, out_dir: Path, metrics: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    """Build tables, statistics, figures and the PDF report of one round. Returns a summary dict."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.backends.backend_pdf import PdfPages  # noqa: PLC0415

    metrics = metrics or LADDER_METRICS
    # only an endpoint chosen in the config is primary (no choice = nothing is confirmatory); the default flag is a hint for the UI
    metrics = [{**m, "primary": bool(cfg.primary) and m["col"] == cfg.primary} for m in metrics]
    out_dir = Path(out_dir)
    (out_dir / "abrak").mkdir(parents=True, exist_ok=True)
    animals = load_animals(cfg)

    runs, events, dec_l = load_ladder(cfg)
    hp, dec_h = load_hotpad(cfg)
    runs, miss_l = attach_animals(runs, animals)
    hp, miss_h = attach_animals(hp, animals)
    if not events.empty:
        events = events.merge(animals, on="Egyed_ID", how="inner")
    metrics = [m for m in metrics if not runs.empty and m["col"] in runs.columns]
    means = animal_means(runs, metrics).merge(animals, on="Egyed_ID", how="left") if not runs.empty else pd.DataFrame()

    results: list[dict[str, Any]] = []
    for comp in cfg.comparisons:
        if comp.get("ladder", True) and not runs.empty:
            for m in metrics:
                results.append(ladder_comparison(runs, m, comp, cfg.times))
                if comp.get("ancova", True):
                    results.extend(ladder_ancova(runs, m, comp, cfg.times))
        if comp.get("hotpad", True) and not hp.empty:
            for tm in cfg.times:
                if tm in set(hp["Ido"]):
                    results.append(hotpad_comparison(hp, comp, tm))
            inter = hotpad_time_interaction(hp, comp, cfg.times)
            if inter is not None:
                results.append(inter)
    res = pd.DataFrame(results)
    if not res.empty:
        res["elsodleges"] = _primary_rows(res, cfg.primary)
        # Tests that fell back to a simpler method answer a different question: their own FDR family
        fb = res["visszaeses"].fillna(False).astype(bool) if "visszaeses" in res.columns else pd.Series(False, index=res.index)
        anc = res["elemzes"].eq("ANCOVA") if "elemzes" in res.columns else pd.Series(False, index=res.index)
        prim = res["elsodleges"] & ~fb
        res["q"] = np.nan
        for fam in (prim, ~fb & ~anc & ~prim, fb, anc & ~fb & ~prim):
            if fam.any():
                res.loc[fam, "q"] = bh_fdr(res.loc[fam, "p"].tolist())
        res["q_csalad"] = np.where(prim, "elsődleges", np.where(fb, "visszaesés", np.where(anc, "ANCOVA", "fő")))

    decisions = pd.DataFrame(dec_l + dec_h)
    for mid in miss_l:
        decisions = pd.concat([decisions, pd.DataFrame([{"nyers_id": mid, "teszt": "létra", "dontes": "kihagyva", "ok": "nincs az allatok.csv-ben"}])])
    for mid in miss_h:
        decisions = pd.concat([decisions, pd.DataFrame([{"nyers_id": mid, "teszt": "hotpad", "dontes": "kihagyva", "ok": "nincs az allatok.csv-ben"}])])

    strata = [c for c in [cfg.facet, cfg.color] if c]
    strata = list(dict.fromkeys(strata))
    val = validation_sample(runs, hp, strata, seed=cfg.seed)
    if not val.empty:
        sheet = val[["Kod", "Teszt", "Ido", "Video_Fajl"]].copy()
        for c in ["Kezi_Athaladasi_Ido_mp", "Kezi_Labhiba_Db", "Kezi_Megallasok_OsszIdeje_mp", "Kezi_Hotpad_Ido_mp", "Pontozo", "Megjegyzes"]:
            sheet[c] = ""
        sheet.to_csv(out_dir / "validacios_pontozolap.csv", sep=";", index=False, encoding="utf-8-sig")
        val.to_csv(out_dir / "validacios_kulcs_NE_NYISD_MEG_pontozas_elott.csv", sep=";", index=False, encoding="utf-8-sig")

    if not runs.empty:
        runs.to_csv(out_dir / "letra_futasok.csv", sep=";", index=False, encoding="utf-8-sig")
        means.to_csv(out_dir / "letra_allat_atlagok.csv", sep=";", index=False, encoding="utf-8-sig")
    if not hp.empty:
        hp.to_csv(out_dir / "hotpad_allatok.csv", sep=";", index=False, encoding="utf-8-sig")
    res.to_csv(out_dir / "statisztika.csv", sep=";", index=False, encoding="utf-8-sig")
    decisions.to_csv(out_dir / "azonositas_dontesek.csv", sep=";", index=False, encoding="utf-8-sig")

    figs: list[tuple[str, Any]] = []
    for m in metrics:
        figs.append((f"letra_{m['col']}", fig_ladder_metric(means, m, cfg)))
    if not hp.empty:
        figs.append(("hotpad_kaplan_meier", fig_hotpad_km(hp, cfg)))
    hm = fig_slip_heatmap(events, runs, cfg)
    if hm is not None:
        figs.append(("letra_hiba_hoterkep", hm))
    for m in metrics[:3]:
        g = fig_covariate(means, animals, cfg, m)
        if g is not None:
            figs.append((f"kovarians_{m['col']}", g))
    for name, f in figs:
        f.savefig(out_dir / "abrak" / f"{name}.png", dpi=150)

    # --- report
    n_l = runs.groupby("Ido")["Egyed_ID"].nunique().reindex(cfg.times).fillna(0).astype(int) if not runs.empty else pd.Series(dtype=int)
    n_h = hp.groupby("Ido")["Egyed_ID"].nunique().reindex(cfg.times).fillna(0).astype(int) if not hp.empty else pd.Series(dtype=int)
    # a test that fell back to a simpler method is never reported as a confirmed result
    fb_rows = res["visszaeses"].fillna(False).astype(bool) if (not res.empty and "visszaeses" in res.columns) else pd.Series(False, index=res.index)
    sig = res[(res["q"] < 0.05) & ~fb_rows] if not res.empty else res
    nom = res[(res["p"] < 0.05) & ~((res["q"] < 0.05) & ~fb_rows)] if not res.empty else res
    note_file = out_dir / "_terv_jegyzet.txt"  # written by the studio: how the settings relate to the locked analysis plan
    plan_note = note_file.read_text(encoding="utf-8").strip().splitlines() if note_file.is_file() else []
    prim_lines = _primary_report_lines(res, cfg.primary, metrics)
    n_undecided = sum(1 for _, r in decisions.iterrows() if str(r.get("ok", "")).startswith("reakció nem detektálva") and r.get("dontes") == "kihagyva") if not decisions.empty else 0
    n_undecided_kept = sum(1 for _, r in decisions.iterrows() if str(r.get("ok", "")).startswith("reakció nem detektálva") and r.get("dontes") == "bent hagyva") if not decisions.empty else 0
    lines = [f"Kör: {cfg.name}   ·   statisztikai modul v{STATS_ENGINE_VERSION}", "",
             *(plan_note + [""] if plan_note else []),
             *prim_lines,
             "## Adatok",
             "Létra (állatok száma időpontonként): " + ", ".join(f"{t}: {n}" for t, n in n_l.items()),
             "Hotpad (állatok száma időpontonként): " + ", ".join(f"{t}: {n}" for t, n in n_h.items()),
             *([f"Hotpad: {n_undecided} próba kimaradt, mert a reakciót nem találta a program és nem született kézi döntés (az Átnézés oldalon kell végpontot választani)."]
               if n_undecided else []),
             *([f"Hotpad: {n_undecided_kept} döntés nélküli próba kifejezett beállítás miatt eseményként bent maradt (a levétel ideje a latencia)."]
               if n_undecided_kept else []),
             f"Létrafutások összesen: {len(runs)}   ·   csoportok: {', '.join(map(str, _levels(animals, cfg))) if cfg.color else '-'}",
             "", "## Eredmény röviden",
             f"FDR után szignifikáns (q < 0,05): {len(sig)} teszt a(z) {res['p'].notna().sum() if not res.empty else 0} közül."]
    for _, r in sig.iterrows():
        lines.append(f"  • {r['osszehasonlitas']} — {r['mutato']}: p={r['p']:.3f}, q={r['q']:.3f}")
    lines.append(f"Csak korrekció nélkül szignifikáns (p < 0,05, de q ≥ 0,05): {len(nom)}")
    for _, r in nom.head(12).iterrows():
        lines.append(f"  • {r['osszehasonlitas']} — {r['mutato']}: p={r['p']:.3f}, q={r['q']:.3f}")
    lines += ["", "## Módszer",
              "Létra: minden futás egy sor; kevert modell: mutató ~ idő × csoport + (1 | állat). A kérdés: másképp változott-e",
              "a csoport az idő során (idő×csoport kölcsönhatás, likelihood-arány teszt). Időket log-transzformálva (lineáris",
              "kevert modell; ≥ 3 időpontnál időmeredekség is véletlen hatás, ha az adat elbírja, különben dokumentáltan",
              "elhagyva; a hatásméret REML-becslés Wald-CI-vel; kis mintánál az elsődleges mutató p-értéke parametrikus",
              "bootstrap LRT-ből). A hibaszámok negatív binomiális GLMM-mel (log kapcsolat, állat véletlen intercept); ha a",
              "lépésszám ismert, log(lépésszám) az offset, így a modell a hibaarányt vizsgálja. Hatásméret: arányok hányadosa",
              "95%-os CI-vel. Mellette ANCOVA (utó ~ alap + csoport, állatátlagokon) minden alap utáni időpontra: külön FDR-család,",
              "korrigált különbség / arány 95%-os CI-vel. Ha a modell nem illeszthető: állatátlagok változása, Kruskal–Wallis / Spearman.",
              "Hotpad: a 20 s-os pontszám lecenzúrázott adat (20 s elérve, vagy a videó a levétel előtt véget ért), ezért",
              "Kaplan–Meier görbe és log-rank próba (dózisnál trendpróba), nem az értékek átlaga; hatásméret: hazárdhányados 95%-os CI-vel",
              "(Cox). Ismételt expozíciónál idő×csoport Cox-modell időpontonként saját alapkockázattal, állatonkénti klaszter-robusztus SE-vel.",
              "Hotpad: az a próba, amelyben nincs észlelt reakció és kézi döntés sem született, nem kerül a statisztikába (a kizártak száma fent).",
              "Egy időponton belüli hotpad-különbség a kiinduló (0. napi) méréskor még nem kezeléshatás, hanem",
              "a csoportok közti kiinduló eltérés.",
              "Minden p-érték együtt korrigálva (Benjamini–Hochberg FDR → q).",
              "", "## Azonosítási döntések (részletesen: azonositas_dontesek.csv)"]
    for _, r in decisions.head(18).iterrows():
        lines.append(f"  • {r.get('teszt', '')} {r.get('ido', '') if pd.notna(r.get('ido', '')) else ''}: {r['nyers_id']} → {r['dontes']} ({r['ok']})")
    if len(decisions) > 18:
        lines.append(f"  … és még {len(decisions) - 18}")
    lines += ["", "## Validálás",
              f"Vak validációs minta: {len(val)} videó (validacios_pontozolap.csv). A kitöltött lapot a",
              "`--validacio` kapcsolóval visszaadva a program ICC-t és Bland–Altman eltérést számol."]
    slug = re.sub(r"\W+", "_", cfg.name).strip("_")
    with PdfPages(out_dir / f"jelentes_{slug}.pdf") as pdf:
        pdf.savefig(_text_page(f"Összesítő jelentés — {cfg.name}", lines))
        if not res.empty:
            for f in _table_pages(res, "Statisztikai tesztek (zöld: q < 0,05)"):
                pdf.savefig(f)
        for _, f in figs:
            pdf.savefig(f)
    plt.close("all")
    return {"hotpad_undecided_excluded": int(n_undecided), "hotpad_undecided_kept": int(n_undecided_kept),
            "runs": len(runs), "hotpad": len(hp), "primary": cfg.primary, "tests": len(res), "significant_q05": int(len(sig)),
            "nominal_p05": int(len(nom)), "validation_videos": int(len(val)), "decisions": int(len(decisions))}


def evaluate_validation(filled_csv: Path, key_csv: Path, runs_csv: Path, hotpad_csv: Optional[Path] = None) -> pd.DataFrame:
    """Agreement of the manual scores in the filled validation sheet with the program's values."""
    sheet = pd.read_csv(filled_csv, sep=";", encoding="utf-8-sig")
    key = pd.read_csv(key_csv, sep=";", encoding="utf-8-sig", dtype={"Egyed_ID": str})
    d = sheet.merge(key[["Kod", "Egyed_ID", "Ido", "Forras"]], on="Kod", how="left")
    out = []
    runs = pd.read_csv(runs_csv, sep=";", encoding="utf-8-sig", dtype={"Egyed_ID": str})
    rm = runs.groupby(["Egyed_ID", "Ido"], as_index=False)[["Teljes_Athaladasi_Ido_mp", "Mancs_Labhiba_Db", "Megallasok_OsszIdeje_mp"]].mean()
    lad = d[d["Teszt"] == "létra"].merge(rm, on=["Egyed_ID", "Ido"], how="left")
    for manual, auto, label in [("Kezi_Athaladasi_Ido_mp", "Teljes_Athaladasi_Ido_mp", "Áthaladási idő"),
                                ("Kezi_Labhiba_Db", "Mancs_Labhiba_Db", "Lábhibák"),
                                ("Kezi_Megallasok_OsszIdeje_mp", "Megallasok_OsszIdeje_mp", "Megállások ideje")]:
        a = agreement(pd.to_numeric(lad[auto], errors="coerce"), pd.to_numeric(lad[manual], errors="coerce"))
        out.append({"mutato": label, **a})
    if hotpad_csv is not None and Path(hotpad_csv).is_file():
        hp = pd.read_csv(hotpad_csv, sep=";", encoding="utf-8-sig", dtype={"Egyed_ID": str})
        h = d[d["Teszt"] == "hotpad"].merge(hp[["Egyed_ID", "Ido", "Ido_s"]], on=["Egyed_ID", "Ido"], how="left")
        a = agreement(pd.to_numeric(h["Ido_s"], errors="coerce"), pd.to_numeric(h["Kezi_Hotpad_Ido_mp"], errors="coerce"))
        out.append({"mutato": "Hotpad idő", **a})
    return pd.DataFrame(out)

