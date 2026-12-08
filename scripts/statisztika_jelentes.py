"""Group statistics + PDF report of one experimental round (ladder + hotpad results).

Usage
  python scripts/statisztika_jelentes.py "<round folder>/statisztika_config.json" [--out DIR]
  python scripts/statisztika_jelentes.py --validacio KITOLTOTT.csv --eredmenyek DIR

The round folder needs ``allatok.csv`` (Egyed_ID + group columns, optional Bevon=igen/nem) and the
config (time points, result folders / CSVs, comparisons). See docs/STATISZTIKA.md.
Outputs (default: <round folder>/statisztika): statisztika.csv (p + FDR q), tidy tables, figures,
blinded validation sheet and jelentes_<round>.pdf.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stats_engine as se  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kör-összesítő statisztika és PDF-jelentés")
    ap.add_argument("config", nargs="?", help="statisztika_config.json a kör mappájában")
    ap.add_argument("--out", help="kimeneti mappa (alap: <kör>/statisztika)")
    ap.add_argument("--validacio", help="kitöltött validacios_pontozolap.csv")
    ap.add_argument("--eredmenyek", help="a jelentés kimeneti mappája (a validáció kulcsa és táblái itt vannak)")
    args = ap.parse_args(argv)
    warnings.simplefilter("ignore")

    if args.validacio:
        res_dir = Path(args.eredmenyek or Path(args.validacio).parent)
        out = se.evaluate_validation(
            Path(args.validacio),
            res_dir / "validacios_kulcs_NE_NYISD_MEG_pontozas_elott.csv",
            res_dir / "letra_futasok.csv",
            res_dir / "hotpad_allatok.csv",
        )
        out.to_csv(res_dir / "validacio_egyezes.csv", sep=";", index=False, encoding="utf-8-sig")
        print(out.to_string(index=False))
        return 0

    if not args.config:
        ap.error("add meg a statisztika_config.json útvonalát")
    cfg = se.RoundConfig.load(Path(args.config))
    out_dir = Path(args.out) if args.out else cfg.root / "statisztika"
    summary = se.run_round(cfg, out_dir)
    print(f"[{cfg.name}] kész → {out_dir}")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
