"""Fill docs/assets/infographic_template.html with metrics -> docs/assets/infographic.html.

Run:  python scripts/build_infographic.py   (uses metrics.json; computes it if absent)
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import config  # noqa: E402
from scripts.validate import DEFAULT_OUT, compute, load_prices  # noqa: E402

TEMPLATE = ROOT / "docs" / "assets" / "infographic_template.html"
OUTPUT = ROOT / "docs" / "assets" / "infographic.html"


def values(m: dict) -> dict:
    d, g, mk = m["data"], m["garch_t"], m["markov"]
    hi, lo = mk["turbulent"], 1 - mk["turbulent"]
    out = {
        "APP": config.APP_NAME, "VERSION": config.VERSION, "COURSE": config.COURSE, "AUTHOR": config.DEV_NAME,
        "N_OBS": f"{d['n_obs']:,}", "START": d["window"][0], "END": d["window"][1],
        "KURT": f"{d['excess_kurtosis']:.1f}", "MU": f"{g['mu']:.4f}", "OMEGA": f"{g['omega']:.4f}",
        "ALPHA": f"{g['alpha']:.4f}", "BETA": f"{g['beta']:.4f}", "NU": f"{g['nu']:.2f}",
        "PERSIST": f"{g['persistence']:.3f}", "SIGMA": f"{m['next_day']['sigma_pct']:.2f}",
        "VAR95": f"{m['next_day']['var95_pct']:.2f}", "VAR99": f"{m['next_day']['var99_pct']:.2f}",
        "CALM_SIGMA": f"{mk['sigma2'][lo] ** 0.5:.2f}", "TURB_SIGMA": f"{mk['sigma2'][hi] ** 0.5:.2f}",
        "CALM_DUR": f"{mk['expected_duration'][lo]:.1f}", "TURB_DUR": f"{mk['expected_duration'][hi]:.1f}",
        "TURB_SHARE": f"{m['regime']['turbulent_share_pct']:.1f}",
        "TEST_N": f"{m['out_of_sample']['test_n']:,}",
    }
    return {k: html.escape(str(v)) for k, v in out.items()}


def render(template: str, m: dict, assets: pathlib.Path) -> str:
    rows = "".join(
        f"<tr><td>{x['distribution']}</td><td>{x['confidence']:.0%}</td><td>{x['violations']} / {x['expected']}</td>"
        f"<td>{x['kupiec_p']:.3f}</td><td class='{'ok' if x['kupiec_p'] >= 0.05 else 'bad'}'>"
        f"{'not rejected' if x['kupiec_p'] >= 0.05 else 'rejected'}</td></tr>"
        for x in m["out_of_sample"]["backtest"])
    figure = assets / "fig5_regime.png"
    img = (f"<img alt='Filtered regime probability' src='data:image/png;base64,"
           f"{base64.b64encode(figure.read_bytes()).decode()}'>" if figure.exists() else "")
    vals = {**values(m), "BACKTEST_ROWS": rows, "REGIME_FIGURE": img}
    missing = set(re.findall(r"\{\{(\w+)\}\}", template)) - set(vals)
    if missing:
        raise SystemExit(f"template has unknown placeholders: {sorted(missing)}")
    return re.sub(r"\{\{(\w+)\}\}", lambda mt: vals[mt.group(1)], template)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--metrics", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--out", type=pathlib.Path, default=OUTPUT)
    args = ap.parse_args(argv)
    m = (json.loads(args.metrics.read_text(encoding="utf-8")) if args.metrics.exists()
         else compute(load_prices()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(TEMPLATE.read_text(encoding="utf-8"), m, args.metrics.parent), encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
