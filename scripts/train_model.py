"""Re-estimate the model, compare it with the shipped parameters, write model/model.pkl.

Run:  python scripts/train_model.py            # writes only if it matches the baseline
      python scripts/train_model.py --force    # write even if the parameters differ
      python scripts/train_model.py --check    # compare only, write nothing
"""
from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import sys
import warnings

import joblib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import model  # noqa: E402
from scripts.validate import DEFAULT_DATA, load_prices  # noqa: E402

OUT = ROOT / "model" / "model.pkl"
TOLERANCE = 0.02


def build(prices) -> dict:
    r = model.to_percent_returns(prices)
    garch = model.refit_garch(r, "t")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        markov = model.refit_markov(r)
    v0 = float(r.var())
    var, _ = model.garch_filter(r.values, garch["mu"], garch["omega"], garch["alpha"], garch["beta"], v0)
    vols = np.quantile(np.sqrt(var), np.linspace(0, 1, 21))
    bundle = model.bundle_from(garch, markov, v0, [round(float(x), 4) for x in vols])
    bundle.update(name=model.BASELINE["name"], trained_on="daily percent returns",
                  trained_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"))
    return bundle


def gaps(bundle: dict) -> dict:
    """Absolute difference from the built-in baseline, parameter by parameter."""
    g, b = bundle["garch"], model.BASELINE
    out = {k: abs(g[k] - b["garch"][k]) for k in ("mu", "omega", "alpha", "beta", "nu")}
    out["transition_matrix"] = float(np.max(np.abs(np.array(bundle["markov"]["P"]) - np.array(b["markov"]["P"]))))
    out["regime_variance_rel"] = float(np.max(np.abs(
        np.array(bundle["markov"]["sigma2"]) / np.array(b["markov"]["sigma2"]) - 1)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    bundle = build(load_prices(args.data))
    diff = gaps(bundle)
    for k, v in diff.items():
        print(f"  {k:22s} gap {v:.6f}")
    matches = max(diff.values()) <= TOLERANCE
    print("matches the baseline" if matches else f"DIFFERS from the baseline by more than {TOLERANCE}")
    if args.check:
        return 0 if matches else 1
    if not matches and not args.force:
        print("model.pkl left unchanged (use --force to overwrite)")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out, compress=3)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
