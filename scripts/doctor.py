"""Check Python, packages, files, data, model and secrets. Secret values are never printed.

Run:  python scripts/doctor.py     (exit status 1 only if something blocks the app)
"""
from __future__ import annotations

import importlib.metadata as md
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REQUIRED = ["app.py", "core/config.py", "core/data.py", "core/model.py", "pages/1_Simulator.py",
            ".streamlit/config.toml", "requirements.txt"]
OPTIONAL = ["data/BTC_USD.csv", "data/ETH_USD.csv", "data/GOOG.csv", "data/GOOGL.csv", "model/model.pkl"]


def report(status: str, text: str) -> None:
    print(f"[{status:4s}] {text}")


def main() -> int:
    failures = 0
    ok = sys.version_info >= (3, 12)
    report("OK" if ok else "FAIL", f"Python {sys.version.split()[0]} (3.12+ needed by the pinned packages)")
    failures += not ok

    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"([A-Za-z0-9_.-]+)==([\w.]+)", line)
        if not match:
            continue
        name, wanted = match.groups()
        try:
            have = md.version(name)
            report("OK" if have == wanted else "WARN", f"{name} {have}" + ("" if have == wanted else f" (pinned {wanted})"))
        except md.PackageNotFoundError:
            report("FAIL", f"{name} is not installed")
            failures += 1

    for rel in REQUIRED:
        if not (ROOT / rel).exists():
            report("FAIL", f"missing {rel}")
            failures += 1
    for rel in OPTIONAL:
        report("OK" if (ROOT / rel).exists() else "WARN", rel + ("" if (ROOT / rel).exists() else " absent (app falls back)"))

    try:
        from core import config, model

        bundle, source = model.load_bundle()
        report("OK", f"model: {source}")
        report("OK", model.describe(bundle))
        for key in [*config.PROVIDER_KEYS.values(), "OPENROUTER_API_KEY", "NVIDIA_NIM_API_KEY",
                    "GMAIL_ADDRESS", "GMAIL_APP_PASSWORD"]:
            report("OK" if config.has(key) else "info", f"{key}: {'set' if config.has(key) else 'not set (optional)'}")
    except Exception as exc:
        report("FAIL", f"core import failed: {type(exc).__name__}: {exc}")
        failures += 1

    print("\nHealthy." if not failures else f"\n{failures} blocking problem(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
