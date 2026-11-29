"""Build report/Model_Validation_Report.pdf from metrics.json and the figures.

Run:  python scripts/build_report.py   (after validate.py and make_figures.py)
Every number in the PDF is read from metrics.json; pass/fail wording is computed.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import config  # noqa: E402
from scripts.validate import DEFAULT_OUT  # noqa: E402

DEFAULT_PDF = ROOT / "report" / "Model_Validation_Report.pdf"
WIDTH = 17 * cm
ST = getSampleStyleSheet()


def P(text: str, style: str = "BodyText") -> Paragraph:
    return Paragraph(text, ST[style])


def table(rows, widths=None) -> Table:
    small = ST["BodyText"].clone("cell", fontSize=8, leading=10)
    t = Table([[Paragraph(str(c), small) for c in row] for row in rows], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e0e7ff")),
                           ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#c7d2fe")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def figure(path: pathlib.Path, caption: str):
    if not path.exists():
        return P(f"<i>{path.name} missing - run scripts/make_figures.py</i>")
    w, h = ImageReader(str(path)).getSize()
    return KeepTogether([Image(str(path), width=WIDTH, height=WIDTH * h / w), P(f"<i>{caption}</i>"),
                         Spacer(1, 8)])


def verdict(p: float) -> str:
    return "not rejected" if p >= 0.05 else "<b>rejected</b>"


def backtest_table(rows) -> Table:
    body = [["Distribution", "Level", "Violations", "Expected", "Rate", "Kupiec p (coverage)",
             "Christoffersen p (independence)"]]
    for x in rows:
        body.append([x["distribution"], f"{x['confidence']:.0%}", x["violations"], x["expected"],
                     f"{x['rate_pct']:.2f}%", f"{x['kupiec_p']:.3f} {verdict(x['kupiec_p'])}",
                     f"{x['christoffersen_p']:.3f} {verdict(x['christoffersen_p'])}"])
    return table(body, [2.4 * cm, 1.3 * cm, 1.8 * cm, 1.8 * cm, 1.5 * cm, 3.6 * cm, 4.6 * cm])


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.drawString(2 * cm, 1.1 * cm, f"{config.APP_NAME} v{config.VERSION} - educational use only, not financial advice.")
    canvas.drawRightString(19 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()


def story(m: dict, assets: pathlib.Path) -> list:
    d, g, gn, mk, oos = m["data"], m["garch_t"], m["garch_normal"], m["markov"], m["out_of_sample"]
    hi, lo = mk["turbulent"], 1 - mk["turbulent"]
    best = min(oos["losses"], key=lambda x: x["qlike"])["forecast"]
    out = [P(f"{config.APP_NAME}: Model Validation Report", "Title"),
           P(f"{config.COURSE}<br/>Developer: {config.DEV_NAME}. Team: {', '.join(config.TEAM)}.<br/>"
             f"Metrics generated {m['generated_at']}."),
           P("1. Data", "Heading1"),
           P(f"{d['n_obs']:,} daily percent returns, {d['window'][0]} to {d['window'][1]}. Mean {d['mean_pct']:.3f}%, "
             f"standard deviation {d['std_pct']:.2f}%, skewness {d['skew']:.2f}, excess kurtosis {d['excess_kurtosis']:.2f}."),
           P("2. Stationarity", "Heading1"),
           P("ADF tests the null of a unit root; KPSS tests the null of stationarity. KPSS p-values are bounded to 0.01 - 0.10."),
           table([["Series", "ADF stat", "ADF p", "KPSS stat", "KPSS p"]] +
                 [[u["series"], f"{u['adf_stat']:.2f}", f"{u['adf_p']:.4f}", f"{u['kpss_stat']:.2f}", f"{u['kpss_p']:.2f}"]
                  for u in m["unit_roots"]]),
           P("3. GARCH(1,1) estimation", "Heading1"),
           table([["Specification", "mu", "omega", "alpha", "beta", "nu", "AIC", "BIC"]] +
                 [[s["spec"], f"{s['mu']:.4f}", f"{s['omega']:.4f}", f"{s['alpha']:.4f}", f"{s['beta']:.4f}",
                   f"{s['nu']:.2f}" if s["nu"] else "-", f"{s['aic']:.1f}", f"{s['bic']:.1f}"] for s in (g, gn)]),
           Spacer(1, 6),
           P(f"Persistence alpha + beta = {g['persistence']:.4f}" +
             (" - on the optimiser boundary, so long-horizon forecasts are indicative only." if g["at_boundary"] else ".")),
           P(f"Ljung-Box (10 lags) p-values: standardised residuals {m['ljung_box_p_lag10']['residuals']:.3f} "
             f"(no autocorrelation {verdict(m['ljung_box_p_lag10']['residuals'])}), squared residuals "
             f"{m['ljung_box_p_lag10']['squared_residuals']:.3f} "
             f"(no remaining ARCH effect {verdict(m['ljung_box_p_lag10']['squared_residuals'])})."),
           figure(assets / "fig1_price_vol.png", "Figure 1. Price and conditional volatility."),
           figure(assets / "fig2_residuals.png", "Figure 2. Residual distribution and Q-Q plot."),
           P("4. Value-at-Risk backtest (in sample)", "Heading1"), backtest_table(m["backtest_in_sample"]),
           Spacer(1, 6), figure(assets / "fig3_var.png", "Figure 3. Returns against the VaR bounds."),
           P("5. Out-of-sample test", "Heading1"),
           P(f"Parameters estimated on the first {oos['train_n']:,} observations and frozen for the remaining "
             f"{oos['test_n']:,} ({oos['test_window'][0]} to {oos['test_window'][1]})."),
           backtest_table(oos["backtest"]), Spacer(1, 6),
           table([["Variance forecast", "QLIKE (lower is better)", "MSE"]] +
                 [[x["forecast"], f"{x['qlike']:.4f}", f"{x['mse']:.1f}"] for x in oos["losses"]]),
           P(f"Lowest QLIKE on this test window: <b>{best}</b>."),
           figure(assets / "fig4_oos.png", "Figure 4. Out-of-sample forecasts."),
           P("6. Regime model", "Heading1"),
           table([["State", "Mean %/day", "Sigma %/day", "Expected duration (days)"]] +
                 [[name, f"{mk['mu'][i]:.3f}", f"{mk['sigma2'][i] ** 0.5:.2f}", f"{mk['expected_duration'][i]:.1f}"]
                  for name, i in (("Calm", lo), ("Turbulent", hi))]),
           P(f"Turbulent on {m['regime']['turbulent_share_pct']:.1f}% of days with {m['regime']['switches']} state "
             "switches. Short durations mean the states behave like a fat-tail mixture, not structural regimes."),
           figure(assets / "fig5_regime.png", "Figure 5. Filtered regime probability."),
           P("7. Limitations", "Heading1"),
           P("The model forecasts risk, not direction. It was fitted on one asset and one sample; applying it to other "
             "markets is an untested transfer. The regime model assumes Gaussian states. A test that is not rejected "
             "does not prove the model correct.")]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--metrics", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_PDF)
    args = ap.parse_args(argv)
    if not args.metrics.exists():
        raise SystemExit("metrics.json not found - run: python scripts/validate.py")
    m = json.loads(args.metrics.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(args.out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                            title=f"{config.APP_NAME} validation report", author=config.DEV_NAME)
    doc.build(story(m, args.metrics.parent), onFirstPage=_footer, onLaterPages=_footer)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
