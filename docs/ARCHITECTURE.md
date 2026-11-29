# Architecture

    pages/*.py, app.py          presentation
            |
    core/ui.py, core/theme.py   charts, assistant widget, styling
            |
    core/signals.py             posture rules
    core/model.py               risk model: GARCH, regimes, VaR, simulation
    core/research.py            coursework analyses used by the Model lab
            |
    core/data.py                Yahoo -> cache -> bundled -> synthetic; optional providers
    core/chat.py                hosted model or local explainer
    core/mail.py                SMTP or local queue
    core/limits.py              per-session and shared rate limits
    core/config.py              paths, branding, secrets

## Request flow (dashboard)

1. `model.load_bundle()` reads `model/model.pkl`, or the built-in `BASELINE`.
2. `data.load_history()` returns a frame plus `source` and `note` (cached for 5 minutes).
3. `model.analyse()` filters volatility and regime probability.
4. `signals.recommend()` turns them into a posture.
5. The assistant receives `ui.context_for()` as its only numeric context.

## Rules

- Data and provider functions report failures in their return value.
- Secrets are read only through `config.secret()`.
- `model.pkl` is a pickle: load only files you created.

## Offline tooling

`validate.py -> metrics.json -> make_figures.py -> build_report.py / build_infographic.py`
