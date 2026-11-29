# Security policy

## Reporting a problem

Please report vulnerabilities privately through the **Security → Report a vulnerability** tab on
this repository. Do not open a public issue. Include the steps to reproduce. This is a
volunteer-maintained educational project, so no response time is guaranteed.

Only the latest version on `main` receives fixes.

## What the app does to protect a public deployment

- Secrets are read from Streamlit secrets or environment variables and are git-ignored.
- Visitors see what failed and the error type; messages and tracebacks stay in the server log.
- Configured API keys are removed from provider error messages.
- Hosted AI replies and contact messages are rate limited, per session and for all visitors.
- Provider test calls are cached for one hour.
- Stored contact messages are not displayed unless the owner sets `SHOW_INBOX`.

## Limits

- There is no user authentication. Anyone with the URL can use the app.
- Rate limits are held in memory and reset when the app restarts.
- The shared limits cap spending but are not fairness controls: one visitor who keeps reloading
  can use up an hour's allowance for everyone.
- Questions typed into the assistant are sent to the configured AI provider, together with the
  numbers shown on the page.
- `model/model.pkl` is a Python pickle. Only load a model file you created yourself.
