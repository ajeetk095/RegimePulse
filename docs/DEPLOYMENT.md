# Deployment

Target: GitHub for the code, Streamlit Community Cloud for the running app. No API key is needed
to deploy.

## 1. Check it locally (recommended)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest -q
streamlit run app.py                 # http://localhost:8501
```

Python **3.12** is the version this project is pinned and tested on.

## 2. Put it on GitHub

The repository `ajeetk095/BTC-Risk-Lab` already holds an older layout. Replace its files on a new
branch, so the old version stays in the history and nothing is lost. Do not just copy the new files
over the old ones: the old `pages/` would show up in the app next to the new pages.

```bash
git clone https://github.com/ajeetk095/BTC-Risk-Lab.git
cd BTC-Risk-Lab
git checkout -b release-3.1
git rm -r -q .                       # removes the old tracked files on this branch only
cp -a /path/to/unzipped/btc-risk-lab/. .
git add -A
git status                           # read the list before committing
git commit -m "BTC Risk Lab 3.1.0"
git push -u origin release-3.1
```

Windows PowerShell: replace the `cp` line with
`Copy-Item -Path C:\path\to\btc-risk-lab\* -Destination . -Recurse -Force`.

Check that these hidden items arrived: `.streamlit/`, `.github/`, `.gitignore`, `.python-version`.
`git status` must **not** list `.streamlit/secrets.toml`, `.env` or `data/inbox.jsonl`.

Then open a pull request from `release-3.1` into `main`. CI runs on the pull request. Merge it once
the checks pass.

### Recommended repository settings

| Setting (GitHub → Settings) | Value |
|---|---|
| Branch protection / ruleset for `main` | Require a pull request and the CI checks |
| Code security → Private vulnerability reporting | On (`SECURITY.md` relies on it) |
| Code security → Secret scanning and push protection | On |
| Code security → Dependabot alerts | On |

## 3. Deploy on Streamlit Community Cloud

1. Sign in at <https://share.streamlit.io> with GitHub and allow access to the repository.
2. Click **Create app**, then **Yup, I have an app**.
3. Repository `ajeetk095/BTC-Risk-Lab`, branch `main`, main file path `app.py`. Choose a URL.
4. Open **Advanced settings**. Select **Python 3.12**. Paste your secrets, if any, in TOML form
   (start from `.streamlit/secrets.toml.example` and delete the lines you leave empty).
5. Click **Deploy**.

The Python version cannot be changed afterwards. To change it, delete the app and deploy it again.

Community Cloud installs `requirements.txt`. The development packages in `requirements-dev.txt`
are not installed.

### Secrets worth setting

| Secrets | Effect |
|---|---|
| none | Everything works; the assistant uses the built-in explainer |
| `OPENROUTER_API_KEY` or `NVIDIA_NIM_API_KEY` | Hosted AI answers |
| `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD`, `CONTACT_TO` | Contact messages are emailed to you |
| `CHAT_HOURLY_LIMIT`, `CONTACT_HOURLY_LIMIT` | Cap on what visitors can spend (defaults 100 and 20) |

Leave `SHOW_INBOX` unset on a public app: it would show visitors' names and messages to anyone.

## 4. After the first deploy

- [ ] Every page in the sidebar opens.
- [ ] The Dashboard says whether data is live. Yahoo Finance sometimes refuses cloud servers; the
      app then shows cached or committed data and says so.
- [ ] Each Model lab button returns results.
- [ ] If you added an AI key, an assistant reply is labelled with the provider name.
- [ ] If you added Gmail secrets, a test message from the Contact page reaches you. Without them,
      messages are written to the server's temporary disk and can be lost, so do not rely on that.
- [ ] Add the app URL to the repository description and the README.

## 5. Running it

- **Updates:** merging into `main` redeploys the app. A change to `requirements.txt` reinstalls
  the packages and takes longer.
- **Sleep:** an app without traffic for 12 hours sleeps until a visitor wakes it.
- **Logs and reboot:** open the app, then **Manage app** in the lower-right corner.
- **Rollback:** revert the merge commit on GitHub (`git revert`), and the app redeploys.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Dependency installation fails | Wrong Python version. Delete the app and deploy with 3.12 |
| `ModuleNotFoundError: core` | Main file path is not `app.py` at the repository root |
| Old emoji-named pages appear | The old `pages/` files are still in the branch. Remove them |
| "Not live right now" banner | Yahoo Finance refused or timed out. The data shown is labelled with its date |
| Assistant says the provider is unavailable | Check the key, or set the model name to one your account offers |
| Generic error message on a page | Read the traceback in **Manage app** logs |

## Docker (alternative)

```bash
docker build -t btc-risk-lab:3.1.0 .
docker run --rm -p 8501:8501 btc-risk-lab:3.1.0
# with secrets: make docker-run   (requires .streamlit/secrets.toml)
# or:           docker compose up --build   (reads an optional .env)
```

Put a TLS-terminating proxy in front of the container for any public use.

## What this deployment does not provide

No authentication, database, persistent storage, uptime guarantee or monitoring beyond the logs.
Add them before using the app for anything beyond demonstration and research.
