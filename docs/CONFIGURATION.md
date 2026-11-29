# Configuration

Settings are read from `.streamlit/secrets.toml` first, then environment variables. All are optional.

| Key | Purpose | Default |
|---|---|---|
| `FRED_API_KEY` | Macro series | none |
| `EIA_API_KEY` | Brent spot | none |
| `ALPHAVANTAGE_API_KEY` | Daily equities | none |
| `FMP_API_KEY` | Quotes | none |
| `POLYGON_API_KEY` | Aggregates | none |
| `OILPRICEAPI_API_KEY` | Crude price | none |
| `AI_PROVIDER` | `auto`, `openrouter` or `nvidia` | `auto` |
| `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` | Assistant | see example file |
| `NVIDIA_NIM_API_KEY`, `NVIDIA_NIM_MODEL` | Assistant | see example file |
| `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD` | Contact delivery | none |
| `CONTACT_TO` | Recipient | author's address |
| `SMTP_HOST`, `SMTP_PORT` | Mail server | `smtp.gmail.com`, `465` |
| `SHOW_INBOX` | List stored messages on the Contact page (local use only) | off |
| `CHAT_HOURLY_LIMIT` | Hosted AI replies per hour, all visitors; `0` disables the hosted model | `100` |
| `CONTACT_HOURLY_LIMIT` | Contact messages per hour, all visitors | `20` |

Hosted model names change; if the assistant reports the provider as unavailable, set the model key
to one your account currently offers.

Each browser session is also limited to 10 AI replies and 3 messages per 10 minutes.

Never commit `secrets.toml` or `.env`.

Appearance is set in `.streamlit/config.toml` and `core/theme.py`.
