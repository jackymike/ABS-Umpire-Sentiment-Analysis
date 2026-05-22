# ABS Umpire Sentiment Analysis (r/baseball)

Reddit data collection and VADER sentiment scoring for umpire-related posts and
comments in r/baseball, comparing a pre-ABS window (April–May 2024) with a
post-ABS window (April–May 2026). Intended as a reproducible, citable
research artifact.

## Requirements

- Python 3.10+
- Reddit API credentials (free “script” app)
- Packages in `requirements.txt`

## Reddit API credentials

1. Log in to Reddit and open [https://www.reddit.com/prefs/apps](https://www.reddit.com/prefs/apps).
2. Click **create another app…** (or **create app**).
3. Choose **script** (personal use; runs from your machine).
4. Set **redirect uri** to `http://localhost:8080` (required but unused for script apps).
5. After creating the app, note:
   - **client id** — the short string under the app name (e.g. `abc123xyz`)
   - **client secret** — labeled “secret”

## Environment variables

Export these in your shell before running the collector (do not commit them):

```bash
export REDDIT_CLIENT_ID="your_client_id"
export REDDIT_CLIENT_SECRET="your_client_secret"
export REDDIT_USER_AGENT="abs-umpire-sentiment/1.0 by u/your_reddit_username"
```

Reddit expects a descriptive `user_agent` string that includes your Reddit username.

## Setup

```bash
cd /path/to/ABS-Umpire-Sentiment-Analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run order

**1. Collect data** (slow; uses checkpoints):

```bash
python collect_umpire_sentiment.py
```

Outputs:

- `checkpoints/submissions_checkpoint.json` — all submission IDs per window + umpire-matched posts
- `checkpoints/comments_checkpoint.json` — umpire-matched top-level comments
- `umpire_sentiment.csv` — raw one-row-per-item dataset with VADER scores

If the collector stops mid-run, run the same command again. Completed windows
and already-processed submission IDs are skipped using the checkpoint files.

**2. Summarize and test**:

```bash
python analyze_umpire_sentiment.py
```

Prints descriptive statistics and Mann-Whitney U results to stdout, and saves
`compound_score_distributions.png`.

## Expected runtime and data volume

| Phase | Rough duration | Notes |
|--------|----------------|--------|
| Submissions (×2 windows) | Minutes per window | One listing query per window; capped at ~1000 posts per window |
| Comments (×2 windows) | **Hours** per window | One API round-trip per submission; default 1 s sleep between posts |
| VADER + CSV | Seconds | Local only |

**Volume (order of magnitude):**

- Up to **~1000 submissions per window** (Reddit search cap), not necessarily all of April–May if the subreddit exceeded that volume.
- **Thousands of top-level comments** scanned; retained rows depend on how often umpire language appears (often hundreds, not tens of thousands).
- Final CSV size typically **hundreds of KB to a few MB** depending on text length.

Adjust `SLEEP_BETWEEN_COMMENT_FETCHES` in `collect_umpire_sentiment.py` if you hit rate limits (increase) or want a faster run at the risk of errors (decrease).

## Known limitation: submission pagination cap

Reddit cloud search returns at most **~1000 submissions per query**. For busy
periods on r/baseball, April–May may contain more than 1000 posts. The
collector:

- Stops listing when the cap is hit
- Sets `hit_cap: true` for that window in the checkpoint
- Prints an explicit **WARNING** to stdout

**If you hit the cap:**

1. Document the limitation in your methods section (truncation toward *newer* posts within the window when using `sort=new`).
2. Consider narrowing the window (e.g. weekly runs merged afterward), or complementary pulls (e.g. additional keyword queries) — any change should be pre-registered or clearly reported as robustness, not ad hoc fishing.
3. Do not treat the sample as exhaustive census of r/baseball for that period.

Comment collection only covers submissions that were successfully listed, so
the cap affects both posts and comments.

## Configuration

Edit constants at the top of `collect_umpire_sentiment.py`:

- Date windows (`PRE_START`, `PRE_END`, `POST_START`, `POST_END`)
- `UMP_KEYWORDS`, `ABS_KEYWORDS`
- `MIN_TEXT_LENGTH`, `OUTPUT_CSV`, `CHECKPOINT_DIR`
- Sleep intervals between requests

## Methodology notes (implemented in code)

- Word-boundary keyword matching (case-insensitive); `"umps"` matches, `"trumps"` does not.
- Items mentioning `"abs"` in the umpire keyword list are **retained** and tagged with `mentions_abs`.
- No sentiment-based filtering before writing the CSV.
- No text normalization beyond excluding `[deleted]` / `[removed]` and very short bodies.
- VADER only (`vaderSentiment`); no LLM scoring.

## Files

| File | Purpose |
|------|---------|
| `collect_umpire_sentiment.py` | PRAW collection, filtering, VADER, CSV |
| `analyze_umpire_sentiment.py` | Descriptives, Mann-Whitney U, histogram |
| `requirements.txt` | Python dependencies |
| `umpire_sentiment.csv` | Raw cited dataset (generated) |
| `checkpoints/` | Resumable intermediate state (generated) |

## Citation

When citing the pipeline, specify Python version, package versions (`pip freeze`),
collection dates, keyword lists, and whether the submission cap was hit for either
window (see checkpoint `hit_cap` or collector stdout).
