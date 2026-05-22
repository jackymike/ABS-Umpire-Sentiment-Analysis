#!/usr/bin/env python3
"""
Collect umpire-related Reddit posts and comments from r/baseball for two
time windows (pre- and post-ABS), score with VADER, and write a raw CSV.

Designed for reproducible academic research: plain logic, checkpoints, and
explicit logging when Reddit's pagination cap may truncate results.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

import praw
from praw.models import Comment, Submission
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------------------------------------------------------------------
# Configuration — edit these constants for your run
# ---------------------------------------------------------------------------

PRE_START = datetime(2024, 4, 1, tzinfo=timezone.utc)
PRE_END = datetime(2024, 5, 31, 23, 59, 59, tzinfo=timezone.utc)
POST_START = datetime(2026, 4, 1, tzinfo=timezone.utc)
POST_END = datetime(2026, 5, 31, 23, 59, 59, tzinfo=timezone.utc)

SUBREDDIT = "baseball"

UMP_KEYWORDS = [
    "umpire",
    "umpires",
    "ump",
    "umps",
    "blue",
    "home plate ump",
    "home-plate ump",
    "the ump",
    "robo ump",
    "robot ump",
    "abs",
]

ABS_KEYWORDS = [
    "abs",
    "automated ball strike",
    "robo ump",
    "robot ump",
    "challenge system",
    "hawkeye",
    "hawk-eye",
]

MIN_TEXT_LENGTH = 10
OUTPUT_CSV = "umpire_sentiment.csv"
CHECKPOINT_DIR = "checkpoints/"

# Reddit cloud search returns at most ~1000 submissions per query.
REDDIT_SEARCH_RESULT_CAP = 1000

# Pause between API-heavy steps (seconds). Increase if you hit rate limits.
SLEEP_BETWEEN_SUBMISSIONS = 1.0
SLEEP_BETWEEN_COMMENT_FETCHES = 1.0

SUBMISSIONS_CHECKPOINT = "submissions_checkpoint.json"
COMMENTS_CHECKPOINT = "comments_checkpoint.json"

WindowLabel = Literal["pre", "post"]
ItemType = Literal["submission", "comment"]


# ---------------------------------------------------------------------------
# Keyword matching (word boundaries, case-insensitive)
# ---------------------------------------------------------------------------


def _compile_keyword_pattern(keywords: list[str]) -> re.Pattern[str]:
    """Build a regex that matches any keyword on word boundaries."""
    # Longer phrases first so alternation prefers specific matches in logs.
    ordered = sorted(keywords, key=len, reverse=True)
    parts = [rf"\b{re.escape(kw)}\b" for kw in ordered]
    return re.compile("|".join(parts), re.IGNORECASE)


UMP_PATTERN = _compile_keyword_pattern(UMP_KEYWORDS)
ABS_PATTERN = _compile_keyword_pattern(ABS_KEYWORDS)


def text_matches_umpire(text: str) -> bool:
    return bool(UMP_PATTERN.search(text))


def text_mentions_abs(text: str) -> bool:
    return bool(ABS_PATTERN.search(text))


def is_analyzable_body(body: str) -> bool:
    """Drop deleted/removed placeholders and very short text."""
    stripped = body.strip()
    if stripped in ("[deleted]", "[removed]"):
        return False
    return len(stripped) >= MIN_TEXT_LENGTH


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


@dataclass
class SubmissionsCheckpoint:
    """
    Per-window submission state.

    all_submission_ids: every post returned for the date window (used to pull
        comments on each submission, not only umpire-matched posts).
    records: umpire-filtered submissions only (written to the final CSV).
    """

    all_submission_ids: dict[str, list[str]] = field(
        default_factory=lambda: {"pre": [], "post": []}
    )
    records: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {"pre": [], "post": []}
    )
    fetch_complete: dict[str, bool] = field(
        default_factory=lambda: {"pre": False, "post": False}
    )
    hit_cap: dict[str, bool] = field(default_factory=lambda: {"pre": False, "post": False})
    fetched_count: dict[str, int] = field(default_factory=lambda: {"pre": 0, "post": 0})


@dataclass
class CommentsCheckpoint:
    """Comment records and which submission IDs already had comments pulled."""

    records: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {"pre": [], "post": []}
    )
    processed_submission_ids: dict[str, list[str]] = field(
        default_factory=lambda: {"pre": [], "post": []}
    )


def _checkpoint_path(filename: str) -> Path:
    path = Path(CHECKPOINT_DIR)
    path.mkdir(parents=True, exist_ok=True)
    return path / filename


def load_submissions_checkpoint() -> SubmissionsCheckpoint:
    path = _checkpoint_path(SUBMISSIONS_CHECKPOINT)
    if not path.exists():
        return SubmissionsCheckpoint()
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return SubmissionsCheckpoint(
        all_submission_ids=data.get("all_submission_ids", {"pre": [], "post": []}),
        records=data.get("records", {"pre": [], "post": []}),
        fetch_complete=data.get("fetch_complete", {"pre": False, "post": False}),
        hit_cap=data.get("hit_cap", {"pre": False, "post": False}),
        fetched_count=data.get("fetched_count", {"pre": 0, "post": 0}),
    )


def save_submissions_checkpoint(cp: SubmissionsCheckpoint) -> None:
    path = _checkpoint_path(SUBMISSIONS_CHECKPOINT)
    payload = {
        "all_submission_ids": cp.all_submission_ids,
        "records": cp.records,
        "fetch_complete": cp.fetch_complete,
        "hit_cap": cp.hit_cap,
        "fetched_count": cp.fetched_count,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_comments_checkpoint() -> CommentsCheckpoint:
    path = _checkpoint_path(COMMENTS_CHECKPOINT)
    if not path.exists():
        return CommentsCheckpoint()
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return CommentsCheckpoint(
        records=data.get("records", {"pre": [], "post": []}),
        processed_submission_ids=data.get(
            "processed_submission_ids", {"pre": [], "post": []}
        ),
    )


def save_comments_checkpoint(cp: CommentsCheckpoint) -> None:
    path = _checkpoint_path(COMMENTS_CHECKPOINT)
    payload = {
        "records": cp.records,
        "processed_submission_ids": cp.processed_submission_ids,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


# ---------------------------------------------------------------------------
# Reddit client
# ---------------------------------------------------------------------------


def make_reddit_client() -> praw.Reddit:
    """Authenticate via environment variables (never hardcode secrets)."""
    client_id = os.environ.get("REDDIT_CLIENT_ID")
    client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
    user_agent = os.environ.get("REDDIT_USER_AGENT")
    missing = [
        name
        for name, val in [
            ("REDDIT_CLIENT_ID", client_id),
            ("REDDIT_CLIENT_SECRET", client_secret),
            ("REDDIT_USER_AGENT", user_agent),
        ]
        if not val
    ]
    if missing:
        print(
            "ERROR: Set these environment variables before running:\n"
            "  REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT\n"
            f"  Missing: {', '.join(missing)}",
            file=sys.stderr,
        )
        sys.exit(1)
    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


# ---------------------------------------------------------------------------
# Fetch submissions for a date window
# ---------------------------------------------------------------------------


def iter_submissions_in_window(
    subreddit: praw.models.Subreddit,
    start: datetime,
    end: datetime,
) -> Iterator[Submission]:
    """
    Yield submissions whose created_utc falls in [start, end].

    Uses Reddit cloud-search timestamp syntax. Results are capped at roughly
    1000 per query; callers must detect and report that.
    """
    start_ts = int(start.timestamp())
    end_ts = int(end.timestamp())
    query = f"timestamp:{start_ts}..{end_ts}"
    return subreddit.search(
        query,
        sort="new",
        syntax="cloudsearch",
        limit=None,
    )


def submission_body_text(submission: Submission) -> str:
    """Full text for a post: title plus selftext when present."""
    title = submission.title or ""
    selftext = submission.selftext or ""
    if selftext.strip():
        return f"{title}\n{selftext}"
    return title


def submission_to_record(
    submission: Submission,
    window: WindowLabel,
) -> dict[str, Any] | None:
    body = submission_body_text(submission)
    if not is_analyzable_body(body):
        return None
    if not text_matches_umpire(body):
        return None
    return {
        "window": window,
        "type": "submission",
        "mentions_abs": text_mentions_abs(body),
        "created_utc": submission.created_utc,
        "score": submission.score,
        "id": submission.id,
        "permalink": f"https://www.reddit.com{submission.permalink}",
        "body": body,
    }


def fetch_submissions_for_window(
    reddit: praw.Reddit,
    window: WindowLabel,
    start: datetime,
    end: datetime,
    cp: SubmissionsCheckpoint,
) -> None:
    if cp.fetch_complete.get(window):
        print(f"[{window}] Submissions already fetched (checkpoint). Skipping.")
        return

    subreddit = reddit.subreddit(SUBREDDIT)
    print(f"[{window}] Fetching submissions from {start.date()} to {end.date()} ...")

    count_all = 0
    count_kept = 0
    for submission in iter_submissions_in_window(subreddit, start, end):
        count_all += 1
        cp.all_submission_ids.setdefault(window, []).append(submission.id)
        record = submission_to_record(submission, window)
        if record is not None:
            cp.records[window].append(record)
            count_kept += 1

        # Persist periodically so a crash does not lose progress.
        if count_all % 50 == 0:
            cp.fetched_count[window] = count_all
            save_submissions_checkpoint(cp)
            print(f"  ... scanned {count_all} submissions, kept {count_kept} so far")

        if count_all >= REDDIT_SEARCH_RESULT_CAP:
            cp.hit_cap[window] = True
            print(
                f"\nWARNING [{window}]: Reached Reddit's ~{REDDIT_SEARCH_RESULT_CAP} "
                "submission cap for this query. Older submissions in the window "
                "may be missing. See README for mitigation options.\n"
            )
            break

        time.sleep(0.05)  # light throttle inside the listing loop

    cp.fetched_count[window] = count_all
    cp.fetch_complete[window] = True
    save_submissions_checkpoint(cp)
    print(
        f"[{window}] Submissions done: scanned {count_all}, "
        f"kept {len(cp.records[window])} umpire-related."
    )
    if cp.hit_cap[window]:
        print(f"[{window}] CAP WARNING recorded in checkpoint (hit_cap=true).")


# ---------------------------------------------------------------------------
# Fetch top-level comments for kept submissions
# ---------------------------------------------------------------------------


def comment_to_record(comment: Comment, window: WindowLabel) -> dict[str, Any] | None:
    body = comment.body or ""
    if not is_analyzable_body(body):
        return None
    if not text_matches_umpire(body):
        return None
    return {
        "window": window,
        "type": "comment",
        "mentions_abs": text_mentions_abs(body),
        "created_utc": comment.created_utc,
        "score": comment.score,
        "id": comment.id,
        "permalink": f"https://www.reddit.com{comment.permalink}",
        "body": body,
    }


def fetch_comments_for_window(
    reddit: praw.Reddit,
    window: WindowLabel,
    cp_sub: SubmissionsCheckpoint,
    cp_com: CommentsCheckpoint,
) -> None:
    # Comments are pulled for every submission in the window, then filtered.
    submission_ids = cp_sub.all_submission_ids.get(window, [])
    if not submission_ids:
        print(f"[{window}] No submissions in checkpoint; skipping comments.")
        return

    processed = set(cp_com.processed_submission_ids.get(window, []))
    subreddit = reddit.subreddit(SUBREDDIT)
    total = len(submission_ids)
    print(
        f"[{window}] Fetching top-level comments for {total} submissions "
        "(entire window; umpire filter applied afterward) ..."
    )

    for idx, sub_id in enumerate(submission_ids, start=1):
        if sub_id in processed:
            continue

        submission = subreddit.submission(sub_id)
        submission.comment_sort = "top"
        submission.comments.replace_more(limit=0)

        for comment in submission.comments:
            if not isinstance(comment, Comment):
                continue
            # Top-level only: parent is the submission (t3_...).
            if not comment.is_root:
                continue
            record = comment_to_record(comment, window)
            if record is not None:
                cp_com.records[window].append(record)

        cp_com.processed_submission_ids.setdefault(window, []).append(sub_id)
        save_comments_checkpoint(cp_com)

        if idx % 10 == 0 or idx == total:
            print(
                f"  ... {idx}/{total} submissions processed "
                f"({len(cp_com.records[window])} comments kept so far)"
            )

        time.sleep(SLEEP_BETWEEN_COMMENT_FETCHES)


# ---------------------------------------------------------------------------
# VADER scoring and CSV export
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "window",
    "type",
    "mentions_abs",
    "created_utc",
    "score",
    "id",
    "permalink",
    "body",
    "neg",
    "neu",
    "pos",
    "compound",
]


def score_with_vader(
    analyzer: SentimentIntensityAnalyzer,
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add VADER scores in place; text is not modified."""
    for item in items:
        scores = analyzer.polarity_scores(item["body"])
        item["neg"] = scores["neg"]
        item["neu"] = scores["neu"]
        item["pos"] = scores["pos"]
        item["compound"] = scores["compound"]
    return items


def merge_checkpoint_records(
    cp_sub: SubmissionsCheckpoint,
    cp_com: CommentsCheckpoint,
) -> list[dict[str, Any]]:
    all_items: list[dict[str, Any]] = []
    for window in ("pre", "post"):
        all_items.extend(cp_sub.records.get(window, []))
        all_items.extend(cp_com.records.get(window, []))
    return all_items


def write_csv(items: list[dict[str, Any]], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for item in items:
            row = dict(item)
            row["created_utc"] = int(row["created_utc"])
            row["mentions_abs"] = bool(row["mentions_abs"])
            writer.writerow(row)
    print(f"Wrote {len(items)} rows to {path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    reddit = make_reddit_client()
    analyzer = SentimentIntensityAnalyzer()

    cp_sub = load_submissions_checkpoint()
    cp_com = load_comments_checkpoint()

    windows: list[tuple[WindowLabel, datetime, datetime]] = [
        ("pre", PRE_START, PRE_END),
        ("post", POST_START, POST_END),
    ]

    # Phase 1: submissions (checkpointed per window)
    for window, start, end in windows:
        fetch_submissions_for_window(reddit, window, start, end, cp_sub)

    # Phase 2: top-level comments on kept submissions (checkpointed per post)
    for window, _start, _end in windows:
        fetch_comments_for_window(reddit, window, cp_sub, cp_com)

    # Phase 3: merge, score, write raw CSV (no filtering by sentiment)
    all_items = merge_checkpoint_records(cp_sub, cp_com)
    print(f"\nTotal items before VADER: {len(all_items)}")
    score_with_vader(analyzer, all_items)
    write_csv(all_items, OUTPUT_CSV)

    # Explicit cap reminder in stdout
    for window in ("pre", "post"):
        if cp_sub.hit_cap.get(window):
            print(
                f"REMINDER: [{window}] submission fetch may be incomplete "
                f"(hit ~{REDDIT_SEARCH_RESULT_CAP} result cap)."
            )


if __name__ == "__main__":
    main()
