#!/usr/bin/env python3
"""Weekly summary to the phone, once per trading week (GitHub, after the paper record).

    python scripts/weekly_digest.py [--push] [--week 2026-11-30] [--dry-run]

The week is Monday..Friday of the last completed session.  It is sent once the
week's last trading day is in the paper book (or had no list), and only once:
data/gap_reversal/weekly_digest.json on `main` records the last week sent.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
GAP_BOOK = ROOT / "data" / "gap_reversal" / "paper_book.csv"
GOLD_BOOK = ROOT / "data" / "gold_book" / "paper_book.csv"
DIGEST = ROOT / "data" / "gap_reversal" / "weekly_digest.json"
SOURCE = {"laptop-morning": "laptop", "laptop-evening": "laptop (evening)", "cloud": "cloud"}


def week_of(day: date) -> tuple[date, date]:
    monday = day - timedelta(days=day.weekday())
    return monday, monday + timedelta(days=4)


def trading_days(monday: date, friday: date) -> list[date]:
    from nse_intraday_ai.nse_calendar import is_trading_day
    return [monday + timedelta(days=i) for i in range(5) if is_trading_day(monday + timedelta(days=i))]


def last_completed_session(now: datetime) -> date:
    from nse_intraday_ai.nse_calendar import is_trading_day
    day = now.date() if now.strftime("%H:%M") >= "15:30" else now.date() - timedelta(days=1)
    while not is_trading_day(day):
        day -= timedelta(days=1)
    return day


def summarize(gap: pd.DataFrame, gold: pd.DataFrame | None, monday: date, friday: date,
              days: list[date]) -> tuple[str, str, dict]:
    """(title, body, record) of the week's message."""
    in_week = gap[(gap["session"] >= monday.isoformat()) & (gap["session"] <= friday.isoformat())]
    per_day = in_week.groupby("session")["net"].sum()
    src = in_week.groupby("session")["source"].first() if "source" in in_week else pd.Series(dtype=str)
    lines = []
    for d in days:
        s = d.isoformat()
        if s in per_day.index:
            lines.append(f"{d:%a %d}  ₹{per_day[s]:+,.0f}  ({SOURCE.get(src.get(s, ''), src.get(s, '?'))})")
        else:
            lines.append(f"{d:%a %d}  no tradable list — not traded")
    week_net = float(per_day.sum())
    total = float(gap["net"].sum())
    body = "\n".join(lines)
    body += (f"\nWeek: ₹{week_net:+,.0f} on ₹10 L ({week_net / 1e6 * 100:+.2f}%), "
             f"{int((per_day > 0).sum())}/{len(per_day)} up days")
    body += f"\nGap book since 29 Sep: ₹{total:+,.0f} over {gap['session'].nunique()} sessions"
    gold_week = None
    if gold is not None and not gold.empty:
        g = gold[(gold["session"] >= monday.isoformat()) & (gold["session"] <= friday.isoformat())
                 & (gold["rule"] != "NONE")]
        gold_week = float(g["net"].sum())
        body += (f"\nGold book (paper): ₹{gold_week:+,.0f} this week ({len(g)} trades), "
                 f"₹{gold[gold['rule'] != 'NONE']['net'].sum():+,.0f} since 25 Nov")
    title = f"📊 Week {monday:%d %b} – {friday:%d %b}: ₹{week_net:+,.0f}"
    record = {"week": monday.isoformat(), "net": round(week_net, 2), "sessions": int(len(per_day)),
              "up_days": int((per_day > 0).sum()), "gold_net": None if gold_week is None else round(gold_week, 2),
              "untraded": [d.isoformat() for d in days if d.isoformat() not in per_day.index]}
    return title, body, record


def read_remote_json(path: Path) -> dict | None:
    from nse_intraday_ai import cloud_sync
    raw = cloud_sync.read_remote(path)
    try:
        return json.loads(raw) if raw else None
    except ValueError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--week", help="Monday of the week to summarize (default: the last completed one)")
    ap.add_argument("--dry-run", action="store_true", help="print, send and publish nothing")
    args = ap.parse_args()
    now = datetime.now(IST)
    if args.week:
        monday, friday = week_of(date.fromisoformat(args.week))
    else:
        monday, friday = week_of(last_completed_session(now))
    days = trading_days(monday, friday)
    if not days:
        print(f"{monday}: no trading days")
        return
    gap = pd.read_csv(GAP_BOOK) if GAP_BOOK.exists() else pd.DataFrame(columns=["session", "net"])
    gold = pd.read_csv(GOLD_BOOK) if GOLD_BOOK.exists() else None
    last = days[-1]
    if not args.week:
        if last_completed_session(now) < last:
            print(f"week of {monday}: its last session {last} is not over yet")
            return
        recorded = last.isoformat() in set(gap["session"])
        if not recorded and now < datetime.combine(last + timedelta(days=1), datetime.min.time(), IST) \
                + timedelta(hours=12):
            print(f"week of {monday}: {last} not recorded yet — waiting (sent anyway from noon the next day)")
            return
        sent = (read_remote_json(DIGEST) or {}) if not args.dry_run else {}
        if sent.get("week") == monday.isoformat():
            print(f"week of {monday}: already sent {sent.get('sent_at', '')[:16]}")
            return
    title, body, record = summarize(gap, gold, monday, friday, days)
    print(f"[{title}]\n{body}")
    if args.dry_run:
        return
    record["sent_at"] = now.isoformat(timespec="seconds")
    DIGEST.parent.mkdir(parents=True, exist_ok=True)
    DIGEST.write_text(json.dumps(record, indent=1))
    from nse_intraday_ai import cloud_sync
    rel = DIGEST.resolve().relative_to(ROOT.resolve()).as_posix()

    def not_sent(read) -> bool:
        try:
            cur = json.loads(read(rel) or "{}")
        except ValueError:
            return True
        return cur.get("week") != monday.isoformat()
    ok = cloud_sync.publish([DIGEST], f"chore(data): weekly digest {monday} [skip ci]",
                            force=bool(os.environ.get("GITHUB_ACTIONS")), attempts=3, guard=not_sent)
    if not ok and os.environ.get("GITHUB_ACTIONS"):
        print("already sent (main has this week) — not pushing")
        return
    if args.push:
        from nse_intraday_ai.alerts import send_ntfy
        send_ntfy(body, title=title, priority="default", tags="bar_chart")


if __name__ == "__main__":
    main()
