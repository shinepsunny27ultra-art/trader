"""Weekly self-improvement: retrain the ranker, re-validate it, promote only on evidence.

    python scripts/learn.py                      # full cycle (~25 min, ~8 GB RAM)
    python scripts/learn.py --push               # and send the verdict to the phone
    python scripts/learn.py --if-needed --push   # the timer: Saturdays, on a drift alarm,
                                                 # or if no review has ever run

Steps: refresh the NSE/F&O/global data, rebuild the point-in-time history,
walk-forward the ranker over the last two years (quarterly refits), compare its
out-of-sample book with the gap rule's, fit a challenger on everything, and
promote it only if it beat the rule with t >= 2.  The verdict and the evidence
are written to data/models/weekly_report.json for the app.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nse_intraday_ai import pipeline as P  # noqa: E402


def wait_for_todays_list(now=None, *, deadline: str = "08:30", poll: float = 30.0, sleep=None) -> bool:
    """On a trading-day morning, let the 08:15 list go out before a retrain starts.

    The retrain timer is persistent, so a laptop switched on at 08:05 would start
    a 10 GB, ~25-minute retrain right away, competing with the list for CPU and
    memory.  Returns True if it waited for (and saw) today's list.
    """
    import time
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from nse_intraday_ai import gap_reversal as G
    from nse_intraday_ai.nse_calendar import is_trading_day

    ist = ZoneInfo("Asia/Kolkata")
    clock = now or (lambda: datetime.now(ist))
    sleep = sleep or time.sleep
    today = clock().date()
    if not is_trading_day(today) or not "05:00" <= clock().strftime("%H:%M") < deadline:
        return False
    print(f"waiting for today's 08:15 list (until {deadline}) before retraining", flush=True)
    while clock().strftime("%H:%M") < deadline:
        payload = G.read_picks()
        if payload and payload.get("session") == today.isoformat() and payload.get("published_at"):
            return True
        sleep(poll)
    return False


def grade_before_retrain() -> None:
    """Fold every finished, unlearned session into the guard with the outgoing models.

    A challenger is trained on everything through today, and `learn_from` will
    not let a model grade a session it was trained on.  Saturday retrains lost
    nothing; an evening retrain after a session (any weekday, since retrains
    follow the review's age) would drop that day's ranker grade from the paired
    record.  2026-10-27: the day's -108 bps ranker book was nearly lost.
    """
    from nse_intraday_ai import meta as M
    from nse_intraday_ai import ranker as R

    try:
        through = P.previous_session(date.today() + timedelta(days=1))
    except P.DataNotReady:
        try:
            through = P.previous_session(date.today())
        except P.DataNotReady as exc:
            print(f"grading skipped: {exc}")
            return
    state = M.MetaState.load()
    if P.learn_through(through, state, R.load_champion(), open_model=R.load_champion("ranker_open"),
                       log=lambda m: print(m, flush=True)):
        state.save()


def retrain_reasons(today: date, last_review: date | None, alarm: bool) -> list[str]:
    """Why a retrain is due now; empty if it is not.  At most one review a day:
    the timer checks every 2 hours (2026-12-14), so a Saturday or a drift alarm
    must not retrain again once today's review is done."""
    if last_review is None:
        return ["never reviewed"]
    reasons = []
    if today.weekday() == 5 and last_review < today:
        reasons.append("weekly schedule")
    # A Saturday the laptop was off must not skip the week: by 2026-10-27 the
    # champion was 11 days old because no Saturday 19:00 had found it on.
    if (today - last_review).days >= 7:
        reasons.append(f"last review {(today - last_review).days} days ago")
    if alarm and last_review < today:
        reasons.append("drift alarm")
    return reasons


def on_ac_power() -> bool:
    """True on mains power, or on a machine with no battery."""
    supplies = Path("/sys/class/power_supply")
    kinds = {}
    for dev in supplies.glob("*"):
        try:
            kinds[dev] = (dev / "type").read_text().strip()
        except OSError:
            continue
    for dev, kind in kinds.items():
        if kind == "Mains":
            try:
                if (dev / "online").read_text().strip() == "1":
                    return True
            except OSError:
                continue
    return "Battery" not in kinds.values()


def defer_reason(now, on_ac: bool) -> str | None:
    """Why a due retrain should wait, or None.

    2026-12-09: the worn battery (60% of design capacity) ran flat twice; a
    10 GB, 25-minute retrain on battery drains it fastest and is the job most
    likely to be mid-write when the power dies.  And not during market hours,
    when the lists, stop levels and intraday scan need the machine."""
    if not on_ac:
        return "the laptop is on battery (waiting for the charger)"
    from nse_intraday_ai.nse_calendar import is_trading_day
    if is_trading_day(now.date()) and "08:00" <= now.strftime("%H:%M") < "15:45":
        return "the market is open (after the close)"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--no-fetch", action="store_true")
    parser.add_argument("--if-needed", action="store_true",
                        help="only retrain on Saturdays, when the drift alarm is up, or when the "
                             "last review is 7+ days old (the timer runs this every evening)")
    args = parser.parse_args()

    if args.if_needed:
        import json
        from datetime import datetime

        from nse_intraday_ai import meta as M
        from nse_intraday_ai import ranker as R

        review = R.MODELS / "weekly_report.json"
        last = (datetime.fromisoformat(json.loads(review.read_text())["at"]).date()
                if review.exists() else None)
        reasons = retrain_reasons(date.today(), last, M.MetaState.load().alarm)
        if not reasons:
            print("no retrain needed now")
            return
        held = defer_reason(datetime.now(), on_ac_power())
        if held:
            print(f"retrain due ({', '.join(reasons)}) but {held} — the timer checks again in 2 hours")
            return
        print("retraining: " + ", ".join(reasons))

    wait_for_todays_list()
    if not args.no_fetch:
        P.refresh(date.today() - timedelta(days=1), days=30)
    grade_before_retrain()
    report = P.weekly(log=lambda m: print(m, flush=True))
    r, b, o = report["ranker"], report["rule"], report["ranker_open"]
    v, vo = report["vs_rule"], report["open_vs_ranker"]
    verdict = lambda n: "PROMOTED" if report["verdicts"][n]["promoted"] else "kept previous"  # noqa: E731
    body = (f"Walk-forward {report['window'][0]}..{report['window'][1]} (net bps/trade):\n"
            f"rule {b.get('net_bps_per_trade', float('nan')):+.1f} | 08:15 ranker "
            f"{r.get('net_bps_per_trade', float('nan')):+.1f} | 09:09 open ranker "
            f"{o.get('net_bps_per_trade', float('nan')):+.1f}\n"
            f"ranker - rule {v['mean_diff_bps']:+.1f}/day (t {v['t_stat']}): {verdict('ranker')}\n"
            f"open - ranker {vo['mean_diff_bps']:+.1f}/day (t {vo['t_stat']}): {verdict('ranker_open')}")
    print(body)
    from nse_intraday_ai import cloud_sync

    cloud_sync.publish(cloud_sync.state_files(), f"chore(data): weekly model review {date.today()} [skip ci]")
    if args.push:
        from nse_intraday_ai.alerts import send_ntfy
        send_ntfy(body, title="🧠 Weekly model review", priority="default", tags="brain")


if __name__ == "__main__":
    main()
