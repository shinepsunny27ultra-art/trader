"""Cloud fallback (GitHub Actions): timing, stand-aside rules, race safety, schedule.

All times are IST.  A fake clock drives `cmd_cloud_fallback`, so a whole
03:00 → 08:21 morning runs in milliseconds.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
IST = ZoneInfo("Asia/Kolkata")
MON = date(2026, 10, 12)


def _gs():
    spec = importlib.util.spec_from_file_location("gap_script_fb", ROOT / "scripts" / "gap_reversal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Clock:
    def __init__(self, hhmm: str, day: date = MON):
        h, m = map(int, hhmm.split(":"))
        self.now = datetime(day.year, day.month, day.day, h, m, tzinfo=IST)
        self.slept = 0.0

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0
        self.slept += seconds
        self.now += timedelta(seconds=seconds)

    def at(self, hhmm: str) -> datetime:
        h, m = map(int, hhmm.split(":"))
        return self.now.replace(hour=h, minute=m, second=0, microsecond=0)


def _list(publisher: str, at: datetime, session: date = MON) -> dict:
    return {"session": session.isoformat(), "generated_at": at.isoformat(timespec="seconds"),
            "publisher": publisher, "picks": []}


def _args(**kw):
    base = dict(push=True, no_fetch=True, history_days=45, build_at="08:00", deadline="08:20",
                dry_run=False, any_day=False)
    return SimpleNamespace(**{**base, **kw})


@pytest.fixture
def env(monkeypatch):
    """The script with the build, the calendar and the phone faked; records what happened."""
    gs = _gs()
    G = gs.G
    rec = SimpleNamespace(built=[], published=[], pushed=[], remote=lambda now: None)
    picks = [G.Pick(rank=i, symbol=f"S{i}.NS", side="SHORT", gap_prev_pct=3.0, prev_close=100.0, atr=2.0,
                    stop_distance=1.5, quantity=1000, position_value=1e5, turnover_cr=50.0, reserve=i > 8)
             for i in range(1, 11)]

    def fake_publish_list(target, fetch, history_days):
        rec.built.append(rec.clock())
        rec.clock.sleep(95)                         # a fresh runner: 45 days of NSE files, ~1.5 min
        return target, target - timedelta(days=3), picks, {"ranked_by": "rule"}

    monkeypatch.setattr(gs, "_publish", fake_publish_list)
    monkeypatch.setattr(gs, "push", lambda title, body, enabled, priority="high":
                        rec.pushed.append((rec.clock(), title, enabled)))
    import nse_intraday_ai.nse_calendar as cal
    monkeypatch.setattr(cal, "is_trading_day", lambda d: d.weekday() < 5 and d != date(2026, 10, 20))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    def run(start: str, day: date = MON, ok: bool = True, **kw):
        rec.clock = Clock(start, day)
        return gs.cmd_cloud_fallback(
            _args(**kw), clock=rec.clock, sleep=rec.clock.sleep, remote=lambda: rec.remote(rec.clock()),
            publish=lambda msg: (rec.published.append((rec.clock(), msg)) or ok))

    rec.run, rec.gs = run, gs
    return rec


def test_laptop_off_main_run_waits_from_0300_and_publishes_before_0830(env):
    assert env.run("03:00") == "published"
    assert env.built[0] == env.clock.at("08:00")                    # slept ~5 h, then built
    when, msg = env.published[0]
    assert env.clock.at("08:20") <= when < env.clock.at("08:22") < env.clock.at("08:30")
    assert "cloud-fallback picks for 2026-10-12" in msg
    t, title, enabled = env.pushed[0]
    assert t >= when and enabled and "Cloud-fallback" in title     # phone only after main has it


def test_laptop_list_at_0816_wins_and_nothing_is_published(env):
    env.remote = lambda now: _list("laptop", now) if now >= now.replace(hour=8, minute=16) else None
    assert env.run("03:00") == "stood aside: laptop"
    assert env.published == [] and env.pushed == []
    assert env.clock() < env.clock.at("08:17")                      # noticed within one poll


def test_laptop_list_already_there_skips_the_build(env):
    env.remote = lambda now: _list("laptop", now.replace(hour=8, minute=16))
    assert env.run("08:24") == "stood aside: laptop"
    assert env.built == [] and env.published == []


def test_backup_run_stands_aside_after_the_main_run_published(env):
    env.remote = lambda now: _list("github-actions", now.replace(hour=8, minute=20))
    assert env.run("08:22") == "stood aside: github-actions"
    assert env.built == [] and env.pushed == []


def test_backup_that_github_started_late_still_publishes_before_0830(env):
    assert env.run("08:25") == "published"                          # main run was dropped
    assert env.published[0][0] < env.clock.at("08:30")


def test_an_evening_list_without_the_model_does_not_count(env):
    sunday = datetime(2026, 10, 11, 21, 0, tzinfo=IST)
    env.remote = lambda now: _list("laptop", sunday)                # session Mon, built Sun, no model
    assert env.run("03:00") == "published"


def _evening(at: datetime) -> dict:
    pick = {"rank": 1, "symbol": "E1.NS", "side": "SHORT", "gap_prev_pct": 2.0, "prev_close": 100.0,
            "atr": 2.0, "stop_distance": 1.5, "quantity": 1250, "position_value": 1.25e5,
            "turnover_cr": 50.0, "reserve": False}
    return {**_list("laptop", at), "model": {"trained_through": "2026-10-09"}, "source": "nse",
            "ranked_by": "ranker", "based_on": "2026-10-09", "picks": [pick]}


def test_last_evenings_model_list_stands_when_the_laptop_is_off(env):
    # Walk-forward: an evening list is as good as the 08:15 one (+0.4 bps, t 0.2) and
    # +18 bps/day better than the cloud's gap rule — so the cloud keeps it.
    sunday = datetime(2026, 10, 11, 21, 0, tzinfo=IST)
    env.remote = lambda now: _evening(sunday)
    assert env.run("03:00") == "evening list stands"
    assert env.built == [] and env.published == []
    t, title, enabled = env.pushed[0]
    assert t >= env.clock.at("08:20") and enabled and "E1" not in title


def test_the_laptops_0815_refresh_beats_its_evening_list(env):
    sunday = datetime(2026, 10, 11, 21, 0, tzinfo=IST)
    env.remote = lambda now: _list("laptop", now) if now >= now.replace(hour=8, minute=16) else _evening(sunday)
    assert env.run("03:00") == "stood aside: laptop"
    assert env.built == [] and env.pushed == []


def test_exchange_holiday_and_weekend_do_nothing(env):
    assert env.run("03:00", day=date(2026, 10, 20)) == "holiday"
    assert env.run("03:00", day=date(2026, 10, 17)) == "holiday"
    assert env.built == [] and env.published == []


def test_losing_the_push_race_to_the_laptop_is_not_an_error(env):
    state = {"laptop": False}

    def remote(now):
        return _list("laptop", now) if state["laptop"] else None

    env.remote = remote

    def lost(msg):          # the guard saw the laptop's commit on main
        state["laptop"] = True
        return False

    env.clock = Clock("03:00")
    out = env.gs.cmd_cloud_fallback(_args(), clock=env.clock, sleep=env.clock.sleep,
                                    remote=lambda: env.remote(env.clock()), publish=lost)
    assert out == "stood aside: laptop" and env.pushed == []


def test_failed_publish_with_nobody_else_fails_the_job(env):
    with pytest.raises(SystemExit):
        env.run("03:00", ok=False)
    assert env.pushed == []


def test_dry_run_builds_but_never_publishes_or_pushes(env):
    assert env.run("13:00", day=date(2026, 10, 11), dry_run=True, any_day=True,
                   build_at="00:00", deadline="00:00") == "dry run"
    assert env.built and env.published == [] and env.pushed == []


def test_published_today_rules():
    gs = _gs()
    at = datetime(2026, 10, 12, 8, 16, tzinfo=IST)
    assert gs.published_today(_list("laptop", at), MON) == "laptop"
    assert gs.published_today(_list("github-actions", at), MON) == "github-actions"
    assert gs.published_today(_list("laptop", at - timedelta(days=1)), MON) is None   # evening list
    assert gs.published_today(_list("laptop", at, session=date(2026, 10, 13)), MON) is None
    assert gs.published_today(None, MON) is None
    legacy = {"session": "2026-10-12", "generated_at": at.isoformat()}
    assert gs.published_today({**legacy, "model": {"x": 1}}, MON) == "laptop"
    assert gs.published_today(legacy, MON) == "github-actions"
    assert gs.laptop_already_published(_list("laptop", at), MON)


def test_laptop_message_says_it_replaces_a_fallback_list(monkeypatch):
    gs = _gs()
    monkeypatch.setattr(gs, "_remote_picks",
                        lambda: _list("github-actions", datetime(2026, 10, 12, 8, 20, tzinfo=IST)))
    assert gs._replaces_fallback_note(MON).startswith("REPLACES the cloud-fallback list sent at 08:20")
    monkeypatch.setattr(gs, "_remote_picks", lambda: _list("laptop", datetime(2026, 10, 12, 8, 16, tzinfo=IST)))
    assert gs._replaces_fallback_note(MON) == ""


def test_cli_parses():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "gap_reversal.py"), "cloud-fallback", "--help"],
                         cwd=ROOT, capture_output=True, text=True, timeout=120,
                         env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin", "HOME": str(Path.home())})
    assert out.returncode == 0 and "--deadline" in out.stdout, out.stderr[-2000:]


# ── the workflow file ───────────────────────────────────────────────────────

def _ist(cron: str) -> tuple[int, int, set[int]]:
    """(hour, minute, ISO weekdays 1-7) in IST of a 'M H * * D' UTC cron with a D range."""
    m, h, _, _, dow = cron.split()
    lo, hi = map(int, dow.split("-"))
    total = int(h) * 60 + int(m) + 330
    shift = total // (24 * 60)
    days = {((d + shift - 1) % 7) + 1 for d in range(lo, hi + 1)}     # cron 0=Sun → ISO 7
    days = {7 if d == 0 else d for d in days}
    return (total % 1440) // 60, total % 60, days


def test_workflow_relays_from_any_start_to_the_next_morning():
    # GitHub starts this repository's scheduled runs 6-12 h late and at random, so
    # the run must keep itself alive from whenever it starts until 07:58 next morning.
    yaml = pytest.importorskip("yaml")
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "gap_picks.yml").read_text())
    on = wf[True] if True in wf else wf["on"]
    assert len(on["schedule"]) >= 3                                       # every day, spread out
    jobs = wf["jobs"]
    legs = [j for j in jobs if j.startswith("relay")]
    assert len(legs) >= 4
    for a, b in zip(legs, legs[1:]):
        assert jobs[b]["needs"] == a
    for leg in legs:
        assert jobs[leg]["timeout-minutes"] <= 360                        # GitHub's hard limit
        step = next(st for st in jobs[leg]["steps"] if "relay" in str(st.get("run", "")))
        assert step.get("continue-on-error") is True                      # a failed leg keeps the chain
    gs = _gs()
    max_h = 5.6                                                           # relay --max-hours default
    assert max_h * 60 + 15 <= 355 and len(legs) * max_h >= 22.0           # 09:20 start reaches 07:58
    morning = jobs["morning_picks"]
    assert morning["needs"] == legs[-1] and morning["if"] == "always()"
    run = next(st["run"] for st in morning["steps"] if "cloud-fallback" in str(st.get("run", "")))
    assert "cloud-fallback --push" in run and "--dry-run" in run
    assert jobs["gold"]["needs"] == "morning_picks"
    assert wf["concurrency"]["cancel-in-progress"] is False
    assert on["workflow_dispatch"]["inputs"]["mode"]["default"] == "dry-run"
    assert gs.FALLBACK_TOO_LATE == "09:05"


def test_relay_targets_today_before_0830_else_the_next_session(monkeypatch):
    gs = _gs()
    from nse_intraday_ai import nse_calendar
    monkeypatch.setattr(nse_calendar, "holidays", lambda refresh=False: {date(2026, 11, 24)})
    mon = date(2026, 11, 23)
    t, m = gs.relay_target(datetime(2026, 11, 23, 3, 0, tzinfo=IST))
    assert t == mon and m == datetime(2026, 11, 23, 7, 58, tzinfo=IST)
    assert gs.relay_target(datetime(2026, 11, 23, 15, 24, tzinfo=IST))[0] == date(2026, 11, 25)   # Tue holiday
    assert gs.relay_target(datetime(2026, 11, 27, 9, 20, tzinfo=IST))[0] == date(2026, 11, 30)    # Fri -> Mon
    # the evening window for Wed 25 starts at 19:00 on Mon 23 (Tue is a holiday)
    assert not gs.in_evening_window(date(2026, 11, 25), datetime(2026, 11, 23, 18, 30, tzinfo=IST))
    assert gs.in_evening_window(date(2026, 11, 25), datetime(2026, 11, 23, 21, 4, tzinfo=IST))
    assert gs.in_evening_window(date(2026, 11, 25), datetime(2026, 11, 25, 2, 44, tzinfo=IST))
    assert not gs.in_evening_window(date(2026, 11, 25), datetime(2026, 11, 25, 7, 40, tzinfo=IST))


def test_cloud_evening_publishes_once_and_never_on_missing_data(monkeypatch, tmp_path):
    gs = _gs()
    G = gs.G
    monkeypatch.setattr(G, "PICKS_PATH", tmp_path / "picks.json")
    monkeypatch.setattr(gs, "_band_filter", lambda s, p, i, fetch: p)
    sent, pushed = [], []
    monkeypatch.setattr(gs, "push", lambda *a, **k: pushed.append(a[0]))
    now = datetime(2026, 11, 23, 21, 4, tzinfo=IST)
    target = date(2026, 11, 25)
    pick = G.Pick(rank=1, symbol="X.NS", side="SHORT", gap_prev_pct=1.0, prev_close=100.0, atr=3.0,
                  stop_distance=2.25, quantity=1250, position_value=1.25e5, turnover_cr=50.0, ranked_by="ranker")
    ok_build = lambda t: (date(2026, 11, 23), [pick], {"ranked_by": "ranker"})        # noqa: E731
    publish = lambda msg: sent.append(msg) or True                                       # noqa: E731
    # main already has Wednesday's list (the laptop's evening list): stand aside
    r = gs.cloud_evening(target, now, push_enabled=True, remote=lambda: {"session": "2026-11-25", "publisher": "laptop"},
                         build=ok_build, publish=publish)
    assert r.startswith("stood aside") and not sent
    # NSE's files not out yet: nothing published, no gap-rule fallback
    def not_ready(t):
        raise RuntimeError("DataNotReady: no bhavcopy for 2026-11-23")
    assert gs.cloud_evening(target, now, push_enabled=True, remote=lambda: None, build=not_ready,
                            publish=publish).startswith("not built")
    assert not sent
    # the model failed to load: leave it to the 08:00 leg, which says so
    bad = lambda t: (date(2026, 11, 23), [pick], {"ranked_by": "rule", "model_error": "ModuleNotFoundError"})  # noqa: E731
    assert gs.cloud_evening(target, now, push_enabled=True, remote=lambda: None, build=bad,
                            publish=publish).startswith("not published")
    # otherwise: published and pushed, marked as sent on time
    assert gs.cloud_evening(target, now, push_enabled=True, remote=lambda: None, build=ok_build,
                            publish=publish) == "published"
    assert sent and pushed
    saved = G.read_picks()
    assert saved["session"] == "2026-11-25" and saved["late"] is False


def test_fallback_publishes_nothing_after_0905():
    gs = _gs()
    clock = Clock("15:24", day=date(2026, 12, 1))
    args = SimpleNamespace(any_day=False, build_at="08:00", deadline="08:20", no_fetch=True,
                           history_days=430, dry_run=False, push=False)
    assert gs.cmd_cloud_fallback(args, clock=clock, sleep=clock.sleep, remote=lambda: None,
                                 publish=lambda msg: True) == "too late"


# ── a late laptop run must not replace a list that went out on time ─────────

def _at_ist(day: date, hhmm: str) -> datetime:
    h, m = map(int, hhmm.split(":"))
    return datetime(day.year, day.month, day.day, h, m, tzinfo=IST)


def test_late_laptop_run_keeps_the_on_time_list():
    # 2026-11-18: the evening list (built 11-17 21:01) was on the phone at the
    # open; the laptop woke at 11:55 and rebuilt it, so `record` dropped the day.
    gs = _gs()
    day = date(2026, 11, 18)
    evening = {"session": "2026-11-18", "publisher": "laptop", "generated_at": "2026-11-17T21:01:41+05:30",
               "published_at": "2026-11-17T21:01:41+05:30", "late": False}
    cloud = {"session": "2026-11-18", "publisher": "github-actions", "generated_at": "2026-11-18T08:13:22+05:30"}
    late = dict(evening, generated_at="2026-11-18T11:55:47+05:30", late=True)
    none = lambda: None                                                  # noqa: E731
    assert gs.on_time_list(day, _at_ist(day, "11:55"), local=lambda: evening, remote=none) is evening
    assert gs.on_time_list(day, _at_ist(day, "09:26"), local=none, remote=lambda: cloud) is cloud
    assert gs.on_time_list(day, _at_ist(day, "11:55"), local=lambda: late, remote=none) is None
    # before the cutoff the 08:15 run refreshes the list as usual
    assert gs.on_time_list(day, _at_ist(day, "08:15"), local=lambda: evening, remote=none) is None
    # the 21:00 run builds tomorrow's list even though today's stands
    assert gs.on_time_list(day, _at_ist(day, "21:00"), local=lambda: evening, remote=none) is None
    # yesterday's list is not today's
    assert gs.on_time_list(date(2026, 11, 19), _at_ist(date(2026, 11, 19), "10:00"),
                           local=lambda: evening, remote=none) is None


def test_laptop_adopts_sessions_the_cloud_recorded():
    import pandas as pd
    gs = _gs()
    local = pd.DataFrame({"session": ["2026-11-17", "2026-11-17"], "symbol": ["A", "B"], "net": [1.0, 2.0]})
    remote = pd.DataFrame({"session": ["2026-11-17", "2026-11-20", "2026-11-20"],
                           "symbol": ["A", "C", "D"], "net": [9.0, 3.0, 4.0]})
    book, new = gs.adopt_remote_sessions(local, remote)
    assert new == ["2026-11-20"]
    assert book.loc[book["session"] == "2026-11-17", "net"].tolist() == [1.0, 2.0]   # local kept
    assert book.loc[book["session"] == "2026-11-20", "symbol"].tolist() == ["C", "D"]
    assert gs.adopt_remote_sessions(local, None) == (local, [])


def test_watchdog_alerts_only_when_todays_list_is_missing_or_unmodelled():
    gs = _gs()
    day = date(2026, 11, 25)
    now = datetime(2026, 11, 25, 8, 35, tzinfo=IST)
    assert "No gap-reversal list" in gs.watchdog_message(None, day, now)
    assert "No gap-reversal list" in gs.watchdog_message({"session": "2026-11-23"}, day, now)
    assert gs.watchdog_message({"session": "2026-11-25", "ranked_by": "ranker"}, day, now) is None
    assert "did not load" in gs.watchdog_message({"session": "2026-11-25", "model_error": "x"}, day, now)


def test_list_source_tags_laptop_morning_evening_and_cloud():
    gs = _gs()
    assert gs.list_source({"session": "2026-11-25", "publisher": "github-actions", "ranked_by": "ranker",
                           "generated_at": "2026-11-25T08:01:00+05:30"}) == ("ranker", "cloud")
    assert gs.list_source({"session": "2026-11-25", "publisher": "laptop", "ranked_by": "ranker",
                           "generated_at": "2026-11-23T21:00:40+05:30"}) == ("ranker", "laptop-evening")
    assert gs.list_source({"session": "2026-11-25", "publisher": "laptop",
                           "generated_at": "2026-11-25T08:15:30+05:30",
                           "picks": [{"ranked_by": "rule"}]}) == ("rule", "laptop-morning")


def test_laptop_evening_list_stands_aside_only_for_an_identical_cloud_list(tmp_path, monkeypatch):
    import json
    gs = _gs()
    from nse_intraday_ai import ranker as R
    monkeypatch.setattr(R, "MODELS", tmp_path)
    (tmp_path / "ranker_x").mkdir()
    (tmp_path / "ranker_x" / "meta.json").write_text(json.dumps({"trained_through": "2026-12-01"}))
    (tmp_path / "champion.json").write_text(json.dumps({"directory": "ranker_x"}))
    now = datetime(2026, 12, 7, 21, 0, tzinfo=IST)
    target = date(2026, 12, 8)
    cloud = {"session": "2026-12-08", "publisher": "github-actions", "generated_at": "2026-12-07T20:33:10+05:30",
             "ranked_by": "ranker", "model": {"trained_through": "2026-12-01"}, "missing_inputs": []}
    assert "stands" in gs.cloud_evening_twin(target, lambda: cloud, now=now)
    for change in ({"publisher": "laptop"}, {"model": {"trained_through": "2026-11-16"}},
                   {"missing_inputs": ["fo_nifty_pcr"]}, {"generated_at": "2026-12-06T20:33:10+05:30"},
                   {"session": "2026-12-09"}, {"ranked_by": "rule"}):
        assert gs.cloud_evening_twin(target, lambda: {**cloud, **change}, now=now) is None, change
    # a morning list is always rebuilt (it needs the overnight closes)
    assert gs.cloud_evening_twin(target, lambda: cloud, now=datetime(2026, 12, 8, 8, 15, tzinfo=IST)) is None
    assert gs.cloud_evening_twin(target, lambda: (_ for _ in ()).throw(OSError("offline")), now=now) is None


def test_build_log_keeps_timestamped_lines(capsys):
    gs = _gs()
    log = gs.BuildLog()
    log("  NSE equity: 1 new sessions, 0 holidays")
    assert log.lines and log.lines[0][2] == ":" and log.lines[0].endswith("0 holidays")
    assert "NSE equity" in capsys.readouterr().out


def test_no_list_for_today_is_built_after_the_entry_cutoff(monkeypatch):
    # 2026-12-10: the laptop woke at 09:50 and replaced the cloud's 08:20 list with a LATE one.
    gs = _gs()
    from nse_intraday_ai import nse_calendar
    monkeypatch.setattr(nse_calendar, "holidays", lambda refresh=False: set())
    assert gs.too_late_to_build(datetime(2026, 12, 10, 9, 50, tzinfo=IST))         # Thu 10 Dec
    assert not gs.too_late_to_build(datetime(2026, 12, 10, 8, 15, tzinfo=IST))     # the 08:15 list
    assert not gs.too_late_to_build(datetime(2026, 12, 10, 21, 0, tzinfo=IST))     # tomorrow's evening list
    assert not gs.too_late_to_build(datetime(2026, 12, 12, 10, 0, tzinfo=IST))     # Saturday: Monday's list


def test_record_keeps_a_day_whose_on_time_list_is_on_main(tmp_path, monkeypatch):
    # The local copy is a late rebuild; main has the cloud's on-time list, which was traded.
    import json
    import pandas as pd
    gs = _gs()
    G = gs.G
    monkeypatch.setattr(G, "OUT_DIR", tmp_path)
    monkeypatch.setattr(G, "PICKS_PATH", tmp_path / "picks.json")
    monkeypatch.setattr(gs, "PAPER", tmp_path / "paper_book.csv")
    monkeypatch.setattr(gs, "OUT", tmp_path)
    late = {"session": "2026-12-10", "publisher": "laptop", "generated_at": "2026-12-10T09:50:51+05:30",
            "published_at": "2026-12-10T09:50:51+05:30", "late": True, "picks": []}
    on_time = {"session": "2026-12-10", "publisher": "github-actions", "generated_at": "2026-12-10T08:00:43+05:30",
               "picks": []}
    dated = G.dated_picks_path(date(2026, 12, 10))
    dated.parent.mkdir(parents=True, exist_ok=True)
    dated.write_text(json.dumps(late))
    pd.DataFrame({"session": ["2026-12-10"], "symbol": ["X.NS"], "net": [5.0]}).to_csv(gs.PAPER, index=False)
    monkeypatch.setattr(gs, "remote_dated_payload", lambda s: on_time)
    monkeypatch.setattr(gs, "_remote_book", lambda: None)
    monkeypatch.setattr(gs, "wait_for_clock", lambda: None)
    monkeypatch.setattr(gs, "last_completed_session", lambda now: date(2026, 12, 10))
    monkeypatch.setattr(gs, "_sync", lambda msg: None)
    from types import SimpleNamespace
    gs.cmd_record(SimpleNamespace(date=None, no_fetch=True, push=False))
    assert "2026-12-10" in set(pd.read_csv(gs.PAPER)["session"])             # not dropped
    assert json.loads(dated.read_text())["publisher"] == "github-actions"     # local copy now agrees


def test_first_bar_entries_are_repriced_once_the_official_open_is_out(monkeypatch):
    # 2026-12-14: 55% of paper trades were booked at Yahoo's first 5-minute price,
    # 7.5 bps worse on average for a short than the official open.
    import pandas as pd
    gs = _gs()
    opens = {"A": 100.0, "B": 50.0}
    today = datetime.now(IST).date()
    d1, d2, d3, d4, d5 = (today - pd.Timedelta(days=k) for k in (5, 4, 3, 2, 1))
    monkeypatch.setattr(gs, "official_opens_with_source",               # d5: NSE has not published yet
                        lambda s: ({}, None) if s == d5 else (opens, "official"))
    book = pd.DataFrame([
        {"session": d1.isoformat(), "symbol": "A.NS", "entry": 100.0, "quantity": 10, "entry_source": "official"},
        {"session": d2.isoformat(), "symbol": "A.NS", "entry": 99.9, "quantity": 10, "entry_source": "first-bar"},
        {"session": d3.isoformat(), "symbol": "B.NS", "entry": 49.9, "quantity": 10, "entry_source": None},    # legacy, off
        {"session": d4.isoformat(), "symbol": "B.NS", "entry": 50.0, "quantity": 10, "entry_source": None},    # legacy, equal
        {"session": d5.isoformat(), "symbol": "A.NS", "entry": 99.0, "quantity": 10, "entry_source": "first-bar"},
    ])
    assert gs.sessions_to_reprice(book) == [d2, d3]
    assert gs.sessions_to_reprice(book.drop(columns=["entry"])) == []
