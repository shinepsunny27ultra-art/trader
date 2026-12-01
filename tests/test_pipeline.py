from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from nse_intraday_ai import meta as M
from nse_intraday_ai import nse_bhav, nse_calendar
from nse_intraday_ai import pipeline as P


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(nse_bhav, "CACHE", tmp_path)
    monkeypatch.setattr(nse_calendar, "holidays", lambda refresh=False: {date(2026, 11, 24)})

    def put(day: date, holiday: bool = False):
        path = nse_bhav._holiday_marker(day, tmp_path) if holiday else nse_bhav._path(day, tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return put


def test_previous_session_skips_weekends_and_verified_holidays(cache):
    cache(date(2026, 9, 11))                       # Friday: a session
    cache(date(2026, 9, 14), holiday=True)         # Monday: holiday marker
    assert P.previous_session(date(2026, 9, 15)) == date(2026, 9, 11)
    cache(date(2026, 9, 15))
    assert P.previous_session(date(2026, 9, 16)) == date(2026, 9, 15)


def test_previous_session_refuses_a_day_without_file_or_marker(cache):
    # 2026-09-29 morning: the previous day's file had not arrived.  The morning
    # must stop rather than silently rank on the day before it.
    cache(date(2026, 9, 28))
    with pytest.raises(P.DataNotReady):
        P.previous_session(date(2026, 9, 30))


def test_previous_session_knows_a_published_holiday_before_it_happens(cache):
    # 2026-11-23 evening, building Wed 25 Nov: Tue 24 Nov is on NSE's holiday
    # list but has no marker yet.  It must be skipped, not treated as missing data.
    cache(date(2026, 11, 23))
    assert P.previous_session(date(2026, 11, 25)) == date(2026, 11, 23)


def _rows(n=30, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([[date(2026, 9, 29)], [f"S{i}" for i in range(n)]],
                                     names=["session", "symbol"])
    return pd.DataFrame({"gap1": rng.normal(0, 0.02, n), "short_bps": rng.normal(0, 100, n),
                         "turn_rank": np.arange(1, n + 1, dtype=float)}, index=idx)


def test_top_book_takes_the_k_best_scores_net_of_cost():
    rows = _rows()
    score = pd.Series(np.arange(30, 0, -1, dtype=float), index=rows.index)   # S0 best
    mask = rows["turn_rank"] <= 30
    got = P.top_book(rows["short_bps"], score, mask, k=4, cost=10.0)
    assert got == pytest.approx(rows["short_bps"].iloc[:4].mean() - 10.0)
    assert P.top_book(rows["short_bps"], score, rows["turn_rank"] <= 2, k=4) is None


def test_traded_expert_prefers_the_most_refined_list_its_record_allows():
    st = M.MetaState(guard_window=5, guard_t=-2.0)
    assert P.traded_expert(st, {"rule"}) == "rule"
    assert P.traded_expert(st, {"rule", "ranker"}) == "ranker"                 # no record yet
    assert P.traded_expert(st, {"rule", "ranker", "ranker_open"}) == "ranker_open"
    for i in range(5):     # open model clearly worse than the morning model lately
        st.track.append({"session": f"x{i}", "rule": 10.0 + i, "ranker": 60.0 + i % 2,
                         "ranker_open": -50.0 + i % 3})
    assert P.traded_expert(st, {"rule", "ranker", "ranker_open"}) == "ranker"


def test_open_rerank_keeps_the_morning_list_without_an_open_model(monkeypatch, tmp_path):
    from nse_intraday_ai import nse_preopen as PO

    monkeypatch.setattr(M, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(P.R, "load_champion", lambda name="ranker": None)
    monkeypatch.setattr(PO, "ARCHIVE_DIR", tmp_path / "preopen")

    def unavailable(*a, **k):
        raise PO.PreOpenNotReady("feed down")
    monkeypatch.setattr(PO, "wait_and_fetch", unavailable)
    assert P.open_rerank(date(2026, 9, 30), log=lambda *a: None) is None      # quietly

    snap = pd.DataFrame({"symbol": ["A"], "series": ["EQ"], "iep": [101.0], "prev_close": [100.0]})
    assert P.open_rerank(date(2026, 9, 30), preopen=snap, log=lambda *a: None) is None
    assert (tmp_path / "preopen" / "2026" / "preopen_20260930.parquet").exists()   # archived anyway


def test_sessions_to_learn_catches_up_a_missed_day(cache):
    # 2026-10-06: the laptop was off for the 10-05 session; the evening run learned
    # only 10-06 and 10-05 was lost once the high-water mark had passed it.
    cache(date(2026, 10, 1))
    cache(date(2026, 10, 2), holiday=True)
    cache(date(2026, 10, 5))
    cache(date(2026, 10, 6))
    st = M.MetaState(updated_through="2026-10-01")
    assert P.sessions_to_learn(st, date(2026, 10, 6)) == [date(2026, 10, 5), date(2026, 10, 6)]
    st.updated_through = "2026-10-05"
    assert P.sessions_to_learn(st, date(2026, 10, 6)) == [date(2026, 10, 6)]
    assert P.sessions_to_learn(M.MetaState(), date(2026, 10, 6)) == [date(2026, 10, 6)]   # fresh state
    st.updated_through = "2026-01-01"                                  # a long gap is bounded
    assert len(P.sessions_to_learn(st, date(2026, 10, 6), max_sessions=3)) == 3


def test_learn_through_grades_each_pending_session_once(cache, monkeypatch):
    cache(date(2026, 10, 1))
    cache(date(2026, 10, 5))
    cache(date(2026, 10, 6))
    builds, graded = [], []
    monkeypatch.setattr(P.FT, "load_inputs", lambda start, end: (start, end))
    monkeypatch.setattr(P.FT, "build", lambda inputs, **kw: builds.append(inputs) or "panel")

    def fake_learn(session, state, model, *, open_model=None, panel=None, log=print):
        assert panel == "panel"
        graded.append(session)
        state.updated_through = str(session)
        return True
    monkeypatch.setattr(P, "learn_from", fake_learn)
    st = M.MetaState(updated_through="2026-10-01")
    assert P.learn_through(date(2026, 10, 6), st, None, log=lambda *a: None) == 2
    assert graded == [date(2026, 10, 5), date(2026, 10, 6)] and len(builds) == 1
    assert P.learn_through(date(2026, 10, 6), st, None, log=lambda *a: None) == 0    # idempotent


def test_evening_lists_drop_todays_unfinished_us_bars():
    # 2026-12-01: two evening builds 16 min apart shared 4 of 8 names (half-finished US bars).
    from nse_intraday_ai import features as FT
    spx = next(s for s, k in FT.MARKET_SERIES.items() if k == "spx")
    n225 = next((s for s, k in FT.MARKET_SERIES.items() if k == "n225"), None)
    days = [date(2026, 11, 27), date(2026, 11, 30), date(2026, 12, 1)]
    frame = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=days)
    series = {spx: frame.copy(), "INFY": frame.copy()}
    if n225:
        series[n225] = frame.copy()
    inputs = FT.Inputs(bhav=pd.DataFrame(), fo=pd.DataFrame(), series=series, participant=pd.DataFrame())
    assert P.drop_unfinished_bars(inputs, date(2026, 12, 1)) == 2
    assert list(inputs.series[spx].index) == days[:2] and list(inputs.series["INFY"].index) == days[:2]
    if n225:                                                  # Tokyo closed hours ago: kept
        assert list(inputs.series[n225].index) == days
