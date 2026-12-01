"""The book's daily and weekly loops: data in, experts scored, weights learned, picks out.

08:15 (before the pre-open auction):
  1. refresh   NSE equity + F&O bhavcopies, crowding files, participant OI,
               overnight global closes
  2. learn     grade every session not yet learned (normally just the previous
               one) for every expert (gap rule, morning ranker, open ranker) on
               official NSE bars; extend their paired record (the guard) and
               the drift alarm
  3. rank      build today's features through the live path (the same code that
               built the training data) and publish the preliminary list

09:09 (after the auction, before the continuous open):
  archive the auction snapshot; if the open model is promoted and its guard
  allows, re-rank on today's opening prices and publish the final list

Weekly (and on a drift alarm):
  rebuild the full point-in-time history, walk-forward the last two years,
  fit challengers, promote each model only on out-of-sample evidence.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nse_intraday_ai import features as FT
from nse_intraday_ai import gap_reversal as G
from nse_intraday_ai import meta as M
from nse_intraday_ai import nse_bhav, nse_calendar, nse_extra, nse_fo, nse_preopen
from nse_intraday_ai import ranker as R

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "data" / "models"
BOOK_UNIVERSE = 300
IST_TZ = ZoneInfo("Asia/Kolkata")
COST_BPS = 13.0
# The 09:09 list is traded with a market order at 09:15, not in the auction.
# Measured on 1-minute bars the first minute costs nothing on average for the
# day's biggest gap-ups (+6 bps in the short's favour, noisy); 5 bps are charged
# anyway so the open model has to beat the morning one net of a real penalty.
OPEN_ENTRY_EXTRA_BPS = 5.0
LIVE_INPUTS = REPORTS / "live_inputs.pkl"


class DataNotReady(RuntimeError):
    """The official files needed for this session are not all there."""


# ── data ────────────────────────────────────────────────────────────────────

def refresh(through: date, *, days: int = 20, log=print) -> None:
    """Pull the last `days` of NSE files and the global closes up to `through`."""
    start = through - timedelta(days=days)
    ok, hol = nse_bhav.backfill(start, through, workers=2, log=log)
    log(f"  NSE equity: {ok} new sessions, {hol} holidays")
    ok, hol = nse_fo.backfill(start, through, workers=2, log=log)
    log(f"  NSE F&O:    {ok} new sessions, {hol} holidays")
    ok, hol = nse_extra.backfill(start, through, workers=2, log=log)
    log(f"  NSE crowding/short-sales: {ok} new sessions, {hol} holidays")
    try:
        from nse_intraday_ai.nse_flows import load_history
        load_history(start, through, ROOT / "data" / "nse_flows", what="oi")
    except Exception as exc:                                  # noqa: BLE001
        log(f"  participant OI refresh failed: {exc}")
    wanted = sorted(set(FT.MARKET_SERIES) | set(FT.ADRS) | set(FT.ASIA_OPEN))
    # nifty/bank/midcap r20 need 21 bars: a fresh runner (long refresh) gets 3 months.
    arrived = G.refresh(wanted, interval="1d", period="1mo" if days <= 45 else "3mo", log=log)
    log(f"  global/market series: {len(arrived)}/{len(wanted)}")
    # Corporate events through this morning (filings up to 08:15 count for
    # today's list) and the board-meeting schedule ahead.  Optional: without
    # them the catalyst features are NaN, never wrong.
    try:
        from nse_intraday_ai import nse_corp
        stats = nse_corp.refresh(through - timedelta(days=10), max(through, date.today()),
                                 log=lambda m: log(f"  {m}"))
        log(f"  NSE corporate events: {stats}")
    except Exception as exc:                                  # noqa: BLE001
        log(f"  corporate events refresh failed: {exc}")
    # Today's security list: price bands, and the names that mark ETFs out of
    # the universe (a fresh machine has no archive of it yet).
    from nse_intraday_ai import nse_bands
    nse_bands.load(date.today(), fetch=True, log=lambda m: log(f"  {m}"))


# Series whose daily bar for today is still trading when an evening list is built
# (US cash indices open 20:00 IST; FX, commodities and Treasuries trade round the
# clock), and the ADRs.  research/gap_book_2026_10/robustness.py tested the evening
# list with exactly these one session older: +0.4 bps/trade vs the 08:15 list.
EVENING_UNFINISHED = ("spx", "ndx", "rut", "usvix", "dax", "ftse", "eem", "inda", "dxy", "inr",
                      "crude", "gold", "copper", "us10y")


def drop_unfinished_bars(inputs: FT.Inputs, today: date) -> int:
    """Remove today's (unfinished) bars of the US/European series and ADRs.

    2026-12-01: two evening builds 16 minutes apart shared 4 of 8 names — the
    model read the half-finished US bars, which it never saw in training."""
    syms = [s for s, k in FT.MARKET_SERIES.items() if k in EVENING_UNFINISHED] + list(FT.ADRS)
    n = 0
    for sym in syms:
        frame = inputs.series.get(sym)
        if frame is None or frame.empty:
            continue
        keep = pd.Index([d < today for d in frame.index], dtype=bool)
        if not keep.all():
            inputs.series[sym] = frame[keep.to_numpy()]
            n += 1
    return n


def previous_session(session: date) -> date:
    """The last NSE session before `session`, from the files themselves.

    Walks back over weekdays: a day with a bhavcopy is a session, a day with a
    holiday marker or on NSE's published holiday list is not; a day with
    neither means the data is not ready.

    2026-11-23: the evening build for Wed 25 Nov looked for Tue 24 Nov (Guru
    Nanak Jayanti) — no file and no marker yet, because the downloader only
    marks a holiday after the day — and fell back to the gap rule.
    """
    day = session - timedelta(days=1)
    for _ in range(15):
        if day.weekday() < 5:
            if nse_bhav._path(day, nse_bhav.CACHE).exists():
                return day
            if (not nse_bhav._holiday_marker(day, nse_bhav.CACHE).exists()
                    and day not in nse_calendar.holidays()):
                raise DataNotReady(f"no NSE bhavcopy (and no holiday marker) for {day}")
        day -= timedelta(days=1)
    raise DataNotReady(f"no NSE session in the 15 days before {session}")


# ── experts ─────────────────────────────────────────────────────────────────

def expert_scores(rows: pd.DataFrame, model: R.Ranker | None,
                  open_model: R.Ranker | None = None) -> dict[str, pd.Series]:
    """Every expert's score for the candidate rows (higher = better short)."""
    scores = {"rule": rows["gap1"].astype(float)}
    if model is not None:
        scores["ranker"] = pd.Series(model.score(rows), index=rows.index)
    if open_model is not None and "gap0" in rows.columns:
        scores["ranker_open"] = pd.Series(open_model.score(rows), index=rows.index)
    return scores


def top_book(outcome: pd.Series, score: pd.Series, mask: pd.Series, k: int = 8,
             cost: float = COST_BPS, gap0: pd.Series | None = None,
             entry_limit: float | None = None) -> float | None:
    """Per-slot net bps of the top-k; with an entry limit, picks that opened
    below prev_close*(1+limit) were never filled and contribute 0 (as in R.book)."""
    s = score.where(mask).dropna()
    if len(s) < k:
        return None
    top = s.nlargest(k).index
    net = outcome.reindex(top) - cost
    if entry_limit is not None and gap0 is not None:
        net = net.where(gap0.reindex(top) >= entry_limit, 0.0)
    return float(net.mean())


def sessions_to_learn(state: M.MetaState, through: date, max_sessions: int = 10) -> list[date]:
    """Sessions after `state.updated_through`, up to and including `through`, oldest first.

    2026-10-06: the laptop was off for a whole session, and the evening catch-up
    learned only the newest one — 2026-10-05 was skipped forever, because the
    state's high-water mark had already moved past it.
    """
    pending = [through]
    while state.updated_through is not None and len(pending) < max_sessions:
        try:
            day = previous_session(pending[-1])
        except DataNotReady:
            break
        if str(day) <= state.updated_through:
            break
        pending.append(day)
    return sorted(pending)


def learn_through(through: date, state: M.MetaState, model: R.Ranker | None, *,
                  open_model: R.Ranker | None = None, log=print) -> int:
    """Grade every session not yet learned, through `through`; one panel build for all."""
    pending = [s for s in sessions_to_learn(state, through)
               if state.updated_through is None or str(s) > state.updated_through]
    if not pending:
        return 0
    if len(pending) > 1:
        log(f"  catching up {len(pending)} unlearned sessions: {pending[0]} .. {pending[-1]}")
    panel = FT.build(FT.load_inputs(pending[0] - timedelta(days=420), through), with_open=True)
    return sum(learn_from(s, state, model, open_model=open_model, panel=panel, log=log) for s in pending)


def learn_from(session: date, state: M.MetaState, model: R.Ranker | None, *,
               open_model: R.Ranker | None = None, panel: pd.DataFrame | None = None,
               log=print) -> bool:
    """Grade every expert on `session`'s real outcome and fold it in (idempotent)."""
    if state.updated_through is not None and str(session) <= state.updated_through:
        return False
    if panel is None:
        inputs = FT.load_inputs(session - timedelta(days=420), session)
        panel = FT.build(inputs, with_open=True)
    if session not in set(panel.index.get_level_values("session")):
        log(f"  no labelled rows for {session}; weights unchanged")
        return False
    rows = panel.xs(session, level="session", drop_level=False)
    rows = rows[rows["was_be_20"].fillna(0) == 0]
    mask = rows["turn_rank"] <= BOOK_UNIVERSE
    # A session the model was trained on is not evidence about it (Saturday's
    # retrain includes Friday; Monday morning must not grade it on Friday).
    if model is not None and model.trained_through and str(session) <= model.trained_through:
        model = None
    if open_model is not None and open_model.trained_through and str(session) <= open_model.trained_through:
        open_model = None
    scores = expert_scores(rows, model, open_model)
    cfg = G.GapReversalConfig()

    def graded(name: str, s: pd.Series) -> float | None:
        if name == "ranker_open":
            return top_book(rows["short_bps"], s, mask, cost=COST_BPS + OPEN_ENTRY_EXTRA_BPS)
        limit = cfg.entry_limit_pct if G.limit_applies(name, cfg) else None   # as each list is traded
        return top_book(rows["short_bps"], s, mask, gap0=rows.get("gap0"), entry_limit=limit)

    returns = {name: graded(name, s) for name, s in scores.items()}
    traded = traded_expert(state, set(scores))
    book = returns.get(traded)
    state.update(str(session), {k: v for k, v in returns.items() if v is not None}, book)
    log(f"  learned {session}: " + ", ".join(f"{k} {v:+.1f}bps" for k, v in returns.items() if v is not None)
        + f" | book {book:+.1f} | weights " + ", ".join(f"{k} {v:.2f}" for k, v in state.weights.items()))
    return True


def traded_expert(state: M.MetaState, available: set[str]) -> str:
    """Which expert's list the book trades: the most refined one its record allows."""
    if "ranker" not in available:
        return "rule"
    morning_choice, _ = state.guard("ranker", "rule")
    if morning_choice == "ranker" and "ranker_open" in available:
        open_choice, _ = state.guard("ranker_open", "ranker")
        return open_choice
    return morning_choice


# ── the morning run ─────────────────────────────────────────────────────────

def morning(session: date, config: G.GapReversalConfig = G.GapReversalConfig(), *,
            fetch: bool = True, history_days: int = 20, log=print) -> tuple[date, list[G.Pick], dict]:
    """Refresh, learn from the previous session, rank `session`; returns (based_on, picks, info).

    `history_days` is how far back the refresh looks.  A machine with the full
    archive only needs the last few files; a fresh one (the GitHub runner) needs
    ~45 calendar days, or the 20-session turnover rank and 14-session ATR are
    computed on a shorter window than the one the book was validated on.
    """
    if fetch:
        refresh(session - timedelta(days=1), days=history_days, log=log)
    prev = previous_session(session)
    model = R.load_champion()
    state = M.MetaState.load()
    learn_through(prev, state, model, open_model=R.load_champion("ranker_open"), log=log)
    state.save()

    inputs = FT.load_inputs(session - timedelta(days=420), session - timedelta(days=1))
    today = datetime.now(IST_TZ).date()
    if session > today:                                       # an evening list
        dropped = drop_unfinished_bars(inputs, today)
        if dropped:
            log(f"  evening list: today's unfinished US/European bars left out ({dropped} series)")
    rows = FT.build(inputs, live_session=session)
    rows = rows.xs(session, level="session", drop_level=False)
    if rows.empty:
        raise DataNotReady(f"no candidates could be built for {session}")
    # Keep the loaded inputs for the 09:09 re-rank: it then only has to add
    # today's opening prices instead of re-reading 14 months of files.
    import pickle
    LIVE_INPUTS.parent.mkdir(parents=True, exist_ok=True)
    LIVE_INPUTS.write_bytes(pickle.dumps({"session": session, "inputs": inputs}, protocol=5))
    # Shortability: names moved to trade-for-trade in the last 20 sessions are
    # the ones brokers refuse to short intraday (measured cost of excluding
    # them: -0.7 bps/trade).
    rows = rows[rows["was_be_20"].fillna(0) == 0]
    scores = expert_scores(rows, model)
    expert, guard_t = state.guard() if "ranker" in scores else ("rule", None)
    outlook = None
    try:                                                      # a size signal, never a pick changer
        from nse_intraday_ai import market_outlook as MO
        o = MO.load()
        outlook = o.predict(rows) if o is not None else None
        if outlook:
            log(f"  market outlook: {outlook['predicted_open_to_close_bps']:+.0f} bps open->close "
                f"({'rally predicted: half size' if outlook['rally_predicted'] else 'full size'})")
    except Exception as exc:                                  # noqa: BLE001 — optional
        log(f"  market outlook unavailable ({type(exc).__name__}: {exc})")
    blank = [] if model is None else R.missing_inputs(model, rows[rows["turn_rank"] <= BOOK_UNIVERSE])
    if blank:
        log(f"  WARNING: {len(blank)} model inputs are blank for every candidate: {', '.join(blank[:8])}")
    picks = G.picks_from_rows(rows.droplevel("session"), scores[expert].droplevel("session"), config,
                              universe=BOOK_UNIVERSE, ranked_by=expert)
    info = {
        "ranked_by": expert, "guard_t": guard_t,
        "weights": state.normalised(list(scores)),
        "experts": list(scores),
        "model": (None if model is None else
                  {"trained_through": model.trained_through, "n_train": model.n_train,
                   "evidence": model.meta.get("evidence")}),
        "drift_alarm": state.alarm, "cusum": round(state.cusum, 1),
        "cautious_mode": state.cautious_mode,
        "size_multiplier": min(state.position_size_multiplier, (outlook or {}).get("size_multiplier", 1.0)),
        "market_outlook": outlook,
        "learned_through": state.updated_through,
        "candidates": int((rows["turn_rank"] <= BOOK_UNIVERSE).sum()),
        "missing_inputs": blank,
        "model_error": R.LAST_LOAD_ERROR if model is None and R.champion_path().exists() else None,
    }
    return prev, picks, info


# ── the 09:09 re-rank on today's opening prices ─────────────────────────────

def open_rerank(session: date, config: G.GapReversalConfig = G.GapReversalConfig(), *,
                preopen: pd.DataFrame | None = None, log=print) -> tuple[list[G.Pick], dict] | None:
    """Re-rank with the auction's opening prices; None = keep the 08:15 list.

    Returns None when no open model is promoted, or when its paired record says
    it has recently been worse than the morning ranker.
    """
    import pickle

    open_model = R.load_champion("ranker_open")
    state = M.MetaState.load()
    # Fetch and archive the auction first, every day, whether or not a model is
    # promoted: the archive is what the auction-microstructure features learn
    # from, and it only grows if it is written on the days nobody trades on it.
    try:
        final = preopen if preopen is not None else nse_preopen.wait_and_fetch(session, log=log)
    except nse_preopen.PreOpenNotReady:
        if open_model is None:
            log("  pre-open feed unavailable; no open model promoted anyway")
            return None
        raise
    try:
        nse_preopen.archive(session, final)
    except Exception as exc:                                  # noqa: BLE001
        log(f"  pre-open archive failed: {exc}")
    if open_model is None:
        log("  no promoted open model: the 08:15 list stands (auction archived)")
        return None
    if traded_expert(state, {"rule", "ranker", "ranker_open"}) != "ranker_open":
        log("  the open model's guard is off (recent record not good enough): 08:15 list stands")
        return None
    cached = pickle.loads(LIVE_INPUTS.read_bytes()) if LIVE_INPUTS.exists() else None
    inputs = (cached["inputs"] if cached and cached["session"] == session
              else FT.load_inputs(session - timedelta(days=420), session - timedelta(days=1)))
    snapshot = final.assign(session=session)
    prior = inputs.preopen if inputs.preopen is not None else pd.DataFrame()
    rows = FT.build(inputs, live_session=session, with_open=True, opens=nse_preopen.opens(final),
                    preopen=pd.concat([prior, snapshot], ignore_index=True))
    rows = rows.xs(session, level="session", drop_level=False)
    rows = rows[(rows["was_be_20"].fillna(0) == 0) & rows["gap0"].notna()]
    score = pd.Series(open_model.score(rows), index=rows.index)
    picks = G.picks_from_rows(rows.droplevel("session"), score.droplevel("session"), config,
                              universe=BOOK_UNIVERSE, ranked_by="ranker_open")
    _, t = state.guard("ranker_open", "ranker")
    info = {"ranked_by": "ranker_open", "guard_t": t, "auctions": int(len(final)),
            "open_model": {"trained_through": open_model.trained_through,
                           "evidence": open_model.meta.get("evidence")}}
    return picks, info


# ── the weekly learning job ─────────────────────────────────────────────────

def weekly(*, eval_years: float = 2.0, min_t: float = 2.0, log=print) -> dict:
    """Retrain both models, re-validate walk-forward, promote each only on evidence.

    ranker       (08:15, no knowledge of the open)   must beat the gap rule
    ranker_open  (09:09, knows today's opening gap)  must beat the ranker, net of
                                                     the extra cost of a 09:15 entry
    """
    morning_cfg = R.RankerConfig(exclude=R.DEFAULT_EXCLUDE + FT.OPEN_FEATURES + FT.UNVALIDATED_FEATURES)
    # Auction-microstructure features join the open model only once the pre-open
    # archive is long enough to learn from; until then they are excluded.
    archived = nse_preopen.archived_sessions()
    open_cfg = R.RankerConfig(exclude=R.DEFAULT_EXCLUDE + FT.UNVALIDATED_FEATURES + (
        () if archived >= FT.MIN_PREOPEN_SESSIONS else FT.PREOPEN_FEATURES))
    panel = FT.history(with_open=True)
    last = max(panel.index.get_level_values("session"))
    start = (pd.Timestamp(last) - pd.DateOffset(years=int(eval_years))).strftime("%Y-%m-%d")
    clean = panel["was_be_20"].fillna(0) == 0          # the live book's shortability filter
    log(f"walk-forward {start}..{last} on {len(panel):,} rows")
    oos = R.walk_forward(panel, morning_cfg, start=start, refit="QS", log=log)
    oos_open = R.walk_forward(panel, open_cfg, start=start, refit="QS", log=log)
    # Each list is booked the way it is traded: the rule's via the pre-open
    # limit, the ranker's (by default) at the open.
    gcfg = G.GapReversalConfig()
    lim = {k: (gcfg.entry_limit_pct if G.limit_applies(k, gcfg) else None) for k in ("rule", "ranker")}
    rule_book = R.book(panel, panel["gap1"].where(clean), universe=BOOK_UNIVERSE, entry_limit=lim["rule"])
    model_book = R.book(panel, oos.where(clean), universe=BOOK_UNIVERSE, entry_limit=lim["ranker"])
    open_book = R.book(panel, oos_open.where(clean), universe=BOOK_UNIVERSE,
                       cost_bps=COST_BPS + OPEN_ENTRY_EXTRA_BPS)
    evidence = {
        "window": [start, str(last)],
        "preopen_archive_sessions": archived,
        "rule": R.summarize(rule_book, start),
        "ranker": R.summarize(model_book, start),
        "ranker_open": R.summarize(open_book, start),
        "vs_rule": R.paired(model_book, rule_book, start),
        "open_vs_ranker": R.paired(open_book, model_book, start),
        "ranker_liquidity_cost": R.summarize(
            R.book(panel, oos.where(clean), universe=BOOK_UNIVERSE, cost_bps=None), start),
        # The book trades the top `picks` (6 since 2026-11-23); the guard and the
        # drift alarm keep grading top-8 books, this is the dashboard's expectation.
        "ranker_traded": R.summarize(R.book(panel, oos.where(clean), k=gcfg.picks, universe=BOOK_UNIVERSE,
                                            entry_limit=lim["ranker"]), start),
        "traded_picks": gcfg.picks,
    }
    verdicts = {}
    for name, cfg, gate, own in (
            ("ranker", morning_cfg, evidence["vs_rule"], evidence["ranker"]),
            ("ranker_open", open_cfg, evidence["open_vs_ranker"], evidence["ranker_open"])):
        challenger = R.Ranker.fit(panel, cfg)
        challenger.meta["evidence"] = evidence
        directory = challenger.save(R.MODELS / f"{name}_{challenger.trained_through}")
        passed = gate["t_stat"] >= min_t and gate["mean_diff_bps"] > 0 and own["net_bps_per_trade"] > 0
        if passed:
            R.promote(directory, evidence, name)
        verdicts[name] = {"promoted": passed, "challenger": directory.name}
        log(f"  {name}: {'PROMOTED' if passed else 'kept previous'} ({directory.name})")

    try:                                                      # the size signal, refit on the same panel
        from nse_intraday_ai import market_outlook as MO
        mo = MO.Outlook.fit(panel, exclude=R.DEFAULT_EXCLUDE + FT.OPEN_FEATURES + FT.UNVALIDATED_FEATURES)
        mo.save()
        log(f"  market outlook refit through {mo.trained_through}: {mo.oos}, rally cut {mo.rally_cut_bps:+.1f} bps")
    except Exception as exc:                                  # noqa: BLE001 — never block the review
        log(f"  market outlook refit failed: {type(exc).__name__}: {exc}")

    state = M.MetaState.load()
    # Seed the guard's paired record with the out-of-sample window so a fresh
    # install can judge both models from day one (live sessions extend it).
    if not any("ranker_open" in r for r in state.track):
        j = pd.concat([model_book, rule_book, open_book], axis=1,
                      keys=["ranker", "rule", "ranker_open"]).dropna().tail(250)
        seeded = [{"session": str(d), **{k: float(v) for k, v in row.items()}} for d, row in j.iterrows()]
        live = [r for r in state.track if seeded and r["session"] > seeded[-1]["session"]]
        state.track = (seeded + live)[-500:]
    if verdicts["ranker_open"]["promoted"]:
        ref = evidence["ranker_open"]
    elif verdicts["ranker"]["promoted"]:
        ref = evidence["ranker"]
    else:
        ref = evidence["rule"]
    state.expected_bps = float(ref.get("net_bps_per_trade", state.expected_bps))
    state.save()
    report = {"at": datetime.now().isoformat(timespec="seconds"), "verdicts": verdicts,
              "promoted": verdicts["ranker"]["promoted"], "challenger": verdicts["ranker"]["challenger"],
              **evidence}
    REPORTS.mkdir(parents=True, exist_ok=True)
    from nse_intraday_ai.atomic_io import atomic_write_json
    atomic_write_json(REPORTS / "weekly_report.json", report)
    return report
