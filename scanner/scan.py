"""PRO4 cloud scanner — one run. GitHub Actions calls it on a schedule.

Each run, for every enabled pair:
  * if a new hourly close needs checking or a paper trade is open, pulls the last 5,000 five-minute bars
    from Twelve Data (1 API credit);
  * follows the open paper trade bar by bar to TP / SL / time exit;
  * checks the newest hourly close with that pair's strategy and opens a paper trade on a signal;
  * sends phone pushes through ntfy and writes docs/data/{journal,state,status}.json for the dashboard.
"""
import json, os, sys, datetime, urllib.request, urllib.parse
from zoneinfo import ZoneInfo
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import strategy as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "docs", "data")
NY = ZoneInfo("America/New_York")


def load(name, default):
    try:
        with open(os.path.join(DATA, name)) as f: return json.load(f)
    except Exception: return default


def save(name, obj):
    with open(os.path.join(DATA, name), "w") as f: json.dump(obj, f, indent=1)


def now_ny_minutes():
    d = datetime.datetime.now(NY)
    return int(datetime.datetime(d.year, d.month, d.day, d.hour, d.minute, tzinfo=datetime.timezone.utc).timestamp() // 60) + d.second / 60


def fmt(t):
    return (datetime.datetime(1970, 1, 1) + datetime.timedelta(minutes=int(t))).strftime("%Y-%m-%d %H:%M")


def parse_dt(s):
    d = datetime.datetime.strptime(s if len(s) > 10 else s + " 00:00:00", "%Y-%m-%d %H:%M:%S")
    return int((d - datetime.datetime(1970, 1, 1)).total_seconds() // 60)


def fetch_m5(pair, key, outputsize=5000):
    q = urllib.parse.urlencode(dict(symbol=pair, interval="5min", outputsize=outputsize, timezone="America/New_York", order="asc", apikey=key))
    with urllib.request.urlopen(f"https://api.twelvedata.com/time_series?{q}", timeout=30) as r:
        js = json.load(r)
    if js.get("status") == "error" or "values" not in js:
        raise RuntimeError(js.get("message", "no data"))
    return sorted(((parse_dt(v["datetime"]), float(v["open"]), float(v["high"]), float(v["low"]), float(v["close"])) for v in js["values"]),
                  key=lambda x: x[0])


def push(title, body, kind, cfg):
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic: return
    headers = {"Title": title.encode("ascii", "ignore").decode(), "Priority": "high" if kind in ("BUY", "SELL", "LOCK") else "default",
               "Tags": {"BUY": "green_circle", "SELL": "red_circle", "LOCK": "pencil2", "WARN": "warning"}.get(kind, "bell")}
    if cfg.get("dashboard_url"): headers["Click"] = cfg["dashboard_url"]
    try:
        urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{urllib.parse.quote(topic)}", data=body.encode(), headers=headers), timeout=15)
    except Exception as e:
        print("ntfy failed:", e)


def run(now=None, fetch=None, notify=None, quiet=False, follow_every=0):
    with open(os.path.join(ROOT, "config.json")) as f: cfg = json.load(f)
    now = now_ny_minutes() if now is None else now
    fetch = fetch or (lambda p: fetch_m5(p, os.environ.get("TWELVE_DATA_KEY", "")))
    notify = notify or (lambda title, body, kind: push(title, body, kind, cfg))
    journal = load("journal.json", []); state = load("state.json", {}); status = load("status.json", {})
    for k in ("last_eval", "open", "credits", "test_state", "rates", "extra", "fade", "fade_sig", "last_fetch"): state.setdefault(k, {})
    fc = cfg.get("fade", {}); max_open = max(1, int(cfg.get("max_open_per_pair", 1)))
    st = cfg["strategy"]; day = fmt(now)[:10]
    credits = state["credits"].get(day, 0); log = []; pairs_status = {}
    last_h1_close = int(now // 60) * 60
    max_entry = cfg.get("max_entry_delay_minutes", cfg["max_signal_delay_minutes"])
    force = os.environ.get("FORCE_SCAN") == "1"      # manual "Run workflow": refresh every pair's readings
    # credit guard (free Twelve Data plan = 800 a day): follow open trades less often as credits run low
    if credits >= 760: follow_every = 10 ** 6          # hourly-close checks only
    elif credits >= 650: follow_every = max(follow_every, 10)
    for pair, pc in cfg["pairs"].items():
        if not pc.get("on"): continue
        strat = pc.get("strategy", "connors"); test = bool(pc.get("test"))
        ses = S.parse_window(S.st_for(cfg, pair)["session_ny"] if strat == "connors" else "07:00-16:00")
        info = dict(strategy=S.STRATEGY_NAMES[strat], test=test, spread=pc["spread_pips"])
        open_tr = state["open"].get(pair); extras = state["extra"].setdefault(pair, []); fd = state["fade"].get(pair)
        needs_eval = (state["last_eval"].get(pair, 0) < last_h1_close and S.in_window(last_h1_close % 1440, ses)
                      and S.market_open(last_h1_close - 5) and now - last_h1_close <= cfg["max_signal_delay_minutes"])
        has_open = bool(open_tr or extras or fd)
        follow_due = has_open and (not follow_every or now - state["last_fetch"].get(pair, 0) >= follow_every - 0.05)
        if not needs_eval and not force and not follow_due:
            prev = status.get("pairs", {}).get(pair, {})
            if not has_open: prev.update(info, note="Outside session" if not S.in_window(int(now) % 1440, ses) else "Waiting for the next hourly close")
            pairs_status[pair] = prev; continue
        try:
            rows = fetch(pair); credits += 1; state["last_fetch"][pair] = now
        except Exception as e:
            pairs_status[pair] = dict(status.get("pairs", {}).get(pair, {}), **info, note=f"Data error: {e}"); log.append(f"{fmt(now)} {pair}: data error {e}"); continue
        rows = [r for r in rows if r[0] + 5 <= now + 0.05 and S.market_open(r[0])]
        if len(rows) < 2600:
            pairs_status[pair] = dict(info, note="Not enough history"); continue
        a = np.array(rows); bars = dict(t=a[:, 0].astype(np.int64), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4])
        F = S.build(bars, pair, cfg); n = len(bars["t"]); last = n - 1
        price = float(bars["c"][last])
        base, quote = pair.split("/")                                  # live USD conversion rates for cross pip values
        if pair == "USD/JPY": state["rates"]["JPY"] = 1 / price
        if pair == "USD/CHF": state["rates"]["CHF"] = 1 / price
        if pair == "GBP/USD": state["rates"]["GBP"] = price
        if pair == "EUR/USD": state["rates"]["EUR"] = price
        rates = state["rates"]; d = S.digits(pair)
        def close_out(tr, why, px, k, tag=""):
            sgn = 1 if tr["side"] == "BUY" else -1
            pips = sgn * (px - tr["entry"]) / F["pip"] - tr["comm_pips"]
            pv = S.pip_value_per_lot(pair, px, rates)
            for jr in journal:
                if jr["id"] == tr["id"]:
                    jr.update(status=why, exit=px, exit_time=int(bars["t"][k] + 5), pips=round(pips, 1), R=round(pips / tr["sl_pips"], 3),
                              usd=round(pips * pv * jr["lots"], 2))
            tag = tag or ("TEST " if tr.get("test") else "")
            notify(f"{tag}{pair} {tr['side']} closed: {why} ({pips:+.1f} pips, ${pips * pv * tr['lots']:+.2f})",
                   f"Entry {tr['entry']:.{d}f} -> exit {px:.{d}f} at {fmt(bars['t'][k] + 5)} NY", "CLOSE")
            log.append(f"{fmt(now)} {pair}: {tag}closed {why} {pips:+.1f}p")

        def follow(tr):
            """Step a Connors paper trade through the new bars. True if it closed."""
            for k in range(n):
                if bars["t"][k] < tr["next_t"]: continue
                was_locked = tr.get("locked", False)
                res = S.step_trade(tr, bars["h"][k], bars["l"][k], bars["c"][k], int(bars["t"][k]))
                tr["next_t"] = int(bars["t"][k] + 5)
                if tr.get("locked") and not was_locked and not (res and res[0] == "LOCK" and res[1] == bars["c"][k]):
                    notify(f"MOVE STOP {pair} {tr['side']}: SL to {tr['sl']:.{d}f}",
                           f"Lock reached at {fmt(bars['t'][k] + 5)} NY ({tr['lock_trig_px']:.{d}f}). Move the stop loss to {tr['sl']:.{d}f} to lock in profit.\n"
                           + f"Entry {tr['entry']:.{d}f} · TP stays {tr['tp']:.{d}f}. The MT5 bot does this by itself; this is for trades you placed by hand.", "LOCK")
                    log.append(f"{fmt(now)} {pair}: lock reached, move SL to {tr['sl']:.{d}f}")
                if res:
                    close_out(tr, res[0], res[1], k, "" if tr is open_tr else "(extra) "); return True
            return False

        # --- follow the open paper trades (up to max_open_per_pair Connors trades) ---
        if open_tr and follow(open_tr):
            state["open"].pop(pair, None); open_tr = None
            if test:   # live-test grading for TEST strategies
                ts, s_ = S.test_status(journal, pair); prev = state["test_state"].get(pair, "testing")
                if ts != prev:
                    state["test_state"][pair] = ts
                    if ts == "passed":
                        notify(f"{pair} PASSED its live test", f"{s_['n']} paper trades, {s_['win']:.0%} wins, {s_['avgR']:+.2f}R per trade. Its grade is now a letter and alerts no longer say paper only. Start at 0.01-0.03 lot.", "INFO")
                    elif ts == "failing":
                        notify(f"{pair} is failing its live test", f"{s_['n']} paper trades, {s_['win']:.0%} wins, {s_['avgR']:+.2f}R per trade. Consider switching it off (config.json: \"on\": false).", "WARN")
        extras[:] = [tr for tr in extras if not follow(tr)]
        if not open_tr and extras: open_tr = extras.pop(0); state["open"][pair] = open_tr      # the oldest extra becomes the main trade

        # --- 4h fade: pending limit order -> filled -> closed ---
        spr_px = pc["spread_pips"] * F["pip"]
        if fd:
            for k in range(n):
                t5 = int(bars["t"][k])
                if t5 < fd["next_t"]: continue
                fd["next_t"] = t5 + 5
                if fd["status"] == "PENDING":
                    if t5 >= fd["valid_until"]:
                        log.append(f"{fmt(now)} {pair}: 4h fade {fd['side']} LIMIT expired (not filled)")
                        notify(f"{pair} 4h fade order expired", f"{fd['side']} LIMIT {fd['entry']:.{d}f} was not filled by {fmt(fd['valid_until'])[11:]} NY. Cancel it if it is still in MT5 (the bot does this).", "INFO")
                        fd = None; break
                    if t5 >= fd["valid_from"] and S.fade_fill(fd, bars["h"][k], bars["l"][k], spr_px):
                        fd["status"] = "OPEN"; fd["opened_time"] = t5
                        journal.insert(0, dict(id=fd["id"], pair=pair, side=fd["side"], strategy="4h fade", test=False, signal_time=fd["signal_time"], opened_time=t5,
                                               entry=fd["entry"], sl=fd["sl"], tp=fd["tp"], sl_pips=fd["sl_pips"], tp_pips=fd["tp_pips"], lots=fd["lots"], status="OPEN"))
                        notify(f"{pair} 4h fade FILLED: {fd['side']} @ {fd['entry']:.{d}f}", f"TP {fd['tp']:.{d}f}  SL {fd['sl']:.{d}f}  lot {fd['lots']:.2f}", fd["side"])
                        log.append(f"{fmt(now)} {pair}: 4h fade {fd['side']} filled @ {fd['entry']:.{d}f}")
                        continue
                else:
                    res = S.fade_step(fd, bars["h"][k], bars["l"][k], spr_px)
                    if res: close_out(fd, res[0], res[1], k, "4h fade "); fd = None; break
        if fc.get("on") and pc.get("fade", True):
            FD = S.build_fade(bars, pair); H = FD["H"]; i4 = len(H) - 1
            while i4 >= 0 and H[i4]["t"] + 240 > now: i4 -= 1          # last COMPLETE 4h candle
            o = S.fade_order(FD, i4, fc) if i4 >= 16 else None
            if o and now < o["valid_until"] and state["fade_sig"].get(pair) != o["signal_time"]:
                state["fade_sig"][pair] = o["signal_time"]
                if fd:
                    log.append(f"{fmt(now)} {pair}: 4h fade {o['side']} ignored (one fade per pair already working)")
                else:
                    pv = S.pip_value_per_lot(pair, o["entry"], rates); comm_p = cfg["commission_usd_per_lot_round_trip"] / pv; lots = float(fc.get("lot", 0.02))
                    fd = dict(o, id=f"{o['signal_time']}-{pair.replace('/', '')}-fade", status="PENDING", next_t=int(o["valid_from"]), lots=lots,
                              comm_pips=float(comm_p), spread=float(spr_px), fade=True, pending=True)
                    notify(f"4h FADE {o['side']} LIMIT {pair} @ {o['entry']:.{d}f} | TP {o['tp']:.{d}f} | SL {o['sl']:.{d}f}",
                           f"Brother's 4h fade: place a {o['side']} LIMIT at the 4h signal candle's {'high' if o['side'] == 'SELL' else 'low'} {o['entry']:.{d}f}.\n"
                           + f"Valid until {fmt(o['valid_until'])[11:]} NY, then cancel it (the MT5 bot places and cancels it).\n"
                           + f"TP {o['tp']:.{d}f} (+{o['tp_pips']}p)  SL {o['sl']:.{d}f} (-{o['sl_pips']}p)\n"
                           + f"Lot {lots:.2f}: win ~ +${(o['tp_pips'] - comm_p) * pv * lots:.2f}, loss ~ -${(o['sl_pips'] + comm_p) * pv * lots:.2f}.", o["side"])
                    log.append(f"{fmt(now)} {pair}: 4h fade {o['side']} LIMIT @ {o['entry']:.{d}f}")
        if fd: fd["pending"] = fd["status"] == "PENDING"; state["fade"][pair] = fd
        else: state["fade"].pop(pair, None)

        # --- check the newest hourly close ---
        i_sig = None
        for k in range(last, max(-1, last - 15), -1):
            if F["nb"][k]: i_sig = k; break
        ev = S.evaluate(F, i_sig if i_sig is not None else last, cfg, strat)
        if needs_eval and i_sig is not None and int(bars["t"][i_sig] + 5) == last_h1_close:
            state["last_eval"][pair] = last_h1_close
            late = now - last_h1_close
            passed = test and state["test_state"].get(pair) == "passed"
            label = ("PASSED TEST " if passed else "TEST paper only ") if test else ""
            if ev and ev["signal"] and late > max_entry:
                log.append(f"{fmt(now)} {pair}: {ev['signal']} skipped (scan {late:.0f} min late)")
            elif ev and ev["signal"]:
                if open_tr and 1 + len(extras) >= max_open:
                    log.append(f"{fmt(now)} {pair}: {ev['signal']} ignored ({1 + len(extras)} trades already open)")
                else:
                    tr = S.make_trade(F, i_sig, ev["signal"], price, cfg, now, strat, rates)
                    if tr is None:
                        log.append(f"{fmt(now)} {pair}: {ev['signal']} skipped (target too small)")
                    else:
                        pv = S.pip_value_per_lot(pair, tr["entry"], rates)
                        lots = cfg.get("fixed_lot") or max(0.01, int(cfg["balance_usd"] * cfg["risk_percent"] / 100 / (tr["sl_pips"] * pv) * 100 + 1e-9) / 100)
                        tr.update(id=f"{tr['signal_time']}-{pair.replace('/', '')}", next_t=int(bars["t"][last] + 5), lots=lots, test=test)
                        if open_tr: extras.append(tr)
                        else: state["open"][pair] = tr; open_tr = tr
                        journal.insert(0, dict(id=tr["id"], pair=pair, side=tr["side"], strategy=S.STRATEGY_NAMES[strat], test=test,
                                               signal_time=tr["signal_time"], opened_time=int(now), entry=tr["entry"], sl=tr["sl"], tp=tr["tp"],
                                               sl_pips=tr["sl_pips"], tp_pips=tr["tp_pips"], lots=lots, status="OPEN"))
                        win_usd = (tr["tp_pips"] - tr["comm_pips"]) * pv * lots; loss_usd = (tr["sl_pips"] + tr["comm_pips"]) * pv * lots
                        hold = f" Close by hand after {tr['hold_bars'] // 12}h if neither hits." if tr["hold_bars"] else ""
                        notify(f"{label}{tr['side']} {pair} @ {tr['entry']:.{d}f} | TP {tr['tp']:.{d}f} | SL {tr['sl']:.{d}f}",
                               (("TEST strategy, paper only. Don't use real money yet.\n" if test and not passed else "")
                                + f"{S.STRATEGY_NAMES[strat]} signal at the {fmt(tr['signal_time'])[11:]} NY hourly close.\n"
                                + f"TP {tr['tp']:.{d}f} (+{tr['tp_pips']}p)  SL {tr['sl']:.{d}f} (-{tr['sl_pips']}p)\n"
                                + (f"LOCK: when price reaches {tr['lock_trig_px']:.{d}f}, move SL to {tr['lock_sl']:.{d}f} (the MT5 bot does this).\n" if "lock_sl" in tr else "")
                                + (f"TIME: still below entry {tr['cut_h']:.0f}h after entry? Close it (the MT5 bot does this).\n" if tr.get("cut_h") else "")
                                + f"Lot {lots:.2f}: full win ~ +${win_usd:.2f}, loss ~ -${loss_usd:.2f}.{hold}"), tr["side"])
                        log.append(f"{fmt(now)} {pair}: {tr['side']} opened @ {tr['entry']:.{d}f}")
        if open_tr: state["open"][pair] = open_tr
        state["extra"][pair] = extras
        pairs_status[pair] = dict(info, price=price, bar_time=int(bars["t"][last] + 5), note="", eval=ev)
    state["credits"] = {day: credits}
    all_open = dict(state["open"])                       # what the phone dashboard lists: main + extra Connors trades + fades
    for p_, L in state["extra"].items():
        for q, tr in enumerate(L): all_open[f"{p_} #{q + 2}"] = tr
    for p_, f_ in state["fade"].items(): all_open[f"{p_} fade"] = f_
    test_info = {p: dict(zip(("state", "stats"), S.test_status(journal, p))) for p, pc in cfg["pairs"].items() if pc.get("on") and pc.get("test")}
    status = dict(last_run=int(now), last_run_text=fmt(now) + " NY" + (" (manual)" if force else ""), credits_today=credits, pairs=pairs_status, open=all_open,
                  log=(log + status.get("log", []))[:60], tests=test_info, test_rules=S.TEST_RULES, strategy=cfg["strategy"],
                  settings=dict(lot=cfg.get("fixed_lot"), commission=cfg["commission_usd_per_lot_round_trip"]))
    save("journal.json", journal); save("state.json", state); save("status.json", status)
    if not quiet: print(fmt(now), "credits", credits, log)
    return log


if __name__ == "__main__":
    run()
