"""Strategy logic for the PRO4 cloud scanner. Pure functions, no network.

Strategies
  connors      Connors RSI-2 (H1), v3 Dec 2026 (EUR/USD, GBP/USD, USD/CHF, NZD/USD, EUR/JPY).
               Target = full distance to the 5-hour average; once price covers 60% of it, the stop moves to
               +55% of it. The 1st Friday of the month (US jobs report) is skipped. A trade still
               losing 30 hours after entry is closed at the market.
               A pair can override any "strategy" setting with its own "overrides" block in config.json.
  nzd_dip      NZD/USD TEST strategy (paper only until it passes its live test)
  eurchf_stoch EUR/CHF TEST strategy (paper only until it passes its live test)

Time convention: timestamps are "New York minutes since 1970-01-01" (naive NY wall-clock minutes), as requested
from Twelve Data with timezone=America/New_York. A 5-minute bar starting at t closes at t + 5.
"""
import datetime
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

USD_PER = {"USD": 1.0, "JPY": 1 / 157.0, "GBP": 1.32, "CHF": 1 / 0.84, "CAD": 1 / 1.42, "EUR": 1.10, "AUD": 0.66, "NZD": 0.55}
def st_for(cfg, pair):
    """The strategy settings for one pair: the shared block plus that pair's overrides."""
    return dict(cfg["strategy"], **cfg["pairs"].get(pair, {}).get("overrides", {}))


STRATEGY_NAMES = {"connors": "Connors RSI-2 (H1)", "nzd_dip": "NZD dip-buy (TEST)", "eurchf_stoch": "EUR/CHF stoch reversal (TEST)"}


def pip(pair): return 1e-2 if "JPY" in pair else 1e-4
def digits(pair): return 3 if "JPY" in pair else 5


def pip_value_per_lot(pair, price, rates=None):
    """USD value of one pip on one standard lot."""
    base, quote = pair.split("/"); units = pip(pair) * 100000
    if quote == "USD": return 10.0
    if base == "USD": return units / price
    r = (rates or {}).get(quote) or USD_PER[quote]
    return units * r


def market_open(t):
    tod = t % 1440; dow = ((t // 1440) + 4) % 7                 # 0 = Sunday
    if dow == 6: return False
    if dow == 5 and tod >= 17 * 60: return False
    if dow == 0 and tod < 17 * 60: return False
    return True


def parse_window(s):
    a, b = s.replace(" ", "").split("-")
    f = lambda x: int(x.split(":")[0]) * 60 + int(x.split(":")[1])
    return f(a), f(b)


def in_window(m, w):
    s, e = w
    if s == e: return False
    return (s <= m < e) if s < e else (m >= s or m < e)


# ---------------- indicators (MetaTrader formulas) ----------------
def sma(x, p):
    """Window average; like numpy convolve, only windows that contain a NaN are NaN."""
    x = np.asarray(x, float); out = np.full(len(x), np.nan)
    if len(x) >= p: out[p - 1:] = sliding_window_view(x, p).mean(axis=1)
    return out


def rolling_std(x, p):
    m = sma(x, p); m2 = sma(np.asarray(x, float) ** 2, p)
    return np.sqrt(np.maximum(m2 - m * m, 0))


def rolling_min(x, p):
    out = np.full(len(x), np.nan); out[p - 1:] = sliding_window_view(np.asarray(x, float), p).min(axis=1); return out


def rolling_max(x, p):
    out = np.full(len(x), np.nan); out[p - 1:] = sliding_window_view(np.asarray(x, float), p).max(axis=1); return out


def pct_rank(x, p):
    out = np.full(len(x), np.nan)
    w = sliding_window_view(np.nan_to_num(np.asarray(x, float), nan=np.inf), p)
    out[p - 1:] = (w < w[:, -1:]).sum(axis=1) / (p - 1)
    return out


def rsi_wilder(c, p):
    n = len(c); r = np.full(n, np.nan)
    if n <= p: return r
    d = np.diff(c); g = np.where(d > 0, d, 0.0); l = np.where(d < 0, -d, 0.0)
    ag = g[:p].mean(); al = l[:p].mean()
    r[p] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    for i in range(p + 1, n):
        ag = (ag * (p - 1) + g[i - 1]) / p; al = (al * (p - 1) + l[i - 1]) / p
        r[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return r


def true_range(h, l, c):
    pc = np.r_[c[0], c[:-1]]
    return np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))


def adx_wilder(h, l, c, p=14):
    n = len(c); out = np.full(n, np.nan)
    if n < 2 * p + 2: return out
    sTR = sP = sM = 0.0; adx = 0.0; dxs = 0.0; cnt = 0
    for i in range(1, n):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        up = h[i] - h[i - 1]; dn = l[i - 1] - l[i]
        pdm = up if (up > dn and up > 0) else 0.0
        mdm = dn if (dn > up and dn > 0) else 0.0
        if i <= p:
            sTR += tr; sP += pdm; sM += mdm
            if i < p: continue
        else:
            sTR = sTR - sTR / p + tr; sP = sP - sP / p + pdm; sM = sM - sM / p + mdm
        pdi = 100 * sP / sTR if sTR > 0 else 0.0
        mdi = 100 * sM / sTR if sTR > 0 else 0.0
        dx = 100 * abs(pdi - mdi) / (pdi + mdi) if (pdi + mdi) > 0 else 0.0
        if cnt < p:
            dxs += dx; cnt += 1
            if cnt == p: adx = dxs / p; out[i] = adx
        else:
            adx = (adx * (p - 1) + dx) / p; out[i] = adx
    return out


# ---------------- shared hourly features ----------------
def build(bars, pair, cfg):
    """bars: numpy arrays t,o,h,l,c (5-minute, closed, market hours only). Hourly bars + every indicator used."""
    st = cfg["strategy"]; t = bars["t"]; key = (t // 60) * 60
    starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1]; ends = np.r_[starts[1:], len(t)]
    h1 = dict(t=key[starts], c=bars["c"][ends - 1], h=np.maximum.reduceat(bars["h"], starts), l=np.minimum.reduceat(bars["l"], starts))
    J = np.searchsorted(h1["t"] + 60, t + 5, side="right") - 1          # last hourly bar closed at each 5-min close
    nb = np.r_[True, J[1:] != J[:-1]]                                     # this 5-min close is an hourly close
    c1 = h1["c"]
    lo14, hi14 = rolling_min(h1["l"], 14), rolling_max(h1["h"], 14)
    raw = (c1 - lo14) / np.where(hi14 - lo14 > 0, hi14 - lo14, np.nan)
    Ks = sma(np.nan_to_num(100 * raw, nan=50), 3); D = sma(Ks, 3)
    mid, sd = sma(c1, 20), rolling_std(c1, 20)
    return dict(pair=pair, pip=pip(pair), bars=bars, h1=h1, J=J, nb=nb,
                sma_trend=sma(c1, st["trend_sma_hours"]), sma200=sma(c1, 200), sma_target=sma(c1, st["target_sma_hours"]),
                rsi2=rsi_wilder(c1, 2), adx=adx_wilder(h1["h"], h1["l"], c1, 14), atr=sma(true_range(h1["h"], h1["l"], c1), 14),
                stoch_raw=raw, Ks=Ks, D=D, bbw=pct_rank(4 * sd / mid, 100))


def evaluate(F, i, cfg, strat="connors"):
    """Conditions at the close of 5-minute bar i (using the last closed hourly bar)."""
    st = st_for(cfg, F["pair"]); j = int(F["J"][i])
    if j < 1: return None
    T = int(F["bars"]["t"][i] + 5); m = T % 1440; dow = ((T // 1440) + 4) % 7
    fresh = bool(F["nb"][i]); P = lambda k: float(F[k][j])
    if strat == "connors":
        vals = dict(close_h1=float(F["h1"]["c"][j]), sma_trend=P("sma_trend"), rsi2=P("rsi2"), adx=P("adx"), atr_pips=P("atr") / F["pip"])
        if any(np.isnan(v) for v in vals.values()): return None
        d = datetime.datetime(1970, 1, 1) + datetime.timedelta(minutes=T)
        jobs_friday = bool(st.get("skip_jobs_friday")) and d.weekday() == 4 and d.day <= 7
        ses = in_window(m, parse_window(st["session_ny"])) and not in_window(m, parse_window(st["rollover_block_ny"])) and not jobs_friday
        L = st["rsi2_threshold"]
        buy = [ses and fresh, vals["close_h1"] > vals["sma_trend"], vals["rsi2"] < L, vals["adx"] > st["min_adx"]]
        sell = [ses and fresh, vals["close_h1"] < vals["sma_trend"], vals["rsi2"] > 100 - L, vals["adx"] > st["min_adx"]]
        adx_lbl = f"ADX > {st['min_adx']}" if st["min_adx"] > 0 else "ADX (not used for this pair)"
        labels = ["Hourly close in session", "Trend (200-hr avg)", f"RSI(2) < {L}", adx_lbl]
        slabels = ["Hourly close in session", "Trend (200-hr avg)", f"RSI(2) > {100 - L}", adx_lbl]
        show = dict(rsi2=vals["rsi2"], adx=vals["adx"], trend="up" if vals["close_h1"] > vals["sma_trend"] else "down", jobs_friday=jobs_friday)
    else:
        ses = (420 <= m < 960) and not (dow == 5 and m >= 900)
        bar_c, bar_o = float(F["bars"]["c"][i]), float(F["bars"]["o"][i])
        if strat == "nzd_dip":
            c, s, r, sr = float(F["h1"]["c"][j]), P("sma200"), P("rsi2"), P("stoch_raw")
            buy = [ses and fresh, c > s, r < 15, sr < 0.15, bar_c > bar_o]
            sell = [ses and fresh, c < s, r > 85, sr > 0.85, bar_c < bar_o]
            labels = ["Hourly close in session", "Above 200-hr avg", "RSI(2) < 15", "Stochastic bottom 15%", "Bullish 5-min candle"]
            slabels = ["Hourly close in session", "Below 200-hr avg", "RSI(2) > 85", "Stochastic top 15%", "Bearish 5-min candle"]
            show = dict(rsi2=r, stoch=sr * 100 if sr == sr else float("nan"), trend="up" if c > s else "down")
        else:   # eurchf_stoch
            k, d, kp, dp, ax, w = P("Ks"), P("D"), float(F["Ks"][j - 1]), float(F["D"][j - 1]), P("adx"), P("bbw")
            buy = [ses and fresh, k > d and kp <= dp and k < 20, ax > 25, w > 0.7]
            sell = [ses and fresh, k < d and kp >= dp and k > 80, ax > 25, w > 0.7]
            labels = ["Hourly close in session", "Stoch crosses up below 20", "ADX > 25", "Bollinger width top 30%"]
            slabels = ["Hourly close in session", "Stoch crosses down above 80", "ADX > 25", "Bollinger width top 30%"]
            show = dict(stoch_k=k, adx=ax, bb_width_rank=w * 100 if w == w else float("nan"))
        vals = dict(atr_pips=P("atr") / F["pip"])
    buy = [bool(x) for x in buy]; sell = [bool(x) for x in sell]
    out = dict(close_time=T, h1_start=int(F["h1"]["t"][j]), buy=buy, sell=sell, buy_labels=labels, sell_labels=slabels,
               signal="BUY" if all(buy) else "SELL" if all(sell) else None, atr_pips=vals["atr_pips"])
    out.update({k: (None if (isinstance(v, float) and v != v) else (round(v, 1) if isinstance(v, float) else v)) for k, v in show.items()})
    return out


def make_trade(F, i, side, entry_bid, cfg, now_t, strat="connors", rates=None):
    pair = F["pair"]; st = st_for(cfg, pair); p = F["pip"]; j = int(F["J"][i])
    spr = cfg["pairs"][pair]["spread_pips"] * p
    entry = entry_bid + spr if side == "BUY" else entry_bid
    pv = pip_value_per_lot(pair, entry_bid, rates)
    comm_p = cfg["commission_usd_per_lot_round_trip"] / pv
    hold = None; lock = None
    if strat == "connors":
        sl_p = round(max(st["stop_atr_multiple"] * F["atr"][j] / p, 4.0), 1)
        dist = (F["sma_target"][j] - entry) / p if side == "BUY" else (entry - F["sma_target"][j]) / p
        tp_p = round(st["tp_fraction_to_target_sma"] * dist, 1)
        if not (tp_p >= st["min_tp_pips"]): return None
        if st.get("lock_stop_fraction", 0) > 0:
            full = tp_p / st["tp_fraction_to_target_sma"]
            lock = (st["lock_at_fraction"] * full, st["lock_stop_fraction"] * full * p)          # (trigger pips, new-stop offset in price)
    elif strat == "nzd_dip":
        tp_p = round(3.0 / (pv * 0.03) + comm_p, 1); sl_p = round(tp_p * 4.0, 1); hold = 288
    else:
        a = F["atr"][j] / p
        if not (a > 0): return None
        tp_p = round(max(0.5 * a, 3.0), 1); sl_p = round(max(2.0 * a, 4.0), 1); hold = 864
    sgn = 1 if side == "BUY" else -1
    return dict(pair=pair, side=side, strategy=strat, signal_time=int(F["bars"]["t"][i] + 5), opened_time=int(now_t),
                entry=float(entry), sl=float(entry - sgn * sl_p * p), tp=float(entry + sgn * tp_p * p),
                sl_pips=float(sl_p), tp_pips=float(tp_p), spread=float(spr), comm_pips=float(comm_p),
                hold_bars=hold, stepped=0, status="OPEN",
                cut_h=float(st.get("close_losing_after_hours", 0) or 0) if strat == "connors" else 0.0,
                **({} if lock is None else dict(lock_trig=float(lock[0]), lock_buf=float(lock[1]), locked=False,
                                               lock_trig_px=float(entry + sgn * lock[0] * p), lock_sl=float(entry + sgn * lock[1]))))


def step_trade(tr, h, l, c, t=None):
    """One 5-minute bar (bid). Time exit on the final bar first (if any), then SL, then TP."""
    sp = tr["spread"]; pp = 1e-2 if "JPY" in tr["pair"] else 1e-4
    stop_name = "LOCK" if tr.get("locked") else "SL"
    if tr.get("hold_bars"):
        tr["stepped"] = tr.get("stepped", 0) + 1
        if tr["stepped"] >= tr["hold_bars"]:
            return "TIME", (c if tr["side"] == "BUY" else c + sp)
    if tr["side"] == "BUY":
        if l <= tr["sl"]: return stop_name, tr["sl"]
        if h >= tr["tp"]: return "TP", tr["tp"]
        if "lock_trig" in tr and not tr["locked"] and h - tr["entry"] >= tr["lock_trig"] * pp:
            tr["sl"] = tr["entry"] + tr["lock_buf"]; tr["locked"] = True
            if c <= tr["sl"]: return "LOCK", c                                  # bar closed back below the new stop: out at market
        if tr.get("cut_h") and t is not None and not tr.get("locked") and t + 5 - tr["signal_time"] >= tr["cut_h"] * 60 and c < tr["entry"]:
            return "TIME", c                                                    # still losing after the time limit
    else:
        if h + sp >= tr["sl"]: return stop_name, tr["sl"]
        if l + sp <= tr["tp"]: return "TP", tr["tp"]
        if "lock_trig" in tr and not tr["locked"] and tr["entry"] - (l + sp) >= tr["lock_trig"] * pp:
            tr["sl"] = tr["entry"] - tr["lock_buf"]; tr["locked"] = True
            if c + sp >= tr["sl"]: return "LOCK", c + sp
        if tr.get("cut_h") and t is not None and not tr.get("locked") and t + 5 - tr["signal_time"] >= tr["cut_h"] * 60 and c + sp > tr["entry"]:
            return "TIME", c + sp
    return None


# ---------------- live test for TEST strategies ----------------
TEST_RULES = dict(min_trades=15, min_win=0.80, fail_after=10, fail_win=0.70)


def test_status(journal, pair):
    L = [j for j in journal if j["pair"] == pair and j.get("test") and j["status"] in ("TP", "SL", "TIME")]
    n = len(L); wins = sum(1 for j in L if j["pips"] > 0); avgR = sum(j["R"] for j in L) / n if n else 0.0
    win = wins / n if n else 0.0
    if n >= TEST_RULES["min_trades"] and win >= TEST_RULES["min_win"] and avgR > 0: st = "passed"
    elif n >= TEST_RULES["fail_after"] and (win < TEST_RULES["fail_win"] or avgR < 0): st = "failing"
    else: st = "testing"
    return st, dict(n=n, win=win, avgR=avgR)


# ---------------- 4h FADE (brother's outside close + rejection, tested version), v4 Dec 2026 ----------------
# 4h candles start at 17:00 NY (17, 21, 1, 5, 9, 13). Signal candle C (just closed) after B and A:
#   B closed outside A; colours flip; C is neither inside nor outside B; C poked past B's high (bull) / low (bear)
#   and closed back inside B; C starts inside the fade window (default 02:00-11:00 NY = the 05:00 and 09:00 candles);
#   C's range >= min_atr x ATR(14, 4h, Wilder). Above the 17:00 NY daily open -> SELL LIMIT at C's high, else
#   BUY LIMIT at C's low. Valid during the next 4h candle only. Stop = stop_x x range, target = target_x x stop.
def agg_4h(bars):
    out = []
    for t, o, h, l, c in zip(bars["t"], bars["o"], bars["h"], bars["l"], bars["c"]):
        k = int((int(t) - 1020) // 240) * 240 + 1020
        if out and out[-1]["t"] == k:
            b = out[-1]; b["h"] = max(b["h"], float(h)); b["l"] = min(b["l"], float(l)); b["c"] = float(c)
        else:
            out.append(dict(t=k, o=float(o), h=float(h), l=float(l), c=float(c)))
    return out


def build_fade(bars, pair):
    H = agg_4h(bars); atr = []; do = []; a = 0.0; dk = None; d_open = float("nan")
    for i, b in enumerate(H):
        tr = max(b["h"] - b["l"], abs(b["h"] - H[i - 1]["c"]), abs(b["l"] - H[i - 1]["c"])) if i else b["h"] - b["l"]
        a = (a * 13 + tr) / 14 if i else tr; atr.append(a)
        d = (b["t"] - 1020) // 1440
        if d != dk: dk = d; d_open = b["o"]
        do.append(d_open)
    return dict(pair=pair, pip=pip(pair), H=H, atr=atr, do=do)


def fade_order(F, i, fc):
    H = F["H"]
    if i < 16: return None
    A, B, C = H[i - 2], H[i - 1], H[i]
    if not (B["c"] > A["h"] or B["c"] < A["l"]): return None
    p_bull, p_bear, s_bull, s_bear = B["c"] > B["o"], B["c"] < B["o"], C["c"] > C["o"], C["c"] < C["o"]
    if not ((p_bull and s_bear) or (p_bear and s_bull)): return None
    if C["h"] < B["h"] and C["l"] > B["l"]: return None
    if C["h"] > B["h"] and C["l"] < B["l"]: return None
    if not ((s_bull and C["h"] >= B["h"]) or (s_bear and C["l"] <= B["l"])): return None
    if not (B["l"] <= C["c"] <= B["h"]): return None
    if not in_window(C["t"] % 1440, parse_window(fc.get("window_ny", "02:00-11:00"))): return None
    rg = C["h"] - C["l"]
    if not (rg >= fc.get("min_atr", 1.25) * F["atr"][i]): return None
    sell = C["c"] > F["do"][i]; entry = C["h"] if sell else C["l"]; R = fc.get("stop_x", 2.0) * rg; T = fc.get("target_x", 0.75) * R
    return dict(pair=F["pair"], side="SELL" if sell else "BUY", entry=entry, sl=entry + R if sell else entry - R, tp=entry - T if sell else entry + T,
                sl_pips=round(R / F["pip"], 1), tp_pips=round(T / F["pip"], 1), valid_from=C["t"] + 240, valid_until=C["t"] + 480, signal_time=C["t"])


def fade_fill(o, h, l, spr):
    """Does a 5-minute bar (bid) fill the limit order? SELL fills on the bid, BUY on the ask."""
    return h >= o["entry"] if o["side"] == "SELL" else l + spr <= o["entry"]


def fade_step(tr, h, l, spr):
    """SL checked before TP inside a bar, like the backtest."""
    if tr["side"] == "BUY":
        if l <= tr["sl"]: return "SL", tr["sl"]
        if h >= tr["tp"]: return "TP", tr["tp"]
    else:
        if h + spr >= tr["sl"]: return "SL", tr["sl"]
        if l + spr <= tr["tp"]: return "TP", tr["tp"]
    return None
