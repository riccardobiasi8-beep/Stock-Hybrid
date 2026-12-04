"""
Strategia Ibrida — l'unica strategia di Stock Hybrid.

Unisce Sentinella Mercati (cosa comprare) e Stock Viewer (quando entrare):
  1. Qualità      aziende in utile, cassa positiva, debito sostenibile          (Sentinella)
  2. Prezzo       la base recente sta nella parte bassa del range a 5 anni       (Sentinella)
  3. Momento      rottura della base con volumi, media a 150 gg piatta o in      (Stock Viewer:
                  salita, prezzo non già scappato, mercato non ribassista         Weinstein 1→2)
  4. Stop         sotto la base appena rotta, tra -8% e -15%
  5. Uscita       metà al primo target (R/R 2,5), il resto con stop mobile a
                  3×ATR dal massimo, fino a +50% o 12 mesi

Le stesse funzioni (indicator_frame, signal_at, simulate) servono sia alla ricerca di oggi sia
al backtest: la strategia che si cerca è esattamente quella che si verifica.
La qualità (punto 1) si controlla solo oggi, perché i fondamentali storici non sono disponibili.
Questo file non usa Streamlit: si può testare da solo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from value import DEFAULT_VALUE_RULE, VALUE_RULES, metrics_at, metrics_from_info, value_check
from layers import (FX_TO_EUR_APPROX, MIN_LIQUIDITY_EUR, TAX_RATE, _f, earnings_warning,
                    fundamentals_layer, guess_currency, looks_like_fund, FUND_REASON,
                    sector_layer, sentiment_layer, INDEX_NAMES, YAHOO_SECTOR_NAME)

# ══════════════════════════════════════════════════════════════════════════════
# PARAMETRI DELLA STRATEGIA — gli unici. Il backtest prova varianti di questi valori.
# ══════════════════════════════════════════════════════════════════════════════
DEFAULT_PARAMS = {
    "max_range_pos": 0.40,     # la base deve stare nel 40% più basso del range a 5 anni
    "breakout_days": 10,       # la rottura deve essere avvenuta nelle ultime 10 sedute
    "vol_mult": 1.3,           # volume del giorno di rottura ≥ 1,3 × media a 3 mesi
    "max_extension": 0.08,     # prezzo al massimo +8% sopra la base (non già scappato)
    "min_ma150_slope": -0.3,   # media a 150 gg piatta o in salita (% in 20 sedute)
    "rsi_max": 75,             # niente ingressi con RSI sopra 75
    "stop_min": 0.08,          # stop almeno all'8% sotto l'entrata
    "stop_max": 0.15,          # e al massimo al 15%
    "rr1": 2.5,                # primo target = entrata + 2,5 × rischio: si vende metà
    "trail_mult": 3.0,         # poi stop mobile a 3 × ATR dal massimo di chiusura
    "final_target": 0.50,      # obiettivo finale +50%
    "max_days": 252,           # al massimo 12 mesi
}

BASE_WINDOW = 40          # sedute che definiscono la base
RANGE_WINDOW = 1260       # 5 anni di sedute
RANGE_MIN_PERIODS = 1000  # almeno ~4 anni di storico
MIN_HISTORY = RANGE_MIN_PERIODS
HISTORY_YEARS = 6         # anni di prezzi da scaricare per l'analisi di oggi
COST_PCT = 0.15           # costi per lato (commissioni + slittamento), in %
YEAR = 252

VERDICTS = {
    "segnale": "Segnale di entrata",
    "attendi": "Segnale, ma aspetta",
    "osservazione": "In osservazione",
    "scartato": "Scartato",
}


# ══════════════════════════════════════════════════════════════════════════════
# INDICATORI (una riga per seduta, solo dati passati)
# ══════════════════════════════════════════════════════════════════════════════
def _naive_index(index) -> pd.DatetimeIndex:
    idx = pd.to_datetime(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def indicator_frame(hist: pd.DataFrame):
    if hist is None or hist.empty:
        return None
    h = hist.dropna(subset=["Close", "High", "Low"])
    if len(h) < RANGE_MIN_PERIODS:
        return None
    close, high, low = (h[c].astype(float) for c in ("Close", "High", "Low"))
    open_ = h["Open"].astype(float).fillna(close) if "Open" in h else close
    volume = h["Volume"].astype(float).fillna(0) if "Volume" in h else pd.Series(0.0, index=h.index)

    prev = close.shift(1)
    true_range = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    ma150 = close.rolling(150).mean()
    low_5y = low.rolling(RANGE_WINDOW, min_periods=RANGE_MIN_PERIODS).min()
    high_5y = high.rolling(RANGE_WINDOW, min_periods=RANGE_MIN_PERIODS).max()
    base_low = low.shift(1).rolling(BASE_WINDOW).min()
    span = (high_5y - low_5y).replace(0, np.nan)

    frame = pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close, "volume": volume,
        "ma150": ma150,
        "ma150_slope": (ma150 / ma150.shift(20) - 1) * 100,
        "atr": true_range.ewm(alpha=1 / 14, adjust=False).mean(),
        "rsi": (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(100.0),
        "base_high": high.shift(1).rolling(BASE_WINDOW).max(),
        "base_low": base_low,
        "low_5y": low_5y, "high_5y": high_5y,
        "base_range_pos": (base_low - low_5y) / span,     # dove sta la base nel range a 5 anni (0 = minimi)
        "avg_volume": volume.shift(1).rolling(63).mean(),
        "liquidity": (close * volume).rolling(20).mean(),
    })
    frame.index = _naive_index(frame.index)
    return frame


def regime_frame(hist: pd.DataFrame):
    """Regime giorno per giorno di un indice: rialzista, neutro o ribassista (media a 200 gg)."""
    if hist is None or hist.empty:
        return None
    close = hist["Close"].dropna().astype(float)
    close.index = _naive_index(close.index)
    ma200 = close.rolling(200).mean()
    slope = ma200 / ma200.shift(20) - 1
    above = close > ma200
    regime = np.select([above & (slope > 0), (~above) & (slope < 0)], ["rialzista", "ribassista"], "neutro")
    out = pd.DataFrame({"regime": regime, "close": close}, index=close.index)
    out.loc[slope.isna(), "regime"] = None
    return out


def regime_at(states: pd.DataFrame | None, date):
    if states is None or states.empty:
        return None
    pos = states.index.searchsorted(date, side="right") - 1
    return states["regime"].iloc[pos] if pos >= 0 else None


# ══════════════════════════════════════════════════════════════════════════════
# SEGNALE TECNICO (identico per la ricerca di oggi e per il backtest)
# ══════════════════════════════════════════════════════════════════════════════
def _arrays(frame: pd.DataFrame) -> dict:
    """Colonne come array numpy, calcolate una volta per titolo (il backtest chiama signal_at migliaia di volte)."""
    cached = frame.attrs.get("_np")
    if cached is None or len(cached["close"]) != len(frame):
        cached = {c: frame[c].to_numpy(dtype=float) for c in frame.columns}
        frame.attrs["_np"] = cached
    return cached


def signal_at(ticker: str, frame: pd.DataFrame, i: int, market_regime, params: dict | None = None) -> dict | None:
    """
    Regole 2–4 nel giorno i. Restituisce None se mancano dati, altrimenti:
    checks (regola → superata?), stage ('osservazione' se qualità di prezzo ok ma manca la rottura),
    plan (entrata, stop, primo target, obiettivo finale).
    """
    p = DEFAULT_PARAMS | (params or {})
    a = _arrays(frame)
    needed = ("ma150", "ma150_slope", "atr", "base_high", "base_low", "base_range_pos", "avg_volume", "liquidity")
    if any(np.isnan(a[k][i]) for k in needed):
        return None
    row = {k: a[k][i] for k in a}
    price = float(row["close"])

    # Rottura della base con volumi nelle ultime N sedute (l'ultima, se più di una)
    lo = max(0, i - p["breakout_days"] + 1)
    broke = (a["close"][lo:i + 1] > a["base_high"][lo:i + 1]) & \
            (a["volume"][lo:i + 1] >= p["vol_mult"] * a["avg_volume"][lo:i + 1])
    k = lo + int(np.flatnonzero(broke)[-1]) if broke.any() else i
    breakout_level = float(a["base_high"][k])
    base_low = float(a["base_low"][k])
    range_pos = float(a["base_range_pos"][k])

    liquidity_eur = row["liquidity"] * FX_TO_EUR_APPROX.get(guess_currency(ticker), 1.0)
    checks = {
        "liquidity": liquidity_eur >= MIN_LIQUIDITY_EUR,
        "near_lows": range_pos <= p["max_range_pos"],
        "market": market_regime != "ribassista",
        "breakout": bool(broke.any()),
        "above_ma150": price > row["ma150"] and row["ma150_slope"] >= p["min_ma150_slope"],
        "not_extended": price <= breakout_level * (1 + p["max_extension"]),
        "still_above_base": price >= breakout_level * 0.98,
        "rsi": row["rsi"] <= p["rsi_max"],
    }

    # Piano: entrata al prezzo attuale (ordine al mercato il giorno dopo)
    entry = price
    stop = max(base_low * 0.99, entry * (1 - p["stop_max"]))
    stop = min(stop, entry * (1 - p["stop_min"]))
    risk = entry - stop
    plan = {
        "entry": entry, "stop": stop, "risk_pct": risk / entry * 100,
        "target1": entry + p["rr1"] * risk, "target1_pct": p["rr1"] * risk / entry * 100,
        "final_target": entry * (1 + p["final_target"]), "final_pct": p["final_target"] * 100,
        "trigger": breakout_level * 1.005,     # per i titoli in osservazione: prezzo che fa scattare la rottura
        "trail_mult": p["trail_mult"], "max_days": p["max_days"],
    }

    value_ok = checks["liquidity"] and checks["near_lows"]
    timing_ok = all(checks[k] for k in ("market", "breakout", "above_ma150", "not_extended",
                                         "still_above_base", "rsi"))
    stage = "segnale" if value_ok and timing_ok else "osservazione" if value_ok else "scartato"
    return {"checks": checks, "stage": stage, "plan": plan, "range_pos": range_pos,
            "price": price, "rsi": float(row["rsi"]), "atr": float(row["atr"]),
            "ma150": float(row["ma150"]), "ma150_slope": float(row["ma150_slope"]),
            "low_5y": float(row["low_5y"]), "high_5y": float(row["high_5y"])}


CHECK_LABELS = {
    "liquidity": "Scambi sufficienti per entrare e uscire",
    "near_lows": "Base nella parte bassa del range a 5 anni",
    "market": "Mercato non in tendenza ribassista",
    "breakout": "Rottura della base con volumi nelle ultime 2 settimane",
    "above_ma150": "Sopra la media a 150 giorni, con la media piatta o in salita",
    "not_extended": "Prezzo non già scappato dalla base",
    "still_above_base": "Prezzo ancora sopra il livello rotto",
    "rsi": "RSI non in ipercomprato",
}


# ══════════════════════════════════════════════════════════════════════════════
# SIMULAZIONE DI UN'OPERAZIONE (backtest)
# ══════════════════════════════════════════════════════════════════════════════
def simulate(frame: pd.DataFrame, i: int, plan: dict) -> dict:
    """
    Ordine al mercato all'apertura del giorno dopo il segnale. Stop prima del target se nella stessa
    seduta si toccano entrambi (ipotesi prudente). Un'apertura oltre un livello esce all'apertura.
    Dopo il primo target si vende metà e lo stop della seconda metà sale almeno al prezzo di entrata,
    poi segue il massimo di chiusura a trail_mult × ATR.
    """
    o, h, l, c, atr = (frame[k].to_numpy() for k in ("open", "high", "low", "close", "atr"))
    n = len(frame)
    j0 = i + 1
    if j0 >= n:
        return {"filled": False}
    fill = o[j0]
    # livelli ricalcolati sul prezzo effettivo di entrata, mantenendo le distanze del piano
    scale = fill / plan["entry"]
    stop, t1, final = plan["stop"] * scale, plan["target1"] * scale, plan["final_target"] * scale
    half_done, first_exit = False, None
    highest = fill
    exit_j, exit_price, outcome = n - 1, c[n - 1], "in corso"
    for j in range(j0, n):
        if half_done and j > j0:
            highest = max(highest, c[j - 1])
            stop = max(stop, highest - plan["trail_mult"] * atr[j - 1])
        if l[j] <= stop:
            exit_j, exit_price = j, (min(o[j], stop) if j > j0 else stop)
            outcome = "stop mobile" if half_done else "stop"
            break
        if not half_done and h[j] >= t1:
            first_exit = max(o[j], t1) if j > j0 else t1
            half_done = True
            stop = max(stop, fill)                 # la seconda metà non può più andare in perdita
        if half_done and h[j] >= final:
            exit_j, exit_price, outcome = j, (max(o[j], final) if j > j0 else final), "obiettivo +50%"
            break
        if j - j0 >= plan["max_days"]:
            exit_j, exit_price, outcome = j, c[j], "scadenza"
            break
    second = (exit_price / fill - 1) * 100
    gross = (0.5 * ((first_exit / fill - 1) * 100) + 0.5 * second) if half_done else second
    gross -= 2 * COST_PCT
    return {
        "filled": True, "outcome": outcome, "half_at_target1": half_done,
        "fill_date": frame.index[j0], "exit_date": frame.index[exit_j], "exit_index": exit_j,
        "fill_price": float(fill), "exit_price": float(exit_price),
        "gross_pct": float(gross), "days": int(exit_j - j0),
    }


# ══════════════════════════════════════════════════════════════════════════════
# ANALISI DI OGGI (aggiunge qualità, settore, sentiment e calendario dei conti)
# ══════════════════════════════════════════════════════════════════════════════
def analyze(ticker: str, info: dict, hist: pd.DataFrame, index_hist, index_symbol: str,
            sector: dict | None = None, news=None, params: dict | None = None,
            today: pd.Timestamp | None = None) -> dict:
    today = (today or pd.Timestamp.today()).normalize()
    info = dict(info or {})
    if sector and sector.get("canonical") and not info.get("sector"):
        info["sector"] = YAHOO_SECTOR_NAME.get(sector["canonical"])
    result = {"ticker": ticker, "name": info.get("longName") or info.get("shortName") or ticker,
              "currency": info.get("currency") or guess_currency(ticker), "price": None,
              "verdict": "scartato", "verdict_label": VERDICTS["scartato"], "signal": None,
              "plan": None, "exclusions": [], "warnings": [], "quality": None, "value": None,
              "details": {}}

    frame = indicator_frame(hist)
    if frame is None:
        n = 0 if hist is None or hist.empty else int(hist["Close"].dropna().shape[0])
        result["exclusions"].append(f"Storico troppo corto ({n} sedute): servono circa 4 anni di prezzi "
                                    "per il range a 5 anni")
        return result
    market = regime_at(regime_frame(index_hist), frame.index[-1]) if index_hist is not None else None
    sig = signal_at(ticker, frame, len(frame) - 1, market, params)
    if sig is None:
        result["exclusions"].append("Indicatori non calcolabili con lo storico disponibile")
        return result
    result.update(price=round(sig["price"], 2), signal=sig, plan=sig["plan"])

    # 1) Qualità (solo oggi)
    if looks_like_fund((sector or {}).get("raw"), result["name"]):
        result["exclusions"].append(FUND_REASON)
    fund = fundamentals_layer(info, sig["price"])
    quality_exclusions = [e for e in fund["exclusions"] if not e.startswith("Valutazione cara")]
    result["exclusions"] += quality_exclusions
    result["quality"] = fund

    # 1b) Prezzo giusto (filtro value): stessa funzione del backtest
    vm = metrics_from_info(info, sig["price"])
    value_ok, value_reasons = value_check(vm, DEFAULT_VALUE_RULE)
    result["exclusions"] += value_reasons
    result["value"] = {**vm, "ok": value_ok, "rule": DEFAULT_VALUE_RULE}

    # 2–4) Regole tecniche
    for key, ok in sig["checks"].items():
        if not ok and key in ("liquidity", "near_lows"):
            result["exclusions"].append(CHECK_LABELS[key] + ": no")

    # Informazioni che non cambiano il segnale
    ind = {"ret_63": float(frame["close"].iloc[-1] / frame["close"].iloc[-64] - 1) * 100}
    sec = sector_layer(ind, sector)
    senti = sentiment_layer(info, news, today)
    result["warnings"] += sec["warnings"] + senti["warnings"]
    earnings = earnings_warning(info, today)
    if earnings:
        result["warnings"].insert(0, earnings)
    if info.get("_source") == "statements":
        result["warnings"].append("Fondamentali calcolati dagli ultimi bilanci annuali: Yahoo non ha fornito "
                                  "il riepilogo (mancano target degli analisti e data dei conti)")

    if result["exclusions"]:
        verdict = "scartato"
    elif sig["stage"] == "segnale":
        verdict = "attendi" if earnings else "segnale"
    else:
        verdict = "osservazione"
    result.update(verdict=verdict, verdict_label=VERDICTS[verdict])
    result["details"] = {
        "valuation": fund["label"], "value_score": fund["value_score"], "quality_score": fund["quality_score"],
        **fund["details"], "market_regime": market, "index": INDEX_NAMES.get(index_symbol, index_symbol),
        "sector": sec["name"], "sector_regime": sec["regime_label"], "sector_source": sec["source"],
        "analysts": senti["analyst_label"], "news_tone": senti["news_tone"], "headlines": senti["headlines"],
    }
    return result


def sort_key(r: dict):
    order = {"segnale": 0, "attendi": 1, "osservazione": 2, "scartato": 3}
    sig = r.get("signal") or {}
    q = (r.get("quality") or {}).get("score")
    return (order.get(r["verdict"], 4), -(q or 0), sig.get("range_pos", 1))


def position_size(max_loss_eur: float, risk_pct: float) -> float:
    """Importo da investire perché lo stop costi al massimo max_loss_eur."""
    return max_loss_eur / (risk_pct / 100) if risk_pct > 0 else 0.0


def net_of_tax(x: float) -> float:
    return x * (1 - TAX_RATE) if x > 0 else x
