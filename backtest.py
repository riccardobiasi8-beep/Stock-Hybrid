"""
Backtest della strategia Ibrida: l'unico metodo di valutazione di Stock Hybrid.

Per ogni data di controllo nel passato applica le regole con i soli dati disponibili quel giorno
(hybrid.signal_at) e segue l'operazione (hybrid.simulate). Il risultato si confronta con l'indice
negli stessi giorni.

Le soglie si scelgono con il metodo prova/verifica: le varianti si confrontano sulla prima metà del
periodo e la migliore si giudica sulla seconda, che nella scelta non è stata usata.
Nessuna dipendenza da Streamlit.
"""
from __future__ import annotations

import itertools

import pandas as pd

from layers import guess_currency
from value import metrics_at, value_check
from hybrid import (DEFAULT_PARAMS, RANGE_MIN_PERIODS, YEAR, _naive_index, indicator_frame,
                    net_of_tax, regime_at, signal_at, simulate)

MIN_TRADES = 30      # sotto questo numero di operazioni un risultato non è affidabile


def snapshot_dates(end, years: float, step_days: int):
    start = pd.Timestamp(end) - pd.DateOffset(days=int(round(years * 365)))
    return list(pd.bdate_range(start, end, freq=f"{step_days}B"))


def _index_return(states, fill_date, exit_date):
    if states is None or states.empty:
        return None
    b = states["close"]
    p0 = b.iloc[b.index.searchsorted(fill_date, side="right") - 1]
    p1 = b.iloc[b.index.searchsorted(exit_date, side="right") - 1]
    return (p1 / p0 - 1) * 100


def run_backtest(histories: dict, market_of: dict, market_states: dict, years: float = 3,
                 step_days: int = 10, variants: dict | None = None, on_progress=None,
                 fundamentals: dict | None = None, sectors: dict | None = None) -> dict:
    """
    variants: {nome: parametri} (vuoto = solo le regole attuali). Un parametro «value_rule» applica anche
    il filtro value con i bilanci già pubblicati in quella data (fundamentals: {ticker: statements_frame}).
    Restituisce {nome: DataFrame delle operazioni}. Un titolo non apre una nuova operazione
    finché la precedente è aperta. Le operazioni aperte restano «in corso», valutate all'ultimo prezzo.
    """
    variants = variants or {"Regole attuali": {}}
    out = {name: [] for name in variants}
    last = [_naive_index(h.index)[-1] for h in histories.values() if h is not None and not h.empty]
    if not last:
        return {name: pd.DataFrame() for name in variants}
    dates = snapshot_dates(max(last), years, step_days)
    tickers = list(histories)
    for k, ticker in enumerate(tickers, start=1):
        if on_progress:
            on_progress(k, len(tickers))
        frame = indicator_frame(histories[ticker])
        if frame is None:
            continue
        states = market_states.get(market_of.get(ticker))
        positions = [(d, frame.index.searchsorted(d, side="right") - 1) for d in dates]
        for name, params in variants.items():
            busy_until = -1
            for _, i in positions:
                if i < RANGE_MIN_PERIODS - 1 or i <= busy_until or i >= len(frame) - 1:
                    continue
                try:
                    sig = signal_at(ticker, frame, i, regime_at(states, frame.index[i]), params)
                    if not sig or sig["stage"] != "segnale":
                        continue
                    rule = params.get("value_rule", "nessuno")
                    vm = None
                    if rule != "nessuno":
                        price = sig["price"]
                        major = price / 100 if guess_currency(ticker) == "GBp" else price
                        vm = metrics_at((fundamentals or {}).get(ticker), frame.index[i], price, major,
                                        (sectors or {}).get(ticker))
                        if not value_check(vm, rule)[0]:
                            continue
                    res = simulate(frame, i, sig["plan"])
                except Exception as e:          # un dato anomalo non deve fermare la simulazione
                    print(f"[Backtest] {ticker} {frame.index[i].date()}: {type(e).__name__}: {str(e)[:80]}")
                    continue
                if not res["filled"]:
                    continue
                busy_until = res["exit_index"]
                bench = _index_return(states, res["fill_date"], res["exit_date"])
                out[name].append({
                    "ticker": ticker, "signal_date": frame.index[i],
                    **{c: v for c, v in res.items() if c not in ("filled", "exit_index")},
                    "risk_pct": sig["plan"]["risk_pct"], "range_pos": sig["range_pos"],
                    "pe": (vm or {}).get("pe"), "graham_margin": (vm or {}).get("graham_margin"),
                    "index_pct": bench, "excess_pct": (res["gross_pct"] - bench) if bench is not None else None,
                })
    return {name: pd.DataFrame(rows) for name, rows in out.items()}


def stats(trades: pd.DataFrame) -> dict:
    """
    Tutte le operazioni, anche quelle aperte valutate all'ultimo prezzo.
    «extra_annuo» = punti guadagnati in più dell'indice per ogni anno di capitale investito.
    """
    if trades is None or trades.empty:
        return {"n": 0}
    t = trades
    bench = t[t["excess_pct"].notna()]
    years_in = max(t["days"].clip(lower=1).sum() / YEAR, 1e-9)
    years_bench = max(bench["days"].clip(lower=1).sum() / YEAR, 1e-9) if not bench.empty else None
    mean = t["gross_pct"].mean()
    return {
        "n": len(t), "aperte": int((t["outcome"] == "in corso").sum()),
        "win": (t["gross_pct"] > 0).mean() * 100,
        "stop": (t["outcome"] == "stop").mean() * 100,
        "half": t["half_at_target1"].mean() * 100,
        "media_lorda": mean, "media_netta": net_of_tax(mean),
        "indice": bench["index_pct"].mean() if not bench.empty else None,
        "extra": bench["excess_pct"].mean() if not bench.empty else None,
        "giorni": t["days"].mean(),
        "annuo": t["gross_pct"].sum() / years_in,
        "extra_annuo": bench["excess_pct"].sum() / years_bench if years_bench else None,
        "peggiore": t["gross_pct"].min(), "migliore": t["gross_pct"].max(),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SCELTA DELLE SOGLIE (prova / verifica)
# ══════════════════════════════════════════════════════════════════════════════
GRID = {
    "max_range_pos": [0.25, 0.40, 0.60],     # quanto vicino ai minimi a 5 anni
    "stop_max": [0.12, 0.15],                # stop più o meno largo
    "vol_mult": [1.0, 1.3],                  # rottura con o senza volumi forti
}


def grid_variants(grid: dict = GRID) -> dict:
    """Tutte le combinazioni della griglia, con nomi leggibili. Le regole attuali sono sempre incluse."""
    out = {"Regole attuali": {}}
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, combo))
        if all(DEFAULT_PARAMS[k] == v for k, v in params.items()):
            continue
        name = (f"Base nel {params['max_range_pos'] * 100:.0f}% basso · stop max {params['stop_max'] * 100:.0f}% · "
                f"volume ≥ {params['vol_mult']:g}×")
        out[name] = params
    return out


def tuning_report(results: dict, variants: dict) -> dict:
    """Divide il periodo a metà; sceglie sulla prima (prova), giudica sulla seconda (verifica)."""
    frames = [t for t in results.values() if not t.empty]
    if not frames:
        return {"rows": [], "split": None, "best": None}
    dates = pd.concat([t["signal_date"] for t in frames], ignore_index=True)
    split = dates.min() + (dates.max() - dates.min()) / 2
    rows = []
    for name, t in results.items():
        a = t[t["signal_date"] < split] if not t.empty else t
        b = t[t["signal_date"] >= split] if not t.empty else t
        rows.append({"name": name, "params": variants.get(name, {}), "a": stats(a), "b": stats(b), "all": stats(t)})
    ok = [r for r in rows if r["a"].get("n", 0) >= MIN_TRADES and r["a"].get("extra_annuo") is not None]
    best = max(ok, key=lambda r: r["a"]["extra_annuo"])["name"] if ok else None
    return {"rows": rows, "split": split, "best": best}


def verdict(report: dict) -> tuple[str, str]:
    """Testo e tono del giudizio finale sulla strategia."""
    rows = {r["name"]: r for r in report["rows"]}
    cur = rows.get("Regole attuali")
    best = report["best"]
    if not cur or best is None:
        return "Troppo poche operazioni per giudicare: prova con più mercati o un periodo più lungo.", "orange"
    cb = cur["b"]
    if best == "Regole attuali" or rows[best]["b"].get("extra_annuo") is None:
        choice, b = "Regole attuali", cb
        lead = "Le regole attuali sono le migliori nel periodo di prova."
    else:
        b = rows[best]["b"]
        if cb.get("extra_annuo") is not None and b["extra_annuo"] > cb["extra_annuo"]:
            choice = best
            lead = (f"La variante «{best}» è la migliore nel periodo di prova e si conferma nella verifica "
                    f"({b['extra_annuo']:+.1f} punti l'anno contro {cb['extra_annuo']:+.1f} delle regole attuali): "
                    "è la candidata da adottare.")
        else:
            choice, b = "Regole attuali", cb
            lead = (f"La variante «{best}» era la migliore nel periodo di prova ma non si conferma nella verifica: "
                    "meglio tenere le regole attuali.")
    if b.get("n", 0) < MIN_TRADES or b.get("extra_annuo") is None:
        return lead + f" Nella verifica ci sono solo {b.get('n', 0)} operazioni: risultato non affidabile.", "orange"
    if b["extra_annuo"] <= 0:
        return (lead + f" Però nella verifica «{choice}» fa {b['extra_annuo']:+.1f} punti l'anno rispetto all'indice: "
                "la strategia non batte il mercato e conviene un ETF sull'indice."), "red"
    if b["extra_annuo"] < 2:
        return (lead + f" Nella verifica batte l'indice di {b['extra_annuo']:+.1f} punti l'anno: vantaggio piccolo, "
                "potrebbe essere in parte fortuna."), "orange"
    return lead + f" Nella verifica batte l'indice di {b['extra_annuo']:+.1f} punti l'anno.", "green"


# ══════════════════════════════════════════════════════════════════════════════
# TEST DEL FILTRO VALUE
# ══════════════════════════════════════════════════════════════════════════════
VALUE_VARIANTS = {
    "Senza filtro value": {},
    "Non caro": {"value_rule": "non_caro"},
    "Non caro + Graham": {"value_rule": "graham"},
}


def value_report(results: dict) -> dict:
    """Statistiche di ogni variante su tutto il periodo e sulle due metà."""
    frames = [t for t in results.values() if not t.empty]
    if not frames:
        return {"rows": [], "split": None}
    dates = pd.concat([t["signal_date"] for t in frames], ignore_index=True)
    split = dates.min() + (dates.max() - dates.min()) / 2
    rows = []
    for name, t in results.items():
        a = t[t["signal_date"] < split] if not t.empty else t
        b = t[t["signal_date"] >= split] if not t.empty else t
        rows.append({"name": name, "all": stats(t), "a": stats(a), "b": stats(b)})
    return {"rows": rows, "split": split}


def value_verdict(report: dict) -> tuple[str, str]:
    rows = {r["name"]: r for r in report["rows"]}
    base = rows.get("Senza filtro value")
    if not base or base["all"].get("n", 0) < MIN_TRADES:
        return "Troppo poche operazioni per giudicare il filtro value: prova con più mercati.", "orange"
    texts, helps = [], []
    for name in ("Non caro", "Non caro + Graham"):
        r = rows.get(name)
        if not r or r["all"].get("n", 0) < MIN_TRADES:
            texts.append(f"«{name}»: meno di {MIN_TRADES} operazioni, non giudicabile.")
            continue
        both = all(r[h].get("extra_annuo") is not None and base[h].get("extra_annuo") is not None
                   and r[h]["extra_annuo"] > base[h]["extra_annuo"] for h in ("a", "b"))
        diff = r["all"]["extra_annuo"] - base["all"]["extra_annuo"]
        if both:
            helps.append(name)
            texts.append(f"«{name}» migliora la strategia in entrambe le metà ({diff:+.1f} punti l'anno sul periodo).")
        else:
            texts.append(f"«{name}» non migliora in modo stabile ({diff:+.1f} punti l'anno sul periodo, "
                         "ma non in entrambe le metà).")
    tone = "green" if helps else "orange"
    return " ".join(texts), tone
