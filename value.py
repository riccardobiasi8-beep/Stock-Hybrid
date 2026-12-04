"""
Filtro value di Rivan Capital: il titolo deve costare il giusto rispetto a quanto vale.

Una sola funzione di calcolo (value_metrics) per la ricerca di oggi e per il backtest: entrambe
partono da P/E, prezzo/patrimonio e rendimento del free cash flow. Oggi questi rapporti arrivano da Yahoo;
nel passato si ricostruiscono dai bilanci annuali, usando solo quelli già pubblicati (90 giorni dopo
la chiusura dell'esercizio).

Regole:
  non_caro  P/E, prezzo/patrimonio e free cash flow non cari rispetto al settore (punteggio ≥ 45)
            e utili non in crollo (non oltre -25% sull'anno prima)
  graham    in più: prezzo non sopra il numero di Graham, √(22,5 × utile per azione × patrimonio per azione)
Nessuna dipendenza da Streamlit.
"""
from __future__ import annotations

import math

import pandas as pd

from layers import DEFAULT_REF, SECTOR_REF, _clamp, _f, _mean, _relative_cheapness

VALUE_RULES = {
    "nessuno": "Nessun filtro value",
    "non_caro": "Non caro rispetto al settore, utili non in crollo",
    "graham": "Non caro, utili non in crollo e prezzo sotto il numero di Graham",
}
DEFAULT_VALUE_RULE = "non_caro"
MIN_VALUE_SCORE = 45          # sotto = caro rispetto al settore
EARNINGS_DROP_MAX = -0.25     # utili scesi più del 25% in un anno = in crollo
REPORT_LAG_DAYS = 90          # un bilancio annuale si considera noto 90 giorni dopo la chiusura


def value_metrics(price: float, pe, pb, fcf_yield, earnings_growth, sector: str | None) -> dict:
    """Valutazione a partire dai rapporti. Il numero di Graham è nella stessa unità del prezzo."""
    pe = _f(pe) if _f(pe) and 0 < _f(pe) <= 300 else None
    pb = _f(pb) if _f(pb) and _f(pb) > 0 else None
    ref = SECTOR_REF.get(sector or "", DEFAULT_REF)
    parts = [_relative_cheapness(ref.get("pe"), pe)]
    if "pb" in ref:
        parts.append(_relative_cheapness(ref["pb"], pb))
    if fcf_yield is not None:
        parts.append(_clamp(20 + fcf_yield * 10))
    eps = price / pe if pe else None
    bvps = price / pb if pb else None
    graham = math.sqrt(22.5 * eps * bvps) if eps and bvps else None
    return {
        "pe": pe, "pb": pb, "fcf_yield": fcf_yield, "earnings_growth": earnings_growth,
        "value_score": _mean(parts), "graham": graham,
        "graham_margin": (graham / price - 1) * 100 if graham else None,   # >0 = prezzo sotto Graham
        "pe_ref": ref.get("pe"), "pb_ref": ref.get("pb"),
    }


def value_check(m: dict | None, rule: str = DEFAULT_VALUE_RULE) -> tuple[bool, list[str]]:
    """(superato, motivi). Un dato mancante non fa scartare: si scarta solo su evidenza."""
    if rule == "nessuno" or not m:
        return True, []
    reasons = []
    if m.get("in_loss"):
        reasons.append("Azienda in perdita nell'ultimo bilancio")
    if m.get("value_score") is not None and m["value_score"] < MIN_VALUE_SCORE:
        pe = f"P/E {m['pe']:.1f} contro {m['pe_ref']} del settore" if m.get("pe") and m.get("pe_ref") else "multipli alti"
        reasons.append(f"Caro rispetto al settore ({pe})")
    g = m.get("earnings_growth")
    if g is not None and g <= EARNINGS_DROP_MAX:
        reasons.append(f"Utili in crollo ({g * 100:+.0f}% sull'anno prima)")
    if rule == "graham" and m.get("graham_margin") is not None and m["graham_margin"] < 0:
        reasons.append(f"Prezzo sopra il numero di Graham ({-m['graham_margin']:.0f}% oltre)")
    return not reasons, reasons


# ── Ricerca di oggi: rapporti da Yahoo ────────────────────────────────────────
def metrics_from_info(info: dict, price: float) -> dict:
    fcf, cap = _f(info.get("freeCashflow")), _f(info.get("marketCap"))
    return value_metrics(price, info.get("trailingPE"), info.get("priceToBook"),
                         fcf / cap * 100 if fcf is not None and cap else None,
                         _f(info.get("earningsGrowth")), info.get("sector"))


# ── Backtest: rapporti ricostruiti dai bilanci annuali ────────────────────────
def _row(df, *names):
    if df is None or df.empty:
        return None
    for n in names:
        if n in df.index:
            return df.loc[n]
    return None


def statements_frame(income, balance, cashflow) -> pd.DataFrame | None:
    """Una riga per esercizio: utile, patrimonio, azioni, free cash flow e data da cui il dato è noto."""
    ni = _row(income, "Net Income", "Net Income Common Stockholders")
    eq = _row(balance, "Stockholders Equity", "Common Stock Equity")
    sh = _row(balance, "Ordinary Shares Number", "Share Issued")
    fcf = _row(cashflow, "Free Cash Flow")
    if ni is None or sh is None:
        return None
    df = pd.DataFrame({"net_income": ni, "equity": eq, "shares": sh, "fcf": fcf}).apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index().dropna(subset=["net_income", "shares"])
    if df.empty:
        return None
    df["prev_income"] = df["net_income"].shift(1)
    df["known_from"] = df.index + pd.Timedelta(days=REPORT_LAG_DAYS)
    return df


def metrics_at(fund: pd.DataFrame | None, date, price: float, price_major: float, sector) -> dict | None:
    """Valutazione in una data del passato con l'ultimo bilancio già pubblicato. None se non ce n'è."""
    if fund is None or fund.empty:
        return None
    known = fund[fund["known_from"] <= date]
    if known.empty:
        return None
    r = known.iloc[-1]
    cap = r["shares"] * price_major
    pe = cap / r["net_income"] if r["net_income"] > 0 else None
    pb = cap / r["equity"] if pd.notna(r["equity"]) and r["equity"] > 0 else None
    fcf_yield = r["fcf"] / cap * 100 if pd.notna(r["fcf"]) and cap else None
    prev = r["prev_income"]
    growth = (r["net_income"] / prev - 1) if pd.notna(prev) and prev > 0 else None
    m = value_metrics(price, pe, pb, fcf_yield, growth, sector)
    m["in_loss"] = r["net_income"] <= 0
    return m
