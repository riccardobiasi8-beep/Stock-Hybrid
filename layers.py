"""
Livelli di analisi condivisi (ripresi da Stock Viewer): dati del titolo, fondamentali,
trend di mercato e di settore, sentiment, stadi di Weinstein.
La strategia vera e propria è in hybrid.py. Questo file non usa Streamlit.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# ══════════════════════════════════════════════════════════════════════════════
# PARAMETRI — tutti qui, modificabili
# ══════════════════════════════════════════════════════════════════════════════
HORIZON_MAX_DAYS = 126          # ~6 mesi di sedute
MIN_RR = 2.0                    # guadagno potenziale almeno 2 volte la perdita
TAX_RATE = 0.26                 # imposta sulle plusvalenze
STOP_MIN_PCT = 0.05             # stop almeno al -5% dall'entrata
STOP_MAX_PCT = 0.10             # stop al massimo al -10% dall'entrata
ATR_STOP_MULT = 2.0             # stop = entrata - 2 × ATR (entro i limiti sopra)
TARGET_MAX_PCT = 0.35           # target al massimo +35% (orizzonte di pochi mesi)
BASE_WINDOW = 40                # sedute usate per definire la base recente
MIN_HISTORY = 260               # sedute minime di storico (~13 mesi)
MIN_LIQUIDITY_EUR = 500_000     # controvalore medio giornaliero minimo
EARNINGS_WARNING_DAYS = 14      # avviso se la trimestrale è entro 14 giorni
SLOPE_FLAT_PCT = 0.3            # media 150 gg 'piatta' se varia meno dello 0,3% in 20 sedute
NEAR_HIGH_PCT = 0.95            # 'vicino ai massimi' = entro il 5% dal massimo a 52 settimane
WEIGHTS = {"fundamentals": 0.20, "trend": 0.15, "sector": 0.15, "chart": 0.40, "sentiment": 0.10}
NEWS_MAX_AGE_DAYS = 21          # notizie considerate per il tono
VALID_THRESHOLD = 65
WATCH_THRESHOLD = 50

# Multipli di riferimento per settore (valori indicativi di lungo periodo).
# Servono a dire se un titolo è caro o economico rispetto ai suoi simili.
SECTOR_REF = {
    "Technology":             {"pe": 25, "ev_ebitda": 18},
    "Healthcare":             {"pe": 22, "ev_ebitda": 15},
    "Financial Services":     {"pe": 12, "pb": 1.3},
    "Consumer Cyclical":      {"pe": 18, "ev_ebitda": 11},
    "Consumer Defensive":     {"pe": 20, "ev_ebitda": 13},
    "Industrials":            {"pe": 20, "ev_ebitda": 13},
    "Energy":                 {"pe": 11, "ev_ebitda": 6},
    "Utilities":              {"pe": 16, "ev_ebitda": 10},
    "Real Estate":            {"pe": 30, "ev_ebitda": 18},
    "Basic Materials":        {"pe": 14, "ev_ebitda": 8},
    "Communication Services": {"pe": 18, "ev_ebitda": 10},
}
DEFAULT_REF = {"pe": 17, "ev_ebitda": 11}
LEVERAGE_OK_SECTORS = {"Financial Services", "Real Estate", "Utilities"}

# Indici di riferimento per il regime di mercato, in ordine di preferenza.
# Se quello nazionale non è disponibile su Yahoo si ripiega sull'Euro Stoxx 50.
EUROPE_FALLBACK_INDEX = "^STOXX50E"
INDEX_BY_SUFFIX = {
    ".MI": ["FTSEMIB.MI"], ".DE": ["^GDAXI"], ".F": ["^GDAXI"], ".PA": ["^FCHI"],
    ".L": ["^FTSE"], ".AS": ["^AEX"], ".MC": ["^IBEX"], ".SW": ["^SSMI"],
    ".BR": ["^BFX"], ".LS": ["PSI20.LS"], ".VI": ["^ATX"], ".IR": ["^ISEQ"],
    ".ST": ["^OMX"], ".CO": ["^OMXC25"], ".HE": ["^OMXH25"], ".OL": ["OSEBX.OL"],
    ".WA": ["WIG20.WA"],
    ".T": ["^N225"], ".HK": ["^HSI"], ".TO": ["^GSPTSE"], ".KS": ["^KS11"], ".AX": ["^AXJO"],
}
EUROPEAN_SUFFIXES = {".MI", ".DE", ".F", ".PA", ".L", ".AS", ".MC", ".SW", ".BR", ".LS",
                     ".VI", ".IR", ".ST", ".CO", ".HE", ".OL", ".WA"}
INDEX_NAMES = {
    "^GSPC": "S&P 500", "FTSEMIB.MI": "FTSE MIB", "^GDAXI": "DAX",
    "^FCHI": "CAC 40", "^FTSE": "FTSE 100", "^AEX": "AEX", "^IBEX": "IBEX 35",
    "^SSMI": "SMI", "^BFX": "BEL 20", "^N225": "Nikkei 225", "^HSI": "Hang Seng",
    "^GSPTSE": "TSX", "^KS11": "KOSPI", "^AXJO": "ASX 200",
    "PSI20.LS": "PSI 20", "^ATX": "ATX", "^ISEQ": "ISEQ", "^OMX": "OMX Stockholm 30",
    "^OMXC25": "OMX Copenhagen 25", "^OMXH25": "OMX Helsinki 25", "OSEBX.OL": "Oslo Børs",
    "WIG20.WA": "WIG20", "^STOXX50E": "Euro Stoxx 50",
}

# Cambi approssimati, usati solo per il filtro di liquidità
FX_TO_EUR_APPROX = {
    "EUR": 1.0, "USD": 0.9, "GBP": 1.15, "GBp": 0.0115, "CHF": 1.05,
    "CAD": 0.65, "AUD": 0.6, "JPY": 0.006, "HKD": 0.115, "KRW": 0.00066,
    "SEK": 0.087, "NOK": 0.085, "DKK": 0.134, "PLN": 0.23,
}

CURRENCY_BY_SUFFIX = {
    ".MI": "EUR", ".DE": "EUR", ".F": "EUR", ".PA": "EUR", ".AS": "EUR", ".MC": "EUR",
    ".BR": "EUR", ".LS": "EUR", ".VI": "EUR", ".HE": "EUR", ".IR": "EUR",
    ".L": "GBp", ".SW": "CHF", ".T": "JPY", ".HK": "HKD", ".TO": "CAD",
    ".KS": "KRW", ".AX": "AUD", ".ST": "SEK", ".CO": "DKK", ".OL": "NOK", ".WA": "PLN",
}

VERDICT_LABELS = {
    "valido": "Setup valido",
    "osservazione": "Da tenere d'occhio",
    "scartato": "Scartato",
}


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def _f(value):
    """Float sicuro: None per valori mancanti, NaN o infiniti."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def _clamp(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


def _mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def index_candidates_for(ticker: str) -> list:
    """Indici da provare, in ordine: prima quello nazionale, poi quello europeo."""
    if "." not in ticker:
        return ["^GSPC"]
    suffix = "." + ticker.rsplit(".", 1)[1].upper()
    candidates = list(INDEX_BY_SUFFIX.get(suffix, ["^GSPC"]))
    if suffix in EUROPEAN_SUFFIXES:
        candidates.append(EUROPE_FALLBACK_INDEX)
    return candidates


def market_index_for(ticker: str) -> str:
    return index_candidates_for(ticker)[0]


def guess_currency(ticker: str) -> str:
    if "." not in ticker:
        return "USD"
    return CURRENCY_BY_SUFFIX.get("." + ticker.rsplit(".", 1)[1].upper(), "USD")


def history_problem(hist) -> str:
    """Messaggio chiaro quando lo storico non basta."""
    if hist is None or hist.empty or hist["Close"].dropna().empty:
        return "Ticker non trovato o senza quotazioni su Yahoo Finance"
    sessions = int(hist["Close"].dropna().shape[0])
    return (f"Storico troppo corto: {sessions} sedute, ne servono almeno {MIN_HISTORY} "
            "(titolo quotato da poco?)")


# ══════════════════════════════════════════════════════════════════════════════
# SETTORI — classificazione comune ed ETF di riferimento
# ══════════════════════════════════════════════════════════════════════════════
SECTOR_IT = {
    "Technology": "Tecnologia", "Financials": "Finanza", "Health Care": "Salute",
    "Energy": "Energia", "Industrials": "Industria",
    "Consumer Discretionary": "Beni di consumo discrezionali",
    "Consumer Staples": "Beni di prima necessità", "Utilities": "Servizi di pubblica utilità",
    "Materials": "Materie prime", "Real Estate": "Immobiliare",
    "Communication Services": "Comunicazioni",
}
# Nome del settore come lo usa Yahoo (serve ai multipli di riferimento SECTOR_REF)
YAHOO_SECTOR_NAME = {
    "Technology": "Technology", "Financials": "Financial Services", "Health Care": "Healthcare",
    "Energy": "Energy", "Industrials": "Industrials", "Consumer Discretionary": "Consumer Cyclical",
    "Consumer Staples": "Consumer Defensive", "Utilities": "Utilities",
    "Materials": "Basic Materials", "Real Estate": "Real Estate",
    "Communication Services": "Communication Services",
}
# Parole chiave → settore, in ordine (le prime regole hanno la precedenza)
SECTOR_RULES = [
    (("utilit", "electric", "water", "power gen"), "Utilities"),
    (("real estate", "reit", "propert"), "Real Estate"),
    (("bank", "insur", "financ", "capital market", "asset manag", "brokerage"), "Financials"),
    (("health", "pharma", "biotech", "medical", "life science"), "Health Care"),
    (("semiconductor", "software", "information technology", "technology", "tech hardware",
      "electronic"), "Technology"),
    (("telecom", "communication", "media", "entertainment", "interactive"), "Communication Services"),
    (("oil", "gas", "energy", "coal"), "Energy"),
    (("staples", "consumer defensive", "food", "beverage", "tobacco", "household",
      "personal care", "grocer", "drug retail"), "Consumer Staples"),
    (("discretionary", "consumer cyclical", "retail", "automobile", "auto ", "autos",
      "apparel", "luxury", "travel", "leisure", "hotel", "restaurant", "textile",
      "consumer products", "personal goods", "footwear"), "Consumer Discretionary"),
    (("industrial", "aerospace", "defen", "construction", "transport", "machinery",
      "engineering", "airline", "logistic", "capital goods", "business services",
      "commercial services"), "Industrials"),
    (("material", "chemical", "mining", "metal", "steel", "basic resource", "paper",
      "forest", "basic industr"), "Materials"),
]
US_SECTOR_ETF = {
    "Technology": ("XLK", "ETF tecnologia USA"), "Financials": ("XLF", "ETF finanza USA"),
    "Health Care": ("XLV", "ETF salute USA"), "Energy": ("XLE", "ETF energia USA"),
    "Industrials": ("XLI", "ETF industria USA"),
    "Consumer Discretionary": ("XLY", "ETF consumi discrezionali USA"),
    "Consumer Staples": ("XLP", "ETF beni di prima necessità USA"),
    "Utilities": ("XLU", "ETF utility USA"), "Materials": ("XLB", "ETF materie prime USA"),
    "Real Estate": ("XLRE", "ETF immobiliare USA"),
    "Communication Services": ("XLC", "ETF comunicazioni USA"),
}
# Europa: ETF iShares STOXX Europe 600 (Xetra). Prima i settori fini, poi quelli generali.
EU_SECTOR_ETF_FINE = [
    (("utilit",), "EXH9.DE", "ETF utility europee"),
    (("bank",), "EXV1.DE", "ETF banche europee"),
    (("insur",), "EXH5.DE", "ETF assicurazioni europee"),
    (("financial serv", "capital market", "asset manag"), "EXH2.DE", "ETF servizi finanziari europei"),
    (("automobile", "auto ", "autos"), "EXV5.DE", "ETF auto europee"),
    (("retail",), "EXH8.DE", "ETF distribuzione europea"),
    (("travel", "leisure", "hotel", "airline", "restaurant"), "EXV9.DE", "ETF viaggi e tempo libero europei"),
    (("media",), "EXH6.DE", "ETF media europei"),
    (("chemical",), "EXV7.DE", "ETF chimica europea"),
    (("construction",), "EXV8.DE", "ETF costruzioni europee"),
    (("telecom",), "EXV2.DE", "ETF telecomunicazioni europee"),
    (("food", "beverage"), "EXH3.DE", "ETF alimentari e bevande europei"),
    (("oil", "gas"), "EXH1.DE", "ETF petrolio e gas europei"),
    (("real estate", "propert"), "EXI5.DE", "ETF immobiliare europeo"),
]
EU_SECTOR_ETF = {
    "Technology": ("EXV3.DE", "ETF tecnologia europea"), "Financials": ("EXV1.DE", "ETF banche europee"),
    "Health Care": ("EXV4.DE", "ETF salute europea"), "Energy": ("EXH1.DE", "ETF petrolio e gas europei"),
    "Industrials": ("EXH4.DE", "ETF industria europea"),
    "Consumer Discretionary": ("EXH7.DE", "ETF beni personali e per la casa europei"),
    "Consumer Staples": ("EXH3.DE", "ETF alimentari e bevande europei"),
    "Utilities": ("EXH9.DE", "ETF utility europee"), "Materials": ("EXV6.DE", "ETF materie prime europee"),
    "Real Estate": ("EXI5.DE", "ETF immobiliare europeo"),
    "Communication Services": ("EXV2.DE", "ETF telecomunicazioni europee"),
}


def canonical_sector(raw):
    """Riconduce le diverse classificazioni (GICS, ICB, Yahoo) a 11 settori comuni."""
    if not raw:
        return None
    text = " " + str(raw).lower() + " "
    for keywords, sector in SECTOR_RULES:
        if any(k in text for k in keywords):
            return sector
    return None


FUND_SECTOR_WORDS = ("closed end", "closed-end", "investment trust", "investment compan",
                     "collective invest", "investment instrument")
FUND_REASON = ("Fondo d'investimento quotato (investment trust), non un'azienda: "
               "fondamentali e settore non sono confrontabili")


def looks_like_fund(raw_sector=None, name=None) -> bool:
    """Fondi chiusi quotati (investment trust): non sono aziende, il modello non li valuta."""
    sector_text = str(raw_sector or "").lower()
    if any(w in sector_text for w in FUND_SECTOR_WORDS) and "real estate" not in sector_text:
        return True
    name_text = str(name or "").lower().strip()
    return bool(re.search(r"\binvestment trust\b|\btrust (plc|ord)\b|\btrust$", name_text))


def region_for(ticker: str):
    if "." not in ticker:
        return "us"
    suffix = "." + ticker.rsplit(".", 1)[1].upper()
    return "eu" if suffix in EUROPEAN_SUFFIXES else None


def sector_benchmark(ticker: str, raw_sector):
    """Settore comune, regione ed ETF di riferimento per un titolo; None se sconosciuto."""
    canonical = canonical_sector(raw_sector)
    region = region_for(ticker)
    if not canonical or not region:
        return None
    if region == "us":
        etf, label = US_SECTOR_ETF[canonical]
    else:
        text = " " + str(raw_sector).lower() + " "
        etf, label = EU_SECTOR_ETF[canonical]
        for keywords, fine_etf, fine_label in EU_SECTOR_ETF_FINE:
            if any(k in text for k in keywords):
                etf, label = fine_etf, fine_label
                break
    return {"canonical": canonical, "region": region, "etf": etf, "etf_label": label,
            "raw": str(raw_sector)}


def peer_average(histories) -> pd.DataFrame:
    """Andamento medio (pesi uguali) di un gruppo di titoli, come riserva quando manca l'ETF."""
    series = []
    for h in histories:
        if h is None or h.empty:
            continue
        close = h["Close"].dropna().astype(float)
        if len(close) >= MIN_HISTORY:
            close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
            series.append(close / close.iloc[0])
    if not series:
        return pd.DataFrame()
    avg = pd.concat(series, axis=1).sort_index().ffill().mean(axis=1).dropna()
    return pd.DataFrame({"Close": avg})


# ══════════════════════════════════════════════════════════════════════════════
# INDICATORI
# ══════════════════════════════════════════════════════════════════════════════
def compute_indicators(hist: pd.DataFrame):
    """Indicatori calcolati sempre su tutto lo storico disponibile."""
    if hist is None or hist.empty:
        return None
    h = hist.dropna(subset=["Close", "High", "Low"])
    if len(h) < MIN_HISTORY:
        return None

    close = h["Close"].astype(float)
    high = h["High"].astype(float)
    low = h["Low"].astype(float)
    volume = h["Volume"].astype(float) if "Volume" in h else pd.Series(0.0, index=h.index)

    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = true_range.ewm(alpha=1 / 14, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    last_loss = float(loss.iloc[-1])
    rsi = 100.0 if last_loss == 0 else 100 - 100 / (1 + float(gain.iloc[-1]) / last_loss)

    ma20 = close.rolling(20).mean()
    ma150 = close.rolling(150).mean()
    log_ret = np.log(close).diff().dropna()

    return {
        "close": close,
        "ma150_series": ma150,
        "price": float(close.iloc[-1]),
        "ma20": float(ma20.iloc[-1]),
        "ma150": float(ma150.iloc[-1]),
        "atr": float(atr.iloc[-1]),
        "rsi": float(rsi),
        # base = ultime 40 sedute escluso oggi, così una rottura di oggi conta
        "base_high": float(high.iloc[-BASE_WINDOW - 1:-1].max()),
        "base_low": float(low.iloc[-BASE_WINDOW - 1:-1].min()),
        "high_52w": float(high.tail(252).max()),
        "sigma": float(log_ret.tail(63).std()),
        "mu": float(log_ret.tail(126).mean()),
        "ret_63": float(close.iloc[-1] / close.iloc[-64] - 1) * 100,
        "liquidity": float((close * volume).tail(20).mean()),
    }


# ══════════════════════════════════════════════════════════════════════════════
# LIVELLO 1 — FONDAMENTALI
# ══════════════════════════════════════════════════════════════════════════════
def _relative_cheapness(reference, value):
    """60 = in linea col settore; >60 più economico; <60 più caro."""
    if value is None or value <= 0 or not reference:
        return None
    ratio = reference / value
    return _clamp(60 + (ratio - 1) * 133)


def fundamentals_layer(info: dict, price: float) -> dict:
    out = {"score": None, "value_score": None, "quality_score": None,
           "label": "Dati insufficienti", "exclusions": [], "warnings": [], "details": {}}

    sector = info.get("sector") or ""
    ref = SECTOR_REF.get(sector, DEFAULT_REF)

    forward_pe = _f(info.get("forwardPE"))
    trailing_pe = _f(info.get("trailingPE"))
    pe = forward_pe if forward_pe and forward_pe > 0 else trailing_pe
    ev_ebitda = _f(info.get("enterpriseToEbitda"))
    pb = _f(info.get("priceToBook"))
    fcf = _f(info.get("freeCashflow"))
    market_cap = _f(info.get("marketCap"))
    margin = _f(info.get("profitMargins"))
    roe = _f(info.get("returnOnEquity"))
    growth = _f(info.get("revenueGrowth"))
    debt_equity = _f(info.get("debtToEquity"))   # Yahoo: 150 = 1,5
    n_analysts = int(_f(info.get("numberOfAnalystOpinions")) or 0)
    analyst_target = _f(info.get("targetMeanPrice"))

    out["details"] = {
        "sector": sector or "n.d.", "pe": pe, "pe_ref": ref.get("pe"),
        "ev_ebitda": ev_ebitda, "ev_ebitda_ref": ref.get("ev_ebitda"),
        "pb": pb, "pb_ref": ref.get("pb"),
        "fcf_yield": (fcf / market_cap * 100) if fcf is not None and market_cap else None,
        "margin": margin * 100 if margin is not None else None,
        "roe": roe * 100 if roe is not None else None,
        "growth": growth * 100 if growth is not None else None,
        "debt_equity": debt_equity / 100 if debt_equity is not None else None,
        "n_analysts": n_analysts, "analyst_target": analyst_target,
    }

    available = sum(v is not None for v in [pe, ev_ebitda, margin, roe, fcf])
    if available < 3:
        out["exclusions"].append("Dati fondamentali insufficienti per valutare l'azienda")
        return out

    # Filtro qualità: evita le aziende economiche perché stanno peggiorando
    if margin is not None and margin <= 0:
        out["exclusions"].append("Azienda in perdita (margine netto negativo)")
    if fcf is not None and fcf < 0:
        out["exclusions"].append("Free cash flow negativo: l'azienda brucia cassa")
    if debt_equity is not None and debt_equity > 200 and sector not in LEVERAGE_OK_SECTORS:
        out["exclusions"].append("Debito elevato (debito/patrimonio sopra 2)")

    # Valutazione rispetto al settore
    value_parts = [_relative_cheapness(ref.get("pe"), pe)]
    if "ev_ebitda" in ref:
        value_parts.append(_relative_cheapness(ref["ev_ebitda"], ev_ebitda))
    if "pb" in ref:
        value_parts.append(_relative_cheapness(ref["pb"], pb))
    if out["details"]["fcf_yield"] is not None:
        value_parts.append(_clamp(20 + out["details"]["fcf_yield"] * 10))
    if n_analysts >= 3 and analyst_target and price:
        upside = (analyst_target / price - 1) * 100
        value_parts.append(_clamp(50 + upside * 2))
    value_score = _mean(value_parts)

    # Qualità
    quality_parts = []
    if roe is not None:
        quality_parts.append(_clamp(roe * 100 * 4))
    if margin is not None:
        quality_parts.append(_clamp(margin * 100 * 5))
    if growth is not None:
        quality_parts.append(_clamp(50 + growth * 100 * 2.5))
    quality_score = _mean(quality_parts)

    if value_score is not None and quality_score is not None:
        score = 0.6 * value_score + 0.4 * quality_score
    else:
        score = value_score if value_score is not None else quality_score

    out["value_score"] = value_score
    out["quality_score"] = quality_score
    out["score"] = score

    if value_score is None:
        out["label"] = "Valutazione non calcolabile"
    elif value_score >= 60:
        out["label"] = "Sottovalutato rispetto al settore"
    elif value_score >= 45:
        out["label"] = "In linea con il settore"
    else:
        out["label"] = "Caro rispetto al settore"
        out["exclusions"].append("Valutazione cara rispetto al settore")

    return out


# ══════════════════════════════════════════════════════════════════════════════
# LIVELLO 2 — TREND DI MERCATO
# ══════════════════════════════════════════════════════════════════════════════
def trend_layer(ind: dict, index_hist, index_symbol: str) -> dict:
    out = {"score": None, "regime": None, "regime_label": "Indice non disponibile",
           "relative_strength": None, "exclusions": [], "warnings": [],
           "index_name": INDEX_NAMES.get(index_symbol, index_symbol)}

    index_return = None
    regime_score = None
    if index_hist is not None and not index_hist.empty:
        idx = index_hist.dropna(subset=["Close"])["Close"].astype(float)
        if len(idx) >= 221:
            ma200 = idx.rolling(200).mean()
            slope = float(ma200.iloc[-1] / ma200.iloc[-21] - 1)
            above = float(idx.iloc[-1]) > float(ma200.iloc[-1])
            if above and slope > 0:
                out["regime"], out["regime_label"], regime_score = "rialzista", "Mercato in tendenza rialzista", 100
            elif not above and slope < 0:
                out["regime"], out["regime_label"], regime_score = "ribassista", "Mercato in tendenza ribassista", 0
                out["exclusions"].append(
                    f"{out['index_name']} in tendenza ribassista: si sospendono gli acquisti")
            else:
                out["regime"], out["regime_label"], regime_score = "neutro", "Mercato senza una tendenza chiara", 50
            index_return = float(idx.iloc[-1] / idx.iloc[-64] - 1) * 100

    if index_return is not None:
        out["relative_strength"] = ind["ret_63"] - index_return
        rs_score = _clamp(50 + out["relative_strength"] * 2.5)
        out["score"] = 0.6 * regime_score + 0.4 * rs_score
    else:
        out["warnings"].append("Indice di riferimento non disponibile: trend di mercato non valutato")

    return out


# ══════════════════════════════════════════════════════════════════════════════
# LIVELLO 2B — TREND DI SETTORE
# ══════════════════════════════════════════════════════════════════════════════
def sector_layer(ind: dict, sector) -> dict:
    """
    sector = {"canonical", "hist" (DataFrame con Close), "source" (descrizione della fonte)}.
    Regime del settore (come per l'indice) + forza del titolo rispetto al settore in 3 mesi.
    """
    out = {"score": None, "name": None, "source": None, "regime": None,
           "regime_label": "Settore non disponibile", "relative_strength": None,
           "exclusions": [], "warnings": []}
    if not sector or not sector.get("canonical"):
        out["warnings"].append("Settore non disponibile: trend di settore non valutato")
        return out
    out["name"] = SECTOR_IT.get(sector["canonical"], sector["canonical"])
    out["source"] = sector.get("source")
    hist = sector.get("hist")
    if hist is None or hist.empty or hist["Close"].dropna().shape[0] < 221:
        out["warnings"].append(f"Andamento del settore {out['name']} non disponibile: "
                               "trend di settore non valutato")
        return out

    close = hist["Close"].dropna().astype(float)
    ma200 = close.rolling(200).mean()
    slope = float(ma200.iloc[-1] / ma200.iloc[-21] - 1)
    above = float(close.iloc[-1]) > float(ma200.iloc[-1])
    if above and slope > 0:
        regime, label, regime_score = "rialzista", "Settore in tendenza rialzista", 100
    elif not above and slope < 0:
        regime, label, regime_score = "ribassista", "Settore in tendenza ribassista", 0
        out["warnings"].append(f"Settore {out['name']} in tendenza ribassista: "
                               "il titolo si muove controcorrente")
    else:
        regime, label, regime_score = "neutro", "Settore senza una tendenza chiara", 50
    sector_return = float(close.iloc[-1] / close.iloc[-64] - 1) * 100
    relative = ind["ret_63"] - sector_return
    out.update(regime=regime, regime_label=label, relative_strength=relative,
               score=0.6 * regime_score + 0.4 * _clamp(50 + relative * 2.5))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# LIVELLO 5 — SENTIMENT (notizie, analisti, short interest)
# Polymarket viene mostrato nel dettaglio ma non entra nel punteggio: le sue domande
# ("chiuderà sopra X?", "batterà le stime?") non si traducono in un segnale univoco.
# ══════════════════════════════════════════════════════════════════════════════
_VADER = None


def _news_analyzer():
    global _VADER
    if _VADER is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _VADER = SentimentIntensityAnalyzer()
        except Exception:
            _VADER = False
    return _VADER or None


def sentiment_layer(info: dict, news=None, today: pd.Timestamp | None = None) -> dict:
    """news = [{"title", "publisher", "time" (unix)}] dalla ricerca di Yahoo."""
    today = today or pd.Timestamp.today()
    out = {"score": None, "news_score": None, "news_tone": None, "news_count": 0, "headlines": [],
           "analyst_score": None, "analyst_label": None, "short_score": None, "short_pct": None,
           "exclusions": [], "warnings": []}

    # 1) Tono delle notizie recenti
    analyzer = _news_analyzer()
    recent = []
    for item in news or []:
        title = str(item.get("title") or "").strip()
        ts = _f(item.get("time"))
        age = (today - pd.Timestamp(ts, unit="s")).days if ts else 0
        if title and age <= NEWS_MAX_AGE_DAYS:
            recent.append(item | {"title": title})
    if analyzer and len(recent) >= 3:
        scored = [(analyzer.polarity_scores(i["title"])["compound"], i) for i in recent]
        tone = sum(c for c, _ in scored) / len(scored)
        out.update(news_tone=tone, news_count=len(scored), news_score=_clamp(50 + tone * 100),
                   headlines=[{"title": i["title"], "publisher": i.get("publisher", ""),
                               "tone": round(c, 2)} for c, i in scored[:6]])
        if tone < -0.15:
            out["warnings"].append(f"Notizie recenti in prevalenza negative ({len(scored)} titoli analizzati)")

    # 2) Giudizio medio degli analisti (1 = acquisto forte … 5 = vendita forte)
    rec = _f(info.get("recommendationMean"))
    n_analysts = int(_f(info.get("numberOfAnalystOpinions")) or 0)
    if rec and n_analysts >= 3:
        out["analyst_score"] = _clamp((5 - rec) / 4 * 100)
        out["analyst_label"] = ("Acquisto forte" if rec <= 1.5 else "Acquisto" if rec <= 2.5 else
                                "Mantenere" if rec <= 3.5 else "Vendita" if rec <= 4.5 else "Vendita forte")
        if rec > 3.5:
            out["warnings"].append(f"Analisti orientati alla vendita ({n_analysts} pareri)")

    # 3) Short interest: molte posizioni ribassiste aperte = mercato scettico
    short = _f(info.get("shortPercentOfFloat"))
    if short is not None:
        short_pct = short * 100 if short < 1 else short
        out["short_pct"] = short_pct
        out["short_score"] = _clamp(60 - short_pct * 2)
        if short_pct > 15:
            out["warnings"].append(f"Short interest alto ({short_pct:.0f}% delle azioni in circolazione)")

    out["score"] = _mean([out["news_score"], out["analyst_score"], out["short_score"]])
    return out


# ══════════════════════════════════════════════════════════════════════════════
# LIVELLO 3 — GRAFICO (stadi di Weinstein)
# ══════════════════════════════════════════════════════════════════════════════
def weinstein_stage(close: pd.Series, ma150: pd.Series, high_52w: float | None = None):
    """Stadio 1 base, 2 rialzo, 3 distribuzione, 4 declino."""
    if ma150.dropna().shape[0] < 101:
        return None
    price = float(close.iloc[-1])
    ma_now = float(ma150.iloc[-1])
    slope = (ma_now / float(ma150.iloc[-21]) - 1) * 100      # % su 20 sedute
    distance = (price / ma_now - 1) * 100
    came_from_decline = ma_now < float(ma150.iloc[-101])
    near_high = high_52w is not None and price >= high_52w * NEAR_HIGH_PCT
    rising, falling = slope > SLOPE_FLAT_PCT, slope < -SLOPE_FLAT_PCT

    if price > ma_now and rising:
        if distance <= 12:
            code, label, score = "2-iniziale", "Stadio 2 iniziale: rialzo appena partito", 100
        elif distance <= 20:
            code, label, score = "2-in-corso", "Stadio 2: rialzo in corso", 80
        else:
            code, label, score = "2-esteso", "Stadio 2 esteso: prezzo lontano dalla media", 45
    elif price < ma_now and falling:
        code, label, score = "4", "Stadio 4: declino", 0
    elif price > ma_now:
        if came_from_decline:
            code, label, score = "1-uscita", "Stadio 1 in uscita: sta rompendo la base", 75
        elif near_high:
            code, label, score = "2-pausa", "Stadio 2 in pausa: media piatta ma prezzo vicino ai massimi", 70
        else:
            code, label, score = "3", "Stadio 3: distribuzione, il rialzo si sta esaurendo", 20
    else:
        if rising:
            code, label, score = "2-correzione", "Stadio 2 in correzione", 40
        elif came_from_decline:
            code, label, score = "1-base", "Stadio 1: base laterale dopo un calo", 55
        else:
            code, label, score = "3", "Stadio 3: distribuzione, il rialzo si sta esaurendo", 20

    return {"code": code, "label": label, "score": score,
            "ma150_slope": slope, "distance_ma150": distance}


def chart_layer(ind: dict) -> dict:
    out = {"score": None, "stage": None, "stage_label": "Non calcolabile",
           "exclusions": [], "warnings": []}
    stage = weinstein_stage(ind["close"], ind["ma150_series"], ind["high_52w"])
    if stage is None:
        out["exclusions"].append("Storico insufficiente per determinare la fase del grafico")
        return out

    score = stage["score"]
    if ind["rsi"] > 75:
        score -= 15
        out["warnings"].append(
            f"RSI a {ind['rsi']:.0f}: titolo ipercomprato, meglio attendere un ritracciamento")
    if stage["code"] == "4":
        out["exclusions"].append("Titolo in declino (stadio 4): rischio di comprare mentre scende")
    elif stage["code"] == "3":
        out["exclusions"].append("Titolo in distribuzione (stadio 3): il rialzo si sta esaurendo")

    out.update(score=_clamp(score), stage=stage, stage_label=stage["label"])
    return out


# ══════════════════════════════════════════════════════════════════════════════
# CALENDARIO DEI CONTI
# ══════════════════════════════════════════════════════════════════════════════
def earnings_warning(info: dict, today: pd.Timestamp):
    ts = _f(info.get("earningsTimestamp")) or _f(info.get("earningsTimestampStart"))
    if not ts:
        return None
    date = datetime.fromtimestamp(ts, tz=timezone.utc).date()
    days = (date - today.date()).days
    if 0 <= days <= EARNINGS_WARNING_DAYS:
        return (f"Trimestrale il {date.strftime('%d/%m/%Y')}: possibile salto di prezzo, "
                f"valuta di entrare dopo la pubblicazione")
    return None
