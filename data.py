"""
Scaricamento dei dati (Yahoo Finance, Wikipedia) con le cache di Streamlit.
Ripreso da Stock Viewer, adattato alla strategia Ibrida (servono ~6 anni di prezzi).
"""
from __future__ import annotations

import concurrent.futures as cf
import random
import time

import pandas as pd
import streamlit as st
import yfinance as yf

from data_sources import enrich_info, fundamentals_from_statements
from hybrid import HISTORY_YEARS, analyze
from layers import (canonical_sector, guess_currency, index_candidates_for, looks_like_fund, region_for,
                    sector_benchmark)
from value import statements_frame
from universes import EXCHANGES, fetch_universe_full, indices_for_ticker

KEY_FIELDS = ("trailingPE", "forwardPE", "enterpriseToEbitda", "profitMargins", "returnOnEquity", "freeCashflow")
_INFO_CACHE = {}
_SUMMARY = {"blocked_until": 0.0, "fails": 0}
DOWNLOAD_FAILED = "Fondamentali non scaricati: Yahoo ha rifiutato le richieste e i bilanci non sono disponibili"
HISTORY_PERIOD = f"{HISTORY_YEARS}y"


def _has_fundamentals(info: dict) -> bool:
    return bool(info) and any(info.get(k) is not None for k in KEY_FIELDS + ("marketCap",))


def _summary_info(t, ticker: str, retries: int = 2) -> dict:
    """Riepilogo Yahoo (ticker.info), con uscita rapida se Yahoo lo rifiuta."""
    if time.time() < _SUMMARY["blocked_until"]:
        return {}
    for attempt in range(retries):
        try:
            info = t.info or {}
        except Exception as e:
            print(f"[Hybrid] info {ticker}: {str(e)[:80]}")
            if any(k in str(e) for k in ("401", "Unauthorized", "Invalid Crumb")):
                _SUMMARY["blocked_until"] = time.time() + 900
                return {}
            info = {}
        if _has_fundamentals(info):
            _SUMMARY["fails"] = 0
            return info
        if attempt < retries - 1:
            time.sleep(1.5 + random.random())
    _SUMMARY["fails"] += 1
    if _SUMMARY["fails"] >= 5:
        _SUMMARY["blocked_until"] = time.time() + 900
    return {}


def fetch_info(ticker: str, fmp_key: str, hist=None) -> dict | None:
    """Fondamentali: riepilogo di Yahoo, altrimenti calcolati dai bilanci. Nessuna chiamata Streamlit (thread)."""
    cached = _INFO_CACHE.get(ticker)
    if cached and time.time() - cached[0] < 1800:
        return cached[1]
    t = yf.Ticker(ticker)
    info = _summary_info(t, ticker)
    if _has_fundamentals(info):
        if sum(info.get(k) is not None for k in KEY_FIELDS) < 3:
            try:
                info = enrich_info(t, ticker, info, fmp_key)
            except Exception as e:
                print(f"[Hybrid] enrich {ticker}: {e}")
    else:
        close = hist["Close"].dropna() if hist is not None and not hist.empty else None
        if close is None or close.empty:
            return None
        try:
            info = fundamentals_from_statements(t, float(close.iloc[-1]), guess_currency(ticker))
        except Exception as e:
            print(f"[Hybrid] bilanci {ticker}: {str(e)[:80]}")
            info = {}
        if not _has_fundamentals(info):
            return None
    _INFO_CACHE[ticker] = (time.time(), info)
    return info


def fetch_history(ticker: str, period: str = HISTORY_PERIOD) -> pd.DataFrame:
    try:
        return yf.Ticker(ticker).history(period=period, auto_adjust=True)
    except Exception:
        return pd.DataFrame()


def bulk_history(tickers, chunk=100, on_progress=None, period=HISTORY_PERIOD, start=None) -> dict:
    """Scarica lo storico di molti titoli con poche richieste."""
    out = {}
    for pos in range(0, len(tickers), chunk):
        batch = tickers[pos:pos + chunk]
        try:
            span = {"start": start} if start else {"period": period}
            df = yf.download(batch, **span, auto_adjust=True, group_by="ticker", threads=True, progress=False)
        except Exception as e:
            print(f"[Hybrid] download: {e}")
            df = None
        for t in batch:
            h = None
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    if t in df.columns.get_level_values(0):
                        h = df[t]
                elif len(batch) == 1:
                    h = df
            out[t] = h.dropna(how="all") if h is not None else pd.DataFrame()
        if on_progress:
            on_progress(min(pos + chunk, len(tickers)), len(tickers))
    return out


def error_result(ticker: str, reason: str) -> dict:
    return {"ticker": ticker, "name": ticker, "verdict": "scartato", "verdict_label": "Scartato",
            "signal": None, "plan": None, "quality": None, "details": {}, "warnings": [],
            "exclusions": [reason], "currency": "", "price": None}


_SECTOR_HISTORY = {}


def get_sector_history(symbol: str) -> pd.DataFrame:
    cached = _SECTOR_HISTORY.get(symbol)
    if cached and time.time() - cached[0] < 1800:
        return cached[1]
    hist = fetch_history(symbol, "2y")
    _SECTOR_HISTORY[symbol] = (time.time(), hist)
    return hist


_YAHOO_SEARCH = {}


def yahoo_search(ticker: str) -> dict:
    """Settore e notizie recenti dalla ricerca di Yahoo (funziona anche quando il riepilogo è bloccato)."""
    if ticker in _YAHOO_SEARCH:
        return _YAHOO_SEARCH[ticker]
    out = {"sector": None, "news": []}
    try:
        search = yf.Search(ticker, max_results=5, news_count=10)
        for q in getattr(search, "quotes", []) or []:
            if str(q.get("symbol", "")).upper() != ticker.upper():
                continue
            if q.get("quoteType") in ("ETF", "MUTUALFUND", "CLOSEDENDFUND"):
                out["sector"] = "Closed End Investments"
            else:
                parts = [q.get("industry") or q.get("industryDisp"), q.get("sector") or q.get("sectorDisp")]
                out["sector"] = " · ".join(p for p in parts if p) or None
            break
        out["news"] = [{"title": n.get("title"), "publisher": n.get("publisher", ""),
                        "time": n.get("providerPublishTime")}
                       for n in getattr(search, "news", []) or [] if n.get("title")]
    except Exception as e:
        print(f"[Hybrid] ricerca {ticker}: {str(e)[:80]}")
    _YAHOO_SEARCH[ticker] = out
    return out


def sector_context(ticker: str, raw_sector):
    """Settore del titolo con l'ETF di riferimento (solo informativo nella strategia Ibrida)."""
    if not raw_sector:
        return None
    canonical = canonical_sector(raw_sector)
    sector = {"canonical": canonical, "raw": str(raw_sector), "hist": None, "source": None}
    if not canonical:
        return sector
    bench = sector_benchmark(ticker, raw_sector)
    if bench:
        hist = get_sector_history(bench["etf"])
        if not hist.empty and hist["Close"].dropna().shape[0] >= 221:
            sector.update(hist=hist, source=f"{bench['etf_label']} ({bench['etf']})")
    return sector


def analyze_with_history(ticker: str, hist, index_hist, index_symbol: str, fmp_key: str, raw_sector=None) -> dict:
    try:
        info = fetch_info(ticker, fmp_key, hist)
        if info is None:
            return error_result(ticker, DOWNLOAD_FAILED)
        raw = raw_sector or info.get("sector") or yahoo_search(ticker)["sector"]
        if not canonical_sector(raw) and not looks_like_fund(raw):
            raw = yahoo_search(ticker)["sector"] or raw
        return analyze(ticker, info, hist, index_hist, index_symbol, sector=sector_context(ticker, raw),
                       news=yahoo_search(ticker)["news"])
    except Exception as e:
        return error_result(ticker, f"Dati non recuperabili: {e}")


@st.cache_data(ttl=900, show_spinner=False)
def resolved_index(candidates: tuple):
    """Primo indice della lista con storico sufficiente (nazionale, poi Euro Stoxx 50)."""
    for symbol in candidates:
        hist = fetch_history(symbol, "3y")
        if not hist.empty and hist["Close"].dropna().shape[0] >= 221:
            return symbol, hist
    return candidates[0], pd.DataFrame()


@st.cache_data(ttl=900, show_spinner=False)
def cached_analysis(ticker: str, fmp_key: str) -> dict:
    hist = fetch_history(ticker)
    if hist.empty:
        return error_result(ticker, "Ticker non trovato o senza quotazioni su Yahoo Finance")
    symbol, index_hist = resolved_index(tuple(index_candidates_for(ticker)))
    return analyze_with_history(ticker, hist, index_hist, symbol, fmp_key, raw_sector=lookup_sector(ticker))


def lookup_sector(ticker: str):
    for name in indices_for_ticker(ticker):
        _, _, _, sectors = load_universe(name)
        if ticker in sectors:
            return sectors[ticker]
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def _universe_ok(name: str):
    symbols, sectors = fetch_universe_full(name)
    if not symbols:
        raise RuntimeError("tabella dei titoli non trovata")
    return symbols, sectors


def load_universe(name: str):
    """(ticker, fonte, errore, settori). Gli errori non vengono memorizzati: si riprova davvero."""
    try:
        symbols, sectors = _universe_ok(name)
        return symbols, "Wikipedia", None, sectors
    except Exception as e:
        return [], None, f"{type(e).__name__}: {str(e)[:150]}", {}


def load_exchange(name: str):
    """Unisce gli indici di una borsa."""
    symbols, sectors, loaded, errors = [], {}, [], []
    for index_name in EXCHANGES[name]:
        short = index_name.split(" (")[0]
        index_symbols, _, error, index_sectors = load_universe(index_name)
        if index_symbols:
            symbols += index_symbols
            sectors.update(index_sectors)
            loaded.append(short)
        else:
            errors.append((short, error))
    if not symbols:
        return [], None, " | ".join(f"{n}: {e}" for n, e in errors), {}
    label = " + ".join(loaded) + (("; non letto: " + ", ".join(n for n, _ in errors)) if errors else "")
    return list(dict.fromkeys(symbols)), label, None, sectors


def load_markets(eu, us):
    """Ticker e settori di tutti i mercati scelti, più l'elenco dei mercati non letti."""
    tickers, sectors, failed = [], {}, {}
    for name in eu:
        s, _, err, sec = load_exchange(name)
        tickers += s; sectors.update(sec)
        if not s:
            failed[name] = err or "elenco vuoto"
    for name in us:
        s, _, err, sec = load_universe(name)
        tickers += s; sectors.update(sec)
        if not s:
            failed[name] = err or "elenco vuoto"
    tickers = [t for t in dict.fromkeys(tickers) if not looks_like_fund(sectors.get(t))]
    return tickers, sectors, failed


@st.cache_data(ttl=3600, show_spinner=False)
def search_companies(query: str):
    try:
        quotes = getattr(yf.Search(query, max_results=10), "quotes", []) or []
    except Exception:
        return []
    return [{"symbol": q["symbol"], "name": q.get("shortname") or q.get("longname") or q["symbol"],
             "exchange": q.get("exchDisp") or q.get("exchange") or ""}
            for q in quotes if q.get("symbol") and q.get("quoteType") == "EQUITY"]


def get_fmp_key() -> str:
    try:
        return st.secrets.get("FMP_API_KEY", "")
    except Exception:
        return ""


def fetch_statements(ticker: str):
    """Bilanci annuali (circa 4 anni) per il test del filtro value. None se non disponibili."""
    try:
        t = yf.Ticker(ticker)
        return statements_frame(t.income_stmt, t.balance_sheet, t.cashflow)
    except Exception as e:
        print(f"[Hybrid] bilanci {ticker}: {str(e)[:80]}")
        return None


def bulk_statements(tickers, on_progress=None, workers: int = 4) -> dict:
    out = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fetch_statements, t): t for t in tickers}
        for k, f in enumerate(cf.as_completed(futs), start=1):
            out[futs[f]] = f.result()
            if on_progress:
                on_progress(k, len(tickers))
    return out
