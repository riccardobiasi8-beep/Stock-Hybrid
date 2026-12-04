"""
Stock Hybrid — una sola strategia, un solo metodo di valutazione.

Strategia Ibrida (hybrid.py): aziende solide con la base vicino ai minimi a 5 anni, comprate quando
rompono la base con volumi. Valutazione: backtest con prova/verifica rispetto all'indice (backtest.py).
"""
import concurrent.futures as cf

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtest import (GRID, MIN_TRADES, VALUE_VARIANTS, grid_variants, run_backtest, stats, tuning_report,
                      value_report, value_verdict, verdict)
from data import (bulk_statements, bulk_history, cached_analysis, analyze_with_history, error_result, get_fmp_key,
                  load_markets, resolved_index, search_companies)
from hybrid import (CHECK_LABELS, DEFAULT_PARAMS, HISTORY_YEARS, VERDICTS, indicator_frame, position_size,
                    regime_at, regime_frame, signal_at, sort_key)
from layers import YAHOO_SECTOR_NAME, canonical_sector, index_candidates_for
from value import DEFAULT_VALUE_RULE, EARNINGS_DROP_MAX, MIN_VALUE_SCORE, VALUE_RULES
from ui import (BLUE, GREEN, LABEL, LABEL2, ORANGE, RED, SEPARATOR, apply_style, badge, esc, footnote,
                html_table, large_title, list_rows, section, tiles)
from universes import EUROPE_EXCHANGES, US_UNIVERSES

st.set_page_config(page_title="Stock Hybrid", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")
apply_style()

VERDICT_COLORS = {"segnale": GREEN, "attendi": ORANGE, "osservazione": BLUE, "scartato": RED}
APPROX_COUNTS = {"Milano": 40, "Francoforte (Xetra)": 140, "Parigi": 40, "Londra": 350, "Amsterdam": 50,
                 "Madrid": 35, "Zurigo": 20, "Bruxelles": 20, "Lisbona": 18, "Vienna": 20, "Dublino": 20,
                 "Stoccolma": 30, "Copenaghen": 25, "Helsinki": 25, "Oslo": 25, "Varsavia": 21,
                 "S&P 500 (USA)": 503}


# ── Utilità ───────────────────────────────────────────────────────────────────
def segmented(label, options, default, key, **kw):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.segmented_control(label, options, key=key, required=True, **kw) or default


def _set_state(key, value):
    st.session_state[key] = value


def market_picker(prefix, default_eu, default_us):
    for key, default in ((f"{prefix}_eu", default_eu), (f"{prefix}_us", default_us)):
        if key not in st.session_state:
            st.session_state[key] = list(default)
    st.pills("Europa", EUROPE_EXCHANGES, selection_mode="multi", key=f"{prefix}_eu")
    c1, c2, _ = st.columns([1.2, 1, 2.5])
    c1.button("Tutta l'Europa", key=f"{prefix}_all", on_click=_set_state,
              args=(f"{prefix}_eu", list(EUROPE_EXCHANGES)), width="stretch")
    c2.button("Nessuna", key=f"{prefix}_none", on_click=_set_state, args=(f"{prefix}_eu", []), width="stretch")
    st.pills("Stati Uniti", US_UNIVERSES, selection_mode="multi", key=f"{prefix}_us",
             format_func=lambda x: x.replace(" (USA)", ""))
    eu = st.session_state.get(f"{prefix}_eu") or []
    us = st.session_state.get(f"{prefix}_us") or []
    return eu, us, sum(APPROX_COUNTS.get(x, 0) for x in eu + us)


def money(v, cur=""):
    return "—" if v is None else f"{v:,.2f} {cur}".strip()


def pct(v):
    return "—" if v is None else f"{v:+.1f}%"


# ── Scheda di un titolo ───────────────────────────────────────────────────────
def render_result(r: dict):
    cur = r.get("currency") or ""
    color = VERDICT_COLORS.get(r["verdict"], LABEL2)
    price = (f"<div class='ios-hero-price'>{r['price']:,.2f} <span class='ios-hero-cur'>{esc(cur)}</span></div>"
             if r.get("price") is not None else "")
    st.markdown(f"<div class='ios-card'><div style='margin-bottom:6px'><span class='ios-chip'>{esc(r['ticker'])}</span>"
                f"<span style='color:{LABEL2};font-size:15px'>{esc(r['name'])}</span></div>{price}"
                f"<div style='margin-top:10px'>{badge(r['verdict_label'], color)}</div></div>", unsafe_allow_html=True)

    sig, plan = r.get("signal"), r.get("plan")
    if plan:
        if r["verdict"] == "osservazione":
            section("Quando diventa un segnale",
                    f"Rottura sopra {money(plan['trigger'], cur)} con volume almeno {DEFAULT_PARAMS['vol_mult']:g} "
                    "volte la media, e le altre regole rispettate. Livelli sotto indicativi, al prezzo di oggi.")
        else:
            section("Piano" if r["verdict"] in ("segnale", "attendi") else "Piano indicativo",
                    "Ordine al mercato. Metà al primo target, il resto con stop mobile fino all'obiettivo o a 12 mesi.")
        tiles([
            ("Entrata", money(plan["entry"], cur), "prezzo di oggi", LABEL),
            ("Stop", money(plan["stop"], cur), f"Rischio {pct(-plan['risk_pct'])} · sotto la base", RED),
            ("Primo target (metà)", money(plan["target1"], cur), f"{pct(plan['target1_pct'])} · R/R {DEFAULT_PARAMS['rr1']:g}", GREEN),
            ("Obiettivo finale", money(plan["final_target"], cur), f"{pct(plan['final_pct'])} sulla seconda metà", GREEN),
            ("Stop mobile", f"{plan['trail_mult']:g} × ATR", f"ATR {money(sig['atr'], cur)}, dopo il primo target", LABEL),
            ("Durata massima", f"{plan['max_days'] // 21} mesi", "poi si esce comunque", LABEL),
        ])
        loss = st.number_input("Perdita massima che accetti su questa operazione (€)", min_value=10, value=50, step=10,
                               key=f"loss_{r['ticker']}")
        footnote(f"Importo da investire: circa {position_size(loss, plan['risk_pct']):,.0f} € "
                 f"(= {loss} € ÷ {plan['risk_pct']:.1f}% di distanza dello stop). Inserisci stop e target nella "
                 "valuta della borsa in cui compri.")

    if sig:
        section("Regole della strategia", "✓ superata · ✗ non superata")
        rows = [(f"{'✓' if ok else '✗'} {CHECK_LABELS[k]}", "", GREEN if ok else RED) for k, ok in sig["checks"].items()]
        q = r.get("quality") or {}
        qual_ok = not [e for e in q.get("exclusions", []) if not e.startswith("Valutazione cara")]
        rows.insert(0, (f"{'✓' if qual_ok else '✗'} Azienda solida (utili, cassa, debito)", q.get("label", ""),
                        GREEN if qual_ok else RED))
        list_rows(rows)
        footnote(f"Base nel {sig['range_pos'] * 100:.0f}% del range a 5 anni ({money(sig['low_5y'])} – "
                 f"{money(sig['high_5y'])}); soglia {DEFAULT_PARAMS['max_range_pos'] * 100:.0f}%. RSI {sig['rsi']:.0f}.")
    v = r.get("value")
    if v:
        section("Prezzo giusto (filtro value)", f"Regola in uso: {VALUE_RULES[v['rule']].lower()}")
        def n(x, dec=1, suf=""):
            return "n.d." if x is None else f"{x:,.{dec}f}{suf}"
        graham_sub = ("prezzo sotto di " if (v.get("graham_margin") or 0) >= 0 else "prezzo sopra di ") + \
            n(abs(v["graham_margin"]), 0, "%") if v.get("graham_margin") is not None else "non calcolabile"
        tiles([
            ("P/E", n(v.get("pe")), f"settore {v.get('pe_ref') or 'n.d.'}", LABEL),
            ("Prezzo/patrimonio", n(v.get("pb"), 2), f"settore {v.get('pb_ref')}" if v.get("pb_ref") else "", LABEL),
            ("Rendimento free cash flow", n(v.get("fcf_yield"), 1, "%"), "cassa generata ÷ capitalizzazione", LABEL),
            ("Punteggio valutazione", n(v.get("value_score"), 0), f"sotto {MIN_VALUE_SCORE} = caro", GREEN if v["ok"] else RED),
            ("Numero di Graham", money(v.get("graham"), cur), graham_sub, LABEL),
            ("Crescita utili", n((v.get("earnings_growth") or 0) * 100 if v.get("earnings_growth") is not None else None, 0, "%"),
             f"sotto {EARNINGS_DROP_MAX * 100:.0f}% = in crollo", LABEL),
        ])
    if r.get("exclusions"):
        section("Perché è scartato")
        list_rows([(x, "", RED) for x in r["exclusions"]])
    if r.get("warnings"):
        section("Da sapere")
        list_rows([(x, "", ORANGE) for x in r["warnings"]])
    d = r.get("details") or {}
    if d:
        with st.expander("Fondamentali e contesto"):
            def num(v, dec=1, suf=""):
                return "n.d." if v is None else f"{v:,.{dec}f}{suf}"
            list_rows([
                (f"Valutazione: {d.get('valuation', 'n.d.')}", "rispetto al settore (informativa)", None),
                (f"P/E {num(d.get('pe'))} · EV/EBITDA {num(d.get('ev_ebitda'))}", f"settore: P/E {num(d.get('pe_ref'), 0)}", None),
                (f"Margine netto {num(d.get('margin'), 1, '%')} · ROE {num(d.get('roe'), 1, '%')}", "", None),
                (f"Debito/patrimonio {num(d.get('debt_equity'), 2)}", "", None),
                (f"Target medio analisti {num(d.get('analyst_target'), 2)}", f"{d.get('n_analysts', 0)} analisti", None),
                (f"Mercato ({d.get('index')}): {d.get('market_regime') or 'n.d.'}", "", None),
                (f"Settore: {d.get('sector') or 'n.d.'}", d.get("sector_regime") or "", None),
            ])


# ── Pagina ────────────────────────────────────────────────────────────────────
large_title("Stock Hybrid", "Aziende solide vicino ai minimi, comprate quando ripartono. Una strategia, un backtest.")
view = segmented("Sezione", ["Cerca", "Analizza", "Backtest", "Regole"], "Cerca", "view", label_visibility="collapsed")

if view == "Cerca":
    with st.container(border=True):
        eu, us, approx = market_picker("scan", [], ["S&P 500 (USA)"])
        n = len(eu) + len(us)
        footnote(f"Circa {approx} titoli · servono {HISTORY_YEARS} anni di prezzi, qualche minuto" if n else "Scegli almeno un mercato.")
        run = st.button("Cerca", type="primary", width="stretch", disabled=not n)
    if run:
        tickers, sectors, failed = load_markets(eu, us)
        if failed:
            st.warning("Elenco non disponibile per: " + ", ".join(failed) + ". Riprova tra qualche minuto.")
        if tickers:
            progress = st.progress(0.0, text=f"Scarico i prezzi di {len(tickers)} titoli…")
            hists = bulk_history(tickers, on_progress=lambda d, t: progress.progress(d / t * 0.5, text=f"Prezzi di {d} di {t} titoli"))
            index_map = {g: resolved_index(g) for g in {tuple(index_candidates_for(t)) for t in tickers}}
            # Primo passaggio, solo prezzi: tiene segnali e titoli in osservazione
            survivors, results = [], []
            regimes = {g: regime_frame(v[1]) for g, v in index_map.items()}
            for t in tickers:
                frame = indicator_frame(hists.get(t))
                if frame is None:
                    continue
                sig = signal_at(t, frame, len(frame) - 1,
                                regime_at(regimes[tuple(index_candidates_for(t))], frame.index[-1]))
                if sig and sig["stage"] != "scartato":
                    survivors.append(t)
            # Secondo passaggio: fondamentali, settore, notizie e conti
            if survivors:
                fmp = get_fmp_key()
                with cf.ThreadPoolExecutor(max_workers=3) as pool:
                    futs = []
                    for t in survivors:
                        symbol, index_hist = index_map[tuple(index_candidates_for(t))]
                        futs.append(pool.submit(analyze_with_history, t, hists[t], index_hist, symbol, fmp, sectors.get(t)))
                    for k, f in enumerate(cf.as_completed(futs), start=1):
                        results.append(f.result())
                        progress.progress(0.5 + 0.5 * k / len(survivors), text=f"Analizzati {k} di {len(survivors)} titoli")
            progress.empty()
            st.session_state["scan"] = {"results": sorted(results, key=sort_key), "n": len(tickers)}

    scan = st.session_state.get("scan")
    if scan:
        res = scan["results"]
        groups = {v: [r for r in res if r["verdict"] == v] for v in VERDICTS}
        section("Risultati", f"{scan['n']} titoli analizzati · {len(groups['segnale'])} segnali · "
                f"{len(groups['attendi'])} da aspettare (conti vicini) · {len(groups['osservazione'])} in osservazione")
        for v in ("segnale", "attendi", "osservazione"):
            if not groups[v]:
                continue
            section(VERDICTS[v])
            html_table(pd.DataFrame([{
                "Ticker": r["ticker"], "Nome": (r["name"] or "")[:28], "Prezzo": r["price"],
                ("Rottura sopra" if v == "osservazione" else "Entrata"): r["plan"]["trigger"] if v == "osservazione" else r["plan"]["entry"],
                "Stop": r["plan"]["stop"], "Rischio": -r["plan"]["risk_pct"],
                "Metà a": r["plan"]["target1"], "Obiettivo": r["plan"]["final_target"],
                "Range 5 anni": r["signal"]["range_pos"] * 100,
            } for r in groups[v]]), formats={
                "Prezzo": lambda x: f"{x:,.2f}", "Entrata": lambda x: f"{x:,.2f}", "Rottura sopra": lambda x: f"{x:,.2f}",
                "Stop": lambda x: f"{x:,.2f}", "Rischio": lambda x: f"{x:+.1f}%", "Metà a": lambda x: f"{x:,.2f}",
                "Obiettivo": lambda x: f"{x:,.2f}", "Range 5 anni": lambda x: f"{x:.0f}%"})
        footnote("Range 5 anni = dove si trova la base nel range degli ultimi 5 anni (0% = minimi). "
                 "I titoli in osservazione hanno qualità e prezzo giusti ma non hanno ancora rotto la base.")
        shown = [r for r in res if r["verdict"] != "scartato"]
        if shown:
            section("Dettaglio")
            labels = [f"{r['ticker']} — {r['name']}" for r in shown]
            pick = st.selectbox("Titolo", labels, label_visibility="collapsed")
            render_result(shown[labels.index(pick)])
        else:
            footnote("Nessun titolo rispetta le regole in questo momento: è normale, la strategia aspetta.")

elif view == "Analizza":
    q = st.text_input("Titolo", placeholder="Cerca un'azienda o un ticker", label_visibility="collapsed").strip()
    if q:
        is_ticker = " " not in q and q == q.upper() and len(q) <= 12
        r = cached_analysis(q, get_fmp_key()) if is_ticker else None
        if r is not None and not (r["price"] is None and r["exclusions"][:1] == ["Ticker non trovato o senza quotazioni su Yahoo Finance"]):
            render_result(r)
        else:
            matches = search_companies(q)
            if matches:
                labels = [f"{m['name']} — {m['symbol']}" + (f" ({m['exchange']})" if m["exchange"] else "") for m in matches]
                choice = st.selectbox("Risultati", labels)
                with st.spinner("Analizzo…"):
                    render_result(cached_analysis(matches[labels.index(choice)]["symbol"], get_fmp_key()))
            else:
                footnote("Nessun titolo trovato. Prova con il nome dell'azienda o il ticker completo, es. AAPL o ENI.MI.")

elif view == "Backtest":
    bt_kind = segmented("Cosa verificare", ["Soglie della strategia", "Filtro value"], "Soglie della strategia", "bt_kind")
if view == "Backtest" and bt_kind == "Filtro value":
    with st.container(border=True):
        footnote("Confronta la strategia senza filtro value, con il filtro «non caro» e con «non caro + Graham». "
                 "I fondamentali del passato si ricostruiscono dai bilanci annuali di Yahoo (circa 4 anni), "
                 "usando solo quelli già pubblicati in ogni data: per questo il test copre gli ultimi 3 anni.")
        eu, us, approx = market_picker("vbt", [], ["S&P 500 (USA)"])
        footnote(f"Circa {approx} titoli · servono i bilanci di ogni titolo, può richiedere 10–20 minuti")
        go_v = st.button("Verifica il filtro value", type="primary", width="stretch", disabled=not (eu or us))
    if go_v:
        start = (pd.Timestamp.today() - pd.DateOffset(years=3 + HISTORY_YEARS)).strftime("%Y-%m-%d")
        tickers, raw_sectors, failed = load_markets(eu, us)
        if failed:
            st.warning("Elenco non disponibile per: " + ", ".join(failed))
        progress = st.progress(0.0, text=f"Scarico lo storico di {len(tickers)} titoli…")
        hists = bulk_history(tickers, start=start, on_progress=lambda d, t: progress.progress(d / t * 0.3, text=f"Prezzi di {d} di {t} titoli"))
        hists = {t: h for t, h in hists.items() if h is not None and not h.empty}
        funds = bulk_statements(list(hists), on_progress=lambda k, n: progress.progress(
            0.3 + 0.4 * k / n, text=f"Bilanci di {k} di {n} titoli"))
        hists = {t: h for t, h in hists.items() if funds.get(t) is not None}      # stesso universo per tutte
        sectors = {t: YAHOO_SECTOR_NAME.get(canonical_sector(raw_sectors.get(t))) for t in hists}
        cands = sorted({c for t in hists for c in index_candidates_for(t)})
        index_hists = bulk_history(cands, start=start)
        market_of = {}
        for t in hists:
            for c in index_candidates_for(t):
                h = index_hists.get(c)
                if h is not None and not h.empty and h["Close"].dropna().shape[0] >= 221:
                    market_of[t] = c
                    break
        states = {c: regime_frame(index_hists[c]) for c in set(market_of.values())}
        res = run_backtest(hists, market_of, states, years=3, step_days=10, variants=VALUE_VARIANTS,
                           fundamentals=funds, sectors=sectors,
                           on_progress=lambda k, n: progress.progress(0.7 + 0.3 * k / n, text=f"Simulo: {k} di {n} titoli"))
        progress.empty()
        st.session_state["vbt"] = {"report": value_report(res), "n": len(hists), "results": res}
    vbt = st.session_state.get("vbt")
    if vbt and vbt["report"]["rows"]:
        rep = vbt["report"]
        split = pd.Timestamp(rep["split"]).strftime("%m/%Y")
        section("Il filtro value aiuta?", f"{vbt['n']} titoli con bilanci · 3 anni · metà periodo {split}")
        text, tone = value_verdict(rep)
        st.markdown(f"<div class='ios-callout' style='border-left-color:{ {'green': GREEN, 'orange': ORANGE, 'red': RED}[tone] }'>"
                    f"{esc(text)}</div>", unsafe_allow_html=True)
        html_table(pd.DataFrame([{
            "Versione": r["name"], "Operazioni": r["all"].get("n", 0), "In guadagno": r["all"].get("win"),
            "Media": r["all"].get("media_lorda"), "Extra all'anno": r["all"].get("extra_annuo"),
            "Prima metà": r["a"].get("extra_annuo"), "Seconda metà": r["b"].get("extra_annuo"),
        } for r in rep["rows"]]), formats={"Operazioni": lambda v: f"{v:.0f}", "In guadagno": lambda v: f"{v:.0f}%",
                                          "Media": lambda v: f"{v:+.1f}%", "Extra all'anno": lambda v: f"{v:+.1f}",
                                          "Prima metà": lambda v: f"{v:+.1f}", "Seconda metà": lambda v: f"{v:+.1f}"},
            colors={k: (lambda v: GREEN if v > 0 else RED) for k in ("Media", "Extra all'anno", "Prima metà", "Seconda metà")})
        footnote(f"Regola in uso nella ricerca: {VALUE_RULES[DEFAULT_VALUE_RULE].lower()}. Si cambia in value.py "
                 "(DEFAULT_VALUE_RULE) se il test mostra che un'altra versione migliora in entrambe le metà. "
                 "Limiti: solo 3 anni; i bilanci di alcune società sono in una valuta diversa da quella di quotazione "
                 "(es. alcune inglesi in dollari) e per loro i rapporti possono essere imprecisi; elenchi dei titoli di oggi.")
if view == "Backtest" and bt_kind == "Soglie della strategia":
    with st.container(border=True):
        footnote("Rigioca la strategia sul passato con i soli dati disponibili in ogni data e la confronta con l'indice "
                 f"negli stessi giorni. Prova {len(grid_variants())} versioni delle soglie: la migliore si sceglie sulla "
                 "prima metà del periodo e si giudica sulla seconda, che nella scelta non viene usata.")
        eu, us, approx = market_picker("bt", ["Milano"], [])
        c1, c2 = st.columns(2)
        with c1:
            period = segmented("Periodo", ["3 anni", "5 anni", "10 anni"], "5 anni", "bt_period")
        with c2:
            freq = segmented("Controlli", ["Ogni settimana", "Ogni 2 settimane"], "Ogni 2 settimane", "bt_freq")
        footnote(f"Circa {approx} titoli · può richiedere diversi minuti" + (" · con 10 anni prova un mercato alla volta" if period == "10 anni" else ""))
        go_bt = st.button("Avvia backtest", type="primary", width="stretch", disabled=not (eu or us))
    if go_bt:
        years = int(period.split()[0])
        start = (pd.Timestamp.today() - pd.DateOffset(years=years + HISTORY_YEARS)).strftime("%Y-%m-%d")
        tickers, _, failed = load_markets(eu, us)
        if failed:
            st.warning("Elenco non disponibile per: " + ", ".join(failed))
        progress = st.progress(0.0, text=f"Scarico lo storico di {len(tickers)} titoli…")
        hists = bulk_history(tickers, start=start, on_progress=lambda d, t: progress.progress(d / t * 0.4, text=f"Prezzi di {d} di {t} titoli"))
        hists = {t: h for t, h in hists.items() if h is not None and not h.empty}
        cands = sorted({c for t in hists for c in index_candidates_for(t)})
        index_hists = bulk_history(cands, start=start)
        market_of = {}
        for t in hists:
            for c in index_candidates_for(t):
                h = index_hists.get(c)
                if h is not None and not h.empty and h["Close"].dropna().shape[0] >= 221:
                    market_of[t] = c
                    break
        states = {c: regime_frame(index_hists[c]) for c in set(market_of.values())}
        variants = grid_variants()
        results = run_backtest(hists, market_of, states, years=years, step_days=5 if freq == "Ogni settimana" else 10,
                               variants=variants, on_progress=lambda k, n: progress.progress(
                                   0.4 + 0.6 * k / n, text=f"Simulo le operazioni: {k} di {n} titoli"))
        progress.empty()
        st.session_state["bt"] = {"results": results, "report": tuning_report(results, variants), "years": years,
                                  "n": len(hists)}

    bt = st.session_state.get("bt")
    if bt:
        rep = bt["report"]
        if not rep["rows"]:
            st.info("Nessuna operazione simulata: prova con più mercati o un periodo più lungo.")
        else:
            split = pd.Timestamp(rep["split"]).strftime("%m/%Y")
            section("Giudizio", f"{bt['n']} titoli · {bt['years']} anni · prova fino a {split}, verifica da {split}")
            text, tone = verdict(rep)
            st.markdown(f"<div class='ios-callout' style='border-left-color:{ {'green': GREEN, 'orange': ORANGE, 'red': RED}[tone] }'>"
                        f"{esc(text)}</div>", unsafe_allow_html=True)

            cur = next(r for r in rep["rows"] if r["name"] == "Regole attuali")
            s = cur["all"]
            if s.get("n"):
                section("Regole attuali, tutto il periodo")
                tiles([
                    ("Operazioni", f"{s['n']}", f"{s['aperte']} ancora aperte", LABEL),
                    ("In guadagno", f"{s['win']:.0f}%", f"metà venduta al primo target nel {s['half']:.0f}%", LABEL),
                    ("Media per operazione", pct(s["media_lorda"]), f"netto {pct(s['media_netta'])}",
                     GREEN if s["media_lorda"] > 0 else RED),
                    ("Indice negli stessi giorni", pct(s["indice"]), "", LABEL),
                    ("Extra all'anno", f"{s['extra_annuo']:+.1f}" if s["extra_annuo"] is not None else "n.d.",
                     "punti sull'indice, per anno investito", GREEN if (s["extra_annuo"] or 0) > 0 else RED),
                    ("Durata media", f"{s['giorni']:.0f} sedute", f"peggiore {pct(s['peggiore'])}, migliore {pct(s['migliore'])}", LABEL),
                ])
                t = bt["results"]["Regole attuali"].sort_values("exit_date")
                curve = t.set_index("exit_date")["excess_pct"].dropna().cumsum()
                fig = go.Figure(go.Scatter(x=curve.index, y=curve.values, mode="lines", line=dict(color=BLUE, width=2.5),
                                           fill="tozeroy", fillcolor="rgba(0,122,255,0.10)"))
                fig.add_vline(x=rep["split"], line_dash="dot", line_color=LABEL2)
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=260,
                                  margin=dict(l=0, r=0, t=6, b=0), font=dict(color=LABEL2), xaxis=dict(showgrid=False),
                                  yaxis=dict(gridcolor=SEPARATOR, side="right"))
                section("Punti cumulati sopra l'indice", "La linea tratteggiata separa prova e verifica")
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

                out = t.groupby("outcome").agg(Operazioni=("gross_pct", "size"), Media=("gross_pct", "mean"),
                                               Giorni=("days", "mean"))
                out.index.name = "Come esce"
                html_table(out, index=True, formats={"Operazioni": lambda v: f"{v:.0f}", "Media": lambda v: f"{v:+.1f}%",
                                                     "Giorni": lambda v: f"{v:.0f}"},
                           colors={"Media": lambda v: GREEN if v > 0 else RED})

            section("Scelta delle soglie", "Extra all'anno rispetto all'indice nei due periodi. ★ = migliore nella prova")
            html_table(pd.DataFrame([{
                "Versione": ("★ " if r["name"] == rep["best"] else "") + r["name"],
                "Prova": r["a"].get("extra_annuo"), "Verifica": r["b"].get("extra_annuo"),
                "Operazioni (verifica)": r["b"].get("n", 0), "In guadagno": r["b"].get("win"),
            } for r in rep["rows"]]), formats={"Prova": lambda v: f"{v:+.1f}", "Verifica": lambda v: f"{v:+.1f}",
                                              "Operazioni (verifica)": lambda v: f"{v:.0f}", "In guadagno": lambda v: f"{v:.0f}%"},
                colors={"Prova": lambda v: GREEN if v > 0 else RED, "Verifica": lambda v: GREEN if v > 0 else RED})
            footnote(f"Sotto le {MIN_TRADES} operazioni un risultato non è affidabile. Per adottare una versione diversa "
                     "dalle regole attuali, si aggiornano i parametri in hybrid.py: così ricerca e backtest restano identici.")
            with st.expander("Tutte le operazioni (regole attuali)"):
                df = bt["results"]["Regole attuali"].copy()
                if not df.empty:
                    for c in ("signal_date", "fill_date", "exit_date"):
                        df[c] = pd.to_datetime(df[c]).dt.strftime("%d/%m/%Y")
                    st.dataframe(df[["ticker", "signal_date", "fill_date", "exit_date", "outcome", "fill_price", "exit_price",
                                     "gross_pct", "index_pct", "excess_pct", "days", "risk_pct", "range_pos"]].round(2),
                                 hide_index=True, width="stretch")
            footnote("Limiti: costi 0,15% per lato; tasse escluse dalle colonne lorde. La qualità dell'azienda (utili, "
                     "cassa, debito) non è verificabile sul passato: il backtest prova solo prezzo e momento d'ingresso. "
                     "Gli elenchi dei titoli sono quelli di oggi, quindi mancano le società fallite o uscite dagli indici: "
                     "per una strategia che compra vicino ai minimi il risultato è un po' ottimistico.")

if view == "Regole":
    p = DEFAULT_PARAMS
    section("La strategia in breve", "Le stesse regole valgono per la ricerca e per il backtest")
    list_rows([
        ("1. Azienda solida", "In utile, con free cash flow positivo e debito/patrimonio sotto 2. Niente fondi.", None),
        ("1b. Prezzo giusto", f"{VALUE_RULES[DEFAULT_VALUE_RULE]}: P/E, prezzo/patrimonio e free cash flow non cari "
         "rispetto al settore; utili non scesi più del 25% in un anno. Numero di Graham mostrato nella scheda.", None),
        ("2. Prezzo vicino ai minimi", f"La base delle ultime {40} sedute sta nel {p['max_range_pos'] * 100:.0f}% più basso "
         "del range degli ultimi 5 anni.", None),
        ("3. Ripartenza confermata", f"Negli ultimi {p['breakout_days']} giorni il prezzo ha chiuso sopra il massimo della "
         f"base con volume ≥ {p['vol_mult']:g}× la media a 3 mesi; è sopra la media a 150 giorni, piatta o in salita; non "
         f"oltre +{p['max_extension'] * 100:.0f}% dal livello rotto; RSI sotto {p['rsi_max']}; mercato non ribassista.", None),
        ("4. Stop", f"Sotto il minimo della base, tra -{p['stop_min'] * 100:.0f}% e -{p['stop_max'] * 100:.0f}% dall'entrata.", None),
        ("5. Uscita", f"Metà al primo target (guadagno = {p['rr1']:g} volte il rischio). Il resto: stop alzato al prezzo di "
         f"entrata, poi mobile a {p['trail_mult']:g}×ATR dal massimo, fino a +{p['final_target'] * 100:.0f}% o "
         f"{p['max_days'] // 21} mesi.", None),
        ("6. Conti in arrivo", "Se la trimestrale è entro 14 giorni il segnale diventa «aspetta».", None),
        ("7. Dimensione", "Importo = perdita che accetti ÷ distanza dello stop. Al massimo 10 titoli, 2 per settore.", None),
        ("8. Valutazione", "Solo il backtest: la strategia si usa se batte l'indice anche nel periodo di verifica.", None),
    ])
    footnote("Origine: Sentinella Mercati (qualità, minimi, obiettivo +50%) + Stock Viewer (rottura della base di "
             "Weinstein, stop tecnico, dimensione in base al rischio).")

st.markdown("<div class='ios-caption' style='margin-top:36px;text-align:center'>Stime basate sui dati storici, non garanzie. "
            "Non è una raccomandazione d'acquisto.</div>", unsafe_allow_html=True)
