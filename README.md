# Stock Hybrid

Una sola strategia, un solo metodo di valutazione.

**Strategia Ibrida** (`hybrid.py`) – unisce Sentinella Mercati e Stock Viewer:

1. **Azienda solida**: in utile, free cash flow positivo, debito/patrimonio sotto 2.
1b. **Prezzo giusto** (`value.py`): P/E, prezzo/patrimonio e rendimento del free cash flow non cari rispetto al settore, utili non scesi più del 25% in un anno. Variante più severa: prezzo sotto il numero di Graham. Il Backtest → «Filtro value» verifica se il filtro migliora la strategia (ultimi 3 anni, bilanci annuali di Yahoo).
2. **Prezzo vicino ai minimi**: la base delle ultime 40 sedute sta nel 40% più basso del range a 5 anni.
3. **Ripartenza confermata**: rottura della base con volumi (≥ 1,3× la media) nelle ultime 10 sedute, sopra la media a 150 giorni piatta o in salita, prezzo non oltre +8% dal livello rotto, RSI ≤ 75, mercato non ribassista.
4. **Stop**: sotto la base, tra -8% e -15%.
5. **Uscita**: metà al primo target (2,5 volte il rischio); il resto con stop alzato all'entrata e poi mobile a 3×ATR, fino a +50% o 12 mesi.

Se la trimestrale è entro 14 giorni il segnale diventa «aspetta». I titoli con qualità e prezzo giusti ma senza rottura restano «in osservazione» con il prezzo che farebbe scattare il segnale.

**Valutazione** (`backtest.py`): le stesse funzioni della ricerca (`signal_at`, `simulate`) rigiocate sul passato, contro l'indice negli stessi giorni. Metrica: punti sopra l'indice per anno investito. Le soglie si scelgono con prova/verifica: 12 versioni confrontate sulla prima metà del periodo, la migliore giudicata sulla seconda.

## File

| File | Contenuto |
|---|---|
| `app.py` | Interfaccia Streamlit: Cerca, Analizza, Backtest, Regole |
| `hybrid.py` | La strategia: indicatori, segnale, piano, simulazione, analisi di oggi |
| `value.py` | Filtro value: valutazione rispetto al settore, numero di Graham, bilanci storici |
| `backtest.py` | Backtest, statistiche, scelta delle soglie e giudizio |
| `data.py` | Download da Yahoo Finance e Wikipedia, con cache |
| `layers.py` | Fondamentali, trend, settore, sentiment (ripresi da Stock Viewer) |
| `universes.py`, `data_sources.py`, `ui.py` | Elenchi dei titoli, fonti dei fondamentali, stile grafico (da Stock Viewer) |

## Avvio

```
pip install -r requirements.txt
streamlit run app.py
```

Su Streamlit Cloud: file principale `app.py`; facoltativo il secret `FMP_API_KEY`.

## Limiti

La qualità dell'azienda non è verificabile sul passato con dati gratuiti: il backtest verifica prezzo e momento d'ingresso. Gli elenchi dei titoli sono quelli di oggi (mancano le società fallite o uscite dagli indici), quindi il backtest è un po' ottimistico.
