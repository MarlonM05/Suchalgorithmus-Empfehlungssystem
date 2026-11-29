"""Page 5 – Ausführung: run the recommended search automatically; compare all strategies.

Every result is checked against an independent reference (``expected_index``,
one NumPy comparison over all data). A wrong result is only possible if the
user guaranteed sortedness for unsorted data; the page then says so clearly.
"""

import numpy as np
import pandas as pd
import streamlit as st

from recommender.executor import ExecutionResult, compare_all, execute, expected_index, indistinguishable, timed_sortedness_check
from recommender.rules import STRATEGIES, selection_features

from . import charts
from .common import compiled, current_features, format_ns, german, index_text, next_step, page_header, recommend, selector_for

WRONG_RESULT = (
    "Das Ergebnis ist **falsch**: Richtig wäre {expected}, geliefert wurde {found}. "
    "Grund: Die Sortierung wurde auf Seite 2 garantiert, die Daten sind aber nicht sortiert. "
    "Ohne Garantie hätte die Sortierprüfung das erkannt."
)


def _shared_check():
    """One timed sortedness check per dataset, shared by the recommendation and the comparison.

    Measured separately, the first run is often slower (cold caches); the
    recommendation would then look worse than the alternatives only because
    of its check.
    """
    if st.session_state.workload.sorted_known:
        return None
    if "timed_check" not in st.session_state:
        st.session_state.timed_check = timed_sortedness_check(st.session_state.data)
    return st.session_state.timed_check


def _run_recommendation(selector: str):
    """Execute the recommendation; if the sortedness check fails, decide again knowing that."""
    workload = st.session_state.workload
    recommendation = recommend(selector)
    first = execute(recommendation.strategy, st.session_state.data, st.session_state.search_key, workload.sorted_known, workload, _shared_check())
    if not first.check_failed:
        return recommendation, first, None
    features = {**selection_features(current_features(), workload), "looks_sorted": 0.0, "disorder": 1.0}
    retry = selector_for(selector).decide(features)
    second = execute(retry.strategy, st.session_state.data, st.session_state.search_key, workload.sorted_known, workload, _shared_check())
    return retry, second, first


def _time_with_range(value: float, low: float, high: float) -> str:
    if np.isnan(low) or format_ns(low) == format_ns(high):
        return format_ns(value)
    return f"{format_ns(value)} ({format_ns(low)} bis {format_ns(high)})"


def _verdict(results: list[ExecutionResult], recommended: str, queries: int) -> None:
    """Compare the recommendation with the fastest strategy, taking the measurement uncertainty into account."""
    best = min(results, key=lambda r: r.total_ns(queries))
    chosen = next((r for r in results if r.strategy == recommended), None)
    if chosen is None:
        return
    if chosen.strategy == best.strategy:
        st.success("Die Empfehlung war die schnellste Strategie.", icon=":material/emoji_events:")
    elif indistinguishable(chosen, best, queries):
        st.success(
            f"Die Empfehlung liegt gleichauf mit „{STRATEGIES[best.strategy].name_de}“: "
            "Die Unterschiede liegen innerhalb der Messunsicherheit.",
            icon=":material/balance:",
        )
    else:
        factor = chosen.total_ns(queries) / best.total_ns(queries)
        st.warning(
            f"Am schnellsten war „{STRATEGIES[best.strategy].name_de}“. Die Empfehlung brauchte {german(round(factor, 2))}-mal so lange. "
            "Das Regelwerk entscheidet nach den Messreihen, nicht nach dieser einen Messung (Annahme A36).",
            icon=":material/info:",
        )


def _comparison(state: tuple, executed: ExecutionResult, expected: int) -> None:
    st.subheader("Vergleichsmodus")
    st.write("Alle anwendbaren Strategien laufen auf denselben Daten mit demselben Zugriffsmuster. So zeigt sich, ob die Empfehlung die beste war.")
    workload = st.session_state.workload
    if st.button("Alle Verfahren vergleichen", type="primary", icon=":material/leaderboard:"):
        with st.spinner("Alle Strategien laufen …"):
            known = {executed.strategy: executed}  # same numbers as above, not a second measurement
            st.session_state.comparison = (state, compare_all(st.session_state.data, st.session_state.search_key, workload.sorted_known, workload, known, _shared_check()))
    comparison = st.session_state.get("comparison")
    if comparison is None or comparison[0] != state:
        return
    results = [r for r in comparison[1] if not r.check_failed]
    q = workload.queries
    ranges = [r.total_range(q) for r in results]
    table = pd.DataFrame(
        {
            "strategy": [r.strategy for r in results],
            "Strategie": [STRATEGIES[r.strategy].name_de for r in results],
            "Ergebnis": [index_text(r.index) for r in results],
            "Korrekt": ["✅" if r.index == expected else "❌" for r in results],
            "Vergleiche": [german(r.comparisons) for r in results],
            "Vorbereitung": [format_ns(r.check_ns + r.preprocessing_ns) if r.check_ns + r.preprocessing_ns else "keine" for r in results],
            "pro Anfrage": [_time_with_range(r.query_ns, *r.query_ci) for r in results],
            "total_ns": [r.total_ns(q) for r in results],
            "total_low": [low for low, _ in ranges],
            "total_high": [high for _, high in ranges],
        }
    ).sort_values("total_ns", ignore_index=True)
    table["empfohlen"] = table["strategy"] == executed.strategy
    table[f"Gesamt ({german(q)} Anfragen)"] = [format_ns(v) for v in table["total_ns"]]

    _verdict(results, executed.strategy, q)
    if (table["Korrekt"] == "❌").any():
        st.error("Mindestens ein Verfahren lieferte ein falsches Ergebnis, weil die Sortierung garantiert wurde, die Daten aber nicht sortiert sind.", icon=":material/error:")

    st.altair_chart(charts.strategy_comparison(table, q), width="stretch")
    table.insert(0, "Empfohlen", np.where(table["empfohlen"], "★", ""))
    with st.expander("Alle Messwerte als Tabelle", icon=":material/table:"):
        st.dataframe(table.drop(columns=["strategy", "total_ns", "total_low", "total_high", "empfohlen"]), hide_index=True, width="stretch")
    st.caption(
        "Balken: geschätzte Gesamtzeit (Median), Strich: Messbereich. Überlappen sich zwei Bereiche, ist die Messung zu ungenau, "
        "um die beiden Strategien zu unterscheiden. Jeder Gitterschritt der Achse ist ein Faktor 10."
    )


def render() -> None:
    page_header(5, "Die empfohlene Strategie wird automatisch auf den aktuellen Daten ausgeführt, gemessen und mit einer unabhängigen Referenz geprüft.")
    compiled()
    selector = st.session_state.get("selector", "Regelwerk")
    workload = st.session_state.workload
    key = st.session_state.search_key
    st.write(f"Gesucht wird **{german(key)}** (ändern auf Seite 2).")

    state = (st.session_state.data_version, key, workload, selector, st.session_state.get("sample_size"))
    if st.session_state.get("execution", (None,))[0] != state:
        with st.spinner("Suche läuft …"):
            st.session_state.execution = (state, *_run_recommendation(selector))
    _, recommendation, result, failed = st.session_state.execution
    expected = expected_index(st.session_state.data, key)

    if failed is not None:
        st.warning(
            f"Die Stichprobe wirkte sortiert, die vollständige Prüfung fand aber eine Unordnung (nach {format_ns(failed.check_ns)}). "
            f"Statt „{STRATEGIES[failed.strategy].name_de}“ wurde deshalb neu entschieden.",
            icon=":material/warning:",
        )
    with st.container(border=True):
        st.markdown(f"#### :material/play_circle: Ausgeführt: {STRATEGIES[result.strategy].name_de}")
        a, b, c = st.columns(3)
        a.metric("Ergebnis", index_text(result.index))
        b.metric("Schlüsselvergleiche", german(result.comparisons))
        c.metric("Gelesene Elemente", german(result.accesses))
        a, b, c, d = st.columns(4)
        a.metric("Sortierprüfung", format_ns(result.check_ns) if result.check_ns else "entfällt")
        b.metric("Vorverarbeitung", format_ns(result.preprocessing_ns) if result.preprocessing_ns else "keine")
        c.metric("Zeit pro Anfrage", format_ns(result.query_ns), help=f"Median, 95-%-Konfidenzintervall: {format_ns(result.query_ci[0])} bis {format_ns(result.query_ci[1])}")
        d.metric(f"Gesamt für {german(workload.queries)} Anfragen", format_ns(result.total_ns(workload.queries)))
    if result.index == expected:
        st.success("Ergebnis geprüft: stimmt mit der Referenz überein (erstes Vorkommen, unabhängig mit NumPy berechnet).", icon=":material/verified:")
    else:
        st.error(WRONG_RESULT.format(expected=index_text(expected), found=index_text(result.index)), icon=":material/error:")
    st.caption(
        "Gemessen wie in den Messreihen: Blöcke von Anfragen mit frischen Schlüsseln nach dem Zugriffsmuster von Seite 2, "
        "15 Wiederholungen, angezeigt ist der Median (Annahme A36). Die Gesamtzeit folgt dem Kostenmodell Vorbereitung + q · Zeit pro Anfrage."
    )

    _comparison(state, result, expected)
    next_step(5)
