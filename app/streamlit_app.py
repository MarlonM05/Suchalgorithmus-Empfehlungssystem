"""Streamlit app of the search algorithm recommender.

Start from the repository root (so ``.streamlit/config.toml`` with the
colour theme is found):

    streamlit run app/streamlit_app.py

Three sections:

* Präsentation: the big picture with the key results (start page) and six
  everyday stories that each lead to a different recommendation,
* Werkzeug: the five work steps data -> access pattern -> analysis ->
  recommendation -> execution, for exploring freely,
* Lernen: the learning mode. Each page lives in its own module in ``app/views/``; shared state and
layout helpers are in ``app/views/common.py``.
"""

import logging
import os
import sys
import threading
from pathlib import Path

import streamlit as st

try:
    import recommender  # noqa: F401  installed by requirements.txt ("-e .")
except ModuleNotFoundError:  # e.g. on a host that skips the editable install: use src/ directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from views import analysis_page, data_page, execution_page, learning_page, recommendation_page, start_page, story_page, workload_page
from views.common import ONLINE, PAGES, STEPS, WEBSITE_URL, init_state, sidebar_summary
from views.stories import STORIES

st.set_page_config(page_title="Suchalgorithmus-Empfehlungssystem", page_icon="🔎", layout="wide")
init_state()


@st.cache_resource
def _prewarm() -> bool:
    """Compile and prepare all stories in the background, once per server process.

    Only with SUCHALGO_PREWARM=1 (set by the presentation launcher): then no
    story has to wait for Numba or its measurements during the talk.
    """

    def work() -> None:
        # Outside a page run Streamlit warns about the missing ScriptRunContext; harmless here.
        logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)
        for key in STORIES:
            story_page.story_results(key)

    threading.Thread(target=work, name="prewarm", daemon=True).start()
    return True


if os.environ.get("SUCHALGO_PREWARM") == "1":
    _prewarm()

RENDERERS = {
    1: (data_page.render, "daten"),
    2: (workload_page.render, "zugriffsmuster"),
    3: (analysis_page.render, "analyse"),
    4: (recommendation_page.render, "empfehlung"),
    5: (execution_page.render, "ausfuehrung"),
    6: (learning_page.render, "lernmodus"),
}
for number, (render, url_path) in RENDERERS.items():
    title, icon, _ = STEPS[number]
    PAGES[number] = st.Page(render, title=f"{number} · {title}", icon=icon, url_path=url_path)
PAGES["start"] = st.Page(start_page.render, title="Überblick", icon=":material/home:", url_path="ueberblick", default=True)
PAGES["story"] = st.Page(story_page.render, title="Geschichten", icon=":material/auto_stories:", url_path="geschichten")

navigation = st.navigation(
    {
        "Präsentation": [PAGES["start"], PAGES["story"]],
        "Werkzeug": [PAGES[n] for n in range(1, 6)],
        "Lernen": [PAGES[6]],
    }
)
with st.sidebar:
    st.markdown("### 🔎 Suchalgorithmus-Empfehlungssystem")
    st.caption("DHBW Ravensburg · Theoretische Informatik")
    st.caption(f"[Webseite mit den Geschichten]({WEBSITE_URL}) · [Code auf GitHub](https://github.com/MarlonM05/Suchalgorithmus-Empfehlungssystem)")
    if ONLINE:
        st.info(
            "**Online-Version** auf einem geteilten Cloud-Server: Die gemessenen Zeiten weichen von den Messungen der Arbeit ab, "
            "Datenmengen gehen bis 1 Million Werte. Lokal: `streamlit run app/streamlit_app.py`.",
            icon=":material/cloud:",
        )
# The summary of the tool's current data only makes sense on the tool pages;
# the stories have their own data and would be confused with it.
if navigation in [PAGES[n] for n in range(1, 7)]:
    sidebar_summary()
navigation.run()
