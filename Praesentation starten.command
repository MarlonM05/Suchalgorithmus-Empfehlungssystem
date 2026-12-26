#!/bin/zsh
# Starts the app locally for the talk: double-click in Finder.
#
# - runs on this laptop (no internet, no sleeping cloud server),
# - keeps the Mac awake as long as this window is open (caffeinate),
# - prepares all stories in the background (SUCHALGO_PREWARM=1),
# - opens the overview in the browser. Link for the slides: http://localhost:8501/
#
# Close this window (or press Ctrl+C) to stop the app.

cd "${0:A:h}"
URL="http://localhost:8501/"

if curl -s --max-time 2 http://localhost:8501/_stcore/health | grep -q ok; then
  echo "Die App läuft schon. Öffne $URL"
  open "$URL"
  exit 0
fi

if [[ ! -x .venv/bin/streamlit ]]; then
  echo "Keine Python-Umgebung gefunden. Einmalig im Terminal ausführen:"
  echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  read -k1 "?Taste drücken zum Schließen"
  exit 1
fi

if pmset -g batt | grep -q "Battery Power"; then
  echo "Hinweis: Der Laptop läuft auf Akku. Für die Messzeiten bitte das Netzteil anschließen."
fi

echo "Die App startet … (dieses Fenster offen lassen)"
SUCHALGO_PREWARM=1 .venv/bin/streamlit run app/streamlit_app.py \
  --server.port 8501 --server.headless true --server.runOnSave false --browser.gatherUsageStats false &
APP=$!
caffeinate -dims -w $APP &  # no sleep, no screen saver while the app runs
trap "kill $APP 2>/dev/null" EXIT INT TERM

until curl -s --max-time 2 http://localhost:8501/_stcore/health | grep -q ok; do
  if ! kill -0 $APP 2>/dev/null; then
    echo "Die App ist beim Start abgebrochen (Meldungen siehe oben)."
    read -k1 "?Taste drücken zum Schließen"
    exit 1
  fi
  sleep 0.5
done
open "$URL"
echo "Bereit: $URL"
echo "Die Geschichten werden im Hintergrund vorbereitet (etwa eine Minute)."
wait $APP
