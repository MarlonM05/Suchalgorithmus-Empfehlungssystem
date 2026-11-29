# Drehbuch für die Live-Vorführung (5–6 Minuten)

**Klick** = was du in der App machst, **Sagen** = was du dazu sprichst.

## Vorher (10 Minuten vor dem Vortrag)

1. Netzteil anschließen, Stromsparmodus aus.
2. Im Finder `Praesentation starten.command` doppelklicken. Das Terminalfenster
   offen lassen: Die App läuft lokal, der Mac bleibt wach, alle Geschichten
   werden im Hintergrund vorbereitet.
3. Link auf der Folie: **http://localhost:8501/** (geht ohne Internet).
4. Den Browser-Tab danach neu laden, damit die App frisch mit den Standarddaten startet.

Reserve, falls etwas nicht geht: Streamlit Cloud, dann die Webseite
(github.io), dann die Screenshots in `docs/bilder/praesentation/`.

## 1 · Überblick (0:00–0:45)

**Klick:** Link auf der Folie. Der Überblick ist offen.

**Sagen:** „Unsere Frage war: Welches Suchverfahren passt zu meinen Daten?
Das hängt von zwei Dingen ab: wie die Daten aussehen und wie oft darin gesucht
wird. Unser Tool geht dafür vier Schritte durch. Es nimmt Daten und Anfragen
auf, macht aus einer kleinen Stichprobe einen Steckbrief, entscheidet mit einem
Regelwerk aus unseren Messungen und führt die Suche dann aus. Unter jedem
Schritt steht, auf welcher Seite der App er passiert. Ich zeige das einmal live.“

## 2 · Daten anlegen (0:45–1:15)

**Klick:** „Selbst ausprobieren: eigene Datenmenge anlegen“. Nichts ändern,
„Datenmenge erzeugen“ drücken, kurz nach unten scrollen.

**Sagen:** „Hier legt man eine Datenmenge an oder lädt eine eigene CSV-Datei
hoch. Ich nehme 100.000 gleichverteilte Zahlen, sortiert, als Array. Unten
sieht man, wie die Werte verteilt sind.“

## 3 · Zugriffsmuster (1:15–1:30)

**Klick:** Unten „Weiter zu 2 · Zugriffsmuster“. Nichts ändern.

**Sagen:** „Als Zweites geben wir an, wie oft gesucht wird, hier 100-mal. Das
ist wichtig: Bei wenigen Anfragen lohnt sich keine Vorbereitung, bei vielen
schon.“

## 4 · Analyse (1:30–2:00)

**Klick:** Unten „Weiter zu 3 · Analyse“.

**Sagen:** „Das Tool schaut sich nicht alle Daten an, sondern nur eine
Stichprobe von 1.000 zufälligen Nachbarpaaren. Keines davon ist falsch geordnet, die Daten
wirken also sortiert. Der KS-Abstand ist fast null, die Werte sind
gleichmäßig verteilt. Das kostet nur wenige Mikrosekunden.“

## 5 · Empfehlung (2:00–2:45)

**Klick:** Unten „Weiter zu 4 · Empfehlung“, dann zu „Entscheidungsweg“ scrollen.

**Sagen:** „Jetzt entscheidet das Regelwerk. Oben steht die Empfehlung: die
verzweigungsfreie binäre Suche. Darunter sieht man Frage für Frage, wie es
dazu kommt: keine Liste, große Daten, die lineare Suche müsste die Daten etwa
50-mal komplett durchlaufen, und die Stichprobe wirkt sortiert. Für eine
Hashtabelle sind 100 Anfragen zu wenig. Jede Schwelle in diesen Fragen stammt
aus unseren Messreihen.“

## 6 · Ausführung (2:45–3:30)

**Klick:** Unten „Weiter zu 5 · Ausführung“. Kurz die Zahlen oben zeigen, dann
„Alle Verfahren vergleichen“.

**Sagen:** „Die Suche läuft automatisch: gefunden nach 19 Vergleichen, und das
Ergebnis ist gegen eine unabhängige Referenz geprüft. Eine Anfrage dauert etwa
15 Nanosekunden. Jetzt lassen wir alle anderen Verfahren auf denselben Daten
laufen. Die Empfehlung liegt vorne, die lineare Suche ist rund hundertmal
langsamer. Der Strich an jedem Balken zeigt die Messunsicherheit.“

Falls „gleichauf“ erscheint: „Bei so wenigen Anfragen kostet die Prüfung der
Sortierung fast die ganze Zeit. Die Unterschiede liegen in der
Messunsicherheit, und das sagt die App dann auch ehrlich.“

## 7 · Andere Daten, andere Empfehlung (3:30–4:15)

**Klick:** Seitenleiste „1 · Daten“, bei Sortierung „unsortiert“ wählen,
„Datenmenge erzeugen“, dann Seitenleiste „4 · Empfehlung“.

**Sagen:** „Was passiert, wenn die Daten nicht sortiert sind? Ich ändere nur
diese eine Einstellung. Jetzt empfiehlt das Tool eine Hashtabelle. Die binäre
Suche geht ohne Sortierung nicht. Die lineare Suche müsste die Daten 50-mal
durchlaufen, der Aufbau der Hashtabelle kostet nur so viel wie ein paar
Durchläufe.“

## 8 · Eine Geschichte: Einkaufsliste (4:15–5:15)

**Klick:** Seitenleiste „Geschichten“, oben „🛒 Einkaufsliste“, nach unten zu
„5 · Was wäre wenn?“ scrollen, den Regler von 5 auf 1.000 ziehen.

**Sagen:** „Neben dem Werkzeug gibt es sechs Geschichten. Das sind fertige
Beispiele, die genau diesen Ablauf durchlaufen. Die Einkaufsliste hat nur zehn
Einträge, man schaut fünfmal nach. Hier gewinnt die einfachste Lösung, die
lineare Suche: Bei zehn Einträgen kostet jedes Nachdenken mehr, als es spart.
Ziehe ich den Regler auf 1.000 Anfragen, kippt die Empfehlung zur Hashtabelle.
Wo sich die Linien kreuzen, lohnt sich die Vorbereitung.“

## 9 · Fazit (5:15–5:45)

**Klick:** Seitenleiste „Überblick“, nach unten zu „Was es bringt“ scrollen.

**Sagen:** „Wir haben das Regelwerk an über 11.000 Testfällen geprüft, die wir
beim Entwickeln nicht benutzt haben. In 87 Prozent wählt es genau die
schnellste Strategie, immer dieselbe Strategie schafft nur 52 Prozent. Im
Mittel ist das Regelwerk nur 1,24-mal langsamer als die jeweils beste Wahl,
die Kosten der Stichprobe schon eingerechnet.“

Die anderen Geschichten und der Lernmodus sind Reserve für Fragen.
