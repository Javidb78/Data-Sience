# DSAI 

Dieses Repository enthält Python-Lösungen und Übungen im Rahmen von **DSAI** (Data Science / Artificial Intelligence)
## Was ist in diesem Repository enthalten?

* **Datenanalyse mit Pandas:** Laden von CSV-Daten, Ermitteln von Maximalwerten, Filtern nach Bedingungen (`ODER`-Verknüpfung), Gruppieren nach Art (`Species`) sowie Sortieren.
* **Visualisierung (Matplotlib):** Erstellung eines Liniendiagramms (durchschnittliche Kelchblattlänge / `SepalLengthCm` pro Art) sowie eines gestapelten Säulendiagramms für `Iris-versicolor` und `Iris-virginica` (`PetalLengthCm`).
* **Prognose mit Linearer Regression (Scikit-Learn):** Aufbereitung der Daten (inkl. Behandlung kategorialer Variablen wie `Species` und Prüfung auf fehlende Werte), Train-Test-Split (`50 %` Training / `50 %` Test, `random_state=20`), Bewertung über `R²` sowie Vorhersage für eine neue Schwertlilie (`Iris-setosa` mit `PetalWidthCm = 0.2`).

## Installation über Anaconda (Weg über das Web)

Anaconda bringt Python sowie `pandas`, `matplotlib`, `scikit-learn` und Jupyter bereits fertig mit, sodass du nicht jedes Paket einzeln einrichten musst:

1. **Installer im Web herunterladen:** Öffne im Browser die offizielle Anaconda-Website (`https://www.anaconda.com/download`) und lade den Anaconda-Installer für dein Betriebssystem (Windows, macOS oder Linux) herunter.
2. **Anaconda lokal installieren:** Starte die heruntergeladene Installationsdatei und folge den Schritten auf dem Bildschirm (die Standardeinstellungen passen in der Regel).
3. **Im Web / Browser arbeiten (Jupyter Notebook oder JupyterLab):**
   * Öffne den **Anaconda Navigator** oder das **Anaconda Prompt / Terminal**.
   * Starte **Jupyter Notebook** oder **JupyterLab** – diese öffnen sich direkt in deinem Webbrowser.
   * Alternativ kannst du für cloudbasierte bzw. browsergestützte Workflows **Anaconda Cloud / Notebooks** im Web nutzen oder dein Skript direkt im Terminal oder Editor ausführen.
4. **Pakete prüfen / nachinstallieren (falls nötig):** Falls in deiner Umgebung doch einmal ein Paket fehlt, kannst du es im Anaconda Prompt oder in einer Jupyter-Zelle nachinstallieren:

```bash
conda install pandas matplotlib scikit-learn
