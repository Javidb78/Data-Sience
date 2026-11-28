# DSAI – Iris-Datenauswertung & Lineare Regression

Dieses Repository enthält Python-Lösungen und Übungen im Rahmen von **DSAI** rund um den **Iris-Datensatz** (`iris.csv` und `iris_erw.csv`)[span_0](start_span)[span_0](end_span). Ziel ist es, Daten zu analysieren, zu visualisieren und mithilfe einer linearen Regression Vorhersagen zu treffen[span_1](start_span)[span_1](end_span).

## Was ist in diesem Repository enthalten?

* **Datenanalyse mit Pandas:** Laden von CSV-Daten, Ermitteln von Maximalwerten, Filtern nach Bedingungen (`ODER`-Verknüpfung), Gruppieren nach Art (`Species`) sowie Sortieren[span_2](start_span)[span_2](end_span).
* **Visualisierung (Matplotlib):** Erstellung eines Liniendiagramms (durchschnittliche Kelchblattlänge / `SepalLengthCm` pro Art) sowie eines gestapelten Säulendiagramms für `Iris-versicolor` und `Iris-virginica` (`PetalLengthCm`)[span_3](start_span)[span_3](end_span).
* **Prognose mit Linearer Regression (Scikit-Learn):** Aufbereitung der Daten (inkl. Behandlung kategorialer Variablen wie `Species` und Prüfung auf fehlende Werte), Train-Test-Split (`50 %` Training / `50 %` Test, `random_state=20`), Bewertung über `R²` sowie Vorhersage für eine neue Schwertlilie (`Iris-setosa` mit `PetalWidthCm = 0.2`)[span_4](start_span)[span_4](end_span).

## Voraussetzungen & Installation

Du benötigst **Python 3** sowie die Bibliotheken für Datenanalyse, Visualisierung und Machine Learning:

```bash
pip install pandas matplotlib scikit-learn
