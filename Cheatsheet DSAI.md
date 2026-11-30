# DSAI / PLF -- Cheat Sheet mit Mini-Beispielen und kompletten Lösungen

> **Ziel:** Diese Datei ist als Nachschlagewerk für PLF-Aufgaben
> gedacht. Zu jedem Thema gibt es: 1. eine kurze Erklärung, 2. ein
> Mini-Beispiel, 3. typische Aufgabenformulierungen, 4. häufige Fehler,
> 5. ein vollständiges Beispiel zum Üben.

------------------------------------------------------------------------

## Inhaltsverzeichnis

1.  [Daten laden und verstehen](#1-daten-laden-und-verstehen)
2.  [Pandas: Spalten, Kennzahlen und Daten
    auswählen](#2-pandas-spalten-kennzahlen-und-daten-auswählen)
3.  [Pandas: Filtern](#3-pandas-filtern)
4.  [Pandas: Gruppieren und
    Sortieren](#4-pandas-gruppieren-und-sortieren)
5.  [Pandas: Fehlende Werte und Daten
    bereinigen](#5-pandas-fehlende-werte-und-daten-bereinigen)
6.  [Matplotlib und Seaborn](#6-matplotlib-und-seaborn)
7.  [Preprocessing: Encoding](#7-preprocessing-encoding)
8.  [Preprocessing: Train-Test-Split, Imputation und
    Scaling](#8-preprocessing-train-test-split-imputation-und-scaling)
9.  [Lineare Regression](#9-lineare-regression)
10. [Evaluation und Interpretation](#10-evaluation-und-interpretation)
11. [Einzelne Prognose für neue
    Daten](#11-einzelne-prognose-für-neue-daten)
12. [Komplettbeispiel 1: Smartphone-Analyse und
    Preisprognose](#12-komplettbeispiel-1-smartphone-analyse-und-preisprognose)
13. [Komplettbeispiel 2: Auto-Analyse und
    Preisprognose](#13-komplettbeispiel-2-auto-analyse-und-preisprognose)
14. [Komplettbeispiel 3:
    Iris-Datensatz](#14-komplettbeispiel-3-iris-datensatz)
15. [PLF-Aufgaben schnell erkennen](#15-plf-aufgaben-schnell-erkennen)
16. [Häufige Fehler -- Kurzcheck](#16-häufige-fehler--kurzcheck)

------------------------------------------------------------------------

## 1. Daten laden und verstehen

### Wofür brauche ich das?

Am Anfang einer Data-Science-Aufgabe lädst du eine CSV-Datei und prüfst,
wie die Daten aufgebaut sind: Zeilen, Spalten, Datentypen und fehlende
Werte.

### Mini-Beispiel

``` python
import pandas as pd

df = pd.read_csv("smartphones_sales.csv")

print(df.head())       # erste 5 Zeilen
print(df.shape)        # (Anzahl Zeilen, Anzahl Spalten)
print(df.columns)      # Spaltennamen
print(df.dtypes)       # Datentypen
print(df.isnull().sum())  # fehlende Werte pro Spalte
```

### Wichtige Befehle

  Befehl                                Bedeutung
  ------------------------------------- ----------------------------------
  `pd.read_csv("datei.csv")`            CSV laden
  `pd.read_csv("datei.csv", sep=";")`   CSV mit Semikolon laden
  `df.head()`                           erste 5 Zeilen
  `df.head(10)`                         erste 10 Zeilen
  `df.tail()`                           letzte 5 Zeilen
  `df.shape`                            Anzahl Zeilen und Spalten
  `df.columns.tolist()`                 Spaltennamen als Liste
  `df.dtypes`                           Datentyp jeder Spalte
  `df.info()`                           kompakte Übersicht
  `df.describe()`                       Kennzahlen numerischer Spalten
  `df.isnull().sum()`                   Anzahl fehlender Werte je Spalte

### Typische PLF-Formulierungen

-   „Laden Sie den Datensatz." → `pd.read_csv(...)`
-   „Geben Sie die ersten fünf Datensätze aus." → `df.head()`
-   „Wie viele Zeilen und Spalten hat der Datensatz?" → `df.shape`
-   „Prüfen Sie auf fehlende Werte." → `df.isnull().sum()`

### Achtung

-   Der Dateiname und der Pfad müssen stimmen.
-   Wenn die Datei mit Semikolon getrennt ist, verwende `sep=";"`.
-   Spaltennamen müssen exakt so geschrieben werden wie in der Datei --
    Groß-/Kleinschreibung zählt.

------------------------------------------------------------------------

## 2. Pandas: Spalten, Kennzahlen und Daten auswählen

### 2.1 Eine oder mehrere Spalten auswählen

``` python
# Eine Spalte -> Series
preise = df["Price_EUR"]

# Mehrere Spalten -> DataFrame
auswahl = df[["Brand", "Price_EUR"]]

# Spalte entfernen
df_ohne_id = df.drop(columns=["Phone_ID"])
```

**Merke:** Bei einer Spalte stehen einfache eckige Klammern, bei
mehreren Spalten doppelte eckige Klammern.

### 2.2 Kennzahlen berechnen

Angenommen, die Spalte `Price_EUR` enthält Smartphone-Preise:

``` python
print(df["Price_EUR"].min())     # kleinster Preis
print(df["Price_EUR"].max())     # größter Preis
print(df["Price_EUR"].mean())    # arithmetischer Durchschnitt
print(df["Price_EUR"].median())  # Median
print(df["Price_EUR"].std())     # Standardabweichung
print(df["Price_EUR"].count())   # Anzahl nicht fehlender Werte
print(df["Price_EUR"].sum())     # Summe
```

  -----------------------------------------------------------------------
  Funktion                Bedeutung               Beispiel-Frage
  ----------------------- ----------------------- -----------------------
  `.min()`                kleinster Wert          Was ist der günstigste
                                                  Preis?

  `.max()`                größter Wert            Wie hoch ist der
                                                  höchste Preis?

  `.mean()`               Durchschnitt            Wie hoch ist der
                                                  durchschnittliche
                                                  Preis?

  `.median()`             mittlerer Wert der      Was ist der
                          sortierten Daten        Medianpreis?

  `.std()`                Standardabweichung /    Wie stark streuen die
                          Streuung                Preise?

  `.count()`              Anzahl nicht fehlender  Wie viele gültige
                          Werte                   Preise gibt es?

  `.sum()`                Summe                   Wie hoch ist der
                                                  Gesamtumsatz?
  -----------------------------------------------------------------------

**Median und Mean sind nicht dasselbe:** - `mean()` addiert alle Werte
und teilt durch ihre Anzahl. - `median()` ist der mittlere Wert einer
sortierten Liste. Bei einer geraden Anzahl wird der Mittelwert der zwei
mittleren Werte genommen. - Der Median ist oft weniger empfindlich
gegenüber extremen Ausreißern.

### Mini-Beispiel mit Zahlen

``` python
werte = pd.Series([10, 12, 13, 15, 100])

print(werte.mean())    # 30.0
print(werte.median())  # 13.0
```

Der Ausreißer `100` zieht den Durchschnitt nach oben. Der Median bleibt
näher an den typischen Werten.

### 2.3 Häufigkeiten und Korrelation

``` python
# Wie oft kommt jede Marke vor?
print(df["Brand"].value_counts())

# Fehlende Werte als eigene Kategorie mitzählen
print(df["Brand"].value_counts(dropna=False))

# Korrelationen zwischen numerischen Spalten
print(df.corr(numeric_only=True))
```

**Korrelation:** Werte nahe `+1` zeigen einen starken positiven linearen
Zusammenhang, nahe `-1` einen starken negativen linearen Zusammenhang
und nahe `0` keinen oder nur einen schwachen linearen Zusammenhang.
Korrelation beweist keine Ursache-Wirkung-Beziehung.

### Typische PLF-Formulierungen

-   „Berechnen Sie den durchschnittlichen Preis." →
    `df["Price_EUR"].mean()`
-   „Ermitteln Sie den höchsten Akkuwert." → `df["Battery_mAh"].max()`
-   „Wie viele Geräte pro Marke?" → `df["Brand"].value_counts()`
-   „Untersuchen Sie die Korrelationen." → `df.corr(numeric_only=True)`

------------------------------------------------------------------------

## 3. Pandas: Filtern

### 3.1 Eine Bedingung

``` python
# Nur Apple-Geräte
apple = df[df["Brand"] == "Apple"]

# Geräte mit mindestens 256 GB Speicher
gross = df[df["Storage_GB"] >= 256]

# Geräte unter 500 Euro
guenstig = df[df["Price_EUR"] < 500]
```

### 3.2 Mehrere Bedingungen: UND / ODER

``` python
# UND: beide Bedingungen müssen stimmen
ergebnis_und = df[
    (df["Brand"] == "Apple") &
    (df["Storage_GB"] >= 256)
]

# ODER: mindestens eine Bedingung muss stimmen
ergebnis_oder = df[
    (df["Brand"] == "Apple") |
    (df["Storage_GB"] >= 256)
]
```

**Merke:** - `&` bedeutet UND. - `|` bedeutet ODER. - Jede einzelne
Bedingung muss in Klammern stehen. - Verwende bei Pandas nicht `and`
oder `or` für ganze Series.

### 3.3 Mehrere mögliche Werte: `isin()`

``` python
# Nur Samsung oder Xiaomi
auswahl = df[df["Brand"].isin(["Samsung", "Xiaomi"])]
```

### 3.4 Gegenteil: `~`

``` python
# Alle Marken außer Apple
nicht_apple = df[~df["Brand"].isin(["Apple"])]
```

### 3.5 Filtern mit `query()`

``` python
# Preis über 900 Euro und Alter höchstens 6 Monate
teure_neue = df.query("Price_EUR > 900 and Age_Months <= 6")
```

### Typische PLF-Formulierungen

  Aufgabe                        Code-Muster
  ------------------------------ --------------------------------
  Marke ist Apple                `df[df["Brand"] == "Apple"]`
  Preis größer als 500           `df[df["Price_EUR"] > 500]`
  Apple UND mindestens 256 GB    `(Bedingung1) & (Bedingung2)`
  Apple ODER mindestens 256 GB   `(Bedingung1) \| (Bedingung2)`
  Samsung oder Xiaomi            `.isin(["Samsung", "Xiaomi"])`
  Nicht Apple                    `~(df["Brand"] == "Apple")`

------------------------------------------------------------------------

## 4. Pandas: Gruppieren und Sortieren

### Wofür brauche ich `groupby()`?

Wenn du Kennzahlen getrennt nach einer Kategorie berechnen möchtest --
zum Beispiel den durchschnittlichen Preis pro Marke.

### Mini-Beispiel

``` python
# Durchschnittspreis je Marke
result = df.groupby("Brand")["Price_EUR"].mean()
print(result)
```

### Mehrere Kennzahlen mit `agg()`

``` python
brand_stats = (
    df.groupby("Brand", as_index=False)
      .agg(
          min_price=("Price_EUR", "min"),
          avg_price=("Price_EUR", "mean"),
          median_price=("Price_EUR", "median"),
          max_price=("Price_EUR", "max"),
          number_of_phones=("Phone_ID", "count")
      )
)
print(brand_stats)
```

### Sortieren

``` python
# Aufsteigend: kleinster Wert zuerst
aufsteigend = brand_stats.sort_values("avg_price")

# Absteigend: größter Wert zuerst
absteigend = brand_stats.sort_values("avg_price", ascending=False)
```

### `as_index=False` -- was bedeutet das?

Damit bleibt die Gruppierungsspalte (z. B. `Brand`) eine normale Spalte
und wird nicht zum Index. Das ist besonders praktisch, wenn du
anschließend sortieren oder die Tabelle weiterverwenden möchtest.

### Typische PLF-Formulierungen

-   „Berechnen Sie den durchschnittlichen Preis pro Marke." →
    `groupby("Brand")` und `mean()`
-   „Ermitteln Sie Minimum, Maximum und Durchschnitt pro Kategorie." →
    `groupby(...).agg(...)`
-   „Sortieren Sie nach dem höchsten Durchschnittspreis." →
    `sort_values(..., ascending=False)`

------------------------------------------------------------------------

## 5. Pandas: Fehlende Werte und Daten bereinigen

Fehlende Werte werden häufig als `NaN` angezeigt.

### 5.1 Fehlende Werte finden

``` python
print(df.isnull().sum())
```

### 5.2 Zeilen mit fehlenden Werten entfernen

``` python
# Entfernt jede Zeile, in der mindestens ein Wert fehlt
df_drop = df.dropna()

# Nur Zeilen entfernen, bei denen bestimmte Spalten fehlen
df_drop = df.dropna(subset=["Brand", "Price_EUR"])
```

### 5.3 Fehlende numerische Werte ersetzen

``` python
df_clean = df.copy()

df_clean["Price_EUR"] = df_clean["Price_EUR"].fillna(
    df_clean["Price_EUR"].median()
)
```

### 5.4 Fehlende kategorische Werte ersetzen

``` python
df_clean["Brand"] = df_clean["Brand"].fillna(
    df_clean["Brand"].mode()[0]
)
```

`mode()` liefert den häufigsten Wert. `[0]` nimmt den ersten häufigsten
Wert.

### Mehrere Spalten in einer Schleife auffüllen

``` python
numeric_cols = [
    "Storage_GB", "RAM_GB", "Battery_mAh",
    "Screen_Inch", "Age_Months", "Price_EUR"
]

df_clean = df.copy()

for col in numeric_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
```

### Wann nehme ich was?

-   `dropna()`: wenn das Entfernen der betroffenen Zeilen vertretbar
    ist.
-   `median()`: häufig eine gute Wahl für numerische Daten, besonders
    bei Ausreißern.
-   `mean()`: sinnvoll, wenn die Daten ungefähr symmetrisch verteilt
    sind.
-   `mode()`: für Kategorien und Textwerte.

**Wichtig für Machine Learning:** Wenn du Imputation als Teil eines
ML-Modells verwendest, lerne die Ersatzwerte nur aus den Trainingsdaten.
Siehe Kapitel 8.

------------------------------------------------------------------------

## 6. Matplotlib und Seaborn

### Vorbereitung

``` python
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
```

Bei Diagrammen helfen diese Befehle fast immer:

``` python
plt.figure(figsize=(7, 4))
plt.title("Titel")
plt.xlabel("X-Achse")
plt.ylabel("Y-Achse")
plt.tight_layout()
plt.show()
```

### 6.1 Liniendiagramm -- `plt.plot()`

**Wann?** Für Verläufe und Entwicklungen, beispielsweise Preis nach
Alter.

``` python
avg_price_age = df.groupby("Age_Months")["Price_EUR"].mean()

plt.figure(figsize=(7, 4))
plt.plot(avg_price_age.index, avg_price_age.values, marker="o")
plt.title("Durchschnittspreis nach Alter")
plt.xlabel("Alter (Monate)")
plt.ylabel("Durchschnittspreis (EUR)")
plt.grid(True)
plt.tight_layout()
plt.show()
```

### 6.2 Säulendiagramm -- `plt.bar()`

**Wann?** Zum Vergleichen von Kategorien.

``` python
avg_price_brand = df.groupby("Brand")["Price_EUR"].mean()

plt.figure(figsize=(7, 4))
plt.bar(avg_price_brand.index, avg_price_brand.values)
plt.title("Durchschnittspreis pro Marke")
plt.xlabel("Marke")
plt.ylabel("Durchschnittspreis (EUR)")
plt.tight_layout()
plt.show()
```

### 6.3 Gestapeltes Säulendiagramm -- `bottom=`

**Wann?** Wenn Teile eines Gesamtwerts aufeinander gestapelt werden
sollen. Die Werte sollten inhaltlich addierbare Größen sein, zum
Beispiel Verkäufe verschiedener Produktgruppen.

``` python
kategorien = ["Q1", "Q2", "Q3"]
apple = [10, 15, 12]
samsung = [8, 11, 14]

plt.figure(figsize=(7, 4))
plt.bar(kategorien, apple, label="Apple")
plt.bar(kategorien, samsung, bottom=apple, label="Samsung")
plt.title("Verkäufe pro Quartal")
plt.xlabel("Quartal")
plt.ylabel("Verkäufe")
plt.legend()
plt.tight_layout()
plt.show()
```

**Achtung:** Zwei Durchschnittswerte einfach übereinanderzustapeln ist
oft fachlich irreführend. Ein gestapeltes Diagramm ist vor allem dann
sinnvoll, wenn die Werte Bestandteile eines gemeinsamen Ganzen sind.

### 6.4 Scatterplot -- `sns.scatterplot()`

**Wann?** Um den Zusammenhang zwischen zwei numerischen Variablen zu
untersuchen.

``` python
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="Storage_GB", y="Price_EUR", hue="Brand")
plt.title("Speicher und Preis nach Marke")
plt.xlabel("Speicher (GB)")
plt.ylabel("Preis (EUR)")
plt.tight_layout()
plt.show()
```

-   Jeder Punkt steht für eine Beobachtung.
-   `x` bestimmt die horizontale Achse.
-   `y` bestimmt die vertikale Achse.
-   `hue` färbt die Punkte nach einer Kategorie.

### 6.5 Boxplot -- `sns.boxplot()`

**Wann?** Zum Vergleichen von Verteilungen und zum Erkennen möglicher
Ausreißer.

``` python
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="Brand", y="Price_EUR")
plt.title("Preisverteilung pro Marke")
plt.xlabel("Marke")
plt.ylabel("Preis (EUR)")
plt.tight_layout()
plt.show()
```

### 6.6 Heatmap -- `sns.heatmap()`

**Wann?** Um eine Korrelationsmatrix übersichtlich darzustellen.

``` python
corr = df[
    ["Storage_GB", "RAM_GB", "Battery_mAh", "Age_Months", "Price_EUR"]
].corr()

plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Korrelationsmatrix")
plt.tight_layout()
plt.show()
```

### Diagramm schnell erkennen

  Aufgabenwort                          Diagramm
  ------------------------------------- ----------------------------
  Entwicklung / Verlauf                 Liniendiagramm
  Vergleich von Kategorien              Säulendiagramm
  Anteile gestapelt darstellen          Gestapeltes Säulendiagramm
  Zusammenhang zweier Zahlenvariablen   Scatterplot
  Verteilung / Ausreißer vergleichen    Boxplot
  Korrelationen                         Heatmap

------------------------------------------------------------------------

## 7. Preprocessing: Encoding

Machine-Learning-Modelle benötigen numerische Eingaben. Textkategorien
müssen daher in Zahlen umgewandelt werden.

### 7.1 Nominale Kategorien: One-Hot-Encoding

Nominal bedeutet: Es gibt keine natürliche Reihenfolge. Beispiele:
Marke, Stadt oder Tierart.

``` python
df_ohe = pd.get_dummies(
    df,
    columns=["Brand"],
    drop_first=False,
    dtype=int
)
```

Aus einer Spalte `Brand` mit Apple, Samsung und Xiaomi werden
beispielsweise:

    Brand_Apple   Brand_Samsung   Brand_Xiaomi
  ------------- --------------- --------------
              1               0              0
              0               1              0
              0               0              1

Mini-Beispiel:

``` python
demo = pd.DataFrame({"Brand": ["Apple", "Samsung", "Apple"]})
print(pd.get_dummies(demo, columns=["Brand"], dtype=int))
```

### 7.2 Ordinale Kategorien: Mapping

Ordinal bedeutet: Es gibt eine sinnvolle Reihenfolge.

``` python
size_map = {
    "Small": 1,
    "Medium": 2,
    "Large": 3
}

df["Size_num"] = df["Size"].map(size_map)
```

**Achtung:** Verwende ordinales Mapping nur, wenn die Reihenfolge
fachlich wirklich existiert. Eine Marke wie Apple, Samsung oder Xiaomi
hat keine natürliche Rangfolge.

### 7.3 `drop_first=True` oder `False`?

``` python
# Alle Kategorien als Dummy-Spalten
X = pd.get_dummies(df, columns=["Brand"], drop_first=False, dtype=int)

# Eine Kategorie als Referenz weglassen
X = pd.get_dummies(df, columns=["Brand"], drop_first=True, dtype=int)
```

-   `drop_first=False`: Für jede Kategorie entsteht eine Spalte.
-   `drop_first=True`: Eine Kategorie wird ausgelassen und dient als
    Referenzkategorie.
-   Bei linearer Regression mit Intercept wird häufig `drop_first=True`
    verwendet, um perfekte lineare Abhängigkeit zwischen allen
    Dummy-Spalten und dem Intercept zu vermeiden.
-   Folge immer der konkreten Vorgabe in der Aufgabe.

------------------------------------------------------------------------

## 8. Preprocessing: Train-Test-Split, Imputation und Scaling

### 8.1 Features und Target trennen

-   `X` = Eingabedaten / Features, mit denen das Modell lernt.
-   `y` = Zielvariable / Target, die vorhergesagt werden soll.

``` python
X = df[["Storage_GB", "RAM_GB", "Battery_mAh"]]
y = df["Price_EUR"]
```

### 8.2 Train-Test-Split

``` python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42
)
```

-   `test_size=0.25`: 25 % Testdaten und 75 % Trainingsdaten.
-   `random_state=42`: sorgt dafür, dass die Aufteilung bei erneutem
    Ausführen gleich bleibt.
-   Verwende die Werte, die in der Aufgabenstellung verlangt werden.

### 8.3 Imputation mit `SimpleImputer`

Fehlende Werte auffüllen. Der Imputer wird nur auf den Trainingsdaten
angepasst.

``` python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")

X_train_imp = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)

X_test_imp = pd.DataFrame(
    imputer.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)
```

Strategien: - `"mean"`: Durchschnitt - `"median"`: Median -
`"most_frequent"`: häufigster Wert

### 8.4 Scaling mit `StandardScaler`

``` python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_std = pd.DataFrame(
    scaler.fit_transform(X_train_imp),
    columns=X_train_imp.columns,
    index=X_train_imp.index
)

X_test_std = pd.DataFrame(
    scaler.transform(X_test_imp),
    columns=X_test_imp.columns,
    index=X_test_imp.index
)
```

`StandardScaler` standardisiert jede Spalte ungefähr auf Mittelwert 0
und Standardabweichung 1.

### 8.5 Weitere Scaler

``` python
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer

minmax = MinMaxScaler()  # skaliert Werte typischerweise in den Bereich [0, 1]
quantile = QuantileTransformer()  # transformiert die Verteilung anhand von Quantilen
```

**Wichtig: Data Leakage vermeiden!**

Die korrekte Reihenfolge ist:

1.  Features und Target trennen.
2.  Daten in Train und Test teilen.
3.  Imputer nur auf `X_train` fitten.
4.  Mit dem trainierten Imputer `X_train` und `X_test` transformieren.
5.  Scaler nur auf den Trainingsdaten fitten.
6.  Mit dem trainierten Scaler die Testdaten transformieren.

`fit_transform()` auf Trainingsdaten, `transform()` auf Testdaten. So
gelangen Informationen aus dem Testdatensatz nicht in das Training.

------------------------------------------------------------------------

## 9. Lineare Regression

### Wofür?

Mit linearer Regression wird eine numerische Zielgröße vorhergesagt,
beispielsweise ein Preis anhand von Speicher, RAM, Akku und Alter.

### Mini-Beispiel

``` python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

-   `fit()` trainiert das Modell.
-   `predict()` erstellt Vorhersagen.
-   `X_train` enthält die Eingabedaten.
-   `y_train` enthält die richtigen Zielwerte.

### Koeffizienten und Intercept

``` python
print("Intercept:", model.intercept_)

for name, coef in zip(X_train.columns, model.coef_):
    print(name, coef)
```

-   `intercept_`: Achsenabschnitt.
-   `coef_`: Koeffizient jeder Eingabevariable.
-   Ein positiver Koeffizient bedeutet: Bei einem Anstieg des Features
    steigt die Vorhersage -- bei sonst gleichen Features.
-   Ein negativer Koeffizient bedeutet: Bei einem Anstieg des Features
    sinkt die Vorhersage -- bei sonst gleichen Features.

**Beispiel:** Ein Koeffizient von `-7.3` bei `Age_Months` bedeutet: Ein
zusätzlicher Monat ist im Modell mit ungefähr 7,30 € weniger
vorhergesagtem Preis verbunden, wenn die anderen Features gleich
bleiben.

Das ist eine Interpretation des Modells und nicht automatisch ein Beweis
für einen kausalen Effekt.

------------------------------------------------------------------------

## 10. Evaluation und Interpretation

Nach dem Training prüfst du, wie gut die Vorhersagen sind.

``` python
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error
)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)

print("R²:", r2)
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
```

### Was bedeuten die Metriken?

  -----------------------------------------------------------------------
  Metrik                  Bedeutung               Interpretation
  ----------------------- ----------------------- -----------------------
  `R²`                    Anteil der erklärten    1 = perfekt; 0 = nicht
                          Streuung                besser als die
                                                  Mittelwert-Baseline

  `MAE`                   mittlerer absoluter     durchschnittliche
                          Fehler                  Fehlergröße in der
                                                  Einheit von `y`

  `MSE`                   mittlerer quadratischer große Fehler werden
                          Fehler                  besonders stark
                                                  bestraft

  `RMSE`                  Wurzel aus MSE          Fehler in der
                                                  Originaleinheit;
                                                  reagiert stärker auf
                                                  große Fehler
  -----------------------------------------------------------------------

**Beispiel:** Wenn `MAE = 35` bei einer Preisprognose in Euro ist, liegt
der durchschnittliche absolute Prognosefehler bei ungefähr 35 €.

Ein negatives `R²` ist möglich: Dann ist das Modell auf diesen Testdaten
schlechter als eine Vorhersage, die immer den Mittelwert der
Trainings-Zielwerte verwendet.

### Train- und Test-R² vergleichen

``` python
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

print("Train R²:", r2_score(y_train, y_train_pred))
print("Test R²:", r2_score(y_test, y_test_pred))
```

-   Train-R² sehr hoch, Test-R² deutlich niedriger: mögliches
    Overfitting.
-   Beide niedrig: Modell erklärt die Zielvariable nur schlecht.
-   Beide ähnlich und gut: Modell generalisiert möglicherweise besser.

### Adjusted R² (korrigiertes Bestimmtheitsmaß)

``` python
n = X_test.shape[0]  # Anzahl Testbeobachtungen
k = X_test.shape[1]  # Anzahl Features

if n > k + 1:
    adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    print("Adjusted R²:", adjusted_r2)
```

Adjusted R² berücksichtigt die Anzahl der Features. Die Formel ist nur
sinnvoll, wenn `n > k + 1`. In vielen PLF-Aufgaben reicht das normale
`R²`, sofern nicht ausdrücklich Adjusted R² verlangt wird.

### Residual Plot

Residuum = tatsächlicher Wert minus vorhergesagter Wert.

``` python
residuals = y_test - y_pred

plt.figure(figsize=(6, 4))
plt.scatter(y_pred, residuals)
plt.axhline(0, color="red", linestyle="--")
plt.title("Residual Plot")
plt.xlabel("Vorhergesagte Werte")
plt.ylabel("Residuen")
plt.tight_layout()
plt.show()
```

Idealerweise streuen die Punkte ohne klares Muster um die Nulllinie. Ein
deutliches Muster kann auf Probleme des Modells hindeuten.

------------------------------------------------------------------------

## 11. Einzelne Prognose für neue Daten

Eine neue Beobachtung muss dieselben Features und dieselbe
Spaltenreihenfolge wie beim Training haben.

### Mini-Beispiel mit numerischen Features

``` python
neues_auto = pd.DataFrame(
    [[30000, 150]],
    columns=["Mileage_km", "Horsepower"]
)

preis = model.predict(neues_auto)
print(preis[0])
```

### Beispiel mit One-Hot-Encoding

Wenn das Modell mit One-Hot-Spalten trainiert wurde, müssen diese auch
bei der neuen Beobachtung vorhanden sein:

``` python
neues_phone = pd.DataFrame(0, index=[0], columns=X.columns)

neues_phone["Storage_GB"] = 256
neues_phone["RAM_GB"] = 8
neues_phone["Battery_mAh"] = 4500
neues_phone["Age_Months"] = 2

if "Brand_Samsung" in neues_phone.columns:
    neues_phone["Brand_Samsung"] = 1

prognose = model.predict(neues_phone)
print(prognose[0])
```

**Wichtig:** Wenn beim Training Imputation und Scaling verwendet wurden,
muss die neue Beobachtung ebenfalls mit genau demselben trainierten
Imputer und Scaler transformiert werden -- und zwar in derselben
Reihenfolge wie beim Training.

------------------------------------------------------------------------

# 12. Komplettbeispiel 1: Smartphone-Analyse und Preisprognose

**Datei:** `smartphones_sales.csv`

**Angenommene Spalten:** `Phone_ID`, `Brand`, `Storage_GB`, `RAM_GB`,
`Battery_mAh`, `Age_Months`, `Price_EUR`.

Das Beispiel zeigt Datenimport, Überblick, Kennzahlen, Filter,
Gruppierung, Diagramme, Encoding, Train-Test-Split, Regression und
Evaluation.

``` python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    root_mean_squared_error
)

# ==================================================
# 1. DATEN LADEN UND ÜBERBLICK
# ==================================================

df = pd.read_csv("smartphones_sales.csv")

print(df.head())
print(df.shape)
print(df.dtypes)
print(df.isnull().sum())

# ==================================================
# 2. KENNZAHLEN
# ==================================================

print("Höchster Preis:", df["Price_EUR"].max())
print("Durchschnittspreis:", df["Price_EUR"].mean())
print("Medianpreis:", df["Price_EUR"].median())
print("Durchschnittlicher Akku:", df["Battery_mAh"].mean())
print("Anzahl Geräte:", df["Phone_ID"].count())

# ==================================================
# 3. FILTERN
# Apple ODER mindestens 256 GB Speicher
# ==================================================

df_filtered = df[
    (df["Brand"] == "Apple") |
    (df["Storage_GB"] >= 256)
]

print(df_filtered.head())

# ==================================================
# 4. GRUPPIEREN
# ==================================================

brand_stats = (
    df_filtered.groupby("Brand", as_index=False)
    .agg(
        avg_price=("Price_EUR", "mean"),
        max_price=("Price_EUR", "max"),
        avg_ram=("RAM_GB", "mean"),
        number_of_phones=("Phone_ID", "count")
    )
    .sort_values("avg_price", ascending=False)
)

print(brand_stats)

# ==================================================
# 5. VISUALISIERUNG
# ==================================================

sns.set_style("whitegrid")

# Barplot: Durchschnittspreis pro Marke
avg_price = df.groupby("Brand")["Price_EUR"].mean()

plt.figure(figsize=(7, 4))
plt.bar(avg_price.index, avg_price.values)
plt.title("Durchschnittspreis pro Marke")
plt.xlabel("Marke")
plt.ylabel("Preis (EUR)")
plt.tight_layout()
plt.show()

# Scatterplot: Speicher gegen Preis
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x="Storage_GB",
    y="Price_EUR",
    hue="Brand"
)
plt.title("Speicher gegen Preis")
plt.xlabel("Speicher (GB)")
plt.ylabel("Preis (EUR)")
plt.tight_layout()
plt.show()

# ==================================================
# 6. DATEN FÜR REGRESSION VORBEREITEN
# ==================================================

features = [
    "Brand",
    "Storage_GB",
    "RAM_GB",
    "Battery_mAh",
    "Age_Months"
]
target = "Price_EUR"

# Für dieses einfache Beispiel werden Zeilen mit fehlenden
# Werten in den benötigten Spalten entfernt.
df_model = df.dropna(subset=features + [target]).copy()

# Brand in Dummy-Spalten umwandeln
X = pd.get_dummies(
    df_model[features],
    columns=["Brand"],
    drop_first=True,
    dtype=int
)

y = df_model[target]

# ==================================================
# 7. TRAIN-TEST-SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# ==================================================
# 8. MODELL TRAINIEREN
# ==================================================

model = LinearRegression()
model.fit(X_train, y_train)

# Vorhersagen
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# ==================================================
# 9. EVALUATION
# ==================================================

print("Train R²:", r2_score(y_train, y_train_pred))
print("Test R²:", r2_score(y_test, y_test_pred))
print("MAE:", mean_absolute_error(y_test, y_test_pred))
print("RMSE:", root_mean_squared_error(y_test, y_test_pred))

# Koeffizienten
print("Intercept:", model.intercept_)

for name, coef in zip(X.columns, model.coef_):
    print(name, round(coef, 3))

# ==================================================
# 10. NEUES SMARTPHONE VORHERSAGEN
# ==================================================

new_phone = pd.DataFrame(0, index=[0], columns=X.columns)

new_phone["Storage_GB"] = 256
new_phone["RAM_GB"] = 8
new_phone["Battery_mAh"] = 4500
new_phone["Age_Months"] = 2

# Bei drop_first=True ist die weggelassene Marke
# die Referenzkategorie. Für Samsung setzen wir
# die entsprechende Dummy-Spalte auf 1, falls vorhanden.
if "Brand_Samsung" in new_phone.columns:
    new_phone["Brand_Samsung"] = 1

predicted_price = model.predict(new_phone)[0]

print("Prognostizierter Preis:", round(predicted_price, 2), "EUR")
```

### Wie erkläre ich das Ergebnis in einer PLF?

Beispiel für eine Interpretation -- Zahlen durch deine tatsächliche
Ausgabe ersetzen:

-   **R²:** Ein R² von 0,90 bedeutet, dass das Modell auf den
    betrachteten Testdaten 90 % der Streuung der Zielvariable erklärt.
-   **MAE:** Ein MAE von 40 € bedeutet, dass die Vorhersagen im
    Durchschnitt absolut ungefähr 40 € vom tatsächlichen Preis
    abweichen.
-   **Koeffizient Alter:** Ein negativer Koeffizient bedeutet, dass ein
    höheres Gerätealter bei gleichbleibenden anderen Features mit einem
    niedrigeren vorhergesagten Preis verbunden ist.

------------------------------------------------------------------------

# 13. Komplettbeispiel 2: Auto-Analyse und Preisprognose

Hier wird ein kleiner Beispieldatensatz direkt mit Pandas erstellt.
Dadurch kann der Code auch ohne externe CSV-Datei nachvollzogen werden.

``` python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    root_mean_squared_error
)

# ==================================================
# 1. DATEN ERSTELLEN
# ==================================================

cars_df = pd.DataFrame({
    "Car_ID": [101, 102, 103, 104, 105, 106, 107, 108],
    "Brand": ["VW", "BMW", "Toyota", "VW", "Audi", "Toyota", "BMW", "Audi"],
    "Year": [2021, 2019, 2023, 2018, 2022, 2020, 2022, 2017],
    "Mileage_km": [28000, 74000, 12000, 95000, 35000, 52000, 22000, 110000],
    "Horsepower": [150, 245, 122, 115, 190, 140, 280, 177],
    "Price_EUR": [24500, 31000, 22800, 14900, 34200, 19500, 41500, 16800]
})

print(cars_df.head())

# ==================================================
# 2. KENNZAHLEN
# ==================================================

print("Niedrigster Kilometerstand:", cars_df["Mileage_km"].min())
print("Höchster Kilometerstand:", cars_df["Mileage_km"].max())
print("Durchschnittliche PS:", cars_df["Horsepower"].mean())
print("Medianpreis:", cars_df["Price_EUR"].median())
print("Anzahl Autos:", cars_df["Car_ID"].count())

# ==================================================
# 3. FILTERN
# Autos mit mindestens 150 PS ODER weniger als 30.000 km
# ==================================================

filtered_cars = cars_df[
    (cars_df["Horsepower"] >= 150) |
    (cars_df["Mileage_km"] < 30000)
]

print(filtered_cars)

# ==================================================
# 4. GRUPPIEREN
# ==================================================

brand_summary = (
    filtered_cars.groupby("Brand", as_index=False)
    .agg(
        min_price=("Price_EUR", "min"),
        avg_price=("Price_EUR", "mean"),
        max_price=("Price_EUR", "max"),
        avg_mileage=("Mileage_km", "mean"),
        number_of_cars=("Car_ID", "count")
    )
    .sort_values("avg_price", ascending=False)
)

print(brand_summary)

# ==================================================
# 5. ENCODING UND FEATURES
# ==================================================

X = pd.get_dummies(
    cars_df[["Brand", "Mileage_km", "Horsepower"]],
    columns=["Brand"],
    drop_first=True,
    dtype=int
)

y = cars_df["Price_EUR"]

# ==================================================
# 6. TRAIN-TEST-SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# ==================================================
# 7. REGRESSION
# ==================================================

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ==================================================
# 8. EVALUATION
# ==================================================

print("R²:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", root_mean_squared_error(y_test, y_pred))

# ==================================================
# 9. EINZELPROGNOSE
# ==================================================

new_car = pd.DataFrame(0, index=[0], columns=X.columns)

new_car["Mileage_km"] = 30000
new_car["Horsepower"] = 150

if "Brand_VW" in new_car.columns:
    new_car["Brand_VW"] = 1

price_prediction = model.predict(new_car)[0]

print("Prognostizierter VW-Preis:", round(price_prediction, 2), "EUR")
```

**Hinweis:** Der Datensatz enthält nur acht Autos. Die Testmetriken
können deshalb stark schwanken und sind nicht als verlässliche Aussage
über den realen Automarkt zu verstehen.

------------------------------------------------------------------------

# 14. Komplettbeispiel 3: Iris-Datensatz

## 14.1 Pandas-Aufgabe mit Standard-Spaltennamen

Typische Spalten: - `Species` - `SepalLengthCm` - `SepalWidthCm` -
`PetalLengthCm` - `PetalWidthCm`

``` python
import pandas as pd

df = pd.read_csv("iris.csv")

# Höchste Blütenblattlänge
print(df["PetalLengthCm"].max())

# Iris-setosa ODER SepalLengthCm > 6
df_filtered = df[
    (df["Species"] == "Iris-setosa") |
    (df["SepalLengthCm"] > 6.0)
]

# Durchschnittliche Blütenblattmaße pro Art
result = (
    df_filtered.groupby("Species", as_index=False)
    .agg(
        avg_petal_length=("PetalLengthCm", "mean"),
        avg_petal_width=("PetalWidthCm", "mean")
    )
    .sort_values("Species")
)

print(result)
```

## 14.2 Pandas-Aufgabe mit kleingeschriebenen Spaltennamen

Manche Iris-Dateien verwenden beispielsweise `species`, `petal_length`,
`petal_width` und `sepal_length`.

``` python
import pandas as pd

df = pd.read_csv("iris.csv")

print(df["petal_length"].max())

df_filtered = df[
    (df["species"] == "Iris-setosa") |
    (df["sepal_length"] > 6.0)
]

result = (
    df_filtered.groupby("species", as_index=False)
    .agg(
        avg_petal_length=("petal_length", "mean"),
        avg_petal_width=("petal_width", "mean")
    )
    .sort_values("species")
)

print(result)
```

**Achtung:** Verwende nur die Spaltennamen, die wirklich in deiner Datei
stehen. Prüfe sie mit `print(df.columns.tolist())`.

## 14.3 Iris visualisieren

``` python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("iris.csv")

# Liniendiagramm: durchschnittliche Kelchblattlänge pro Art
avg_sepal = df.groupby("Species")["SepalLengthCm"].mean()

plt.figure(figsize=(7, 4))
plt.plot(avg_sepal.index, avg_sepal.values, marker="o")
plt.title("Durchschnittliche SepalLengthCm pro Species")
plt.xlabel("Species")
plt.ylabel("SepalLengthCm")
plt.grid(True)
plt.tight_layout()
plt.show()

# Scatterplot: Petal-Länge und Petal-Breite
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x="PetalLengthCm",
    y="PetalWidthCm",
    hue="Species"
)
plt.title("Petal Length vs. Petal Width")
plt.tight_layout()
plt.show()
```

## 14.4 Iris-Regression: PetalLengthCm vorhersagen

**Ziel:** `PetalLengthCm` anhand von `Species` und `PetalWidthCm`
vorhersagen.

``` python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("iris_erw.csv")

# Benötigte Spalten prüfen
print(df[["Species", "PetalWidthCm", "PetalLengthCm"]].isnull().sum())

# Fehlende Werte in den benötigten Spalten entfernen
df_clean = df.dropna(
    subset=["Species", "PetalWidthCm", "PetalLengthCm"]
).copy()

# Features und Target
X = pd.get_dummies(
    df_clean[["Species", "PetalWidthCm"]],
    columns=["Species"],
    drop_first=False,
    dtype=int
)

y = df_clean["PetalLengthCm"]

# Split – Werte aus der Aufgabenstellung verwenden
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=20
)

# Modell trainieren
model = LinearRegression()
model.fit(X_train, y_train)

# Vorhersage und Evaluation
y_pred = model.predict(X_test)

print("R²:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

# Neue Blume vorhersagen
new_flower = pd.DataFrame(0, index=[0], columns=X.columns)
new_flower["PetalWidthCm"] = 0.2

if "Species_Iris-setosa" in new_flower.columns:
    new_flower["Species_Iris-setosa"] = 1

print("Prognose:", model.predict(new_flower)[0])
```

### Iris: `drop_first=True`

``` python
X = pd.get_dummies(
    df_clean[["Species", "PetalWidthCm"]],
    columns=["Species"],
    drop_first=True,
    dtype=int
)
```

Bei `drop_first=True` ist die ausgelassene Kategorie die Referenz. Wenn
beispielsweise `Iris-setosa` ausgelassen wurde, bedeutet eine Zeile mit
allen Species-Dummy-Spalten auf 0 die Referenzkategorie `Iris-setosa`.

### Iris: Ordinales Mapping

``` python
species_map = {
    "Iris-setosa": 1,
    "Iris-versicolor": 2,
    "Iris-virginica": 3
}

df_clean["Species_code"] = df_clean["Species"].map(species_map)

X_ordinal = df_clean[["Species_code", "PetalWidthCm"]]
y = df_clean["PetalLengthCm"]
```

**Wichtige fachliche Unterscheidung:** Iris-Arten besitzen keine
natürliche Rangfolge. One-Hot-Encoding ist daher normalerweise die
passendere Darstellung. Verwende das Ordinal-Mapping nur, wenn es
ausdrücklich verlangt wird oder die Aufgabenstellung diese Codierung
vorgibt.

------------------------------------------------------------------------

## 15. PLF-Aufgaben schnell erkennen

  Wenn in der Aufgabe steht ...         Verwende ...
  ------------------------------------- -----------------------------
  Datei laden                           `pd.read_csv()`
  erste Zeilen anzeigen                 `head()`
  Anzahl Zeilen und Spalten             `shape`
  Datentypen anzeigen                   `dtypes`
  fehlende Werte zählen                 `isnull().sum()`
  Durchschnitt berechnen                `mean()`
  Median berechnen                      `median()`
  größten / kleinsten Wert              `max()` / `min()`
  Häufigkeit pro Kategorie              `value_counts()`
  Spalten auswählen                     `df[["A", "B"]]`
  Zeilen nach Bedingung auswählen       `df[condition]`
  UND / ODER                            `&` / `\|`
  mehrere Kategorien auswählen          `isin()`
  Kennzahlen pro Kategorie              `groupby().agg()`
  Ergebnis sortieren                    `sort_values()`
  fehlende Zeilen entfernen             `dropna()`
  fehlende Zahlen ersetzen              `fillna(median())`
  Textkategorien umwandeln              `get_dummies()`
  Trainings- und Testdaten erstellen    `train_test_split()`
  lineares Modell trainieren            `LinearRegression().fit()`
  Vorhersage erstellen                  `predict()`
  Modellgüte                            `r2_score()`
  durchschnittlicher absoluter Fehler   `mean_absolute_error()`
  quadratischer Fehler                  `mean_squared_error()`
  Fehler in Originaleinheit             `root_mean_squared_error()`
  Zusammenhang zweier Zahlenvariablen   `sns.scatterplot()`
  Kategorien vergleichen                `plt.bar()`
  Entwicklung zeigen                    `plt.plot()`
  Ausreißer und Verteilung              `sns.boxplot()`
  Korrelationsmatrix                    `sns.heatmap()`

------------------------------------------------------------------------

## 16. Häufige Fehler -- Kurzcheck

### Pandas

-   [ ] Spaltennamen exakt geprüft?
-   [ ] Bei mehreren Spalten doppelte eckige Klammern verwendet?
-   [ ] Bei `&` und `|` jede Bedingung in Klammern gesetzt?
-   [ ] `&` für UND und `|` für ODER verwendet?
-   [ ] Bei `groupby().agg()` die richtigen Spalten und Funktionen
    gewählt?
-   [ ] Vor dem Gruppieren geprüft, ob fehlende Werte das Ergebnis
    beeinflussen?

### Visualisierung

-   [ ] Achsentitel und Diagrammtitel gesetzt?
-   [ ] `plt.show()` aufgerufen?
-   [ ] Beim Scatterplot sinnvolle numerische X- und Y-Spalten gewählt?
-   [ ] Gestapelte Balken nur für sinnvoll addierbare Werte verwendet?

### Machine Learning

-   [ ] `X` (Features) und `y` (Target) richtig getrennt?
-   [ ] Textkategorien passend enkodiert?
-   [ ] Train-Test-Split mit den geforderten Parametern durchgeführt?
-   [ ] Imputer und Scaler nur auf Trainingsdaten gefittet?
-   [ ] Testdaten nur mit `transform()` transformiert?
-   [ ] Modell auf `X_train` und `y_train` trainiert?
-   [ ] Evaluation auf Testdaten durchgeführt?
-   [ ] Neue Daten mit denselben Features und derselben
    Spaltenreihenfolge erstellt?
-   [ ] Bei einem trainierten Preprocessing auch neue Daten durch
    denselben Imputer und Scaler geschickt?

### Allgemeine Python-Fehler

-   [ ] Imports vorhanden?
-   [ ] Klammern und Anführungszeichen geschlossen?
-   [ ] Variablennamen einheitlich geschrieben?
-   [ ] Groß- und Kleinschreibung beachtet?
-   [ ] Richtige CSV-Datei geladen?
-   [ ] Bibliotheken installiert und verfügbar?

------------------------------------------------------------------------

## Mini-Merkschema für eine typische ML-Aufgabe

``` python
# 1. Daten laden
df = pd.read_csv("datei.csv")

# 2. Fehlende benötigte Zielwerte behandeln
df = df.dropna(subset=["Target"]).copy()

# 3. Features und Target
X = df[["Feature1", "Feature2"]]
y = df["Target"]

# 4. Kategorien umwandeln, falls nötig
X = pd.get_dummies(X, columns=["Kategorie"], drop_first=True, dtype=int)

# 5. Train-Test-Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 6. Modell trainieren
model = LinearRegression()
model.fit(X_train, y_train)

# 7. Vorhersage
y_pred = model.predict(X_test)

# 8. Evaluation
print("R²:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
```

> **Prüfungstipp:** Passe Dateinamen, Spaltennamen, Filterbedingungen,
> Features, Target, `test_size` und `random_state` immer an die konkrete
> Aufgabenstellung an. Die Beispiele sind Vorlagen -- nicht jede Aufgabe
> verlangt alle Schritte.
