# DSAI PLF Cheatsheet – Pandas, Visualisierung, Transforming & Lineare Regression

> **Prüfungs-Regel Nr. 1:** Fragen aus der Angabe immer als `# KOMMENTAR` direkt in den Python-Code schreiben!

---

## 0. Standard-Imports

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler, QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score
from scipy.stats import pearsonr
```

---

## 1. Pandas – Tabellen laden, filtern, gruppieren & säubern

**Kurz erklärt:** Pandas ist wie Excel in Python. Ein `DataFrame` ist eine Tabelle (Zeilen und Spalten), eine `Series` ist nur eine einzelne Spalte.

```python
import pandas as pd

# 1. Datei laden (Achtung: Trennzeichen prüfen, oft ',' oder ';')
df = pd.read_csv("iris.csv")  # ggf. sep=';' ergänzen

# 2. Schnellübersicht & Infos
print(df.head(5))      # erste 5 Zeilen
print(df.tail(5))      # letzte 5 Zeilen
print(df.shape)        # (Zeilen, Spalten)
print(df.columns)      # Spaltennamen
print(df.dtypes)       # Datentypen
print(df.info())       # Datentypen, Non-Null, Speicher
print(df.describe())   # Mittelwert, Min, Max, Quartile für Zahlen

# 3. Spalten auswählen & löschen
s = df["Species"]                           # Series (1 Spalte)
sub_df = df[["Species", "PetalLengthCm"]]   # DataFrame (mehrere Spalten)
ohne_id = df.drop(columns=["Id"])           # Spalte entfernen

# 4. Filtern mit Bedingungen (& = UND, | = ODER, Klammern sind Pflicht!)
f1 = df[df["Species"] == "Iris-setosa"]
f2 = df[df["SepalLengthCm"] > 6.0]
f_und = df[(df["Species"] == "Iris-setosa") & (df["SepalLengthCm"] > 5.0)]
f_oder = df[(df["Species"] == "Iris-setosa") | (df["SepalLengthCm"] > 6.0)]
f_isin = df[df["Species"].isin(["Iris-versicolor", "Iris-virginica"])]

# 5. Gruppieren (groupby + agg) & Sortieren
grp = (
    df.groupby("Species", as_index=False)
    .agg(
        avg_petal_len=("PetalLengthCm", "mean"),
        avg_petal_wd=("PetalWidthCm", "mean"),
        anzahl=("Id", "count"),
    )
    .sort_values("Species", ascending=True)  # alphabetisch A -> Z
)
print(grp)

# 6. Fehlende Werte (NaN) prüfen, löschen, füllen
print(df.isnull().sum())                                # Anzahl NaN pro Spalte
df_drop = df.dropna()                                   # Zeilen mit NaN löschen
df_fill_num = df.fillna(df.mean(numeric_only=True))     # Zahlen mit Mittelwert füllen
df_fill_med = df.fillna(df.median(numeric_only=True))   # Zahlen mit Median füllen
df_fill_cat = df.fillna("Unbekannt")                    # Text mit Fixwert füllen
```

---

## 2. Matplotlib & Seaborn – Diagramme zeichnen

**Kurz erklärt:** `matplotlib` ist der Baukasten für Basis-Plots (z. B. gestapelte Säulen, Pie Charts). `seaborn` baut darauf auf und macht Statistik-Plots (Boxplots, Heatmaps, Pairplots, Lineplots mit Konfidenzintervall) besonders einfach.

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")  # Theme: darkgrid, whitegrid, dark, white, ticks

# --- MATPLOTLIB ---

# Liniendiagramm
plt.figure(figsize=(7, 4))
plt.plot(df["SepalLengthCm"], marker="o")
plt.title("Titel")
plt.xlabel("X-Achse")
plt.ylabel("Y-Achse")
plt.grid(True)
plt.tight_layout()
plt.show()

# Säulendiagramm (vertikal bar / horizontal barh)
plt.figure(figsize=(6, 4))
plt.bar(x=["A", "B"], height=[10, 20])
plt.title("Säulendiagramm")
plt.show()

# Gestapeltes Säulendiagramm (Stacked Bar)
plt.figure(figsize=(6, 5))
plt.bar("Gruppe 1", 4.26, label="Iris-versicolor")
plt.bar("Gruppe 1", 5.55, bottom=4.26, label="Iris-virginica")  # bottom stapelt!
plt.ylabel("Durchschnitt")
plt.legend()
plt.tight_layout()
plt.show()

# Histogramm (Verteilung)
plt.figure(figsize=(6, 4))
plt.hist(df["PetalLengthCm"].dropna(), bins=20)
plt.title("Histogramm")
plt.xlabel("Wert")
plt.ylabel("Anzahl")
plt.show()

# --- SEABORN ---

# Lineplot mit Aggregation (default = mean, z. B. estimator='sum' oder errorbar=None)
plt.figure(figsize=(7, 4))
sns.lineplot(data=df, x="Species", y="SepalLengthCm", errorbar=None, marker="o")
plt.title("Seaborn Lineplot")
plt.show()

# Barplot (mit hue für Gruppierung / nebeneinander)
plt.figure(figsize=(7, 4))
sns.barplot(data=df, x="Species", y="PetalLengthCm", errorbar=None)
plt.title("Seaborn Barplot")
plt.show()

# Countplot (zählt Häufigkeiten automatisch)
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Species")
plt.title("Anzahl pro Kategorie")
plt.show()

# Histogramm in Seaborn (stat='count' oder 'probability')
plt.figure(figsize=(6, 4))
sns.histplot(data=df, x="PetalLengthCm", bins=15, kde=True)
plt.title("Seaborn Histplot")
plt.show()

# Scatterplot (Punktewolke, optional hue & size)
plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x="PetalWidthCm", y="PetalLengthCm", hue="Species")
plt.title("Scatterplot")
plt.show()

# Boxplot (Median, Quartile, Ausreißer)
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Species", y="PetalLengthCm")
plt.title("Boxplot")
plt.show()

# Pairplot (alle numerischen Spalten gegeneinander + Verteilungen)
sns.pairplot(df.drop(columns=["Id"], errors="ignore"), hue="Species")
plt.show()

# Korrelations-Heatmap
plt.figure(figsize=(6, 5))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True)
plt.title("Korrelationsheatmap")
plt.show()
```

---

## 3. Transforming – Scaling, Encoding & Missing Values

**Kurz erklärt:**
* **Scaling:** Bringt Zahlen auf denselben Maßstab (wichtig z. B. bei KNN oder linearen Modellen mit verglichenen Koeffizienten, **nicht** nötig bei Baummodellen). `StandardScaler` macht Mittelwert = 0 und Std = 1; `MinMaxScaler` drückt auf `[0, 1]`; `QuantileTransformer` verteilt gleichmäßig und ist unempfindlich gegen Ausreißer. **Wichtig:** Immer erst `fit` auf Trainingsdaten, dann `transform` auf Testdaten (kein Data Leakage!).
* **Encoding:** Modelle brauchen Zahlen statt Text. **Ohne Rangfolge** (z. B. `Species`, `City`): `pd.get_dummies(...)` (One-Hot). **Mit Rangfolge** (z. B. `1st < 2nd < 3rd`): `.map({...})` (Ordinal).
* **Missing Values:** `SimpleImputer` (oder `.fillna()`) nur auf Trainingsdaten fitten, dann auf Train und Test anwenden.

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, StandardScaler

# --- 1. SCALING (immer nach train_test_split!) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# StandardScaler (Mittelwert=0, Std=1; Ausreißer bleiben Ausreißer)
scaler = StandardScaler()
scaler.set_output(transform="pandas")  # behält DataFrame statt NumPy-Array
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)  # NUR transform auf Testdaten!

# MinMaxScaler (Wertebereich ca. 0 bis 1)
mm_scaler = MinMaxScaler()
X_train_mm = mm_scaler.fit_transform(X_train)
X_test_mm = mm_scaler.transform(X_test)

# QuantileTransformer (gleichmäßige Verteilung, robust gegen Ausreißer)
qt_scaler = QuantileTransformer(n_quantiles=min(100, len(X_train)), random_state=42)
X_train_qt = qt_scaler.fit_transform(X_train)
X_test_qt = qt_scaler.transform(X_test)

# --- 2. ENCODING ---
# A) Nominal (keine Reihenfolge -> One-Hot-Encoding)
df_ohe = pd.get_dummies(df, columns=["Species"], drop_first=False, dtype=int)

# B) Ordinal (mit Reihenfolge -> Mapping-Dictionary)
rank_mapper = {"1st": 1, "2nd": 2, "3rd": 3}
df["Rank_num"] = df["Rank"].map(rank_mapper)

# --- 3. IMPUTATION mit SimpleImputer (ohne Data Leakage) ---
imp_num = SimpleImputer(strategy="mean")  # 'mean', 'median', 'most_frequent', 'constant'
X_train_num_imp = imp_num.fit_transform(X_train[["PetalWidthCm"]])
X_test_num_imp = imp_num.transform(X_test[["PetalWidthCm"]])

imp_cat = SimpleImputer(strategy="most_frequent")
X_train_cat_imp = imp_cat.fit_transform(X_train[["Species"]])
X_test_cat_imp = imp_cat.transform(X_test[["Species"]])
```

---

## 4. Scikit-Learn & Lineare Regression + Evaluation

**Kurz erklärt:** Lineare Regression zieht eine Gerade (bei 1 Feature) bzw. Ebene/Hyperebene (bei mehreren Features) so, dass die quadrierten Fehler (Residuen = Ist minus Vorhersage) möglichst klein sind.
* **MAE:** Durchschnittlicher absoluter Fehler (leicht verständlich in Original-Einheit).
* **MSE:** Durchschnittlicher quadratischer Fehler (bestraft große Fehler/Ausreißer stark).
* **RMSE:** Wurzel aus MSE (wieder in Original-Einheit, aber stärker ausreißerempfindlich als MAE).
* **R²:** Wie viel Prozent der Streuung im Zielwert das Modell erklärt (`1` = perfekt, `0` = so gut wie der Mittelwert).
* **Adjusted R²:** Bestraft unnötig viele Features (gegen Overfitting).

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

# 1. Features X und Ziel y definieren
X = df[["PetalWidthCm"]]  # immer 2D (DataFrame / Matrix)
y = df["PetalLengthCm"]   # 1D (Series / Vektor)

# 2. Train-Test-Split (optional stratify=y nur bei kategorialem y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Modell erstellen, trainieren (fit) und vorhersagen (predict)
model = LinearRegression()
model.fit(X_train, y_train)

print("Intercept (beta_0):", model.intercept_)
print("Coefficients (beta_1..):", model.coef_)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# 4. Metriken berechnen (Train vs. Test)
mae_test = mean_absolute_error(y_test, y_test_pred)
mse_test = mean_squared_error(y_test, y_test_pred)
rmse_test = root_mean_squared_error(y_test, y_test_pred)
r2_test = r2_score(y_test, y_test_pred)

n_test = len(y_test)
k_features = X_test.shape[1]
adj_r2_test = 1 - (1 - r2_test) * (n_test - 1) / (n_test - k_features - 1)

print(f"Train R²: {r2_score(y_train, y_train_pred):.4f} | Test R²: {r2_test:.4f}")
print(f"Test MAE: {mae_test:.4f}, MSE: {mse_test:.4f}, RMSE: {rmse_test:.4f}, Adj R²: {adj_r2_test:.4f}")

# 5. Einzelne Prognose für neue Werte
neu = pd.DataFrame({"PetalWidthCm": [0.2]})
print("Prognose:", model.predict(neu)[0])

# 6. Residual Plot & Fit Plot
residuals = y_test - y_test_pred

plt.figure(figsize=(6, 4))
plt.scatter(y_test_pred, residuals)
plt.axhline(0, color="red", linestyle="--")
plt.title("Residual Plot")
plt.xlabel("Vorhergesagte Werte")
plt.ylabel("Residuen (Ist - Vorhersage)")
plt.show()

plt.figure(figsize=(6, 4))
sns.regplot(x=X_test.iloc[:, 0], y=y_test, line_kws={"color": "red"})
plt.title("Fit Plot")
plt.xlabel(X_test.columns[0])
plt.ylabel(y.name)
plt.show()
```

---

## 5. Iris-PLF – Alle Konstellationen als fertige Code-Blöcke

**Kurz erklärt:** In Prüfungen/PLFs variieren oft Kleinigkeiten wie **Spaltennamen** (`Species` vs. `species`, `PetalLengthCm` vs. `petal_length`), **Encoding** (`One-Hot` vs. `Ordinal` vs. `drop_first=True/False`), **Train-Test-Split** (`test_size=0.5` oder `0.2`, `random_state=20`) oder **fehlende Werte / Ausreißer**. Unten hast du jede Konstellation direkt kopierbar.

### Konstellation A: Pandas-Aufgabe (Standard-Spaltennamen `Species`, `PetalLengthCm`, `PetalWidthCm`)

```python
import pandas as pd

# 1. Daten laden
df = pd.read_csv("iris.csv")

# 2. Höchste Blütenblattlänge ausgeben
max_petal_length = df["PetalLengthCm"].max()
print("Höchste Blütenblattlänge:", max_petal_length)

# 3. Filter: Species == 'Iris-setosa' ODER SepalLengthCm > 6.0
# Gruppiert nach Species, Durchschnitt von PetalLengthCm und PetalWidthCm, alphabetisch sortiert
df_filtered = df[(df["Species"] == "Iris-setosa") | (df["SepalLengthCm"] > 6.0)]

result_df = (
    df_filtered.groupby("Species", as_index=False)
    .agg(
        avg_PetalLengthCm=("PetalLengthCm", "mean"),
        avg_PetalWidthCm=("PetalWidthCm", "mean"),
    )
    .sort_values("Species", ascending=True)
)

print(result_df)
```

### Konstellation B: Pandas-Aufgabe (falls Spaltennamen in der CSV klein/mit Unterstrich sind: `species`, `petal_length`, `petal_width`, `sepal_length`)

```python
import pandas as pd

df = pd.read_csv("iris.csv")

# Höchste Blütenblattlänge ausgeben
print("Höchste Blütenblattlänge:", df["petal_length"].max())

# Filter & Aggregation mit Kleinbuchstaben-Spaltennamen
df_filtered = df[(df["species"] == "Iris-setosa") | (df["sepal_length"] > 6.0)]

result_df = (
    df_filtered.groupby("species", as_index=False)
    .agg(
        avg_petal_length=("petal_length", "mean"),
        avg_petal_width=("petal_width", "mean"),
    )
    .sort_values("species", ascending=True)
)

print(result_df)
```

### Konstellation C: Visualisierungsaufgabe (Liniendiagramm + gestapeltes Säulendiagramm)

```python
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("iris.csv")

# 1. Liniendiagramm: durchschnittliche SepalLengthCm pro Species (ungfiltert)
avg_sepal = df.groupby("Species")["SepalLengthCm"].mean()

plt.figure(figsize=(7, 4))
plt.plot(avg_sepal.index, avg_sepal.values, marker="o")
plt.title("Durchschnittliche SepalLengthCm pro Species")
plt.xlabel("Species")
plt.ylabel("Durchschnittliche SepalLengthCm")
plt.grid(True)
plt.tight_layout()
plt.show()

# 2. Gestapeltes Säulendiagramm für 'Iris-versicolor' und 'Iris-virginica' (Ø PetalLengthCm)
arten = ["Iris-versicolor", "Iris-virginica"]
avg_petal = df[df["Species"].isin(arten)].groupby("Species")["PetalLengthCm"].mean().reindex(arten)

plt.figure(figsize=(6, 5))
plt.bar("Iris-versicolor & Iris-virginica", avg_petal["Iris-versicolor"], label="Iris-versicolor")
plt.bar(
    "Iris-versicolor & Iris-virginica",
    avg_petal["Iris-virginica"],
    bottom=avg_petal["Iris-versicolor"],
    label="Iris-virginica",
)
plt.title("Gestapeltes Säulendiagramm: Ø PetalLengthCm")
plt.ylabel("Durchschnittliche PetalLengthCm")
plt.legend()
plt.tight_layout()
plt.show()
```

### Konstellation D: Prognose PetalLengthCm – Variante 1: One-Hot-Encoding (`drop_first=False`) + 50/50 Split (`random_state=20`)

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

# 1. Daten laden
df_erw = pd.read_csv("iris_erw.csv")

# 2. Analyse & Aufbereitung:
# - 'Species' ist kategorial (Text) und braucht One-Hot-Encoding (keine natürliche Reihenfolge).
# - 'PetalWidthCm' ist bereits numerisch.
# - Fehlende Werte prüfen und ggf. entfernen/füllen.
print("Fehlende Werte:\n", df_erw[["Species", "PetalWidthCm", "PetalLengthCm"]].isnull().sum())
df_clean = df_erw.dropna(subset=["Species", "PetalWidthCm", "PetalLengthCm"]).copy()

X = pd.get_dummies(df_clean[["Species", "PetalWidthCm"]], columns=["Species"], drop_first=False, dtype=int)
y = df_clean["PetalLengthCm"]

# 3. Split (50% Training / 50% Test, random_state=20) & Modell trainieren
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=20)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"R² auf Testdaten: {r2:.4f}")

# Antwort & Begründung (als Kommentar im Code):
# Ja, ich bin mit dem Ergebnis zufrieden: Ein R² von ca. 0.94-0.95 bedeutet, dass rund 94-95 %
# der Streuung von PetalLengthCm durch Species und PetalWidthCm erklärt werden. Da der Datensatz
# klein ist und 50 % Testdaten verwendet werden, kann R² bei anderen random_state-Werten leicht variieren.

# 4. Prognose für Iris-setosa mit PetalWidthCm = 0.2
neue_blume = pd.DataFrame(0, index=[0], columns=X.columns)
neue_blume["PetalWidthCm"] = 0.2
if "Species_Iris-setosa" in neue_blume.columns:
    neue_blume["Species_Iris-setosa"] = 1

vorhersage = model.predict(neue_blume)[0]
print(f"Prognostizierte PetalLengthCm (Iris-setosa, PetalWidthCm=0.2): {vorhersage:.4f}")
```

### Konstellation E: Prognose PetalLengthCm – Variante 2: One-Hot-Encoding mit `drop_first=True`

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

df_erw = pd.read_csv("iris_erw.csv").dropna(subset=["Species", "PetalWidthCm", "PetalLengthCm"]).copy()

# drop_first=True spart eine Dummy-Spalte (Referenzkategorie wird durch 0en dargestellt)
X = pd.get_dummies(df_erw[["Species", "PetalWidthCm"]], columns=["Species"], drop_first=True, dtype=int)
y = df_erw["PetalLengthCm"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=20)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"R² auf Testdaten (drop_first=True): {r2_score(y_test, y_pred):.4f}")

# Prognose für Iris-setosa mit PetalWidthCm = 0.2:
# Bei drop_first=True ist 'Iris-setosa' (alphabetisch erste Kategorie) die Referenz -> alle Species_* Spalten sind 0
neue_blume = pd.DataFrame(0, index=[0], columns=X.columns)
neue_blume["PetalWidthCm"] = 0.2
print("Prognose:", model.predict(neue_blume)[0])
```

### Konstellation F: Prognose PetalLengthCm – Variante 3: Ordinales Encoding (falls ausdrücklich ein numerisches Mapping verlangt wird)

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

df_erw = pd.read_csv("iris_erw.csv").dropna(subset=["Species", "PetalWidthCm", "PetalLengthCm"]).copy()

# Hinweis: Species hat eigentlich keine natürliche Rangfolge (nominal),
# falls aber ein numerisches Mapping vorgegeben ist, hier als Beispiel:
species_map = {"Iris-setosa": 1, "Iris-versicolor": 2, "Iris-virginica": 3}
df_erw["Species_code"] = df_erw["Species"].map(species_map)

X = df_erw[["Species_code", "PetalWidthCm"]]
y = df_erw["PetalLengthCm"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=20)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"R² auf Testdaten (Ordinal): {r2_score(y_test, y_pred):.4f}")

neue_blume = pd.DataFrame({"Species_code": [species_map["Iris-setosa"]], "PetalWidthCm": [0.2]})
print("Prognose:", model.predict(neue_blume)[0])
```

### Konstellation G: Prognose PetalLengthCm – Variante 4: Mit fehlenden Werten (Imputation ohne Data Leakage) & allen Metriken

```python
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

df_erw = pd.read_csv("iris_erw.csv").dropna(subset=["PetalLengthCm"]).copy()

X_raw = pd.get_dummies(df_erw[["Species", "PetalWidthCm"]], columns=["Species"], drop_first=False, dtype=int)
y = df_erw["PetalLengthCm"]

X_train, X_test, y_train, y_test = train_test_split(X_raw, y, test_size=0.5, random_state=20)

# Imputation nur auf X_train fitten, dann auf X_train und X_test anwenden
imputer = SimpleImputer(strategy="mean")
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)

model = LinearRegression()
model.fit(X_train_imp, y_train)

y_test_pred = model.predict(X_test_imp)
print("Test R²:", r2_score(y_test, y_test_pred))
print("Test MAE:", mean_absolute_error(y_test, y_test_pred))
print("Test MSE:", mean_squared_error(y_test, y_test_pred))
print("Test RMSE:", root_mean_squared_error(y_test, y_test_pred))

neue_blume = pd.DataFrame(0, index=[0], columns=X_train_imp.columns)
neue_blume["PetalWidthCm"] = 0.2
if "Species_Iris-setosa" in neue_blume.columns:
    neue_blume["Species_Iris-setosa"] = 1
print("Prognose:", model.predict(neue_blume)[0])
```
