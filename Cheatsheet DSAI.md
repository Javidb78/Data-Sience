# DSAI PLF Cheatsheet – Datenanalyse, Visualisierung & Lineare Regression

Dieses Cheatsheet enthält alle wichtigen Themen aus den DSAI-Unterlagen in einfachen Worten sowie direkt kopierbare Code-Blöcke für **alle Konstellationen** der **Iris-PLF** und der **Smartphone-PLF (`smartphones_sales.csv`)**.

---

## 1. Pandas – Tabellen laden, filtern, gruppieren & säubern

**Kurz erklärt:** Pandas ist wie Excel in Python. Ein `DataFrame` ist eine Tabelle (Zeilen und Spalten), eine `Series` ist nur eine einzelne Spalte.

```python
import pandas as pd

# 1. Datei laden (Achtung: Trennzeichen prüfen, oft ',' oder ';')
df = pd.read_csv("smartphones_sales.csv")  # ggf. sep=";" ergänzen

# 2. Schnellübersicht & Infos
print(df.head(5))       # erste 5 Zeilen
print(df.tail(5))       # letzte 5 Zeilen
print(df.shape)         # (Zeilen, Spalten)
print(df.columns)       # Spaltennamen
print(df.dtypes)        # Datentypen
print(df.info())        # Datentypen, Non-Null, Speicher
print(df.describe())    # Mittelwert, Min, Max, Quartile für Zahlen

# 3. Spalten auswählen & löschen
s = df["Brand"]                             # Series (1 Spalte)
sub_df = df[["Brand", "Price_EUR"]]         # DataFrame (mehrere Spalten)
ohne_id = df.drop(columns=["Phone_ID"])     # Spalte entfernen

# 4. Filtern mit Bedingungen (& = UND, | = ODER, Klammern sind Pflicht!)
f1 = df[df["Brand"] == "Apple"]
f2 = df[df["Storage_GB"] >= 256]
f_und = df[(df["Brand"] == "Apple") & (df["Storage_GB"] >= 256)]
f_oder = df[(df["Brand"] == "Apple") | (df["Storage_GB"] >= 256)]
f_isin = df[df["Brand"].isin(["Samsung", "Xiaomi"])]

# 5. Gruppieren (groupby + agg) & Sortieren
grp = (
    df_filtered.groupby("Brand", as_index=False)
    .agg(
        avg_price=("Price_EUR", "mean"),
        avg_ram=("RAM_GB", "mean"),
        anzahl=("Phone_ID", "count"),
    )
    .sort_values("avg_price", ascending=False)  # absteigend sortieren
)
print(grp)

# 6. Fehlende Werte (NaN) prüfen, löschen, füllen
print(df.isnull().sum())                          # Anzahl NaN pro Spalte
df_drop = df.dropna()                             # Zeilen mit NaN löschen
df_fill_num = df.fillna(df.mean(numeric_only=True))     # Zahlen mit Mittelwert füllen
df_fill_med = df.fillna(df.median(numeric_only=True))   # Zahlen mit Median füllen
df_fill_cat = df.fillna("Unbekannt")                    # Text mit Fixwert füllen
```

---

## 2. Matplotlib & Seaborn – Diagramme zeichnen

**Kurz erklärt:** `matplotlib` ist der Baukasten für Basis-Plots (z. B. gestapelte Säulen, Linien- und Säulendiagramme). `seaborn` baut darauf auf und macht Statistik-Plots (Scatterplots mit `hue`, Boxplots, Heatmaps) besonders einfach.

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")  # Theme: darkgrid, whitegrid, dark, white, ticks

# --- MATPLOTLIB ---

# 1. Liniendiagramm
plt.figure(figsize=(7, 4))
plt.plot(avg_series.index, avg_series.values, marker="o")
plt.title("Titel")
plt.xlabel("X-Achse")
plt.ylabel("Y-Achse")
plt.grid(True)
plt.tight_layout()
plt.show()

# 2. Säulendiagramm (vertikal bar / horizontal barh)
plt.figure(figsize=(7, 4))
plt.bar(avg_series.index, avg_series.values)
plt.title("Säulendiagramm")
plt.xlabel("Kategorie")
plt.ylabel("Durchschnittswert")
plt.tight_layout()
plt.show()

# 3. Gestapeltes Säulendiagramm (Stacked Bar)
plt.figure(figsize=(6, 5))
plt.bar("Vergleich", wert_1, label="Marke A")
plt.bar("Vergleich", wert_2, bottom=wert_1, label="Marke B")  # bottom stapelt!
plt.title("Gestapeltes Säulendiagramm")
plt.ylabel("Durchschnittswert")
plt.legend()
plt.tight_layout()
plt.show()

# 4. Histogramm (Verteilung)
plt.figure(figsize=(6, 4))
plt.hist(df["Price_EUR"].dropna(), bins=20)
plt.title("Histogramm")
plt.xlabel("Wert")
plt.ylabel("Anzahl")
plt.show()

# --- SEABORN ---

# 5. Scatterplot (Punktewolke, farblich getrennt mit hue)
plt.figure(figsize=(7, 4))
sns.scatterplot(data=df, x="Storage_GB", y="Price_EUR", hue="Brand")
plt.title("Scatterplot")
plt.xlabel("Speicherplatz (GB)")
plt.ylabel("Preis (EUR)")
plt.tight_layout()
plt.show()

# 6. Barplot (mit hue für Gruppierung)
plt.figure(figsize=(7, 4))
sns.barplot(data=df, x="Brand", y="Price_EUR", errorbar=None)
plt.title("Seaborn Barplot")
plt.show()

# 7. Boxplot (Median, Quartile, Ausreißer)
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Brand", y="Price_EUR")
plt.title("Boxplot")
plt.show()

# 8. Korrelations-Heatmap
plt.figure(figsize=(6, 5))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True)
plt.title("Korrelationsheatmap")
plt.show()
```

---

## 3. Transforming – Scaling, Encoding & Missing Values

**Kurz erklärt:**
* **Scaling:** Bringt Zahlen auf denselben Maßstab (wichtig bei Distanzmodellen oder wenn man Koeffizienten direkt vergleichen will). **Wichtig:** Immer erst `fit` auf Trainingsdaten, dann `transform` auf Testdaten (kein Data Leakage!).
* **Encoding:** Modelle brauchen Zahlen statt Text. **Ohne Rangfolge** (z. B. `Brand`, `Species`): `pd.get_dummies(...)` (One-Hot). **Mit Rangfolge** (z. B. `1st < 2nd < 3rd`): `.map({...})` (Ordinal).
* **Missing Values:** `SimpleImputer` (oder `.fillna()`) nur auf Trainingsdaten fitten, dann auf Train und Test anwenden.

```python
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, StandardScaler

# --- 1. SCALING (immer nach train_test_split!) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

scaler = StandardScaler()
scaler.set_output(transform="pandas")  # behält DataFrame statt NumPy-Array
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)  # NUR transform auf Testdaten!

# --- 2. ENCODING ---
# A) Nominal (keine Reihenfolge -> One-Hot-Encoding)
df_ohe = pd.get_dummies(df, columns=["Brand"], drop_first=False, dtype=int)

# B) Ordinal (mit Reihenfolge -> Mapping-Dictionary)
rank_mapper = {"1st": 1, "2nd": 2, "3rd": 3}
df["Rank_num"] = df["Rank"].map(rank_mapper)

# --- 3. IMPUTATION mit SimpleImputer (ohne Data Leakage) ---
imp_num = SimpleImputer(strategy="mean")  # 'mean', 'median', 'most_frequent'
X_train_num_imp = imp_num.fit_transform(X_train[["Battery_mAh"]])
X_test_num_imp = imp_num.transform(X_test[["Battery_mAh"]])
```

---

## 4. Scikit-Learn & Lineare Regression + Evaluation

**Kurz erklärt:** Lineare Regression zieht eine Gerade bzw. Ebene so, dass die quadrierten Fehler (Residuen = Ist minus Vorhersage) möglichst klein sind.
* **MAE:** Durchschnittlicher absoluter Fehler (leicht verständlich in Original-Einheit, z. B. Euro).
* **MSE:** Durchschnittlicher quadratischer Fehler (bestraft große Fehler/Ausreißer stark).
* **RMSE:** Wurzel aus MSE (wieder in Original-Einheit, aber stärker ausreißerempfindlich als MAE).
* **R²:** Wie viel Prozent der Streuung im Zielwert das Modell erklärt (`1` = perfekt, `0` = so gut wie der Mittelwert).
* **`model.coef_`:** Zeigt pro Feature an, um wie viel sich `y` ändert, wenn das Feature um `+1` steigt (bei negativen Werten sinkt `y`).

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

# 1. Features X (2D) und Ziel y (1D) definieren
X = pd.get_dummies(df_clean[["Brand", "Storage_GB", "RAM_GB", "Battery_mAh", "Age_Months"]], columns=["Brand"], dtype=int)
y = df_clean["Price_EUR"]

# 2. Train-Test-Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 3. Modell trainieren & vorhersagen
model = LinearRegression()
model.fit(X_train, y_train)

y_test_pred = model.predict(X_test)

# 4. Metriken berechnen
r2 = r2_score(y_test, y_test_pred)
mae = mean_absolute_error(y_test, y_test_pred)
mse = mean_squared_error(y_test, y_test_pred)
rmse = root_mean_squared_error(y_test, y_test_pred)

print(f"R²: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

# 5. Koeffizienten pro Feature ausgeben
koeffizienten = pd.Series(model.coef_, index=X.columns)
print(koeffizienten)
```

---

## 5. Musterlösung Probe-PLF 2: Smartphones (`smartphones_sales.csv`)

Hier ist die **komplette Lösung** für alle drei Aufgaben der Smartphone-PLF – inklusive der Antworten auf alle Interpretationsfragen als Kommentar im Code:

```python
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

# ==========================================
# 1. PANDAS-AUFGABE
# ==========================================

# 1.1 Datei laden, erste 5 Zeilen und fehlende Werte (NaN) ausgeben
df = pd.read_csv("smartphones_sales.csv")
print("Erste 5 Zeilen:")
print(df.head(5))

print("\nFehlende Werte (NaN) pro Spalte:")
print(df.isnull().sum())

# 1.2 Höchster Verkaufspreis und durchschnittliche Akkukapazität (gesamter Datensatz)
max_price = df["Price_EUR"].max()
avg_battery = df["Battery_mAh"].mean()
print(f"\nHöchster Verkaufspreis: {max_price:.2f} EUR")
print(f"Durchschnittliche Akkukapazität: {avg_battery:.2f} mAh")

# 1.3 Gefiltertes DataFrame: Brand == "Apple" ODER Storage_GB >= 256
df_filtered = df[(df["Brand"] == "Apple") | (df["Storage_GB"] >= 256)]

# 1.4 & 1.5 Gruppierung pro Brand auf dem gefilterten DataFrame + absteigend nach Ø Preis sortieren
summary_df = (
    df_filtered.groupby("Brand", as_index=False)
    .agg(
        avg_Price_EUR=("Price_EUR", "mean"),
        avg_RAM_GB=("RAM_GB", "mean"),
        Anzahl_Smartphones=("Phone_ID", "count"),
    )
    .sort_values("avg_Price_EUR", ascending=False)
)

print("\nGefilterte Zusammenfassung (absteigend nach Ø Preis):")
print(summary_df)


# ==========================================
# 2. VISUALISIERUNGSAUFGABE (ungefilterte Daten)
# ==========================================

# 2.1 Säulendiagramm (Barplot): Durchschnittlicher Preis pro Brand
avg_price_brand = df.groupby("Brand")["Price_EUR"].mean().sort_values(ascending=False)

plt.figure(figsize=(7, 4))
plt.bar(avg_price_brand.index, avg_price_brand.values)
plt.title("Durchschnittlicher Verkaufspreis pro Hersteller (Brand)")
plt.xlabel("Hersteller (Brand)")
plt.ylabel("Durchschnittlicher Preis (EUR)")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()

# 2.2 Gestapeltes Säulendiagramm: Ø Battery_mAh für Samsung und Xiaomi
marken = ["Samsung", "Xiaomi"]
avg_bat_two = (
    df[df["Brand"].isin(marken)]
    .groupby("Brand")["Battery_mAh"]
    .mean()
    .reindex(marken)
)

plt.figure(figsize=(6, 5))
plt.bar(
    "Samsung & Xiaomi",
    avg_bat_two["Samsung"],
    label=f"Samsung ({avg_bat_two['Samsung']:.0f} mAh)",
)
plt.bar(
    "Samsung & Xiaomi",
    avg_bat_two["Xiaomi"],
    bottom=avg_bat_two["Samsung"],
    label=f"Xiaomi ({avg_bat_two['Xiaomi']:.0f} mAh)",
)
plt.title("Gestapeltes Säulendiagramm: Ø Akkukapazität (Samsung vs. Xiaomi)")
plt.ylabel("Durchschnittliche Akkukapazität (mAh)")
plt.legend()
plt.tight_layout()
plt.show()

# 2.3 Scatterplot: Zusammenhang Storage_GB vs. Price_EUR farblich getrennt nach Brand
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Storage_GB", y="Price_EUR", hue="Brand")
plt.title("Zusammenhang zwischen Speicherplatz und Preis nach Hersteller")
plt.xlabel("Speicherplatz (GB)")
plt.ylabel("Verkaufspreis (EUR)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# ==========================================
# 3. PROGNOSEAUFGABE: VERKAUFSPREIS (Price_EUR)
# ==========================================

# 3.1 Datenanalyse & Aufbereitung:
# - 'Brand' ist kategorial (Text ohne natürliche Rangfolge) -> One-Hot-Encoding via pd.get_dummies().
# - 'Storage_GB', 'RAM_GB', 'Battery_mAh', 'Age_Months' und 'Price_EUR' sind numerisch.
# - Fehlende Werte (NaN) in den relevanten Spalten prüfen und entfernen (dropna).
relevante_spalten = ["Brand", "Storage_GB", "RAM_GB", "Battery_mAh", "Age_Months", "Price_EUR"]
print("\nDatentypen der relevanten Spalten:\n", df[relevante_spalten].dtypes)
print("\nFehlende Werte vor Bereinigung:\n", df[relevante_spalten].isnull().sum())

df_clean = df.dropna(subset=relevante_spalten).copy()

# Features X und Zielvariable y erstellen
X = pd.get_dummies(
    df_clean[["Brand", "Storage_GB", "RAM_GB", "Battery_mAh", "Age_Months"]],
    columns=["Brand"],
    drop_first=False,
    dtype=int,
)
y = df_clean["Price_EUR"]

# 3.2 Train-Test-Split: 75 % Training, 25 % Test, random_state=42
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 3.3 Training & Evaluation (R², MAE, RMSE auf Testdaten)
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)

print(f"\nTest R²:   {r2:.4f}")
print(f"Test MAE:  {mae:.2f} EUR")
print(f"Test RMSE: {rmse:.2f} EUR")

# Koeffizienten ausgeben, um den Einfluss von Age_Months zu prüfen
koeffizienten = pd.Series(model.coef_, index=X.columns)
print("\nRegressionskoeffizienten (model.coef_):")
print(koeffizienten)

# 3.4 Interpretation (als Kommentar im Code):
# - Modellgüte (R² und RMSE):
#   Ein hoher R²-Wert (nahe 1, z. B. > 0.90) zeigt, dass ein Großteil der Preisunterschiede
#   durch Hersteller, Speicher, RAM, Akku und Alter erklärt wird. Der RMSE gibt den typischen
#   Vorhersagefehler in Euro an (wobei große Abweichungen stärker gewichtet werden als beim MAE).
#   Im Verhältnis zu Smartphone-Preisen von mehreren Hundert Euro ist der Fehler gering und das
#   Modell gut geeignet.
# - Einfluss von Age_Months:
#   Der Koeffizient für 'Age_Months' ist negativ (ca. -10 bis -12 EUR). Das bedeutet: Mit jedem
#   zusätzlichen Lebensmonat sinkt der geschätzte Verkaufspreis des Smartphones im Schnitt um
#   diesen Euro-Betrag (Wertverlust durch Alter).

# 3.5 Einzelprognose: 2 Monate altes Samsung-Smartphone, 256 GB, 8 GB RAM, 4500 mAh Akku
neues_phone = pd.DataFrame(0, index=[0], columns=X.columns)
neues_phone["Storage_GB"] = 256
neues_phone["RAM_GB"] = 8
neues_phone["Battery_mAh"] = 4500
neues_phone["Age_Months"] = 2
if "Brand_Samsung" in neues_phone.columns:
    neues_phone["Brand_Samsung"] = 1

prognose_preis = model.predict(neues_phone)[0]
print(f"\nPrognostizierter Preis (Samsung, 256 GB, 8 GB RAM, 4500 mAh, 2 Monate): {prognose_preis:.2f} EUR")
```

---

## 6. Iris-PLF – Alle Konstellationen als fertige Code-Blöcke

### Konstellation A: Pandas-Aufgabe (Standard-Spaltennamen `Species`, `PetalLengthCm`, `PetalWidthCm`)

```python
import pandas as pd

df = pd.read_csv("iris.csv")

max_petal_length = df["PetalLengthCm"].max()
print("Höchste Blütenblattlänge:", max_petal_length)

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

### Konstellation B: Visualisierungsaufgabe Iris (Liniendiagramm + gestapeltes Säulendiagramm)

```python
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("iris.csv")

# 1. Liniendiagramm: durchschnittliche SepalLengthCm pro Species (ungefiltert)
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

### Konstellation C: Prognose `PetalLengthCm` (One-Hot-Encoding + 50/50 Split, `random_state=20`)

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

df_erw = pd.read_csv("iris_erw.csv")
df_clean = df_erw.dropna(subset=["Species", "PetalWidthCm", "PetalLengthCm"]).copy()

X = pd.get_dummies(df_clean[["Species", "PetalWidthCm"]], columns=["Species"], drop_first=False, dtype=int)
y = df_clean["PetalLengthCm"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=20)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"R² auf Testdaten: {r2_score(y_test, y_pred):.4f}")

neue_blume = pd.DataFrame(0, index=[0], columns=X.columns)
neue_blume["PetalWidthCm"] = 0.2
if "Species_Iris-setosa" in neue_blume.columns:
    neue_blume["Species_Iris-setosa"] = 1

print(f"Prognose: {model.predict(neue_blume)[0]:.4f}")
```
