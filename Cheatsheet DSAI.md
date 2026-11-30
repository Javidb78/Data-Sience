# DSAI / PLF – Cheat Sheet (Kompakt & Kopierfertig)

> **Ziel:** Nachschlagewerk für PLF-Aufgaben mit kurzen Erklärungen, direkt kopierbaren Code-Blöcken und 3 Komplettbeispielen.

---

## Inhaltsverzeichnis
1. [Daten laden und verstehen](#1-daten-laden-und-verstehen)
2. [Pandas: Spalten, Kennzahlen und Korrelation](#2-pandas-spalten-kennzahlen-und-korrelation)
3. [Pandas: Filtern](#3-pandas-filtern)
4. [Pandas: Gruppieren und Sortieren](#4-pandas-gruppieren-und-sortieren)
5. [Pandas: Fehlende Werte bereinigen](#5-pandas-fehlende-werte-bereinigen)
6. [Matplotlib und Seaborn](#6-matplotlib-und-seaborn)
7. [Preprocessing: Encoding](#7-preprocessing-encoding)
8. [Preprocessing: Split, Imputation und Scaling](#8-preprocessing-split-imputation-und-scaling)
9. [Lineare Regression](#9-lineare-regression)
10. [Evaluation und Interpretation](#10-evaluation-und-interpretation)
11. [Einzelne Prognose für neue Daten](#11-einzelne-prognose-für-neue-daten)
12. [Komplettbeispiel 1: Smartphones](#12-komplettbeispiel-1-smartphones)
13. [Komplettbeispiel 2: Autos](#13-komplettbeispiel-2-autos)
14. [Komplettbeispiel 3: Iris (alle Varianten)](#14-komplettbeispiel-3-iris-alle-varianten)
15. [PLF-Übersetzungstabelle & Kurzcheck](#15-plf-übersetzungstabelle--kurzcheck)

---

## 1. Daten laden und verstehen

**Kurz erklärt:** Am Anfang lädst du die CSV-Datei und prüfst Aufbau, Datentypen und fehlende Werte (`NaN`).

```python
import pandas as pd

# CSV laden (bei Semikolon als Trennzeichen: sep=";")
df = pd.read_csv("smartphones_sales.csv")

print(df.head())           # Erste 5 Zeilen (df.head(3) für die ersten 3)
print(df.shape)            # (Anzahl Zeilen, Anzahl Spalten)
print(df.columns.tolist()) # Alle Spaltennamen als Liste
print(df.dtypes)           # Datentypen pro Spalte
print(df.isnull().sum())   # Fehlende Werte (NaN) pro Spalte
```

**Achtung:** Groß-/Kleinschreibung bei Spaltennamen muss exakt stimmen.

---

## 2. Pandas: Spalten, Kennzahlen und Korrelation

### 2.1 Spalten auswählen & löschen
**Kurz erklärt:** Eine Spalte (`Series`) braucht einfache Klammern `[]`, mehrere Spalten (`DataFrame`) brauchen doppelte Klammern `[[]]`.

```python
preise = df["Price_EUR"]                   # Eine Spalte (Series)
auswahl = df[["Brand", "Price_EUR"]]       # Mehrere Spalten (DataFrame)
df_ohne_id = df.drop(columns=["Phone_ID"]) # Spalte entfernen
```

### 2.2 Kennzahlen berechnen
**Kurz erklärt:** Der **Mittelwert (`mean`)** reagiert stark auf extreme Ausreißer, der **Median (`median`)** (mittlerer Wert der sortierten Daten) bleibt stabil.

```python
print("Min:", df["Price_EUR"].min())       # Kleinster Wert
print("Max:", df["Price_EUR"].max())       # Größter Wert
print("Mean:", df["Price_EUR"].mean())     # Durchschnitt
print("Median:", df["Price_EUR"].median()) # Median
print("Std:", df["Price_EUR"].std())       # Standardabweichung (Streuung)
print("Count:", df["Price_EUR"].count())   # Anzahl gültiger (nicht-NaN) Werte
print("Sum:", df["Price_EUR"].sum())       # Summe
```

### 2.3 Häufigkeiten und Korrelation
**Kurz erklärt:** `value_counts()` zählt Kategorien. `corr()` zeigt lineare Zusammenhänge zwischen `-1` (stark negativ) und `+1` (stark positiv).

```python
# Häufigkeit pro Marke (inkl. NaN mit dropna=False)
print(df["Brand"].value_counts(dropna=False))

# Korrelationsmatrix für numerische Spalten
print(df.corr(numeric_only=True))
```

---

## 3. Pandas: Filtern

**Kurz erklärt:** Mit `&` (UND) und `|` (ODER) filterst du Zeilen. **Wichtig:** Jede Bedingung muss in eigene runde Klammern `(...)`!

```python
# Eine Bedingung
apple = df[df["Brand"] == "Apple"]
gross = df[df["Storage_GB"] >= 256]

# UND (&) / ODER (|)
und_filter = df[(df["Brand"] == "Apple") & (df["Storage_GB"] >= 256)]
oder_filter = df[(df["Brand"] == "Apple") | (df["Storage_GB"] >= 256)]

# Mehrere Werte mit isin() / Gegenteil mit ~
auswahl = df[df["Brand"].isin(["Samsung", "Xiaomi"])]
nicht_apple = df[~(df["Brand"] == "Apple")]

# Alternative mit query()
teure_neue = df.query("Price_EUR > 900 and Age_Months <= 6")
```

---

## 4. Pandas: Gruppieren und Sortieren

**Kurz erklärt:** Mit `groupby()` teilst du Daten in Gruppen (z. B. nach Marke) und berechnest mit `agg()` Kennzahlen pro Gruppe. `as_index=False` behält die Gruppenspalte als normale Spalte.

```python
brand_stats = (
    df.groupby("Brand", as_index=False)
    .agg(
        min_price=("Price_EUR", "min"),
        avg_price=("Price_EUR", "mean"),
        max_price=("Price_EUR", "max"),
        anzahl=("Phone_ID", "count")
    )
    .sort_values("avg_price", ascending=False) # False = absteigend, True = aufsteigend
)

print(brand_stats)
```

---

## 5. Pandas: Fehlende Werte bereinigen

**Kurz erklärt:** Zeilen mit `NaN` kannst du löschen (`dropna`) oder durch Ersatzwerte (`fillna`) auffüllen: Zahlen meist mit dem **Median**, Textkategorien mit dem **häufigsten Wert (`mode()[0]`)**.

```python
# Variante A: Zeilen löschen, wo wichtige Werte fehlen
df_drop = df.dropna(subset=["Brand", "Price_EUR"]).copy()

# Variante B: Fehlende Werte auffüllen
df_clean = df.copy()
df_clean["Price_EUR"] = df_clean["Price_EUR"].fillna(df_clean["Price_EUR"].median())
df_clean["Brand"] = df_clean["Brand"].fillna(df_clean["Brand"].mode()[0])
```

---

## 6. Matplotlib und Seaborn

**Kurz erklärt:** Matplotlib erstellt Basis-Diagramme (`plot`, `bar`), Seaborn baut darauf auf und macht statistische Plots (`scatterplot`, `boxplot`, `heatmap`) besonders einfach.

### 6.1 Liniendiagramm (`plt.plot`) – Verläufe & Entwicklungen
```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

avg_price_age = df.groupby("Age_Months")["Price_EUR"].mean()

plt.figure(figsize=(7, 4))
plt.plot(avg_price_age.index, avg_price_age.values, marker="o")
plt.title("Durchschnittspreis nach Alter")
plt.xlabel("Alter (Monate)")
plt.ylabel("Durchschnittspreis (EUR)")
plt.tight_layout()
plt.show()
```

### 6.2 Säulendiagramm (`plt.bar` / `plt.barh`) – Kategorien vergleichen
```python
avg_price_brand = df.groupby("Brand")["Price_EUR"].mean()

plt.figure(figsize=(7, 4))
plt.bar(avg_price_brand.index, avg_price_brand.values) # plt.barh(...) für horizontale Balken
plt.title("Durchschnittspreis pro Marke")
plt.xlabel("Marke")
plt.ylabel("Durchschnittspreis (EUR)")
plt.tight_layout()
plt.show()
```

### 6.3 Gestapeltes Säulendiagramm (`bottom=`) – Werte übereinander stapeln
```python
marken = ["Samsung", "Xiaomi"]
avg_bat = df[df["Brand"].isin(marken)].groupby("Brand")["Battery_mAh"].mean().reindex(marken)

plt.figure(figsize=(6, 5))
plt.bar("Samsung & Xiaomi", avg_bat["Samsung"], label="Samsung")
plt.bar("Samsung & Xiaomi", avg_bat["Xiaomi"], bottom=avg_bat["Samsung"], label="Xiaomi")
plt.title("Gestapeltes Säulendiagramm: Ø Akkukapazität")
plt.ylabel("Durchschnittliche Battery_mAh")
plt.legend()
plt.tight_layout()
plt.show()
```

### 6.4 Scatterplot, Boxplot & Heatmap (Seaborn)
```python
# Scatterplot: Zusammenhang zweier Zahlenvariablen
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="Storage_GB", y="Price_EUR", hue="Brand")
plt.title("Speicher vs. Preis nach Marke")
plt.tight_layout()
plt.show()

# Boxplot: Verteilung und Ausreißer vergleichen
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="Brand", y="Price_EUR")
plt.title("Preisverteilung pro Marke")
plt.tight_layout()
plt.show()

# Heatmap: Korrelationsmatrix visualisieren
corr = df[["Storage_GB", "RAM_GB", "Battery_mAh", "Age_Months", "Price_EUR"]].corr()
plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Korrelationsmatrix")
plt.tight_layout()
plt.show()
```

---

## 7. Preprocessing: Encoding

**Kurz erklärt:** ML-Modelle verstehen nur Zahlen. Textspalten **ohne Rangfolge** (z. B. Marke, Stadt) werden mit **One-Hot-Encoding (`get_dummies`)** in 0/1-Spalten umgewandelt. Spalten **mit echter Rangfolge** (z. B. Small/Medium/Large) bekommen ein **Mapping**.

```python
# 1. Nominales Encoding (One-Hot-Encoding)
# drop_first=False -> für jede Kategorie eine Spalte
# drop_first=True  -> erste Kategorie wird als Referenz weggelassen
X = pd.get_dummies(df, columns=["Brand"], drop_first=False, dtype=int)

# 2. Ordinales Mapping (nur bei echter Reihenfolge!)
size_map = {"Small": 1, "Medium": 2, "Large": 3}
df["Size_num"] = df["Size"].map(size_map)
```

---

## 8. Preprocessing: Split, Imputation und Scaling

**Kurz erklärt:** Um **Data Leakage** (Informationsabfluss aus den Testdaten ins Training) zu verhindern, werden `SimpleImputer` und `StandardScaler` **immer erst nach dem Split** und **nur auf `X_train`** gefittet (`fit_transform`), auf `X_test` nur angewendet (`transform`).

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# 1. Features (X = 2D) und Target (y = 1D) trennen
X = df[["Storage_GB", "RAM_GB", "Battery_mAh"]]
y = df["Price_EUR"]

# 2. Train-Test-Split (z. B. 75 % Training, 25 % Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 3. Fehlende Werte imputieren (nur auf X_train fitten!)
imputer = SimpleImputer(strategy="median") # Optionen: "mean", "median", "most_frequent"
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)

# 4. Skalieren (Mittelwert 0, Standardabweichung 1)
scaler = StandardScaler()
X_train_std = pd.DataFrame(scaler.fit_transform(X_train_imp), columns=X_train_imp.columns, index=X_train_imp.index)
X_test_std = pd.DataFrame(scaler.transform(X_test_imp), columns=X_test_imp.columns, index=X_test_imp.index)
```

---

## 9. Lineare Regression

**Kurz erklärt:** Das Modell berechnet eine Formel ($y = \beta_0 + \beta_1 x_1 + \dots$), um eine numerische Zielgröße vorherzusagen. Ein positiver Koeffizient erhöht die Vorhersage, ein negativer senkt sie (bei sonst gleichen Features).

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)        # Modell trainieren

y_pred = model.predict(X_test)     # Vorhersagen für Testdaten

print("Intercept:", model.intercept_)
for name, coef in zip(X_train.columns, model.coef_):
    print(f"{name}: {coef:.4f}")
```

---

## 10. Evaluation und Interpretation

**Kurz erklärt:**
* **`R²` (Bestimmtheitsmaß):** Anteil der erklärten Streuung (`1.0` = perfekt, `0.0` = nur so gut wie der Durchschnitt).
* **`MAE`:** Durchschnittlicher absoluter Fehler in der Originaleinheit (z. B. Euro).
* **`RMSE`:** Wurzel aus dem mittleren quadratischen Fehler (Originaleinheit, bestraft große Ausreißer stärker als MAE).

```python
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, root_mean_squared_error

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)

print(f"Test R²: {r2:.4f} | MAE: {mae:.2f} | MSE: {mse:.2f} | RMSE: {rmse:.2f}")

# Overfitting-Check (Train vs. Test)
print("Train R²:", round(r2_score(y_train, model.predict(X_train)), 4))

# Adjusted R² (berücksichtigt Anzahl der Features k)
n, k = X_test.shape
if n > k + 1:
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    print("Adjusted R²:", round(adj_r2, 4))
```

---

## 11. Einzelne Prognose für neue Daten

**Kurz erklärt:** Neue Daten brauchen **exakt dieselben Spalten und dieselbe Reihenfolge** wie `X` beim Training.

```python
# Leere Zeile mit 0en und exakt den Spalten aus X anlegen
neues_phone = pd.DataFrame(0, index=[0], columns=X.columns)

neues_phone["Storage_GB"] = 256
neues_phone["RAM_GB"] = 8
neues_phone["Battery_mAh"] = 4500
neues_phone["Age_Months"] = 2

# Dummy-Spalte aktivieren (falls drop_first=True und Referenzkategorie gewählt -> alles auf 0 lassen)
if "Brand_Samsung" in neues_phone.columns:
    neues_phone["Brand_Samsung"] = 1

print("Prognose:", round(model.predict(neues_phone)[0], 2))
```

---

## 12. Komplettbeispiel 1: Smartphones

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

# 1. Laden & Überblick
df = pd.read_csv("smartphones_sales.csv")
print(df.head())
print(df.isnull().sum())

# 2. Kennzahlen
print("Max Preis:", df["Price_EUR"].max())
print("Ø Akku:", df["Battery_mAh"].mean())

# 3. Filtern (Apple ODER >= 256 GB) & Gruppieren
df_filtered = df[(df["Brand"] == "Apple") | (df["Storage_GB"] >= 256)]
brand_stats = (
    df_filtered.groupby("Brand", as_index=False)
    .agg(
        avg_price=("Price_EUR", "mean"),
        avg_ram=("RAM_GB", "mean"),
        anzahl=("Phone_ID", "count")
    )
    .sort_values("avg_price", ascending=False)
)
print(brand_stats)

# 4. Visualisierung (ungefiltert)
avg_price = df.groupby("Brand")["Price_EUR"].mean()
plt.figure(figsize=(7, 4))
plt.bar(avg_price.index, avg_price.values)
plt.title("Durchschnittspreis pro Marke")
plt.xlabel("Marke")
plt.ylabel("Preis (EUR)")
plt.tight_layout()
plt.show()

# 5. Regression vorbereiten & trainieren
features = ["Brand", "Storage_GB", "RAM_GB", "Battery_mAh", "Age_Months"]
target = "Price_EUR"
df_model = df.dropna(subset=features + [target]).copy()

X = pd.get_dummies(df_model[features], columns=["Brand"], drop_first=True, dtype=int)
y = df_model[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"R²: {r2_score(y_test, y_pred):.4f} | MAE: {mean_absolute_error(y_test, y_pred):.2f} | RMSE: {root_mean_squared_error(y_test, y_pred):.2f}")

# 6. Einzelprognose
new_phone = pd.DataFrame(0, index=[0], columns=X.columns)
new_phone["Storage_GB"] = 256
new_phone["RAM_GB"] = 8
new_phone["Battery_mAh"] = 4500
new_phone["Age_Months"] = 2
if "Brand_Samsung" in new_phone.columns:
    new_phone["Brand_Samsung"] = 1

print("Prognostizierter Preis:", round(model.predict(new_phone)[0], 2), "EUR")
```

---

## 13. Komplettbeispiel 2: Autos

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

# 1. Beispieldaten erstellen
cars_df = pd.DataFrame({
    "Car_ID": [101, 102, 103, 104, 105, 106, 107, 108],
    "Brand": ["VW", "BMW", "Toyota", "VW", "Audi", "Toyota", "BMW", "Audi"],
    "Mileage_km": [28000, 74000, 12000, 95000, 35000, 52000, 22000, 110000],
    "Horsepower": [150, 245, 122, 115, 190, 140, 280, 177],
    "Price_EUR": [24500, 31000, 22800, 14900, 34200, 19500, 41500, 16800]
})

# 2. Filtern & Gruppieren
filtered_cars = cars_df[(cars_df["Horsepower"] >= 150) | (cars_df["Mileage_km"] < 30000)]
brand_summary = (
    filtered_cars.groupby("Brand", as_index=False)
    .agg(
        avg_price=("Price_EUR", "mean"),
        avg_mileage=("Mileage_km", "mean"),
        anzahl=("Car_ID", "count")
    )
    .sort_values("avg_price", ascending=False)
)
print(brand_summary)

# 3. Regression & Prognose
X = pd.get_dummies(cars_df[["Brand", "Mileage_km", "Horsepower"]], columns=["Brand"], drop_first=True, dtype=int)
y = cars_df["Price_EUR"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
model = LinearRegression().fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"R²: {r2_score(y_test, y_pred):.4f} | MAE: {mean_absolute_error(y_test, y_pred):.2f}")

new_car = pd.DataFrame(0, index=[0], columns=X.columns)
new_car["Mileage_km"] = 30000
new_car["Horsepower"] = 150
if "Brand_VW" in new_car.columns:
    new_car["Brand_VW"] = 1

print("Prognostizierter VW-Preis:", round(model.predict(new_car)[0], 2), "EUR")
```

---

## 14. Komplettbeispiel 3: Iris (alle Varianten)

### 14.1 Pandas & Visualisierung (Standard-Spaltennamen)
*Hinweis: Falls die CSV kleingeschriebene Spalten hat, ersetze `Species` → `species`, `PetalLengthCm` → `petal_length`, `PetalWidthCm` → `petal_width`, `SepalLengthCm` → `sepal_length`.*

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("iris.csv")

# Höchste Blütenblattlänge
print("Max PetalLengthCm:", df["PetalLengthCm"].max())

# Filter (Iris-setosa ODER SepalLengthCm > 6.0) & Gruppierung
df_filtered = df[(df["Species"] == "Iris-setosa") | (df["SepalLengthCm"] > 6.0)]
result = (
    df_filtered.groupby("Species", as_index=False)
    .agg(
        avg_petal_length=("PetalLengthCm", "mean"),
        avg_petal_width=("PetalWidthCm", "mean")
    )
    .sort_values("Species", ascending=True)
)
print(result)

# Liniendiagramm: Durchschnittliche SepalLengthCm pro Species (ungefiltert)
avg_sepal = df.groupby("Species")["SepalLengthCm"].mean()
plt.figure(figsize=(7, 4))
plt.plot(avg_sepal.index, avg_sepal.values, marker="o")
plt.title("Durchschnittliche SepalLengthCm pro Species")
plt.xlabel("Species")
plt.ylabel("SepalLengthCm")
plt.grid(True)
plt.tight_layout()
plt.show()

# Gestapeltes Säulendiagramm: Iris-versicolor & Iris-virginica (Ø PetalLengthCm)
arten = ["Iris-versicolor", "Iris-virginica"]
avg_petal = df[df["Species"].isin(arten)].groupby("Species")["PetalLengthCm"].mean().reindex(arten)

plt.figure(figsize=(6, 5))
plt.bar("Vergleich", avg_petal["Iris-versicolor"], label="Iris-versicolor")
plt.bar("Vergleich", avg_petal["Iris-virginica"], bottom=avg_petal["Iris-versicolor"], label="Iris-virginica")
plt.title("Gestapeltes Säulendiagramm: Ø PetalLengthCm")
plt.ylabel("Durchschnittliche PetalLengthCm")
plt.legend()
plt.tight_layout()
plt.show()
```

### 14.2 Iris-Regression (50/50 Split, random_state=20)
```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("iris_erw.csv")
df_clean = df.dropna(subset=["Species", "PetalWidthCm", "PetalLengthCm"]).copy()

# One-Hot-Encoding (falls Ordinal-Mapping verlangt: df_clean["Species"].map({"Iris-setosa": 1, ...}))
X = pd.get_dummies(df_clean[["Species", "PetalWidthCm"]], columns=["Species"], drop_first=False, dtype=int)
y = df_clean["PetalLengthCm"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=20)

model = LinearRegression().fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"Test R²: {r2_score(y_test, y_pred):.4f} | MAE: {mean_absolute_error(y_test, y_pred):.4f}")

# Prognose: Iris-setosa mit PetalWidthCm = 0.2
new_flower = pd.DataFrame(0, index=[0], columns=X.columns)
new_flower["PetalWidthCm"] = 0.2
if "Species_Iris-setosa" in new_flower.columns:
    new_flower["Species_Iris-setosa"] = 1

print("Prognose PetalLengthCm:", round(model.predict(new_flower)[0], 4))
```

---

## 15. PLF-Übersetzungstabelle & Kurzcheck

| Aufgabe in der PLF | Code-Befehl |
| :--- | :--- |
| Datei laden | `pd.read_csv("datei.csv")` |
| Erste `n` Zeilen / Form / Fehlende Werte | `df.head(n)` / `df.shape` / `df.isnull().sum()` |
| Min / Max / Durchschnitt / Median | `.min()` / `.max()` / `.mean()` / `.median()` |
| Zeilen filtern (UND / ODER / Liste) | `(Bed1) & (Bed2)` / `(Bed1) \| (Bed2)` / `.isin([...])` |
| Kennzahlen pro Kategorie & Sortieren | `df.groupby("Kat", as_index=False).agg(...).sort_values(...)` |
| Fehlende Zeilen löschen / auffüllen | `dropna(subset=[...])` / `fillna(median)` |
| Textkategorien in Zahlen umwandeln | `pd.get_dummies(df, columns=["Kat"], dtype=int)` |
| Train-Test-Split | `train_test_split(X, y, test_size=0.25, random_state=42)` |
| Modell trainieren & vorhersagen | `model = LinearRegression().fit(X_train, y_train)` / `model.predict(X_test)` |
| Modellgüte & Fehler | `r2_score(y_test, y_pred)` / `mean_absolute_error(...)` / `root_mean_squared_error(...)` |

**Prüfungs-Check vor Abgabe:**
- [ ] **Immer** auf dem gefilterten DataFrame gruppieren (nicht versehentlich wieder `df` nehmen).
- [ ] Bei `&` und `|` jede Bedingung in Klammern setzen.
- [ ] Imputer & Scaler nur auf `X_train` fitten (`fit_transform`), auf `X_test` nur `transform`.
- [ ] Geforderte Interpretationen (z. B. `R²`, `RMSE`, Koeffizienten) direkt als `# Kommentar` in den Code schreiben.
- [ ] Vor Abgabe einmal komplett von oben bis unten ausführen (`Run All`).
