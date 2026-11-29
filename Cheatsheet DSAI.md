# DSAI PLF Cheat Sheet – Sortiert nach Workflow

Dieses Cheat Sheet folgt exakt dem typischen Ablauf einer Data-Science-Aufgabe und PLF:
1. **Daten laden & erster Überblick**
2. **Pandas (Kennzahlen `min`/`max`/`mean`/`median`, Filtern, Gruppieren & Säubern)**
3. **Matplotlib & Seaborn (Visualisierung)**
4. **Preprocessing (Encoding, Scaling & Missing Values)**
5. **Lineare Regression & Evaluation (Prognose & Metriken)**
6. **Komplette Beispiele & Probe-PLFs (Autos, Smartphones & alle Iris-Konstellationen)**

---

## 1. Daten laden & erster Überblick

**Kurz erklärt:** Als Erstes liest du die CSV-Datei in ein Pandas-`DataFrame` ein und prüfst, wie die Tabelle aufgebaut ist (Spaltennamen, Datentypen, fehlende Werte). Falls eine CSV-Datei Semikolons statt Kommas verwendet, ergänzt du `sep=";"`.

```python
import pandas as pd

# 1. CSV-Datei laden
df = pd.read_csv("smartphones_sales.csv")  # falls nötig: sep=";"

# 2. Struktur & erste Zeilen prüfen
print("Erste 5 Zeilen:\n", df.head(5))
print("\nLetzte 5 Zeilen:\n", df.tail(5))
print("\nZeilen & Spalten (shape):", df.shape)
print("\nSpaltennamen:", df.columns.tolist())
print("\nDatentypen:\n", df.dtypes)

# 3. Zusammenfassung & fehlende Werte (NaN)
print("\nInfo:")
df.info()
print("\nStatistische Übersicht:\n", df.describe())
print("\nFehlende Werte pro Spalte:\n", df.isnull().sum())
```

---

## 2. Pandas – Kennzahlen, Filtern, Gruppieren & Säubern

**Kurz erklärt:**
* **Sinnvolle Kennzahlen:** `min()`, `max()`, `mean()` (Durchschnitt), `median()` (Mittelwert der sortierten Daten, robust gegen Ausreißer), `std()` (Streuung) und `count()` (Anzahl). Achte darauf, dass Kennzahl und Spalte fachlich zusammenpassen (z. B. `max()` beim Preis oder `min()` beim Alter, aber nicht `sum()` bei IDs).
* **Filtern:** Mehrere Bedingungen verknüpfst du mit `&` (UND) oder `|` (ODER). Jede Einzelbedingung muss in runden Klammern `(...)` stehen!
* **Gruppieren:** Mit `.groupby(..., as_index=False).agg(...)` berechnest du mehrere Kennzahlen pro Gruppe auf einmal.

```python
import pandas as pd

df = pd.read_csv("smartphones_sales.csv")

# --- A) Sinnvolle Kennzahlen (min, max, mean, median, std, count) ---
min_price = df["Price_EUR"].min()          # günstigstes Smartphone (€)
max_price = df["Price_EUR"].max()          # teuerstes Smartphone (€)
avg_price = df["Price_EUR"].mean()         # Durchschnittspreis (€)
med_price = df["Price_EUR"].median()       # Median-Preis (€)
std_price = df["Price_EUR"].std()          # Streuung der Preise (€)

min_battery = df["Battery_mAh"].min()      # kleinster Akku (mAh)
max_battery = df["Battery_mAh"].max()      # größter Akku (mAh)
avg_battery = df["Battery_mAh"].mean()     # durchschnittliche Akkukapazität (mAh)

youngest_age = df["Age_Months"].min()      # neuestes Gerät (in Monaten)
oldest_age = df["Age_Months"].max()        # ältestes Gerät (in Monaten)
total_devices = df["Phone_ID"].count()     # Anzahl gültiger Einträge

print(f"Preis: Min={min_price}, Max={max_price}, Ø={avg_price:.2f}, Median={med_price:.2f}")
print(f"Akku:  Min={min_battery}, Max={max_battery}, Ø={avg_battery:.1f}")
print(f"Alter: Min={youngest_age} Mon., Max={oldest_age} Mon. | Anzahl={total_devices}")

# Häufigkeiten & Korrelationen
print("\nAnzahl pro Marke:\n", df["Brand"].value_counts(dropna=False))
print("\nKorrelationen:\n", df.corr(numeric_only=True))

# --- B) Spalten auswählen & entfernen ---
s = df["Brand"]                                  # Series (1 Spalte)
sub_df = df[["Brand", "Price_EUR"]]              # DataFrame (mehrere Spalten)
ohne_id = df.drop(columns=["Phone_ID"])          # Spalte entfernen

# --- C) Filtern (& = UND, | = ODER, .isin(), .query()) ---
f_und = df[(df["Brand"] == "Apple") & (df["Storage_GB"] >= 256)]
f_oder = df[(df["Brand"] == "Apple") | (df["Storage_GB"] >= 256)]
f_isin = df[df["Brand"].isin(["Samsung", "Xiaomi"])]
f_query = df.query("Price_EUR > 900 and Age_Months <= 6")

# --- D) Gruppieren & Sortieren ---
brand_stats = (
    df.groupby("Brand", as_index=False)
    .agg(
        min_price=("Price_EUR", "min"),
        avg_price=("Price_EUR", "mean"),
        med_price=("Price_EUR", "median"),
        max_price=("Price_EUR", "max"),
        avg_battery=("Battery_mAh", "mean"),
        anzahl_geraete=("Phone_ID", "count"),
    )
    .sort_values("avg_price", ascending=False)
)
print("\nKennzahlen pro Marke:\n", brand_stats)

# --- E) Fehlende Werte (NaN) bereinigen ---
df_drop = df.dropna()  # Zeilen mit NaN entfernen

df_clean = df.copy()
for col in ["Storage_GB", "RAM_GB", "Battery_mAh", "Screen_Inch", "Age_Months", "Price_EUR"]:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
df_clean["Brand"] = df_clean["Brand"].fillna(df_clean["Brand"].mode()[0])
```

---

## 3. Matplotlib & Seaborn – Visualisierung

**Kurz erklärt:**
* **Matplotlib (`plt`):** Ideal für Liniendiagramme, Säulendiagramme und gestapelte Säulendiagramme (`bottom=...`). Mit `.reindex([...])` stellst du sicher, dass die Gruppen beim Stapeln in der gewünschten Reihenfolge vorliegen.
* **Seaborn (`sns`):** Macht statistische Diagramme wie Scatterplots mit Farbgruppen (`hue`), Boxplots (für Ausreißer) und Korrelations-Heatmaps besonders übersichtlich.

```python
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("smartphones_sales.csv").dropna(subset=["Brand", "Price_EUR", "Battery_mAh", "Storage_GB"])
sns.set_style("whitegrid")

# 1. Liniendiagramm (Matplotlib)
avg_price_age = df.groupby("Age_Months")["Price_EUR"].mean()
plt.figure(figsize=(7, 4))
plt.plot(avg_price_age.index, avg_price_age.values, marker="o")
plt.title("Durchschnittspreis nach Alter in Monaten")
plt.xlabel("Alter (Monate)")
plt.ylabel("Durchschnittspreis (EUR)")
plt.grid(True)
plt.tight_layout()
plt.show()

# 2. Säulendiagramm / Barplot (Matplotlib)
avg_price_brand = df.groupby("Brand")["Price_EUR"].mean().sort_values(ascending=False)
plt.figure(figsize=(7, 4))
plt.bar(avg_price_brand.index, avg_price_brand.values)
plt.title("Durchschnittlicher Verkaufspreis pro Marke")
plt.xlabel("Brand")
plt.ylabel("Durchschnittlicher Price_EUR")
plt.tight_layout()
plt.show()

# 3. Gestapeltes Säulendiagramm (Stacked Bar)
marken = ["Samsung", "Xiaomi"]
avg_bat = df[df["Brand"].isin(marken)].groupby("Brand")["Battery_mAh"].mean().reindex(marken)

plt.figure(figsize=(6, 5))
plt.bar("Samsung & Xiaomi", avg_bat["Samsung"], label="Samsung")
plt.bar(
    "Samsung & Xiaomi",
    avg_bat["Xiaomi"],
    bottom=avg_bat["Samsung"],  # stapelt den zweiten Balken auf den ersten
    label="Xiaomi",
)
plt.title("Gestapeltes Säulendiagramm: Ø Battery_mAh")
plt.ylabel("Durchschnittliche Battery_mAh")
plt.legend()
plt.tight_layout()
plt.show()

# 4. Scatterplot (Punktewolke mit Farbtrennung nach Kategorie)
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="Storage_GB", y="Price_EUR", hue="Brand")
plt.title("Storage_GB vs. Price_EUR nach Brand")
plt.xlabel("Storage_GB")
plt.ylabel("Price_EUR")
plt.tight_layout()
plt.show()

# 5. Boxplot (Median, Quartile, Ausreißer)
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="Brand", y="Price_EUR")
plt.title("Preisverteilung & Ausreißer nach Marke")
plt.tight_layout()
plt.show()

# 6. Korrelations-Heatmap
plt.figure(figsize=(7, 5))
corr = df[["Storage_GB", "RAM_GB", "Battery_mAh", "Age_Months", "Price_EUR"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Korrelationsmatrix")
plt.tight_layout()
plt.show()
```

---

## 4. Preprocessing – Encoding, Scaling & Missing Values

**Kurz erklärt:**
* **Encoding (Text zu Zahlen):** Machine-Learning-Modelle können nur mit Zahlen rechnen.
  * **Nominal (keine Rangfolge, z. B. `Brand`, `Species`):** One-Hot-Encoding mit `pd.get_dummies(..., columns=[...], dtype=int)`.
  * **Ordinal (feste Rangfolge, z. B. `Low < Medium < High`):** Mapping-Dictionary mit `.map({...})`.
* **Imputation & Scaling (ohne Data Leakage):** `SimpleImputer`, `StandardScaler`, `MinMaxScaler` oder `QuantileTransformer` dürfen immer **erst nach `train_test_split`** und **nur auf `X_train`** mit `.fit_transform()` angepasst werden. Auf `X_test` wird ausschließlich `.transform()` aufgerufen!

```python
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, StandardScaler

# 1. ENCODING
# A) Nominal (keine natürliche Reihenfolge -> One-Hot-Encoding)
df_ohe = pd.get_dummies(df, columns=["Brand"], drop_first=False, dtype=int)

# B) Ordinal (mit natürlicher Reihenfolge -> Mapping)
size_map = {"Small": 1, "Medium": 2, "Large": 3}
# df["Size_num"] = df["Size"].map(size_map)

# 2. TRAIN-TEST-SPLIT (vor Imputation & Scaling!)
X = df_ohe[["Storage_GB", "RAM_GB", "Battery_mAh", "Age_Months"]]
y = df_ohe["Price_EUR"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 3. IMPUTATION (fehlende Werte auffüllen – nur auf X_train fitten!)
imputer = SimpleImputer(strategy="median")  # Optionen: 'mean', 'median', 'most_frequent'
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)

# 4. SCALING (Zahlen auf einheitlichen Maßstab bringen – nur auf X_train fitten!)
# StandardScaler: Mittelwert = 0, Standardabweichung = 1
scaler = StandardScaler()
scaler.set_output(transform="pandas")
X_train_std = scaler.fit_transform(X_train_imp)
X_test_std = scaler.transform(X_test_imp)

# Alternative Scaler:
# mm_scaler = MinMaxScaler()               # skaliert auf [0, 1]
# qt_scaler = QuantileTransformer(...)     # robust gegenüber Ausreißern
```

---

## 5. Lineare Regression & Evaluation (Prognose & Metriken)

**Kurz erklärt:**
* **Modell:** `LinearRegression()` sucht eine Gerade/Hyperebene, die den Abstand zwischen echten Werten (`y`) und Vorhersagen (`y_pred`) minimiert.
* **Koeffizienten (`model.coef_`):** Zeigen, um wie viel sich `y` verändert, wenn das jeweilige Feature um `1` steigt (alle anderen Features bleiben gleich). Ein negativer Koeffizient bedeutet: steigt das Feature, sinkt die Zielgröße.
* **Metriken:**
  * **$R^2$ (Bestimmtheitsmaß):** Anteil der erklärten Streuung (`1.0` = perfekt, `0.0` = so gut wie der Mittelwert).
  * **MAE:** Durchschnittlicher absoluter Fehler in der Original-Einheit.
  * **MSE:** Durchschnittlicher quadratischer Fehler (bestraft große Fehler stark).
  * **RMSE:** Wurzel aus MSE, wieder in der Original-Einheit (reagiert stärker auf Ausreißer als MAE).
* **Einzelprognose:** Die neue Zeile für `.predict(...)` muss exakt dieselben Spalten in derselben Reihenfolge wie `X` besitzen!

```python
import matplotlib.pyplot as plt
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

# 1. Daten vorbereiten (NaNs entfernen & kategoriale Spalten enkodieren)
features = ["Brand", "Storage_GB", "RAM_GB", "Battery_mAh", "Age_Months"]
target = "Price_EUR"
df_clean = df.dropna(subset=features + [target]).copy()

X = pd.get_dummies(df_clean[features], columns=["Brand"], drop_first=False, dtype=int)
y = df_clean[target]

# 2. Train-Test-Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 3. Modell trainieren & Vorhersagen berechnen
model = LinearRegression()
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# 4. Metriken berechnen
r2_test = r2_score(y_test, y_test_pred)
mae_test = mean_absolute_error(y_test, y_test_pred)
mse_test = mean_squared_error(y_test, y_test_pred)
rmse_test = root_mean_squared_error(y_test, y_test_pred)

n_test, k = X_test.shape
adj_r2_test = 1 - (1 - r2_test) * (n_test - 1) / (n_test - k - 1)

print(f"Train R²: {r2_score(y_train, y_train_pred):.4f} | Test R²: {r2_test:.4f} | Adj R²: {adj_r2_test:.4f}")
print(f"Test MAE: {mae_test:.2f} | MSE: {mse_test:.2f} | RMSE: {rmse_test:.2f}")

print("\nIntercept (Achsenabschnitt):", round(model.intercept_, 4))
print("Koeffizienten:")
for col, coef in zip(X.columns, model.coef_):
    print(f"  {col}: {coef:.4f}")

# 5. Einzelprognose für neuen Datensatz (exakt gleiche Spalten wie X!)
neu = pd.DataFrame(0, index=[0], columns=X.columns)
neu["Storage_GB"] = 256
neu["RAM_GB"] = 8
neu["Battery_mAh"] = 4500
neu["Age_Months"] = 2
if "Brand_Samsung" in neu.columns:
    neu["Brand_Samsung"] = 1

print("Prognostizierter Wert:", round(model.predict(neu)[0], 2))

# 6. Residual Plot (sollte zufällig um 0 streuen)
residuals = y_test - y_test_pred
plt.figure(figsize=(6, 4))
plt.scatter(y_test_pred, residuals)
plt.axhline(0, color="red", linestyle="--")
plt.title("Residual Plot")
plt.xlabel("Vorhergesagte Werte")
plt.ylabel("Residuen (Ist - Vorhersage)")
plt.tight_layout()
plt.show()
```

---

## 6. Komplette Beispiele & Probe-PLFs

### Beispiel A (2. Komplettbeispiel): Auto-Marktanalyse & Preisprognose (`cars_df`)

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Daten erstellen / laden
cars_df = pd.DataFrame({
    "Car_ID": [101, 102, 103, 104, 105, 106, 107, 108],
    "Brand": ["VW", "BMW", "Toyota", "VW", "Audi", "Toyota", "BMW", "Audi"],
    "Year": [2021, 2019, 2023, 2018, 2022, 2020, 2022, 2017],
    "Mileage_km": [28000, 74000, 12000, 95000, 35000, 52000, 22000, 110000],
    "Horsepower": [150, 245, 122, 115, 190, 140, 280, 177],
    "Price_EUR": [24500, 31000, 22800, 14900, 34200, 19500, 41500, 16800],
})

# 2. Sinnvolle Kennzahlen berechnen
min_mileage = cars_df["Mileage_km"].min()        # niedrigster Kilometerstand
max_mileage = cars_df["Mileage_km"].max()        # höchster Kilometerstand
avg_hp = cars_df["Horsepower"].mean()            # durchschnittliche Leistung (PS)
med_car_price = cars_df["Price_EUR"].median()    # Median-Preis (€)
total_cars = cars_df["Car_ID"].count()           # Gesamtanzahl Fahrzeuge

print(f"Kilometerstand: Min={min_mileage} km, Max={max_mileage} km")
print(f"Ø Leistung: {avg_hp:.1f} PS | Median-Preis: {med_car_price:.0f} € | Anzahl: {total_cars}")

# 3. Filtern & Gruppieren: Autos mit >= 150 PS ODER < 30.000 km
filtered_cars = cars_df[(cars_df["Horsepower"] >= 150) | (cars_df["Mileage_km"] < 30000)]

cars_summary = (
    filtered_cars.groupby("Brand", as_index=False)
    .agg(
        min_preis=("Price_EUR", "min"),
        avg_preis=("Price_EUR", "mean"),
        max_preis=("Price_EUR", "max"),
        avg_km=("Mileage_km", "mean"),
        anzahl=("Car_ID", "count"),
    )
    .sort_values("avg_preis", ascending=False)
)
print("\nGefilterte Auto-Auswertung nach Marke:\n", cars_summary)

# 4. Lineare Regression: Preis anhand von Brand, Mileage_km und Horsepower vorhersagen
X_cars = pd.get_dummies(
    cars_df[["Brand", "Mileage_km", "Horsepower"]],
    columns=["Brand"],
    drop_first=False,
    dtype=int,
)
y_cars = cars_df["Price_EUR"]

X_tr, X_te, y_tr, y_te = train_test_split(X_cars, y_cars, test_size=0.25, random_state=42)

car_model = LinearRegression()
car_model.fit(X_tr, y_tr)

y_te_pred = car_model.predict(X_te)
print(f"\nAuto-Modell R²:   {r2_score(y_te, y_te_pred):.4f}")
print(f"Auto-Modell MAE:  {mean_absolute_error(y_te, y_te_pred):.2f} €")
print(f"Auto-Modell RMSE: {root_mean_squared_error(y_te, y_te_pred):.2f} €")

# 5. Einzelprognose: VW, 30.000 km, 150 PS
neues_auto = pd.DataFrame(0, index=[0], columns=X_cars.columns)
neues_auto["Mileage_km"] = 30000
neues_auto["Horsepower"] = 150
if "Brand_VW" in neues_auto.columns:
    neues_auto["Brand_VW"] = 1

print("Prognostizierter Preis (VW, 30.000 km, 150 PS):", round(car_model.predict(neues_auto)[0], 2), "€")
```

---

### Beispiel B (Probe-PLF 1): Smartphones (`smartphones_sales.csv`)

```python
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

# ==========================================
# 1. PANDAS-AUFGABE
# ==========================================
df = pd.read_csv("smartphones_sales.csv")

print("Erste 5 Zeilen:\n", df.head(5))
print("\nFehlende Werte (NaN) pro Spalte:\n", df.isnull().sum())

max_price = df["Price_EUR"].max()
avg_battery = df["Battery_mAh"].mean()
print(f"\nHöchster Verkaufspreis (Price_EUR): {max_price:.2f} EUR")
print(f"Durchschnittliche Akkukapazität (Battery_mAh): {avg_battery:.2f} mAh")

df_filtered = df[(df["Brand"] == "Apple") | (df["Storage_GB"] >= 256)]

grp = (
    df_filtered.groupby("Brand", as_index=False)
    .agg(
        avg_price=("Price_EUR", "mean"),
        avg_ram=("RAM_GB", "mean"),
        anzahl_smartphones=("Phone_ID", "count"),
    )
    .sort_values("avg_price", ascending=False)
)
print("\nGefilterte Auswertung pro Brand:\n", grp)

# ==========================================
# 2. VISUALISIERUNGSAUFGABE (ungefiltert)
# ==========================================
sns.set_style("whitegrid")

# 2.1 Barplot: Durchschnittlicher Preis pro Brand
avg_price_by_brand = df.groupby("Brand")["Price_EUR"].mean()
plt.figure(figsize=(7, 4))
plt.bar(avg_price_by_brand.index, avg_price_by_brand.values)
plt.title("Durchschnittlicher Verkaufspreis pro Brand")
plt.xlabel("Brand")
plt.ylabel("Durchschnittlicher Price_EUR")
plt.tight_layout()
plt.show()

# 2.2 Gestapeltes Säulendiagramm: Samsung & Xiaomi (Ø Battery_mAh)
marken = ["Samsung", "Xiaomi"]
avg_bat_two = df[df["Brand"].isin(marken)].groupby("Brand")["Battery_mAh"].mean().reindex(marken)

plt.figure(figsize=(6, 5))
plt.bar("Samsung & Xiaomi", avg_bat_two["Samsung"], label="Samsung")
plt.bar(
    "Samsung & Xiaomi",
    avg_bat_two["Xiaomi"],
    bottom=avg_bat_two["Samsung"],
    label="Xiaomi",
)
plt.title("Gestapeltes Säulendiagramm: Ø Battery_mAh")
plt.ylabel("Durchschnittliche Battery_mAh")
plt.legend()
plt.tight_layout()
plt.show()

# 2.3 Scatterplot: Storage_GB vs. Price_EUR nach Brand
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="Storage_GB", y="Price_EUR", hue="Brand")
plt.title("Storage_GB vs. Price_EUR nach Brand")
plt.xlabel("Storage_GB")
plt.ylabel("Price_EUR")
plt.tight_layout()
plt.show()

# ==========================================
# 3. PROGNOSEAUFGABE: VERKAUFSPREIS (Price_EUR)
# ==========================================
features = ["Brand", "Storage_GB", "RAM_GB", "Battery_mAh", "Age_Months"]
target = "Price_EUR"

print("\nDatentypen:\n", df[features + [target]].dtypes)
df_clean = df.dropna(subset=features + [target]).copy()

X = pd.get_dummies(df_clean[features], columns=["Brand"], drop_first=False, dtype=int)
y = df_clean[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_test_pred = model.predict(X_test)
print(f"\nTest R²:   {r2_score(y_test, y_test_pred):.4f}")
print(f"Test MAE:  {mean_absolute_error(y_test, y_test_pred):.2f} EUR")
print(f"Test RMSE: {root_mean_squared_error(y_test, y_test_pred):.2f} EUR")

for col, coef in zip(X.columns, model.coef_):
    print(f"  {col}: {coef:.4f}")

# Interpretation als Kommentar im Code:
# - Modellgüte (R² & RMSE): Mit R² ≈ 0.94 erklärt das Modell ca. 94 % der Preisstreuung auf
#   den Testdaten. Der RMSE von ca. 44 EUR (MAE ca. 36 EUR) ist im Verhältnis zu Smartphone-Preisen
#   von mehreren hundert Euro ein sehr guter Wert.
# - Einfluss von Age_Months: Der Koeffizient von Age_Months ist negativ (ca. -7.32 EUR pro Monat).
#   Das bedeutet: Mit jedem zusätzlichen Monat Alter sinkt der prognostizierte Verkaufspreis
#   durchschnittlich um rund 7,32 EUR (Wertverlust bei konstant gehaltenen übrigen Merkmalen).

# Einzelprognose: 2 Monate altes Samsung-Smartphone, 256 GB, 8 GB RAM, 4500 mAh
neues_phone = pd.DataFrame(0, index=[0], columns=X.columns)
neues_phone["Storage_GB"] = 256
neues_phone["RAM_GB"] = 8
neues_phone["Battery_mAh"] = 4500
neues_phone["Age_Months"] = 2
if "Brand_Samsung" in neues_phone.columns:
    neues_phone["Brand_Samsung"] = 1

print(f"\nPrognostizierter Preis: {model.predict(neues_phone)[0]:.2f} EUR")
```

---

### Beispiel C (Probe-PLF 2): Alle Iris-Konstellationen (`iris.csv` & `iris_erw.csv`)

#### Konstellation 1: Pandas-Aufgabe (Standard-Spaltennamen `Species`, `PetalLengthCm`, `PetalWidthCm`)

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

#### Konstellation 2: Pandas-Aufgabe (Kleinschreibung: `species`, `petal_length`, `petal_width`, `sepal_length`)

```python
import pandas as pd

df = pd.read_csv("iris.csv")
print("Höchste Blütenblattlänge:", df["petal_length"].max())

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

#### Konstellation 3: Visualisierung (Liniendiagramm + gestapeltes Säulendiagramm)

```python
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("iris.csv")

# 1. Liniendiagramm: Ø SepalLengthCm pro Species (ungefiltert)
avg_sepal = df.groupby("Species")["SepalLengthCm"].mean()
plt.figure(figsize=(7, 4))
plt.plot(avg_sepal.index, avg_sepal.values, marker="o")
plt.title("Durchschnittliche SepalLengthCm pro Species")
plt.xlabel("Species")
plt.ylabel("Durchschnittliche SepalLengthCm")
plt.grid(True)
plt.tight_layout()
plt.show()

# 2. Gestapeltes Säulendiagramm für Iris-versicolor & Iris-virginica (Ø PetalLengthCm)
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

#### Konstellation 4: Prognose `PetalLengthCm` (One-Hot `drop_first=False`, 50/50 Split, `random_state=20`)

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

df_erw = pd.read_csv("iris_erw.csv")
print("Fehlende Werte:\n", df_erw[["Species", "PetalWidthCm", "PetalLengthCm"]].isnull().sum())

df_clean = df_erw.dropna(subset=["Species", "PetalWidthCm", "PetalLengthCm"]).copy()

X = pd.get_dummies(df_clean[["Species", "PetalWidthCm"]], columns=["Species"], drop_first=False, dtype=int)
y = df_clean["PetalLengthCm"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=20)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"R² auf Testdaten: {r2_score(y_test, y_pred):.4f}")

# Begründung als Kommentar im Code:
# Ja, ein R²-Wert von ca. 0.94–0.95 auf den Testdaten ist sehr gut: Rund 94–95 % der Streuung
# von PetalLengthCm werden durch Species und PetalWidthCm erklärt. Da der Datensatz klein ist
# und 50 % Testdaten verwendet werden, kann R² bei anderen random_state-Werten leicht schwanken.

neue_blume = pd.DataFrame(0, index=[0], columns=X.columns)
neue_blume["PetalWidthCm"] = 0.2
if "Species_Iris-setosa" in neue_blume.columns:
    neue_blume["Species_Iris-setosa"] = 1

print(f"Prognose (Iris-setosa, PetalWidthCm=0.2): {model.predict(neue_blume)[0]:.4f}")
```

#### Konstellation 5: Prognose `PetalLengthCm` (`drop_first=True` & Ordinal-Variante)

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

df_erw = pd.read_csv("iris_erw.csv").dropna(subset=["Species", "PetalWidthCm", "PetalLengthCm"]).copy()

# Variante 1: One-Hot mit drop_first=True (Iris-setosa ist Referenzkategorie = alle Dummy-Spalten 0)
X_ohe = pd.get_dummies(df_erw[["Species", "PetalWidthCm"]], columns=["Species"], drop_first=True, dtype=int)
y = df_erw["PetalLengthCm"]

X_tr, X_te, y_tr, y_te = train_test_split(X_ohe, y, test_size=0.5, random_state=20)
m1 = LinearRegression().fit(X_tr, y_tr)
print("R² (drop_first=True):", round(r2_score(y_te, m1.predict(X_te)), 4))

blume_ref = pd.DataFrame(0, index=[0], columns=X_ohe.columns)
blume_ref["PetalWidthCm"] = 0.2
print("Prognose (drop_first=True):", round(m1.predict(blume_ref)[0], 4))

# Variante 2: Ordinales Mapping (nur falls ausdrücklich verlangt)
species_map = {"Iris-setosa": 1, "Iris-versicolor": 2, "Iris-virginica": 3}
df_erw["Species_code"] = df_erw["Species"].map(species_map)
X_ord = df_erw[["Species_code", "PetalWidthCm"]]

X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X_ord, y, test_size=0.5, random_state=20)
m2 = LinearRegression().fit(X_tr2, y_tr2)
print("R² (Ordinal):", round(r2_score(y_te2, m2.predict(X_te2)), 4))
```
