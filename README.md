[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1RKp5bA-wdBolzYfxIgpxYrDFeZ-iEAHG)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://flightdelayml.streamlit.app/)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?logo=streamlit&logoColor=white)

# ✈️ US Hub Flight Delay & Slow-Block Risk Predictor

An end-to-end machine learning pipeline that ingests multi-source aviation, meteorological, and airport infrastructure data across **12 major US airport hubs** to predict pre-flight delay and slow-block disruption risk in real time.

🔗 **Live Interactive Web App:** [https://flightdelayml.streamlit.app/](https://flightdelayml.streamlit.app/)  
📓 **One-Click Colab Notebook:** [Open in Google Colab](https://colab.research.google.com/drive/1RKp5bA-wdBolzYfxIgpxYrDFeZ-iEAHG)  
📄 **Technical Report:** [`reports/technical_report.md`](reports/technical_report.md)

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [System Architecture](#-system-architecture)
- [Data Sources & Schema](#-data-sources--schema)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Modeling Pipeline & Benchmarks](#-modeling-pipeline--benchmarks)
- [Threshold Calibration](#-threshold-calibration)
- [Interactive Web Application](#-interactive-web-application)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Deployment Notes & Troubleshooting](#-deployment-notes--troubleshooting)
- [Limitations & Roadmap](#-limitations--roadmap)
- [Authors](#-authors)

---

## 📌 Project Overview

Flight delays propagate quickly through busy hub networks, disrupting gate assignments, schedules, and passenger connections. Rather than training on a static pre-cleaned CSV, this project implements a reproducible end-to-end engineering workflow from raw web ingestion to live deployment:

- **Problem Formulation:** Binary classification (`is_delayed` ∈ `{0, 1}`) predicting whether a flight experiences a disruption before takeoff.
- **Disruption Target (`is_delayed = 1`):** Flags both **reported disruptions** and **slow-block flights** taking at least **12 minutes** longer than the normal (median) duration for their route.
- **Class Imbalance:** Out of **4,350** unique flights, **582 (13.4%)** meet the disruption criteria and **3,768 (86.6%)** are on time.

### Pipeline Stages

1. **Multi-Source Data Ingestion (`scripts/collect_data.py`):** Automated, deduplicated collection across FlightAware, NOAA Aviation Weather (METAR), and Wikipedia into `data/raw/`.
2. **Weather Alignment, Feature Engineering & EDA (`notebooks/01_scraping_and_eda.ipynb`):** Joins each flight with its matched hourly METAR observation, computes thermodynamic dewpoint spread (`temp_c - dewpoint_c`), tags peak local hours and international routes, and outputs `data/processed/master_flight_dataset.csv`.
3. **Model Benchmarking & Calibration (`notebooks/02_model_training_and_evaluation.ipynb`):** Compares five classifier families inside a leak-free `scikit-learn` pipeline using 5-fold stratified cross-validation, selects the top model, calibrates the alert probability threshold, and serializes the bundle to `models/best_flight_delay_model.joblib`.
4. **Cloud Deployment (`app.py`):** Serves real-time risk predictions and hub metadata through an interactive Streamlit interface.

---

## 🏗️ System Architecture

```text
┌───────────────────────────┐   ┌────────────────────────────┐   ┌───────────────────────────┐
│        FlightAware        │   │  NOAA Aviation Weather     │   │         Wikipedia         │
│  Live Boards (12 US Hubs) │   │   Hourly METAR Reports     │   │ Elevation & Runway Specs  │
└─────────────┬─────────────┘   └─────────────┬──────────────┘   └─────────────┬─────────────┘
              │                               │                                │
              └───────────────────────────────┼────────────────────────────────┘
                                              ▼
                               scripts/collect_data.py
                              (Deduplicated Ingestion)
                                              ▼
                 data/raw/{raw_flights, raw_weather, raw_airports}.csv
                                              ▼
                         notebooks/01_scraping_and_eda.ipynb
                   (Hourly Join • Feature Engineering • EDA)
                                              ▼
                      data/processed/master_flight_dataset.csv
                         (4,350 rows × 16 columns)
                                              ▼
                  notebooks/02_model_training_and_evaluation.ipynb
           (ColumnTransformer → 172 features • 5-Fold Stratified CV • Tuning)
                                              ▼
                     models/best_flight_delay_model.joblib
                   (Pipeline + airports_ref + 0.5711 Threshold)
                                              ▼
                          app.py (Streamlit Cloud)
                       [https://flightdelayml.streamlit.app/](https://flightdelayml.streamlit.app/)
```

---

## 🗂️ Data Sources & Schema

### Covered Hubs (12 Major US Airports)

`ATL` · `BOS` · `CLT` · `DEN` · `DFW` · `EWR` · `JFK` · `LAX` · `MIA` · `ORD` · `SEA` · `SFO`

### Public Sources

| Source | Raw Output | Information Collected |
| :--- | :--- | :--- |
| **FlightAware** | `data/raw/raw_flights.csv` | Airline ICAO prefix, aircraft type, board category (`Arrivals`, `Departures`, `En Route/Scheduled`, `Scheduled Departures`), local times, and status |
| **NOAA Aviation Weather (METAR)** | `data/raw/raw_weather.csv` | **589** matched hourly surface observations: sustained wind, wind gusts, temperature, dewpoint, and active precipitation (`RA`/`SN`/`TS`) |
| **Wikipedia** | `data/raw/raw_airports.csv` | Physical hub specifications: field elevation (ft) and runway count |

### Dataset Summary

- **Total Unique Flights:** `4,350` deduplicated records
- **Matched Hourly METAR Reports:** `589`
- **Target Split:** `582` disrupted (`13.4%`) / `3,768` on-time (`86.6%`)
- **Columns:** `16` total (`15` input features + `1` binary target)

### Feature Schema (`master_flight_dataset.csv`)

| Column | Type | Role | Description |
| :--- | :--- | :--- | :--- |
| `hub_iata` | Categorical | Input | US hub airport IATA code (12 hubs) |
| `airline_code` | Categorical | Input | Airline ICAO prefix (e.g., `AAL`, `DAL`, `UAL`, `SWA`, `JBU`, `OTHER`) |
| `aircraft_type` | Categorical | Input | ICAO aircraft type designator (e.g., `A21N`, `B738`, `CRJ9`, `E75L`, `BCS3`) |
| `board_type` | Categorical | Input | Flight board category (`Arrivals`, `Departures`, `En Route/Scheduled`, `Scheduled Departures`) |
| `dep_hour_local` | Numeric | Input | Local departure/scheduled hour (`0`–`23`) |
| `is_peak_hour` | Binary | Input | `1` if `14 <= dep_hour_local <= 21` (`14:00–21:59` local time), else `0` |
| `is_international` | Binary | Input | `1` for international routes (4-letter ICAO indicator), else `0` |
| `wind_kt` | Numeric | Input | Sustained surface wind speed in knots |
| `gust_kt` | Numeric | Input | Peak wind gust speed in knots |
| `temp_c` | Numeric | Input | Surface air temperature (°C) |
| `dewpoint_c` | Numeric | Input | Surface dewpoint temperature (°C) |
| `temp_dew_spread` | Numeric | Input | Engineered moisture gap (`temp_c - dewpoint_c`, °C) |
| `has_precip` | Binary | Input | `1` if METAR flags active precipitation (`RA`/`SN`/`TS`), else `0` |
| `elevation_ft` | Numeric | Input | Hub airport field elevation in feet |
| `runway_count` | Numeric | Input | Scraped airport runway count |
| `is_delayed` | Binary | **Target** | `1` = reported disruption or ≥12 min slow-block flight; `0` = on time |

---

## 📊 Exploratory Data Analysis

Univariate disruption rates highlight how meteorological stress and peak scheduling elevate delay likelihood above the overall dataset baseline:

| Condition | Flights (`n`) | Disruption Rate | Delta vs. Baseline |
| :--- | :---: | :---: | :---: |
| **Overall Dataset Baseline** | 4,350 | **13.4%** | — |
| **Peak Local Hours (`14:00–21:59`)** | 741 | **15.1%** | +1.7 pp |
| **Low Temp–Dewpoint Spread (`≤ 1 °C`)** | 461 | **15.6%** | +2.2 pp |
| **Active Precipitation (METAR `RA`/`SN`/`TS`)** | 314 | **17.5%** | +4.1 pp |

> *Note: Condition subgroups overlap (for example, peak-hour flights can coincide with active precipitation or near-saturated air).*

<!-- Uncomment once committed to reports/figures/:
![Exploratory Data Analysis Summary](reports/figures/eda_summary.png)
-->

---

## 🤖 Modeling Pipeline & Benchmarks

### Leak-Free Preprocessing & Validation

- **Split:** Stratified 80/20 holdout split — **3,480** training records and **870** unseen test records (`116` disruptions / `754` normal flights).
- **Cross-Validation:** 5-fold stratified cross-validation (`is_delayed` strictly separated before transformation).
- **Pipeline (`ColumnTransformer`):**
  - `StandardScaler` fit per fold on the **11** numeric/binary features.
  - `OneHotEncoder` on the **4** categorical features, grouping rare categories appearing **fewer than 3 times**.
  - Transforms the **15** raw input columns into **172** model features.

### Five-Model Comparison

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Avg. Precision (PR-AUC) | F1 @ 0.50 Cutoff | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Random Forest (Selected)** | **0.6928** | **0.6985** | **0.2578** | **0.3210** | Best ranking & balanced probability separation |
| RBF SVM | — | 0.6915 | — | 0.0000 | Close second in ROC-AUC (`−0.0070`), misses positives at `0.50` |
| Gradient Boosting | — | 0.682 | — | 0.0328 | Competitive tree ensemble baseline |
| Decision Tree | — | 0.6743 | — | — | Interpretable single-tree baseline |
| L2 Logistic Regression | — | 0.6393 | — | — | Regularized linear baseline |

### Why Random Forest Works Here

The selected **Random Forest** averages **200 decorrelated trees**, each trained on a bootstrap sample and evaluating $\sqrt{172} \approx 13$ randomly selected features per split. Ensembling reduces prediction variance according to:

$$\mathrm{Var}(\hat{f}) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2$$

where $B = 200$ is the number of trees, $\sigma^2$ is single-tree variance, and $\rho$ is the pairwise correlation between trees. Lowering $\rho$ through feature subsampling improves generalization across mixed hub, airline, aircraft, and weather interactions.

<!-- Uncomment once committed to reports/figures/:
![Model Comparison](reports/figures/model_comparison.png)
-->

---

## 🎯 Threshold Calibration

Because disruptions represent only **13.4%** of flights, an uncalibrated `0.50` cutoff produces excessive false alarms. The operating alert threshold was tuned by **maximizing F1 on out-of-fold training predictions subject to at least 35% recall**, yielding **`0.5711`**.

### Holdout Test Set Trade-Off (`n = 870`: `116` Disruptions, `754` Normal)

| Metric | Default Cutoff (`0.50`) | Calibrated Cutoff (`0.5711`) | Change |
| :--- | :---: | :---: | :---: |
| **True Positives (Caught Delays)** | 52 | **35** | −17 |
| **False Positives (False Alarms)** | 156 | **99** | **−57** |
| **False Negatives (Missed Delays)** | 64 | **81** | +17 |
| **True Negatives (On-Time Cleared)** | 598 | **655** | +57 |
| **Precision** | 25.0% | **26.1%** | +1.1 pp |
| **Recall** | 44.8% | **30.2%** | −14.6 pp |
| **F1 Score** | 0.321 | **0.280** | −0.041 |

Raising the cutoff to **`0.5711`** eliminates **57 false alarms** while nudging precision upward (`25.0%` → `26.1%`), at the cost of missing **17 additional disruptions** (`81 / 116` missed on the test split).

---

## 🌐 Interactive Web Application

[`app.py`](app.py) loads the self-contained artifact `models/best_flight_delay_model.joblib` (cached via `@st.cache_resource`), which bundles:

- The trained `scikit-learn` preprocessing + Random Forest pipeline (`model`)
- Hub infrastructure lookup table (`airports_ref`: `elevation_ft`, `runway_count`)
- Evaluation metadata (`model_name`, `test_roc_auc`) and the calibrated cutoff (`threshold = 0.5711`)

### Interactive Inputs

- **Flight & Hub Context:** Hub airport (`hub_iata`), airline ICAO prefix (`airline_code`), aircraft type (`aircraft_type`), flight board category (`board_type`), local departure hour slider (`0–23`, auto-computing `is_peak_hour`), and international route toggle (`is_international`).
- **Weather Conditions:** Sustained wind (`0–50 kt`), wind gusts (`wind_kt–65 kt`), temperature (`-30` to `45 °C`), dewpoint (`-35` to `40 °C`, auto-computing `temp_dew_spread`), and active METAR precipitation (`No` / `Yes (RA/SN/TS)`).

### Default Example Output

Running the app's default scenario (`JFK`, `AAL`, `A21N`, `Arrivals`, `17:00` local time, `15 °C` temp, `10 °C` dewpoint / `5 °C` spread, `14 kt` wind / `22 kt` gust, no precipitation) produces a predicted delay probability of **`57.3%`**, just above the **`57.1%`** alert threshold — triggering a **`HIGH DELAY RISK`** alert.

---

## 🗂️ Repository Structure

```text
Flight_Delay_Prediction/
├── .devcontainer/
│   └── devcontainer.json                             # VS Code / Codespaces environment config
├── data/
│   ├── raw/
│   │   ├── raw_airports.csv                          # Scraped Wikipedia hub elevation & runway specs
│   │   ├── raw_flights.csv                           # Raw FlightAware flight board records
│   │   └── raw_weather.csv                           # Raw NOAA METAR surface observations
│   └── processed/
│       └── master_flight_dataset.csv                 # Cleaned 4,350-row × 16-col modeling dataset
├── models/
│   └── best_flight_delay_model.joblib                # Serialized pipeline + airports_ref + threshold
├── notebooks/
│   ├── 01_scraping_and_eda.ipynb                     # Hourly weather join, feature engineering & EDA
│   ├── 02_model_training_and_evaluation.ipynb        # 5-model benchmarking, tuning & serialization
│   └── Flight_Delay_Prediction_OneClickRunner.ipynb  # End-to-end one-click pipeline runner
├── reports/
│   └── technical_report.md                           # Full project documentation & technical report
├── scripts/
│   └── collect_data.py                               # Append-safe multi-source data collector
├── app.py                                            # Interactive Streamlit web application
├── requirements.txt                                  # Python dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone & Install Dependencies

```bash
git clone [https://github.com/arrmmirr/Flight_Delay_Prediction.git](https://github.com/arrmmirr/Flight_Delay_Prediction.git)
cd Flight_Delay_Prediction

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Core dependencies listed in `requirements.txt`: `pandas`, `numpy`, `requests`, `beautifulsoup4`, `scikit-learn`, `joblib`, `matplotlib`, `seaborn`, and `streamlit`.

*(Alternatively, open the repository in VS Code Dev Containers or GitHub Codespaces using `.devcontainer/devcontainer.json`.)*

### 2. Run the Streamlit App Locally

```bash
streamlit run app.py
```

### 3. Reproduce the Data & Modeling Pipeline

Run each stage sequentially:

```bash
# Step 1: Collect fresh raw flights, NOAA METAR weather, and airport specs
python scripts/collect_data.py
```

- **Step 2:** Open and run `notebooks/01_scraping_and_eda.ipynb` to align weather observations, engineer features, and regenerate `data/processed/master_flight_dataset.csv`.
- **Step 3:** Open and run `notebooks/02_model_training_and_evaluation.ipynb` to train all five models, tune the alert cutoff, and write `models/best_flight_delay_model.joblib`.
- **One-Click Option:** Run `notebooks/Flight_Delay_Prediction_OneClickRunner.ipynb` locally or in [Google Colab](https://colab.research.google.com/drive/1RKp5bA-wdBolzYfxIgpxYrDFeZ-iEAHG).

---

## 🛠️ Deployment Notes & Troubleshooting

During Streamlit Cloud deployment, loading the serialized Random Forest artifact raised a `TypeError` in `Tree.__cinit__`.

- **Root Cause:** Environment version skew — the model was originally serialized locally with **`scikit-learn 1.9.1`**, while Streamlit Cloud ran **`scikit-learn 1.10.0`** on **Python 3.14**.
- **Resolution:** Pin `scikit-learn==1.10.0` in `requirements.txt`, retrain in the matching environment, and re-export `models/best_flight_delay_model.joblib`.

---

## ⚠️ Limitations & Roadmap

### Current Limitations

- **Single-Hub Observability:** Relying solely on origin/hub surface conditions misses upstream and downstream disruptions, causing the model to miss **81 of 116** test-set disruptions.
- **Proxy Disruption Label:** `is_delayed` combines reported disruptions with a ≥12-minute slow-block heuristic rather than official carrier-reported BTS 15-minute delay causes.
- **Univariate Overlap:** Weather and peak-hour risk signals correlate and overlap; single-feature rates are descriptive rather than causal.

### Planned Improvements

- [ ] **Destination & NAS Context:** Incorporate arrival-airport weather along with FAA Ground Delay Programs (GDP) and Ground Stops.
- [ ] **Tail-Number Propagation:** Link sequential flight legs via aircraft tail numbers to capture inbound late-aircraft knock-on delays.
- [ ] **Automated Drift Monitoring & Retraining:** Schedule periodic data collection, drift checks, and weekly retraining using GitHub Actions.

---

## 👥 Authors

- **Armen Mirzoyan** — [@arrmmirr](https://github.com/arrmmirr)
- **Hovsep Stepanyan**

Built as a Machine Learning project at the **French University in Armenia (UFAR)**.
