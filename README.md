<div align="center">

# ✈️ Commercial Flight Delay Risk Prediction

### A Machine Learning & Multi-Source Aviation Analysis Project

*Predicting pre-takeoff flight disruptions across major U.S. hub airports through multi-source data collection and supervised machine learning.*

This project was developed as part of the Machine Learning course at the **French University in Armenia (UFAR)**, under the academic supervision of [Dr. Varazdat Avetisyan](https://www.linkedin.com/in/varazdat-avetisyan-phd-66346650/), [Varuzhan Baghdasaryan](https://www.linkedin.com/in/varuzhan-baghdasaryan-74b064147/)

[![GitHub](https://img.shields.io/badge/GitHub-View%20Repository-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/arrmmirr/Flight_Delay_Prediction)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-Open%20Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1nkq1dpwZNETfQBHKBugK-Moql24L0_yr#scrollTo=benchmark)
[![Presentation](https://img.shields.io/badge/Presentation-View%20Slides-F4B400?style=for-the-badge&logo=microsoftpowerpoint&logoColor=white)](https://docs.google.com/presentation/d/1eYNT64iVfN_sUcJo3u-Oe9F1fbAcSn8r/edit?slide=id.p1#slide=id.p1)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://flightdelayml.streamlit.app)

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.10.0-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-8B5CF6?style=flat-square)

---

[Overview](#-project-overview) •
[Dataset](#-dataset) •
[Methodology](#-methodology) •
[Models](#-machine-learning-models) •
[Evaluation](#-model-evaluation) •
[Installation](#-getting-started)

</div>

*p.s. data scraped from [FlightAware](https://www.flightaware.com/), [NOAA Aviation Weather Center (METAR)](https://aviationweather.gov/), and [Wikipedia](https://en.wikipedia.org/)*

---

## 📖 Project Overview

Commercial flight delays and disruptions ripple rapidly through major hub airports, disrupting gate assignments, airline schedules, and passenger connections. Rather than downloading a static historical Kaggle CSV with fixed airports and dates, this project builds a custom three-source ingestion pipeline to collect live airport flight boards, weather reports, and airport infrastructure metadata.

This project develops an end-to-end machine learning pipeline to flag whether a flight is likely to experience a disruption before takeoff, pairing multi-source scraping, leak-free preprocessing, stratified cross-validation, model comparison, alert-threshold optimization, and live web deployment.

> **Research Question:** Can machine learning warn about a commercial flight disruption before takeoff using real-time single-hub flight boards, local weather reports, and airport infrastructure data?

---

## 🎯 Project Objectives

- Build an automated multi-source data pipeline combining flight boards, weather observations, and airport infrastructure metadata.
- Analyze how adverse weather (precipitation, temperature–dew point spread) and peak departure windows relate to disruption rates.
- Prevent data leakage by fitting all preprocessing transformations inside a single Scikit-learn pipeline used identically for training and inference.
- Train and compare five supervised classification algorithms using 5-fold stratified cross-validation and an unseen test split.
- Optimize the decision threshold on out-of-fold probabilities to balance false alarms against missed disruptions.
- Document tree-ensemble behavior and real-world deployment constraints honestly, including single-hub visibility limits.
- Deploy the trained pipeline as an interactive, publicly accessible Streamlit web application.

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Project Objectives](#-project-objectives)
- [Dataset](#-dataset)
- [Technology Stack](#-technology-stack)
- [Methodology](#-methodology)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Statistical Analysis](#-statistical-analysis)
- [Feature Engineering](#-feature-engineering)
- [Machine Learning Models](#-machine-learning-models)
- [Hyperparameter & Threshold Optimization](#-hyperparameter--threshold-optimization)
- [Model Evaluation](#-model-evaluation)
- [Model Explainability](#-model-explainability)
- [Project Outputs](#-project-outputs)
- [Business Applications](#-business-applications)
- [Getting Started](#-getting-started)
- [Reproducibility](#-reproducibility)
- [Limitations and Future Work](#-limitations-and-future-work)
- [References](#-references)

---

## 📊 Dataset

Instead of using a static pre-packaged dataset, the project constructs **`master_flight_dataset.csv`** across **12 major U.S. hub airports**:

`ATL` · `BOS` · `CLT` · `DEN` · `DFW` · `EWR` · `JFK` · `LAX` · `MIA` · `ORD` · `SEA` · `SFO`

| Attribute | Description |
|---|---|
| Total observations | 4,350 flight records |
| Total columns | 16 columns (15 model inputs + 1 target) |
| Problem type | Binary classification |
| Target variable | `is_delayed` |
| Target class 0 (On time) | 3,768 flights (86.6%) |
| Target class 1 (Disruption) | 582 flights (13.4%) |
| Slow-block duration rule | Flights taking ≥ 12 minutes longer than the route median duration |
| Coverage | 12 major U.S. commercial hub airports |
| Prediction time | Pre-takeoff (single-hub snapshot) |

### Dataset Sources

[![FlightAware](https://img.shields.io/badge/FlightAware-Live%20Boards-002B5C?style=for-the-badge&logoColor=white)](https://www.flightaware.com/)
[![NOAA METAR](https://img.shields.io/badge/NOAA-METAR%20Weather-0077C8?style=for-the-badge&logoColor=white)](https://aviationweather.gov/)
[![Wikipedia](https://img.shields.io/badge/Wikipedia-Airport%20Metadata-000000?style=for-the-badge&logo=wikipedia&logoColor=white)](https://en.wikipedia.org/)

The pipeline automatically collects, cleans, and joins records from three independent public sources:

1. **FlightAware Live Airport Boards** — airline, aircraft type, board type, scheduled/actual flight times, and reported flight status.
2. **NOAA Aviation Weather METAR Reports** — wind speed, wind gusts, temperature, dew point, and active precipitation (rain/snow).
3. **Wikipedia Airport Pages** — static airport elevation and active runway counts stored in `airports_ref`.

### External Data Collection

All external data is retrieved programmatically via `requests` and parsed with `BeautifulSoup` / structured METAR API responses inside the project notebook, merging real-time operational schedules with airport-matched meteorological reports and infrastructure capacity into `master_flight_dataset.csv`.

---

## 🛠 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Tabular ingestion, joining, and preprocessing |
| NumPy | Numerical computations and route-duration calculations |
| Matplotlib | Evaluation charts and diagnostic plotting |
| Seaborn | Statistical visualization |
| Scikit-learn (`1.10.0`) | Unified preprocessing pipelines, classifiers, CV, and metrics |
| Requests | HTTP retrieval for FlightAware, NOAA METAR, and Wikipedia |
| BeautifulSoup | HTML parsing of flight boards and Wikipedia airport pages |
| Joblib | Serialization of the pipeline, `airports_ref`, and cutoff |
| Streamlit | Interactive web application deployment (`flightdelayml.streamlit.app`) |
| Google Colab | Cloud development, scraping execution, and experimentation |
| Jupyter Notebook | Reproducible research documentation |

---

## 🔬 Methodology

The project follows a structured, end-to-end machine learning workflow from live scraping to cloud deployment.

```mermaid
flowchart TD
    A[3-Source Data Collection<br/>FlightAware · NOAA METAR · Wikipedia] --> B[Data Integration<br/>master_flight_dataset.csv]
    B --> C[Target Labeling & Cleaning<br/>is_delayed & ≥12 min Rule]
    C --> D[Data Leakage Audit<br/>15 Pre-Takeoff Inputs]
    D --> E[Stratified 80/20 Split<br/>3,480 Train · 870 Test]
    E --> F[Exploratory Data Analysis<br/>Weather & Peak-Hour Rates]
    F --> G[Unified ColumnTransformer<br/>StandardScaler + OneHotEncoder]
    G --> H[5-Fold Stratified CV<br/>5 Candidate Classifiers]
    H --> I[Model Selection<br/>Random Forest · 200 Trees]
    I --> J[OOF Threshold Optimization<br/>0.50 → 0.5711]
    J --> K[Final Test Evaluation<br/>870 Unseen Flights]
    K --> L[Ensemble Inspection & Error Analysis]
    L --> M[Joblib Export & Streamlit Deployment<br/>scikit-learn==1.10.0]

    style A fill:#2563eb,color:#fff
    style E fill:#7c3aed,color:#fff
    style H fill:#0891b2,color:#fff
    style K fill:#ea580c,color:#fff
    style M fill:#16a34a,color:#fff
```

### Data Cleaning and Preprocessing

All trainable preprocessing steps live inside a single Scikit-learn `ColumnTransformer` + `Pipeline` so each cross-validation fold fits its own scaler and encoder strictly on training data:

- Strict separation of the target column (`is_delayed`) from the 15 input features.
- Route-level duration labeling flagging flights ≥ 12 minutes slower than the normal (median) route time.
- **`StandardScaler`** applied to the **11 numerical and binary features** (weather metrics, local hour, airport capacity, and route indicator).
- **`OneHotEncoder`** applied to the **4 categorical features** (hub, airline, aircraft type, flight board type), grouping rare categories occurring fewer than **3 times**.
- Expansion from **15 raw input columns** to **172 encoded model features** prior to classification.

### Data Splitting Strategy

The dataset is divided using a **stratified 80/20 train–test split**, preserving the **13.4%** disruption rate across both partitions. Cross-validation and threshold selection operate strictly within the training split.

| Partition | Flights | Proportion | Class Balance | Purpose |
|---|---:|---:|---|---|
| Training set | 3,480 | 80% | Stratified (~13.4% positive) | 5-fold stratified CV, model selection, OOF threshold tuning |
| Test set | 870 | 20% | 116 disrupted / 754 normal | Independent final evaluation |

```mermaid
pie showData
    title Dataset Partitioning (4,350 Flights)
    "Training (5-Fold Stratified CV)" : 80
    "Held-Out Test" : 20
```

---

## 📈 Exploratory Data Analysis

Exploratory analysis compares disruption frequency across key operational and meteorological regimes relative to the **13.4%** dataset baseline (**582 / 4,350 flights**):

| Condition | Subset Size | Disruption Rate | Change vs. 13.4% Baseline |
|---|---:|---:|---:|
| Overall dataset baseline | 4,350 flights | 13.4% | — |
| Peak local hours (`14:00–21:59`) | 741 flights | 15.1% | +1.7 pp |
| Temperature–dew point spread ≤ 1°C | 461 flights | 15.6% | +2.2 pp |
| Active precipitation (METAR rain/snow) | 314 flights | 17.5% | +4.1 pp |

*Note: These weather and timing groups overlap with one another (e.g., a flight can depart during peak afternoon hours while active precipitation is reported).*

### Visualization Techniques

| Visualization | Purpose |
|---|---|
| Bar charts | Compare disruption rates across weather conditions, peak hours, and hubs |
| Distribution plots | Inspect flight durations relative to route medians and temperature/dew-point spreads |
| ROC & Precision–Recall curves | Compare ranking quality across all five classifiers under class imbalance |
| Confusion matrices | Compare false alarms and missed disruptions at `0.50` vs. `0.5711` |
| Threshold performance curves | Inspect precision, recall, and F1 trade-offs on out-of-fold probabilities |

---

## 📐 Statistical Analysis

To quantify practical operational signal under a **13.4% minority-class imbalance**, disruption rates across defined meteorological and scheduling strata are evaluated directly against the dataset baseline:

| Factor Analyzed | Comparison Criterion | Observed Effect |
|---|---|---|
| Active precipitation | METAR rain/snow flag vs. baseline | Raises disruption rate from **13.4% → 17.5%** (314 flights) |
| Air saturation proximity | Temperature–dew point spread ≤ 1°C vs. baseline | Raises disruption rate from **13.4% → 15.6%** (461 flights) |
| Hub peak banking hours | `14:00–21:59` local time vs. baseline | Raises disruption rate from **13.4% → 15.1%** (741 flights) |
| Route duration baseline | Flight time vs. route median | Labels unusually slow flights (≥ **12 minutes** over median) as disruptions |

Because operational factors overlap and unobserved upstream causes exist, observed subgroup associations are not interpreted as evidence of direct causation.

---

## ⚙️ Feature Engineering

The model consumes **15 input features** drawn from the 16-column `master_flight_dataset.csv` table, transforming them into **172 numeric features** inside the Scikit-learn `ColumnTransformer`:

| Feature Group | Count | Input Type | Transformation | Contents |
|---|---:|---|---|---|
| Weather & atmospheric | Numerical & binary | Continuous / binary | `StandardScaler` | Wind speed, wind gusts, temperature, dew point, active precipitation |
| Temporal & route context | Included in 11 numeric/binary | Numerical / binary | `StandardScaler` | Local time and route indicator flag |
| Airport infrastructure | Included in 11 numeric/binary | Numerical | `StandardScaler` | Airport elevation and runway count (`airports_ref`) |
| Operational identifiers | 4 categorical | Nominal | `OneHotEncoder` (rare < 3 grouped) | Hub airport, airline, aircraft type, flight board type |

### Data Leakage Prevention

- The target column **`is_delayed`** is stripped completely before constructing the feature matrix and fitting any transformer.
- **`StandardScaler`** and **`OneHotEncoder`** are fit independently inside every training fold rather than on the full dataset, ensuring unseen validation/test distributions and rare categories never leak into training.
- Only one unified pipeline object is exported into `best_flight_delay_model.joblib`, eliminating training–serving skew between the Colab notebook and the Streamlit app.

---

## 🤖 Machine Learning Models

Five supervised classification algorithms were trained on **3,480 flights** (5-fold stratified CV) and evaluated on **870 unseen test flights** using the identical preprocessing pipeline:

| Model | Approach | CV ROC-AUC | Test ROC-AUC | Test Avg. Precision | Test F1 (0.50 cutoff) |
|---|---|---:|---:|---:|---:|
| **Random Forest (200 trees)** | Bagged tree ensemble | **0.6928** | **0.6985** | **0.2578** | **0.3210** |
| SVM (RBF Kernel) | Nonlinear margin classifier | — | 0.6915 | — | 0.0000 |
| Gradient Boosting | Sequential boosted trees | — | — | — | 0.0328 |
| Decision Tree | Single rule-based tree | — | 0.6743 | — | — |
| Logistic Regression (L2) | Regularized linear baseline | — | 0.6393 | — | — |

*Cells marked `—` denote metrics not highlighted in the final model-comparison summary; full per-model outputs are generated when executing the Colab notebook.*

### How 200 Trees Make One Score

Each tree in the winning Random Forest trains on a bootstrap sample of training flights and inspects approximately $\sqrt{p}$ random features per split — for **172** encoded columns, that equals **13 random features per split**. Individual tree predictions vary widely across samples (for example, `42.3%`, `77.8%`, and `66.7%` on a test JFK AAL Airbus A21N departure at `17:00`), and averaging all **200 trees** yields a single ensemble probability (`57.3%`).

Ensemble variance follows:

$$\mathrm{Var}(\hat{f}) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2$$

where $B = 200$ is the number of trees, $\sigma^2$ is the variance of a single tree, and $\rho$ is the pairwise correlation between trees. Lowering tree similarity ($\rho$) via feature subsampling enables averaging to reduce variance without inflating bias.

### Model Selection

**Random Forest (200 trees)** finished first across all reported criteria: highest **5-fold CV ROC-AUC (`0.6928`)**, highest **Test ROC-AUC (`0.6985`)**, outperforming second-place RBF SVM (`0.6915`) by **`0.0070`**, and strongest default-cutoff balance (**F1 = `0.3210`**, compared with `0.0000` for RBF SVM and `0.0328` for Gradient Boosting at `0.50`).

---

## 🔍 Hyperparameter & Threshold Optimization

To maximize practical alerting value on an imbalanced target (`13.4%` disruptions), the project combines ensemble regularization settings with out-of-fold decision-threshold calibration:

| Component | Configuration / Rule | Detail |
|---|---|---|
| Random Forest ensemble | `n_estimators = 200`, `max_features = √p` | 13 random features considered per split across 172 encoded columns |
| Categorical encoder | Rare-category grouping (`< 3` occurrences) | Consolidates sparse airlines/aircraft to prevent overfitting |
| Linear baseline | L2-regularized Logistic Regression | Penalized baseline for linear separability benchmarking |
| Decision threshold search | Maximize OOF F1 with **Recall ≥ 35%** | Computed strictly on out-of-fold training scores; fixed at **`0.5711`** |

---

## 📉 Model Evaluation

Because **86.6%** of flights operate without meeting the disruption rule, raw accuracy is misleading. Performance is evaluated using ranking, precision–recall, and alerting metrics across **870 unseen test flights** (**116 disrupted**, **754 normal**):

| Metric | Purpose |
|---|---|
| ROC-AUC | Overall class-ranking ability across thresholds (`0.6985` for Random Forest) |
| Average Precision (PR-AUC) | Summary of precision–recall performance on the 13.4% minority class (`0.2578`) |
| Precision | Share of raised delay alerts that correspond to real disruptions |
| Recall | Share of actual disruptions successfully caught before takeoff |
| F1-score | Harmonic mean balancing alert precision and disruption detection |

### Decision Threshold Optimization (`0.50` → `0.5711`)

Moving the alert cutoff from the default `0.50` to the OOF-selected **`0.5711`** prioritizes reducing false alarms while documenting the exact recall trade-off:

| Metric (Test Set: 870 Flights) | Default Cutoff (`0.50`) | Tuned Cutoff (`0.5711`) | Net Change |
|---|---:|---:|---:|
| True Alerts (TP) | 52 | 35 | -17 |
| False Alarms (FP) | 156 | 99 | **-57 fewer false alarms** |
| Missed Disruptions (FN) | 64 | 81 | +17 more missed |
| Precision | 25.0% | **26.1%** | +1.1 pp |
| Recall | 44.8% | 30.2% | -14.6 pp |
| F1-score | 0.321 | 0.280 | -0.041 |

### Evaluation Visualizations

The Colab notebook and presentation workflow generate:

- Cross-validated & test ROC-AUC comparisons across all 5 models.
- Threshold trade-off analysis comparing `0.50` vs. `0.5711` alerts.
- Conditional disruption-rate comparisons (active precipitation, dew-point spread ≤ 1°C, peak hours).
- Confusion-matrix counts on the 870 unseen test flights.

### Deployment Troubleshooting (Production Version Skew)

When deploying `best_flight_delay_model.joblib` to Streamlit Cloud, startup initially crashed with a `TypeError` in `Tree.__cinit__` due to a Scikit-learn binary mismatch:

- **Local training environment:** `scikit-learn 1.9.1`
- **Streamlit Cloud runtime:** `scikit-learn 1.10.0` on **Python 3.14**
- **Fix:** Pinned **`scikit-learn==1.10.0`** in `requirements.txt`, retrained and re-exported `best_flight_delay_model.joblib` with that exact version, and verified smooth cloud loading at [flightdelayml.streamlit.app](https://flightdelayml.streamlit.app).

---

## 🧠 Model Explainability

Beyond aggregate metrics, the model is examined through individual prediction walkthroughs and error auditing:

- **Live Reference Scenario (`JFK`, 17:00 local, AAL, Airbus A21N):** With `15°C` temperature, `10°C` dew point (`5°C` spread), and no precipitation, individual tree votes span values such as `42.3%`, `77.8%`, and `66.7%`. The 200-tree ensemble average outputs **`57.3%`**, sitting just above the **`0.5711`** alert cutoff and triggering a **High Delay Risk** alert.
- **False-Positive Audit:** Raising the cutoff from `0.50` to `0.5711` removes **57 false alarms** (`156 → 99`) across 754 normal test flights.
- **False-Negative Audit:** At `0.5711`, **81 out of 116** test disruptions go unflagged because single-hub boards cannot observe upstream inbound aircraft delays, destination thunderstorms, or national airspace flow restrictions.

---

## 📁 Project Outputs

| File | Description |
|---|---|
| `master_flight_dataset.csv` | Integrated 4,350-row, 16-column dataset combining FlightAware, NOAA METAR, and Wikipedia |
| `best_flight_delay_model.joblib` | Serialized Scikit-learn pipeline, `airports_ref` elevation/runway table, and `0.5711` cutoff |
| `app.py` | Interactive Streamlit web application for live single-flight scenario scoring |
| `Flight_Delay_OneClickRunner.ipynb` | Complete Google Colab notebook for scraping, EDA, training, evaluation, and export |
| `requirements.txt` | Dependency specification with pinned `scikit-learn==1.10.0` for cloud parity |

---

## 💼 Business Applications

| Application | Operational Benefit |
|---|---|
| Pre-takeoff disruption alerts | Flag higher-risk departures before passengers board or connections break |
| Gate & crew scheduling | Support proactive buffer planning during `14:00–21:59` peak banks and wet weather |
| Passenger notification triage | Focus proactive alerts on higher-probability disruptions while lowering false-alarm fatigue |
| Scenario stress testing | Let operators test hub, aircraft, and weather shifts interactively via Streamlit |

This system is designed as a decision-support signal alongside airline operations tools, not an autonomous dispatch or cancellation mechanism.

---

## 🚀 Getting Started

### Option 1 — Google Colab (Recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1c9nngwIejcL-hS-kKmOBK4cCe2zqDdWP)

1. Open the project notebook in Google Colab using the badge above.
2. Connect to a Python runtime.
3. Select **Runtime → Run all**.
4. Allow the notebook to pull data from FlightAware, NOAA METAR, and Wikipedia (or load `master_flight_dataset.csv`).
5. Inspect the EDA charts, 5-model benchmark, threshold analysis, and exported `.joblib` bundle.

### Option 2 — Local Installation & Streamlit App

Clone the repository and move into the project directory:

```bash
git clone [https://github.com/arrmmirr/Flight_Delay_Prediction.git](https://github.com/arrmmirr/Flight_Delay_Prediction.git)
cd Flight_Delay_Prediction
```

Install the required packages (matching the Streamlit Cloud Scikit-learn version):

```bash
pip install numpy pandas matplotlib seaborn scikit-learn==1.10.0 requests beautifulsoup4 joblib streamlit jupyter
```

Launch the interactive Streamlit application locally:

```bash
streamlit run app.py
```

Or open the notebook in Jupyter:

```bash
jupyter notebook
```

---

## 🔄 Reproducibility

- Single Scikit-learn `Pipeline` + `ColumnTransformer` shared identically across CV, test evaluation, and Streamlit serving.
- Target column (`is_delayed`) strictly separated prior to fitting scalers or encoders.
- Fold-isolated scaling and encoding inside 5-fold stratified cross-validation.
- Out-of-fold threshold calibration keeping the held-out 870-flight test set untouched until final evaluation.
- Version-pinned `scikit-learn==1.10.0` in `requirements.txt` eliminating pickle/Cython incompatibility (`Tree.__cinit__`) between training and production.
- Bundled deployment artifact (`best_flight_delay_model.joblib`) storing pipeline, `airports_ref`, and decision threshold together.

---

## 🔮 Limitations and Future Work

### Current Limitations

- **Single-hub visibility:** Observing only the departure/reference hub leaves **81 of 116** test disruptions undetected due to unobservable off-hub causes.
- **No destination weather or airspace alerts:** Arrival-airport storms and FAA ground delays are outside the current feature set.
- **No tail-number tracking:** Incoming late aircraft propagation from prior legs is not modeled.
- **Proxy/board-based label & static snapshot:** Relies on collected board statuses and ≥ 12-minute route-median slow blocks rather than multi-season FAA/BTS records, without chronological train–test splitting.

### Future Improvements

- **Destination conditions:** Integrate arrival-airport NOAA METAR weather and FAA Ground Delay Program (GDP) / Ground Stop notices.
- **Late-arriving aircraft:** Link sequential flight legs via aircraft tail numbers to capture cascading turnaround delays.
- **Automated drift monitoring & retraining:** Schedule GitHub Actions workflows to detect data drift and retrain the pipeline weekly on fresh boards.
- **Chronological validation & official labels:** Evaluate across seasonal shifts and align targets with official FAA/BTS 15-minute delay definitions where available.

---

## 📚 References

1. [FlightAware — Live Airport Flight Boards](https://www.flightaware.com/)
2. [NOAA Aviation Weather Center — METAR Observations & API](https://aviationweather.gov/)
3. [Wikipedia — Airport Elevation & Runway Data / Flight Cancellation and Delay](https://en.wikipedia.org/wiki/Flight_cancellation_and_delay)
4. [Scikit-learn Documentation (`1.10.0`)](https://scikit-learn.org/stable/)
5. [Streamlit Documentation](https://docs.streamlit.io/)
6. [Joblib Documentation](https://joblib.readthedocs.io/)
7. [Pandas Documentation](https://pandas.pydata.org/docs/)
8. [BeautifulSoup Documentation](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)

---

<div align="center">

## 👨‍💻 Authors

### Armen Mirzoyan & Hovsep Stepanyan

*Computer Science & Applied Mathematics · French University in Armenia (UFAR)*

*Machine Learning · Data Science · Multi-Source Pipelines*

[![GitHub](https://img.shields.io/badge/GitHub-Armen%20Mirzoyan-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/arrmmirr)
[![Live App](https://img.shields.io/badge/Streamlit-flightdelayml.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://flightdelayml.streamlit.app)

---

### ⭐ If you find this project interesting, consider giving the repository a star!

*Developed as an academic machine learning project.*

![Made with Python](https://img.shields.io/badge/Made%20with-Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Made with Love](https://img.shields.io/badge/Made%20with-♡-E91E63?style=flat-square)
![Academic Project](https://img.shields.io/badge/Academic%20Project-2026-6366F1?style=flat-square)

</div>
