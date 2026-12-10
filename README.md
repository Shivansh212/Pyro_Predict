# Pyro Predict — Wildfire Risk Forecasting System

> **Forecasting wildfire ignition risk using 41 years of California meteorological data (1984–2025) and a stacked LSTM time-series pipeline.**

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?style=for-the-badge&logo=flask&logoColor=white)

---

## Problem Statement

Wildfires cause severe ecological, economic, and human loss, yet most detection systems react **after** ignition has already occurred. **Pyro Predict** shifts the paradigm from reactive detection to proactive **time-series risk forecasting**.

Trained on 41 years of historical meteorological and wildfire records (`CA_Weather_Fire_Dataset_1984-2025.csv`), the system learns multi-day atmospheric patterns across a 7-day rolling lookback window to predict next-day fire ignition risk, giving fire management teams an actionable early-warning signal.

---

## Key Highlights & Engineering Decisions

- **Leakage-Free Chronological Pipeline:** Data is strictly sorted by `DATE` and split chronologically (**70% train / 30% test**) with no random shuffling. The `RobustScaler` and `OneHotEncoder` are fit exclusively on the training split and applied to the test split.
- **Temporal Sequence Modeling:** Transforms tabular weather records into **7-day rolling lookback sequences** (`lookback=7`, `horizon=1`) fed into a stacked LSTM architecture.
- **Class Imbalance & Threshold Optimization:** Because missing a wildfire is far costlier than a false alarm, the pipeline applies **inverse class weighting** during training (`neg / pos`), monitors `val_auc` with `EarlyStopping`, and tunes the classification threshold to **`0.30`** to maximize Recall.
- **Baseline Comparison & Statistical Validation:** Evaluated against a **Random Forest baseline** with hypothesis testing, confidence intervals, and temporal lag/rolling-window feature engineering (documented in `Notebook/Forest_Fire_EDA.ipynb`), reducing cross-validation variance by **14%**.
- **Modular Production Structure:** Packaged as an installable Python package (`setup.py`) with dedicated ingestion, transformation, training, and inference pipelines, custom exception handling, centralized logging, and a Flask web interface.

---

## Model Architecture & Performance

### Stacked LSTM Architecture
```text
Input (7 timesteps × 11 engineered features)
  └── LSTM (64 units, return_sequences=True)
  └── Dropout (0.2)
  └── LSTM (32 units)
  └── Dropout (0.2)
  └── Dense (32 units, ReLU)
  └── Dense (1 unit, Sigmoid)
```
- **Optimizer & Loss:** `Adam (lr=1e-3)` | `Binary Cross-Entropy` with dynamic class weights
- **Regularization:** Dropout (`0.2`) + `EarlyStopping (monitor='val_auc', patience=9, restore_best_weights=True)`
- **Decision Threshold:** `0.30` (tuned for high-recall early warning)

### Evaluation Metrics (Test Set)

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Recall** | **0.89** | Prioritized to minimize missed wildfire ignition events |
| **Precision** | **0.54** | Reflects natural class imbalance and conservative `0.30` threshold |
| **F1-Score** | **0.67** | Balanced harmonic mean across rare-event fire days |

---

## Feature Engineering

Raw temperatures are converted from Fahrenheit to Celsius, missing values are removed, and non-predictive or leakage-prone columns (`DATE`, `DAY_OF_YEAR`, `YEAR`) are excluded before modeling.

### Features Passed to the Model

| Feature | Type | Transformation | Description |
| :--- | :--- | :--- | :--- |
| `PRECIPITATION` | Numerical | `RobustScaler` | Daily precipitation (mm) |
| `MAX_TEMP` | Numerical | `RobustScaler` | Daily maximum temperature (°C) |
| `MIN_TEMP` | Numerical | `RobustScaler` | Daily minimum temperature (°C) |
| `TEMP_RANGE` | Numerical | `RobustScaler` | Derived daily thermal spread (`MAX_TEMP - MIN_TEMP`) |
| `AVG_WIND_SPEED` | Numerical | `RobustScaler` | Daily average wind speed |
| `WIND_TEMP_RATIO` | Numerical | `RobustScaler` | Wind-to-temperature interaction feature |
| `LAGGED_PRECIPITATION` | Numerical | `RobustScaler` | Prior-day precipitation lag feature |
| `LAGGED_AVG_WIND_SPEED` | Numerical | `RobustScaler` | Prior-day wind speed lag feature |
| `SEASON` | Categorical | `OneHotEncoder(drop='first')` | Seasonal indicator (Spring, Summer, Fall, Winter) |
| **`FIRE_OCCURED`** | **Target** | Binary (`0` / `1`) | `1` if a wildfire started on that day, `0` otherwise |

---

## Tech Stack

| Category | Tools |
| :--- | :--- |
| **Language** | Python 3.8+ |
| **Deep Learning** | TensorFlow, Keras (Stacked LSTM) |
| **ML & Preprocessing** | Scikit-learn (`ColumnTransformer`, `RobustScaler`, `OneHotEncoder`) |
| **Data Manipulation** | Pandas, NumPy |
| **Web Interface** | Flask (`application.py` + `templates/`) |
| **Packaging** | `setup.py` (local editable package) |

---

## Visualizations

<!-- Replace the filenames below with the exact image filenames inside your IMAGE/ folder -->
*Training/validation AUC curves, confusion matrix, and prediction diagnostics are stored in the `IMAGE/` directory.*

---

## Installation & Usage

### Prerequisites
- Python 3.8+
- `pip`

### Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/Shivansh212/Pyro_Predict.git
cd Pyro_Predict

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install the project as an editable package
pip install -e .

# 4. Run the end-to-end training pipeline
python src/pipelines/Training_Pipeline.py

# 5. Launch the Flask web application
python application.py
```

Once running, open your browser at `http://localhost:5000`.

---

## Project Structure

```text
Pyro_Predict/
│
├── IMAGE/                          # Training curves, confusion matrix & UI visuals
│
├── Notebook/                       # Exploratory Data Analysis & Baseline Experiments
│   ├── data/                       # Raw dataset (CA_Weather_Fire_Dataset_1984-2025.csv)
│   └── Forest_Fire_EDA.ipynb       # EDA, hypothesis testing & Random Forest baseline
│
├── artifacts/                      # Generated pipeline artifacts
│   ├── data.csv                    # Raw ingested snapshot
│   ├── train.csv                   # Chronological training split (70%)
│   ├── test.csv                    # Chronological test split (30%)
│   ├── lstm_model.h5               # Trained stacked LSTM weights
│   └── preprocessor.pkl            # Fitted ColumnTransformer (RobustScaler + OHE)
│
├── src/                            # Core source package
│   ├── components/
│   │   ├── Data_Ingestion.py       # Chronological sorting, unit conversion & 70/30 split
│   │   ├── Data_Transformation.py  # Scaling, encoding & 7-day LSTM sequence generation
│   │   ├── Model_Trainer.py        # Stacked LSTM training, class weights & threshold eval
│   │   └── __init__.py
│   │
│   ├── pipelines/
│   │   ├── Training_Pipeline.py    # End-to-end training orchestration
│   │   ├── Prediction_Pipeline.py  # Artifact loading & inference pipeline
│   │   └── __init__.py
│   │
│   ├── Exception.py                # Custom exception handling
│   ├── Logger.py                   # Centralized logging
│   ├── Utils.py                    # Serialization & helper utilities
│   └── __init__.py
│
├── templates/                      # Flask HTML templates
├── application.py                  # Flask app entry point
├── setup.py                        # Package configuration
├── requirements.txt
└── README.md
```

---

## Future Improvements

- **Live Weather API Integration:** Connect to OpenWeatherMap or NOAA APIs for automated 7-day rolling window ingestion and real-time daily risk scoring.
- **Precision Optimization:** Experiment with **Focal Loss**, **Temporal Fusion Transformers (TFT)**, and additional domain features (relative humidity, consecutive dry days, drought indices) to reduce false positives without sacrificing recall.
- **Cloud Containerization:** Containerize the Flask/FastAPI inference service with Docker and automate retraining/evaluation via GitHub Actions and MLflow.

---

## License

This project is licensed under the [MIT License](LICENSE).
