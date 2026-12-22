# 🌍 Global Earthquake Severity Prediction System

An end-to-end Deep Learning classification application that predicts seismic event severity (**Severe — Class 1** vs. **Moderate / Low — Class 0**) using engineered rolling-window seismic activity and tectonic features. Built with **TensorFlow/Keras**, **Optuna**, **scikit-learn**, and deployed via **Streamlit**.

---

## 📌 Project Overview

* **Objective:** Binary classification of earthquake severity based on historical rolling-window seismic indicators and tectonic context.
* **Data Leakage Prevention:** Dropped the raw `magnitude` column prior to training so the model relies strictly on pre-event rolling statistics and geological features.
* **Validation Strategy:** Chronological Train / Validation / Test split (`shuffle=False`) to preserve temporal order and avoid leaking rolling-window patterns across splits.
* **Class Balance Handling:** Applied `SMOTE` oversampling strictly on the training split.
* **Hyperparameter Optimization:** Tuned a Keras Sequential ANN using **Optuna** (`TPESampler`, 10 trials) optimizing validation ROC-AUC.

---

## 📊 Dataset Summary

* **Source File:** `stage_4_earthquake_dataset.csv`
* **Records:** `124,507` raw rows → `124,506` deduplicated rows (`0` missing values, `1` duplicate removed)
* **Target Distribution (`label`):**
  * Class `1` (Severe): \~66.2%
  * Class `0` (Moderate / Low): \~33.8%
* **Input Features (`23` features after dropping `label` and `magnitude`):**
  * **Rolling Seismic Windows (1d, 7d, 30d, 90d):** `count_prev_*`, `meanmag_prev_*`, `maxmag_prev_*`, `log_energy_prev_*`
  * **Timing & Rate Features:** `days_since_last_event`, `rate_change_7d_vs_30d`
  * **Tectonic & Geological Context:** `dist_to_boundary_km`, `boundary_type`, `elevation_m`, `crust_type`, `month`

---

## 🧠 Model Pipeline

1. **Data Cleaning:** Removed duplicate rows and dropped `magnitude` to eliminate target leakage.
2. **Splitting:** Chronological 80/20 Train+Val / Test split, followed by an 80/20 Train / Val split (`Train: 79,683`, `Val: 19,921`, `Test: 24,902`).
3. **Preprocessing (`preprocessor.pkl`):**
   * `ColumnTransformer` applying `MinMaxScaler` to numerical features and `OneHotEncoder(drop="first", handle_unknown="ignore")` to `boundary_type`, `crust_type`, and `month`.
   * Expands the `23` raw input features into `38` model-ready features.
4. **Resampling:** Applied `SMOTE(random_state=21)` to the transformed training set only.
5. **Architecture & Tuning (`model.keras`):**
   * Keras Sequential ANN with `Dense` layers, `BatchNormalization`, `Dropout`, and `L1/L2` regularization.
   * Tuned learning rate, layer count, units, dropout, optimizer (`Adam` / `RMSprop`), activation (`relu` / `tanh`), and batch size with **Optuna** (`EarlyStopping` on `val_auc`).

---

## 🗂️ Repository Structure

```text
├── app.py                                    # Streamlit web application
├── model.keras                               # Trained Optuna-tuned Keras ANN
├── preprocessor.pkl                          # Fitted ColumnTransformer pipeline
├── Earthquake Severity Prediction.ipynb      # Training, tuning & evaluation notebook
├── requirements.txt                          # Python dependencies
└── README.md                                 # Project documentation
```

---

## 🚀 Run Locally

1. **Clone the repository:**

   ```bash
   git clone https://github.com/saiteja-0518/global-earthquake-severity-prediction.git
   cd global-earthquake-severity-prediction
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app:**

   ```bash
   streamlit run app.py
   ```

---

## 🌐 Features of the Web App

* Clean, wide, sidebar-free interface organized into **Rolling Seismic Activity Windows** (1d, 7d, 30d, 90d) and **Tectonic Context & Timing**.
* Dynamic category loading directly from `preprocessor.pkl` for consistent inference.
* Configurable **Alert Threshold** slider (`0.1` to `0.9`, default `0.5`).
* Live **Severity Probability**, **Classification verdict**, visual **Risk Meter**, and an expandable **feature vector inspector**.

---

## 🛠️ Tech Stack

* **Language:** Python
* **Deep Learning:** TensorFlow / Keras
* **Preprocessing & Evaluation:** scikit-learn, imbalanced-learn (`SMOTE`)
* **Hyperparameter Tuning:** Optuna
* **Data Manipulation:** Pandas, NumPy
* **Deployment & UI:** Streamlit, Streamlit Community Cloud

---

* GitHub: [github.com/saiteja-0518](https://github.com/saiteja-0518)
* LinkedIn: [linkedin.com/in/sai-teja-gollapalli](https://www.linkedin.com/in/sai-teja-gollapalli)
