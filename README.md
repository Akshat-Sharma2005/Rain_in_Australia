Here is an updated, well-balanced `README.md` that incorporates deeper details about the preprocessing workflow, evaluation metrics, and feature engineering while keeping the structure clean and readable.

```markdown
# Rain in Australia - ML Prediction App

An end-to-end Machine Learning solution and interactive web application that predicts whether it will rain tomorrow in Australia based on historical daily weather observations.

---

## 📌 Model Performance & Highlights

* **Algorithm:** LightGBM Classifier (`LGBMClassifier`)
* **Test Accuracy:** **84.13%** (Minimal overfitting with ~2.88% train-test gap)
* **ROC-AUC Score:** **0.8975**
* **Best F1-Score:** **0.6766** (Achieved at an optimal probability threshold of `0.45`)
* **Core Stack:** Python, LightGBM, scikit-learn, Streamlit, `uv`

---

## 🛠️ Data Pipeline & Feature Engineering

The project uses a scikit-learn `Pipeline` paired with a `ColumnTransformer` to automate data transformations end-to-end:

* **Custom Transformers (`custom_transformers.py`):**
  * `DateTransformer`: Parses dates to extract temporal features (`Year`, `Month`, `Season`).
  * `DiffTransformer`: Engineers domain-specific differential metrics:
    * `TempDiff` = `MaxTemp` − `MinTemp`
    * `PressureDiff` = `Pressure9am` − `Pressure3pm`
    * `HumidityDiff` = `Humidity3pm` − `Humidity9am`
* **Preprocessing:**
  * Numerical features imputed via **Median** strategy.
  * Categorical features imputed via **Most Frequent** strategy and encoded using `OneHotEncoder(handle_unknown='ignore')`.
* **Hyperparameter Tuning:** Optimized using `GridSearchCV` with 5-fold `StratifiedKFold` cross-validation targeting `F1-Score` (`learning_rate: 0.1`, `n_estimators: 150`, `num_leaves: 63`, `scale_pos_weight: 2`).

---

## 🔝 Top Predictive Features

Based on LightGBM feature importance rankings:
1. **Pressure Metrics:** `Pressure3pm` & `PressureDiff`
2. **Humidity Metrics:** `Humidity3pm` & `HumidityDiff`
3. **Solar & Wind:** `Sunshine` & `WindGustSpeed`
4. **Temperature Range:** `TempDiff`

---

## 📁 Repository Structure

```text
Rain_in_Australia/
├── app.py                      # Streamlit dashboard for real-time predictions
├── custom_transformers.py      # Preprocessing & feature engineering classes
├── weather_lgbm_pipeline.pkl   # Complete serialized sklearn pipeline + LightGBM model
├── Solution.ipynb              # EDA, data cleaning, feature engineering, and training notebook
├── weatherAUS.csv              # Historical dataset (~10 years of daily Australian weather data)
├── pyproject.toml / uv.lock    # Fast dependency management via uv
├── requirements.txt            # standard pip dependencies
└── README.md                   # Project documentation

```

---

## ⚡ Quickstart

### 1. Clone the Repository

```bash
git clone [https://github.com/Akshat-Sharma2005/Rain_in_Australia.git](https://github.com/Akshat-Sharma2005/Rain_in_Australia.git)
cd Rain_in_Australia

```

### 2. Install Dependencies

**Using `uv` (Recommended):**

```bash
uv sync

```

**Using `pip`:**

```bash
pip install -r requirements.txt

```

### 3. Run the Streamlit Web App

```bash
streamlit run app.py

```

Navigate to `http://localhost:8501` in your browser to interact with the model.

---

## 👤 Author

* **Akshat Sharma** - [@Akshat-Sharma2005](https://github.com/Akshat-Sharma2005)

```

```
