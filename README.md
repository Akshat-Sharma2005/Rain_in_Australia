
```markdown
# Rain in Australia 🌧️🇦🇺

An end-to-end Machine Learning web application that predicts whether it will rain tomorrow in Australia based on historical daily weather observations, powered by LightGBM and Streamlit.

## 🚀 Key Highlights & Performance

- **Algorithm:** LightGBM Classifier (`LGBMClassifier`)
- **Test Accuracy:** **84.13%** (Minimal overfitting with ~2.88% train-test gap)
- **ROC-AUC Score:** **0.8975**
- **Optimal F1-Score:** **0.6766** (Achieved at decision threshold `0.45`)
- **Top Features:** `Pressure3pm`, `PressureDiff`, `Humidity3pm`, `HumidityDiff`, `Sunshine`, `WindGustSpeed`, `TempDiff`

## 🛠️ Tech Stack & Libraries

- **Language:** Python
- **Machine Learning & Pipeline:** LightGBM, Scikit-learn, NumPy, Pandas
- **Web Framework:** Streamlit
- **Dependency & Package Management:** `uv` / `pip`

## 📊 Data Pipeline & Modeling

The project uses a scikit-learn `Pipeline` paired with a `ColumnTransformer` inside `Solution.ipynb` to handle preprocessing and training end-to-end:

1. **Custom Feature Engineering:**
   - `DateTransformer`: Extracts `Year`, `Month`, and `Season` from weather dates.
   - `DiffTransformer`: Computes differential metrics:
     - `TempDiff` = `MaxTemp` − `MinTemp`
     - `PressureDiff` = `Pressure9am` − `Pressure3pm`
     - `HumidityDiff` = `Humidity3pm` − `Humidity9am`
2. **Preprocessing & Encoding:** Numerical features are imputed using median values; categorical variables use most-frequent imputation followed by `OneHotEncoder(handle_unknown='ignore')`.
3. **Hyperparameter Tuning:** Optimized using `GridSearchCV` with 5-fold `StratifiedKFold` cross-validation targeting F1-Score (`learning_rate: 0.1`, `n_estimators: 150`, `num_leaves: 63`, `scale_pos_weight: 2`).

## 📁 Repository Structure

- `app.py` - Streamlit application interface
- `custom_transformers.py` - Feature engineering & preprocessing classes
- `weather_lgbm_pipeline.pkl` - Complete end-to-end serialized LightGBM pipeline
- `Solution.ipynb` - Notebook covering EDA, data cleaning, tuning, and evaluation
- `weatherAUS.csv` - Historical dataset containing daily weather observations
- `pyproject.toml` / `uv.lock` - Project dependency management via `uv`
- `requirements.txt` - Standard Python package requirements

## 📦 Installation & Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/Akshat-Sharma2005/Rain_in_Australia.git](https://github.com/Akshat-Sharma2005/Rain_in_Australia.git)
cd Rain_in_Australia

```

### 2. Install Dependencies

Using **uv** (recommended):

```bash
uv sync

```

Using standard **pip**:

```bash
pip install -r requirements.txt

```

### 3. Run the App

```bash
streamlit run app.py

```

## 👤 Author

* **Akshat Sharma** - [@Akshat-Sharma2005](https://github.com/Akshat-Sharma2005)

```

```
