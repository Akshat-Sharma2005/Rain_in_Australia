
# 🌧️ Rain in Australia

An end-to-end machine learning application that predicts whether it will rain the following day based on historical weather observations from Australia.

The project uses a complete machine learning pipeline built with **LightGBM** and **scikit-learn**, with an interactive prediction interface powered by **Streamlit**.

---

## 📊 Model Performance

| Metric                         |      Score |
| :----------------------------- | ---------: |
| **Test Accuracy**              | **84.13%** |
| **ROC-AUC Score**              | **0.8975** |
| **Best F1-Score**              | **0.6766** |
| **Optimal Decision Threshold** |   **0.45** |

The model maintains a relatively small train-test performance gap, indicating limited overfitting.

---

## 🧠 Machine Learning Pipeline

The project uses a complete `scikit-learn` pipeline combining custom feature engineering, preprocessing, and model training.

### Feature Engineering

Custom transformers are used to extract meaningful information from the raw weather data:

* `DateTransformer`

  * Extracts `Year`, `Month`, and `Season` from the date.

* `DiffTransformer`

  * Calculates temperature difference:

    ```text
    TempDiff = MaxTemp - MinTemp
    ```

  * Calculates pressure difference:

    ```text
    PressureDiff = Pressure9am - Pressure3pm
    ```

  * Calculates humidity difference:

    ```text
    HumidityDiff = Humidity3pm - Humidity9am
    ```

### Data Preprocessing

* Numerical features:

  * Missing values handled using median imputation.

* Categorical features:

  * Missing values handled using most-frequent imputation.
  * Encoded using `OneHotEncoder(handle_unknown="ignore")`.

All preprocessing steps are integrated into the final machine learning pipeline.

---

## ⚙️ Model & Hyperparameter Tuning

The model uses:

```text
LGBMClassifier
```

Hyperparameters were optimized using:

```text
GridSearchCV
```

with:

* **5-fold Stratified Cross-Validation**
* **F1-Score** as the optimization metric

### Selected Parameters

```python
{
    "learning_rate": 0.1,
    "n_estimators": 150,
    "num_leaves": 63,
    "scale_pos_weight": 2
}
```

The decision threshold was further optimized to **0.45** to improve the F1-score.

---

## 🔍 Important Features

The most influential features identified by the model include:

* `Pressure3pm`
* `PressureDiff`
* `Humidity3pm`
* `HumidityDiff`
* `Sunshine`
* `WindGustSpeed`
* `TempDiff`

These features highlight the importance of atmospheric pressure, humidity, sunshine, wind, and temperature variation in predicting next-day rainfall.

---

## 🛠️ Tech Stack

* **Python**
* **LightGBM**
* **scikit-learn**
* **pandas**
* **NumPy**
* **Streamlit**
* **uv / pip**

---

## 📁 Project Structure

```text
Rain_in_Australia/
│
├── app.py
│   └── Streamlit web application
│
├── custom_transformers.py
│   └── Custom feature engineering transformers
│
├── Solution.ipynb
│   └── EDA, preprocessing, model training,
│       hyperparameter tuning, and evaluation
│
├── weather_lgbm_pipeline.pkl
│   └── Serialized end-to-end ML pipeline
│
├── weatherAUS.csv
│   └── Historical Australian weather dataset
│
├── pyproject.toml
├── uv.lock
├── requirements.txt
└── README.md
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Akshat-Sharma2005/Rain_in_Australia.git

cd Rain_in_Australia
```

### 2. Install Dependencies

Using `pip`:

```bash
pip install -r requirements.txt
```

Or using `uv`:

```bash
uv sync
```

### 3. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, allowing you to enter weather conditions and receive a prediction for whether it will rain the following day.

---

## 🎯 Key Learnings

This project demonstrates practical experience with:

* End-to-end machine learning pipelines
* Custom scikit-learn transformers
* Feature engineering for time-series weather data
* Handling missing numerical and categorical data
* LightGBM classification
* Hyperparameter tuning with cross-validation
* F1-score and ROC-AUC evaluation
* Decision threshold optimization
* Model serialization
* Deploying machine learning models with Streamlit



