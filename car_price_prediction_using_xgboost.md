# 🚗 Car Price Prediction using XGBoost

This project builds an **end-to-end machine learning pipeline** to predict the price of used cars based on their features such as manufacturer, model, engine details, mileage, fuel type, and more. The solution is implemented using **Python, Scikit-learn, and XGBoost**, following best practices for data preprocessing, model training, evaluation, and inference.

---

## 📌 Project Overview

The goal of this project is to:
- Clean and preprocess raw car data
- Perform feature engineering
- Train a robust regression model
- Evaluate model performance using standard metrics
- Predict the price of unseen (new) car data

The entire workflow is wrapped inside a **Scikit-learn Pipeline**, ensuring consistency between training and prediction.

---

## 🧾 Dataset Description

The dataset (`car_price_prediction.csv`) contains information about used cars. Each row represents one car.

### Target Variable
- **Price** – The selling price of the car (continuous numerical value)

### Feature Categories

#### Numerical Features
- Levy
- Prod. year
- Engine volume
- Mileage
- Cylinders
- Airbags
- Turbo (engine feature created during preprocessing)

#### Categorical Features
- Manufacturer
- Model
- Category
- Leather interior
- Fuel type
- Gear box type
- Drive wheels
- Doors
- Wheel
- Color

---

## 🔧 Step-by-Step Explanation

### 1️⃣ Importing Required Libraries

We use:
- **Pandas & NumPy** for data handling
- **Scikit-learn** for preprocessing, pipelines, evaluation
- **XGBoost** for regression modeling
- **Matplotlib & Seaborn** for visualization

These libraries together provide a complete ML workflow.

---

### 2️⃣ Loading the Dataset

The dataset is loaded using Pandas. The `ID` column is removed because it does not contribute to price prediction.

```python
df = pd.read_csv('car_price_prediction.csv')
df.drop(columns=['ID'], inplace=True)
```

---

### 3️⃣ Data Cleaning & Feature Engineering

This step converts raw text-based features into machine-learning-friendly formats.

#### Mileage
- Converted from strings like `"120000 km"` to numeric values.

#### Levy
- Replaced invalid values (e.g., `'-'`) with NaN and converted to numeric.

#### Engine Volume & Turbo
- Engine volume values like `"2.0 Turbo"` are split into:
  - `Engine volume = 2.0`
  - `Turbo = 1`

This improves model interpretability and performance.

#### Doors
- Irregular values (`"04-May"`, `">5"`) are normalized into integers.

---

### 4️⃣ Feature–Target Split

- **X (features):** All columns except `Price`
- **y (target):** Log-transformed car price

```python
y = np.log1p(df['Price'])
```

📌 **Why log transform?**
Car prices are typically right-skewed. Log transformation stabilizes variance and improves regression performance.

---

### 5️⃣ Preprocessing Pipeline

We use a `ColumnTransformer` to process numerical and categorical features differently.

#### Numerical Pipeline
- Missing values → replaced with median
- Features → standardized

#### Categorical Pipeline
- Missing values → replaced with most frequent value
- One-hot encoding applied

This ensures all features are in a format suitable for XGBoost.

---

### 6️⃣ Train–Test Split

The data is split into:
- **80% Training data**
- **20% Testing data**

This allows us to evaluate how well the model generalizes to unseen data.

---

### 7️⃣ Model Selection – XGBoost Regressor

XGBoost is chosen because:
- It handles non-linear relationships well
- It performs robustly on tabular data
- It automatically captures feature interactions

The regressor is added directly to the pipeline after preprocessing.

---

### 8️⃣ Model Training

The entire pipeline is trained using:

```python
model.fit(X_train, y_train)
```

All preprocessing steps are learned **only from training data**, preventing data leakage.

---

### 9️⃣ Model Evaluation

Predictions are made on test data and transformed back to original price scale.

Evaluation metrics:
- **RMSE (Root Mean Squared Error)** – Average prediction error in price units
- **R² Score** – Proportion of variance explained by the model

These metrics give a clear understanding of model accuracy.

---

## 🚘 Predicting the Price of a New Car

To predict a car price:

### Step 1: Create input data
```python
new_car = pd.DataFrame([{
    'Manufacturer': 'BMW',
    'Model': 'X5',
    'Category': 'Jeep',
    'Leather interior': 'Yes',
    'Fuel type': 'Diesel',
    'Gear box type': 'Automatic',
    'Drive wheels': 'AWD',
    'Doors': 4,
    'Wheel': 'Left wheel',
    'Color': 'Black',
    'Levy': 1200,
    'Prod. year': 2019,
    'Engine volume': 3.0,
    'Mileage': 75000,
    'Cylinders': 6,
    'Airbags': 8,
    'Turbo': 1
}])
```

### Step 2: Predict
```python
predicted_log_price = model.predict(new_car)
predicted_price = np.expm1(predicted_log_price)
```

The pipeline automatically applies:
- Missing value handling
- Scaling
- Encoding
- Regression

---

## 📊 Key Advantages of This Approach

✔ No manual preprocessing during prediction  
✔ Prevents data leakage  
✔ Easy to deploy in production  
✔ Clean, modular, and scalable design  

---

## 🎓 How to Explain This Project (Interview Ready)

> “I implemented an end-to-end car price prediction system using XGBoost and Scikit-learn pipelines. The model performs automated preprocessing, feature engineering, and regression, ensuring consistent and reliable predictions for unseen car data.”

---

## 🔮 Possible Improvements

- Hyperparameter tuning with `GridSearchCV`
- SHAP-based feature explainability
- Model deployment using Flask or FastAPI
- Handling high-cardinality features using target encoding

---

## ✅ Conclusion

This project demonstrates a **complete machine learning workflow**, from raw data to real-world prediction. The structured pipeline approach makes the model reliable, maintainable, and production-ready.

---

Happy Learning 🚀

