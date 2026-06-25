# House Price Prediction using Linear Regression

## Project Overview

This project predicts house prices using a Linear Regression model. It demonstrates the complete machine learning workflow, including data preprocessing, exploratory data analysis (EDA), feature engineering, model training, evaluation, and visualization.


---

## Dataset

Dataset Used:
- kc_house_data.csv

The dataset contains information about houses, including:

- Price
- Bedrooms
- Bathrooms
- Floors
- Square Footage
- Zipcode
- Year Built
- Location
- Other house-related features

Target Variable:
- **price**

---

## Project Workflow

### 1. Data Loading
- Loaded dataset using Pandas.

### 2. Exploratory Data Analysis (EDA)
- Displayed dataset preview
- Checked dataset shape
- Displayed column names
- Checked missing values

### 3. Data Preprocessing
- Handled missing values
- Removed price outliers using the IQR method
- Encoded categorical feature (`zipcode`)
- Selected relevant features

### 4. Data Splitting
- Split the dataset into training and testing sets.

### 5. Feature Scaling
- Standardized feature values using StandardScaler.

### 6. Model Training
- Linear Regression

### 7. Model Evaluation

The following evaluation metrics were calculated:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### 8. Visualization

The project includes:

- Actual vs Predicted House Prices
- House Price Distribution Histogram

---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

---

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Run the Python file:

```bash
python house_price_prediction.py
```

---

## Project Structure

```
OptimusAutomate_HousePricePrediction
│
├── house_price_prediction.py
├── kc_house_data.csv
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Learning Outcomes

This project demonstrates:

- Exploratory Data Analysis (EDA)
- Data Cleaning
- Missing Value Handling
- Outlier Detection
- Feature Selection
- Feature Scaling
- Linear Regression
- Model Evaluation
- Data Visualization

---

## Author

**Umer Karamat**

Machine Learning Virtual Internship

Optimus Automate