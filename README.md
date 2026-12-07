# Supply Chain Demand Forecasting AI

An AI-powered demand forecasting and analytics platform designed to analyze historical retail sales and predict future product demand across multiple stores.

## Project Overview

This project uses historical retail sales data from the Corporación Favorita dataset to understand demand patterns and generate future sales predictions.

It combines machine learning, time-series features, recursive forecasting and an interactive Streamlit dashboard to support demand-based planning.

## Key Features

- Historical sales data analysis
- Data preprocessing and feature engineering
- Lag-based demand features
- Random Forest forecasting model
- 16-day recursive demand forecasting
- Model performance comparison
- Interactive five-page Streamlit dashboard
- Store-level and product-family demand analysis

## Machine Learning

**Algorithm:** Random Forest Regressor

The forecasting model uses historical features such as:
- Previous-day sales
- Previous 7-day sales
- 7-day rolling average
- Product family information

### Model Performance

| Model | MAE | RMSE |
|---|---:|---:|
| Random Forest with Historical Features | 69.04 | 231.50 |
| Random Forest Baseline | 97.13 | 310.00 |
| Average-sales Benchmark | 143.64 | 506.74 |

The 15-day recursive validation achieved:
- MAE: 95.70
- RMSE: 323.57
- R²: 0.9324

*Note: One-day-ahead validation and recursive validation use different evaluation methods.*

## Dashboard

The Streamlit dashboard contains five sections:

1. **Command Centre** – Overall sales and forecast overview.
2. **Demand Explorer** – Explore historical demand by product family or store.
3. **Forecast Studio** – View future demand predictions.
4. **Model Laboratory** – Compare model performance and validation results.
5. **Decision Intelligence** – Explore historical sales leaders and forecasted demand opportunities.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Plotly
- Streamlit
- Joblib

## Project Structure

```text
Supply-Chain-Demand-Forecasting/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── src/
│   └── data_processing/
│
├── tests/
│
├── .streamlit/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project

```bash
cd Supply-Chain-Demand-Forecasting
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the dashboard

```bash
python -m streamlit run dashboard/app.py
```

*The dashboard also requires the prepared processed data and trained model-comparison files to be present in their expected project folders.*

## Dataset

**Corporación Favorita Grocery Sales Forecasting**

The dataset contains historical retail sales information across stores and product families.

## Important Note

This project focuses on demand forecasting. The dataset does not contain actual inventory-on-hand information, so the dashboard does not claim to provide verified stockout alerts or inventory measurements.

## Author

Developed as an AI and machine learning project.