# Retail Demand Forecasting and Optimization using Time Series Analysis

## Project Overview
This project, conducted in June 2025, focuses on forecasting retail demand and optimizing inventory using time series analysis. By analyzing historical sales data, predictive models are developed to enhance supply chain efficiency, reduce stockouts, and prevent overstocking. A Streamlit dashboard provides real-time forecasting and product-level insights for actionable decision-making.

## Objectives
- Analyze time series data to identify trends, seasonality, and stationarity.  
- Compare multiple time series forecasting models to achieve high predictive accuracy.  
- Develop an interactive dashboard for real-time demand forecasting and inventory optimization insights.  

## Dataset
The dataset contains historical retail sales data with:
- **Features**: Sales data (daily/weekly), product IDs, timestamps, and external factors such as promotions or economic indicators.  
- **Target Variable**: Sales or demand values for forecasting.  
- **Characteristics**: Exhibits trends, seasonality, and potential non-stationarity.  

## Methodology

### Exploratory Data Analysis (EDA)
- **ADF Test**: Assessed stationarity of the time series.  
- **KPSS Test**: Confirmed stationarity or trend-stationarity.  
- **Seasonal Decomposition**: Identified trends, seasonality, and residuals to guide model selection.  

### Data Preprocessing
- **Stationarity Handling**: Applied differencing or transformations (e.g., log) based on test results.  
- **Feature Engineering**: Extracted time-based features (day, month, year) and added external variables (holidays, promotions).  
- **Data Splitting**: Divided data into training and test sets.  

### Model Training and Evaluation
Models compared:
- **ARIMA**: Baseline model for non-seasonal series.  
- **SARIMA**: Seasonal extension of ARIMA.  
- **Prophet**: Captures trends, seasonality, and holidays.  

**Metrics**: Prophet achieved RMSE of **7.5K**, a **60% reduction** compared to ARIMA.  

### Streamlit Dashboard
- **Functionality**: Interactive filters for product-level insights and real-time forecasting.  
- **Features**: Visualizations of forecasted demand, actual vs. predicted sales, and inventory recommendations.  
- **Libraries**: Streamlit, Plotly, Matplotlib.  

## Results
- **EDA Insights**: ADF and KPSS confirmed non-stationarity; seasonal decomposition revealed strong trends and seasonality.  
- **Model Performance**: Prophet outperformed ARIMA and SARIMA, achieving RMSE of 7.5K.  
- **Streamlit Dashboard**: Provides real-time forecasts with dynamic filters and inventory optimization recommendations.  
- **Impact**: Improves retail decision-making, reduces costs, and increases supply chain efficiency.  

## Requirements
```bash
pip install pandas numpy statsmodels prophet streamlit plotly matplotlib seaborn scipy
