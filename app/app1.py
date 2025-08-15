# app/dashboard.py

import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX




st.set_page_config(page_title="Superstore SCM Dashboard", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv('D:\ML PROJECTS\superstore-operations-analytics\data\superstore_cleaned.csv', parse_dates=['Order Date', 'Ship Date'])
    df['Lead Time'] = (df['Ship Date'] - df['Order Date']).dt.days
    df['Month'] = df['Order Date'].dt.to_period("M").astype(str)
    return df

df = load_data()

st.title("📦 Superstore Supply Chain & Operations Dashboard")

# Sidebar filters
st.sidebar.header("🔎 Filter")
category = st.sidebar.multiselect("Select Category", df['Category'].unique(), default=df['Category'].unique())
ship_mode = st.sidebar.multiselect("Select Ship Mode", df['Ship Mode'].unique(), default=df['Ship Mode'].unique())
segment = st.sidebar.multiselect("Select Segment", df['Segment'].unique(), default=df['Segment'].unique())
st.sidebar.markdown("📅 Forecast Settings")
forecast_horizon = st.sidebar.slider("Select Forecast Horizon (months)", min_value=3, max_value=12, value=6, step=1)


df_filtered = df[
    (df['Category'].isin(category)) &
    (df['Ship Mode'].isin(ship_mode)) &
    (df['Segment'].isin(segment))
]


# KPIs
st.subheader("📊 Key Metrics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Sales", f"${df_filtered['Sales'].sum():,.0f}")
col2.metric("Total Profit", f"${df_filtered['Profit'].sum():,.0f}")
col3.metric("Avg. Lead Time", f"{df_filtered['Lead Time'].mean():.2f} days")
col4.metric("Total Orders", df_filtered['Order ID'].nunique())

# Monthly Sales Trend
st.markdown("### 📈 Monthly Sales Trend")
sales_trend = df_filtered.groupby('Month')['Sales'].sum().reset_index()
fig1 = px.line(sales_trend, x='Month', y='Sales', title="Monthly Sales")
st.plotly_chart(fig1, use_container_width=True)

# =========================================
# 🔮 Sales Forecast (Separate Section)
# =========================================

st.markdown("### 🔮 Forecasted Sales for Next 6 Months")

# Ensure datetime
df_filtered['Order Date'] = pd.to_datetime(df_filtered['Order Date'])

# Group monthly sales
monthly_sales = df_filtered.set_index('Order Date').resample('M')['Sales'].sum()
train = monthly_sales[:-6]
# Run ARIMA model only if we have enough months
if len(monthly_sales) >= 24:
    # Fit ARIMA
    model_sarima = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,12))
    model_sarima_fit = model_sarima.fit()


    forecast = model_sarima_fit.forecast(steps=forecast_horizon)


    # Prepare forecast dates
    future_dates = pd.date_range(start=monthly_sales.index[-1] + pd.offsets.MonthEnd(1), periods=forecast_horizon, freq='M')

    forecast_df = pd.DataFrame({'Month': future_dates, 'Sales': forecast.values})

    # Plot forecast
    fig_forecast = px.line(forecast_df, x='Month', y='Sales', markers=True,
                           title="🔮 Next 6 Months Sales Forecast (SARIMA)",
                           labels={'Sales': 'Forecasted Sales'})
    fig_forecast.update_traces(line=dict(dash='dash', color='orange'))
    st.plotly_chart(fig_forecast, use_container_width=True)

    # Optional: Show next month KPI
    st.info(f"📊 Expected Sales in {future_dates[0].strftime('%B %Y')}: **${forecast.values[0]:,.0f}**")

else:
    st.warning("Not enough historical data for forecasting. Need at least 24 months.")



# Lead Time by Ship Mode
st.markdown("### ⏱️ Lead Time by Ship Mode")
lead_time_chart = df_filtered.groupby('Ship Mode')['Lead Time'].mean().reset_index()
fig2 = px.bar(lead_time_chart, x='Ship Mode', y='Lead Time', color='Ship Mode', title="Average Lead Time by Ship Mode")
st.plotly_chart(fig2, use_container_width=True)

# Discount vs Profit Scatter
st.markdown("### 💸 Discount vs Profit by Category")
fig3 = px.scatter(df_filtered, x='Discount', y='Profit', color='Category', hover_data=['Sub-Category'], title="Discount vs Profit")
st.plotly_chart(fig3, use_container_width=True)

# Top Products by Turnover
st.markdown("### 🚚 Top Products by Turnover Ratio")
product_perf = df_filtered.groupby('Product Name').agg({'Sales': 'sum', 'Quantity': 'sum', 'Profit': 'sum'})
product_perf['Turnover Ratio'] = product_perf['Sales'] / product_perf['Quantity']
top_turnover = product_perf.sort_values('Turnover Ratio', ascending=False).head(10).reset_index()
fig4 = px.bar(top_turnover, x='Product Name', y='Turnover Ratio', title="Top 10 Products by Turnover Ratio")
st.plotly_chart(fig4, use_container_width=True)

# Footer
st.markdown("---")
st.caption("Created by Syed Feraz Qamar | Supply Chain & Operations Analytics Project")