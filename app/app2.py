import streamlit as st
import pandas as pd
import plotly.express as px
from prophet import Prophet
from prophet.plot import plot_plotly
import pickle

# Set wide layout
st.set_page_config(layout="wide")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("D:\ML PROJECTS\superstore-operations-analytics\Superstore (1).xlsx", parse_dates=["Order Date"])
    df["Order Month"] = df["Order Date"].dt.to_period("M").dt.to_timestamp()
    return df

df = load_data()

# Sidebar - Filters
st.sidebar.header("📊 Filters")
selected_region = st.sidebar.selectbox("Region", options=["All"] + sorted(df["Region"].unique()))
selected_category = st.sidebar.selectbox("Category", options=["All"] + sorted(df["Category"].unique()))

# Filter data
filtered_df = df.copy()
if selected_region != "All":
    filtered_df = filtered_df[filtered_df["Region"] == selected_region]
if selected_category != "All":
    filtered_df = filtered_df[filtered_df["Category"] == selected_category]

# Forecast Panel
st.title("🔮 Sales Forecasting and Business Insights Dashboard")

st.subheader("1️⃣ Monthly Sales Forecast using Facebook Prophet")

# Prepare data for Prophet
monthly_sales = (
    filtered_df.groupby("Order Month")["Sales"]
    .sum()
    .reset_index()
    .rename(columns={"Order Month": "ds", "Sales": "y"})
)

# Train or load model
with st.spinner("Training Forecast Model..."):
    m = Prophet()
    m.fit(monthly_sales)

    future = m.make_future_dataframe(periods=6, freq="M")
    forecast = m.predict(future)

# Plot forecast
fig1 = plot_plotly(m, forecast)
st.plotly_chart(fig1, use_container_width=True)

# Show components
with st.expander("Forecast Components"):
    fig2 = m.plot_components(forecast)
    st.write(fig2)

# KPIs Panel
st.subheader("2️⃣ Key Performance Indicators (KPIs)")

col1, col2, col3 = st.columns(3)
col1.metric("Total Sales", f"${filtered_df['Sales'].sum():,.0f}")
col2.metric("Total Profit", f"${filtered_df['Profit'].sum():,.0f}")
col3.metric("Total Quantity", int(filtered_df["Quantity"].sum()))

# Visualizations
st.subheader("3️⃣ Business Trends")

tab1, tab2 = st.tabs(["📦 Shipping Mode Analysis", "🌍 Regional Sales & Profit"])

with tab1:
    ship_plot = (
        filtered_df.groupby("Ship Mode")[["Sales", "Profit"]]
        .sum()
        .reset_index()
        .melt(id_vars="Ship Mode", var_name="Metric", value_name="Value")
    )
    fig3 = px.bar(ship_plot, x="Ship Mode", y="Value", color="Metric", barmode="group")
    st.plotly_chart(fig3, use_container_width=True)

with tab2:
    region_plot = (
        filtered_df.groupby("Region")[["Sales", "Profit"]]
        .sum()
        .reset_index()
        .melt(id_vars="Region", var_name="Metric", value_name="Value")
    )
    fig4 = px.bar(region_plot, x="Region", y="Value", color="Metric", barmode="group")
    st.plotly_chart(fig4, use_container_width=True)

st.caption("📁 Built with Prophet, Plotly & Streamlit")
