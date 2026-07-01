import streamlit as st
import pandas as pd
import plotly.express as px

# NASLOV DASHBOARDA
st.title("BI dashboard - analiza kompanije Philip Morris")

# =========================
# UČITAVANJE PODATAKA
# =========================
df = pd.read_csv("Sample - Superstore.csv", encoding="latin1")

# Pretvaranje kolone u datum
df['Order Date'] = pd.to_datetime(df['Order Date'])

# Dodavanje novih kolona (za analizu)
df['Year'] = df['Order Date'].dt.year
df['Month'] = df['Order Date'].dt.month

# =========================
# FILTERI
# =========================
st.sidebar.header("Filteri")

year = st.sidebar.selectbox("Odaberi godinu", sorted(df['Year'].unique()))
region = st.sidebar.selectbox("Odaberi regiju", df['Region'].unique())

# Filtriranje podataka
filtered_df = df[(df['Year'] == year) & (df['Region'] == region)]

# =========================
# SIMULACIJA PMI KATEGORIJA
# =========================
def map_category(cat):
    if cat == "Technology":
        return "Bezdimni proizvodi"
    else:
        return "Tradicionalni proizvodi"

filtered_df['PMI_Category'] = filtered_df['Category'].apply(map_category)

# =========================
# SIMULACIJA PMI PROIZVODNIH GRUPA
# =========================
product_mapping = {
    "Technology": "IQOS uređaji",
    "Furniture": "Tradicionalni duhanski proizvodi",
    "Office Supplies": "Prateći proizvodi i oprema"
}

filtered_df['PMI_Product_Group'] = filtered_df['Category'].map(product_mapping)

# =========================
# KPI
# =========================
total_sales = filtered_df['Sales'].sum()
total_profit = filtered_df['Profit'].sum()

st.subheader("Ključni pokazatelji")

col1, col2 = st.columns(2)

col1.metric("Ukupan prihod", f"{total_sales:,.0f} KM")
col2.metric("Ukupan profit", f"{total_profit:,.0f} KM")

# dodatni KPI
profit_margin = (total_profit / total_sales) * 100 if total_sales != 0 else 0
orders_count = filtered_df['Order ID'].nunique()

col3, col4 = st.columns(2)
col3.metric("Profitna marža", f"{profit_margin:.1f}%")
col4.metric("Broj narudžbi", orders_count)

# =========================
# GRAFIKON 1 — PRIHOD PO REGIJI
# =========================
sales_region = filtered_df.groupby('Region')['Sales'].sum().reset_index()

fig_region = px.bar(
    sales_region,
    x='Region',
    y='Sales',
    title='Prihod po regiji'
)

st.plotly_chart(fig_region)

# =========================
# GRAFIKON 2 — MJESEČNI TREND
# =========================
sales_trend = filtered_df.groupby(
    filtered_df['Order Date'].dt.to_period('M')
)['Sales'].sum().reset_index()

sales_trend['Order Date'] = sales_trend['Order Date'].astype(str)

fig_trend = px.line(
    sales_trend,
    x='Order Date',
    y='Sales',
    title='Mjesečni trend prihoda'
)

st.plotly_chart(fig_trend)

# =========================
# GRAFIKON 3 — STRUKTURA PRODAJE
# =========================
sales_category = filtered_df.groupby('PMI_Product_Group')['Sales'].sum().reset_index()

fig_category = px.pie(
    sales_category,
    names='PMI_Product_Group',
    values='Sales',
    title='Struktura prodaje po grupama proizvoda'
)

st.plotly_chart(fig_category)

# =========================
# GRAFIKON 4 — PRODAJA PO GRUPAMA
# =========================
top_products = filtered_df.groupby('PMI_Product_Group')['Sales'].sum().reset_index()
top_products = top_products.sort_values(by='Sales', ascending=True)

fig_top = px.bar(
    top_products,
    x='Sales',
    y='PMI_Product_Group',
    orientation='h',
    title='Prodaja po grupama proizvoda'
)

fig_top.update_layout(yaxis_title="")
st.plotly_chart(fig_top)

# =========================
# GRAFIKON 5 — TRADICIONALNI VS BEZDIMNI
# =========================
pmi_sales = filtered_df.groupby('PMI_Category')['Sales'].sum().reset_index()

fig_pmi = px.pie(
    pmi_sales,
    names='PMI_Category',
    values='Sales',
    title='Udio tradicionalnih i bezdimnih proizvoda'
)

st.plotly_chart(fig_pmi)

# =========================
# FORECAST (PRODUŽENJE U BUDUĆNOST)
# =========================

from sklearn.linear_model import LinearRegression
import numpy as np

# mjesečna prodaja
forecast_df = filtered_df.groupby(
    filtered_df['Order Date'].dt.to_period('M')
)['Sales'].sum().reset_index()

forecast_df['Order Date'] = forecast_df['Order Date'].dt.to_timestamp()

# pravimo numerički indeks mjeseca: 0, 1, 2, 3...
forecast_df['Month_Index'] = range(len(forecast_df))

X = forecast_df[['Month_Index']]
y = forecast_df['Sales']

# treniranje jednostavnog modela
model = LinearRegression()
model.fit(X, y)

# naredna 3 mjeseca
future_index = np.array(range(len(forecast_df), len(forecast_df) + 3)).reshape(-1, 1)

future_dates = pd.date_range(
    start=forecast_df['Order Date'].max() + pd.offsets.MonthBegin(1),
    periods=3,
    freq='MS'
)

future_sales = model.predict(future_index)

future_df = pd.DataFrame({
    'Order Date': future_dates,
    'Predikcija': future_sales
})

fig_forecast = px.line(
    forecast_df,
    x='Order Date',
    y='Sales',
    title='Predikcija prodaje na osnovu linearnog trenda'
)

fig_forecast.add_scatter(
    x=future_df['Order Date'],
    y=future_df['Predikcija'],
    mode='lines+markers',
    name='Predikcija',
    line=dict(dash='dash', width=3)
)

st.plotly_chart(fig_forecast)