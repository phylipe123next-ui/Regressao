import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
import requests

# Configuração da página
st.set_page_config(page_title="BTC Cycle Navigation Dashboard", layout="wide", initial_sidebar_state="collapsed")

# Estilo Dark Mode
st.markdown("""
    <style>
    .stApp { background-color: #0b0e11; color: #e0e0e0; }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    </style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=3600)
def load_btc_data():
    # 1. Histórico antigo (2010-2014) via Blockchain.info
    url = "https://api.blockchain.info/charts/market-price?timespan=all&format=json&sampled=false"
    resp = requests.get(url).json()
    df_old = pd.DataFrame(resp['values'])
    df_old['Date'] = pd.to_datetime(df_old['x'], unit='s').dt.normalize()
    df_old = df_old[['Date', 'y']].rename(columns={'y': 'Close'})
    df_old = df_old[df_old['Close'] > 0]

    # 2. Dados recentes até hoje via Yahoo Finance
    btc_yf = yf.download("BTC-USD", start="2014-09-17", progress=False)
    if isinstance(btc_yf.columns, pd.MultiIndex):
        btc_yf.columns = btc_yf.columns.get_level_values(0)
    df_new = btc_yf[['Close']].reset_index()
    df_new['Date'] = pd.to_datetime(df_new['Date']).dt.tz_localize(None).dt.normalize()

    # Unir datasets
    df = pd.concat([df_old[df_old['Date'] < '2014-09-17'], df_new]).drop_duplicates(subset=['Date']).sort_values('Date')
    df = df.dropna().reset_index(drop=True)
    
    # Variáveis logarítmicas
    df['days'] = (df['Date'] - df['Date'].min()).dt.days + 1
    df['log_t'] = np.log(df['days'])
    df['log_p'] = np.log(df['Close'])
    
    # Médias Móveis (em dias aproximados para série diária contínua)
    # 20W SMA = 140 dias | 21W EMA = 147 dias | 200D SMA = 200 dias | 200W SMA = 1400 dias
    df['SMA_20W'] = df['Close'].rolling(window=140).mean()
    df['EMA_21W'] = df['Close'].ewm(span=147, adjust=False).mean()
    df['SMA_200D'] = df['Close'].rolling(window=200).mean()
    df['SMA_200W'] = df['Close'].rolling(window=1400, min_periods=200).mean()
    
    return df

@st.cache_data(ttl=3600)
def calculate_models(df, future_days=365):
    quantiles = [0.01, 0.10, 0.25, 0.50, 0.75, 0.95, 0.99]
    
    # Estender datas para projeção futura
    last_date = df['Date'].max()
    last_day_num = df['days'].max()
    
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=future_days)
    df_future = pd.DataFrame({
        'Date': future_dates,
        'days': np.arange(last_day_num + 1, last_day_num + future_days + 1)
    })
    df_future['log_t'] = np.log(df_future['days'])
    
    df_all = pd.concat([
        df[['Date', 'Close', 'days', 'log_t', 'log_p', 'SMA_20W', 'EMA_21W', 'SMA_200D', 'SMA_200W']], 
        df_future
    ], ignore_index=True)
    
    # Regressão Quantílica Quadrática
    preds = {}
    for q in quantiles:
        mod = smf.quantreg('log_p ~ log_t + I(log_t**2)', df)
        res = mod.fit(q=q, max_iter=2000)
        preds[q] = res.predict(df_all)
        
    pred_df = pd.DataFrame(preds)
    
    # Reordenação dos Quantis (Rearranged Quantile Estimates)
    sorted_vals = np.sort(pred_df.values, axis=1)
    for i, q in enumerate(quantiles):
        df_all[f'Q{int(q*100)}'] = np.exp(sorted_vals[:, i])
        
    # Linhas de Tail Risk (pavios históricos abaixo de Q1)
    df_all['Wick_Nov22'] = df_all['Q1'] * (1 - 0.0735)
    df_all['Wick_Mar20'] = df_all['Q1'] * (1 - 0.1740)
    df_all['Wick_Aug15'] = df_all['Q1'] * (1 - 0.2260)
    df_all['Wick_Aug10'] = df_all['Q1'] * (1 - 0.3460)
    
    # --- CÁLCULO DA MÉTRICA DE RISCO (0.0 a 1.0) ---
    # 1. Posição logarítmica normalizada entre Q1 e Q99 (peso 50%)
    log_q1 = np.log(df_all['Q1'])
    log_q99 = np.log(df_all['Q99'])
    r_quantile = (df_all['log_p'] - log_q1) / (log_q99 - log_q1)
    
    # 2. Extensão logarítmica face à 200W SMA (peso 30%)
    # Rácio histórico log(Close/200W_SMA) varia tipicamente entre -0.3 (fundo) e +1.6 (topo)
    log_200w = np.log(df_all['Close'] / df_all['SMA_200W'])
    r_200w = (log_200w - (-0.25)) / (1.55 - (-0.25))
    
    # 3. Mayer Multiple normalizado (Close / 200D SMA) (peso 20%)
    # Varia tipicamente entre 0.5 (fundo) e 2.6 (topo)
    mayer = df_all['Close'] / df_all['SMA_200D']
    r_mayer = (mayer - 0.55) / (2.50 - 0.55)
    
    # Combinar e limitar estritamente entre 0.0 e 1.0
    raw_risk = 0.50 * r_quantile + 0.30 * r_200w + 0.20 * r_mayer
    df_all['Risk'] = np.clip(raw_risk, 0.0, 1.0)
    
    return df_all

def get_risk_zone(risk_val):
    if risk_val < 0.20:
        return "🟢 Acumulação Agressiva (< 0.20)"
    elif risk_val < 0.35:
        return "🟢 Zona de Compra / DCA (0.20 - 0.35)"
    elif risk_val < 0.65:
        return "⚪ Zona Neutra / Hold (0.35 - 0.65)"
    elif risk_val < 0.80:
        return "🟠 Início de Realização (0.65 - 0.80)"
    else:
        return "🔴 Euforia / Venda Forte (> 0.80)"

# Executar cálculos
with st.spinner("A processar modelos quantílicos e métricas de risco..."):
    df_raw = load_btc_data()
    df_model = calculate_models(df_raw, future_days=365)

latest = df_
