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

latest = df_model.dropna(subset=['Close']).iloc[-1]
risk_now = latest['Risk']
bmsb_low = min(latest['SMA_20W'], latest['EMA_21W'])
bmsb_high = max(latest['SMA_20W'], latest['EMA_21W'])
trend_status = "Acima da BMSB (Bullish)" if latest['Close'] > bmsb_high else ("Dentro da BMSB (Teste)" if latest['Close'] >= bmsb_low else "Abaixo da BMSB (Bearish)")

# Cabeçalho e Cartões de Métricas
st.markdown("### Bitcoin Cycle Navigation: Asymmetric Quantile Fan, Risk & BMSB")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Preço Atual BTC", f"${latest['Close']:,.0f}", trend_status)
col2.metric("Métrica de Risco (0-1)", f"{risk_now:.3f}", get_risk_zone(risk_now))
col3.metric("Bull Market Support Band", f"${bmsb_low:,.0f} - ${bmsb_high:,.0f}", "20W SMA / 21W EMA")
col4.metric("Range Estrutural (Q1 - Q99)", f"${latest['Q1']:,.0f} - ${latest['Q99']:,.0f}", f"Mediana Q50: ${latest['Q50']:,.0f}")

# Controlos de Visualização
ctrl1, ctrl2 = st.columns([2, 1])
with ctrl1:
    timeframe = st.radio(
        "Janela Temporal:", 
        ["Últimos 18 Meses + Projeção", "Desde 2017", "Histórico Completo (2010+)"], 
        horizontal=True
    )
with ctrl2:
    show_bmsb = st.checkbox("Mostrar Bull Market Support Band (20W/21W)", value=True)

if timeframe == "Últimos 18 Meses + Projeção":
    plot_df = df_model[df_model['Date'] >= (pd.Timestamp.now() - pd.DateOffset(months=18))]
elif timeframe == "Desde 2017":
    plot_df = df_model[df_model['Date'] >= '2017-01-01']
else:
    plot_df = df_model

# Criar Subplots (Gráfico Principal em cima + Gráfico de Risco em baixo)
fig = make_subplots(
    rows=2, cols=1, 
    shared_xaxes=True, 
    vertical_spacing=0.05, 
    row_heights=[0.75, 0.25],
    subplot_titles=("Asymmetric Quantile Regression Fan & Price", "Métrica de Risco Dinâmica (0.0 - 1.0)")
)

# --- PAINEL 1: LEQUE QUANTÍLICO E PREÇO ---
# Bandas superiores
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q99'], name='Q99 (99th)', line=dict(color='#ff4d4d', width=1.2)), row=1, col=1)
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q95'], name='Q95 (95th)', line=dict(color='#ff8080', width=1), fill='tonexty', fillcolor='rgba(255, 77, 77, 0.14)'), row=1, col=1)
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q75'], name='Q75 (75th)', line=dict(color='#aaaaaa', width=0.8), fill='tonexty', fillcolor='rgba(255, 128, 128, 0.06)'), row=1, col=1)

# Mediana
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q50'], name='Q50 (Median)', line=dict(color='#ffffff', width=1.2)), row=1, col=1)

# Bandas inferiores
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q25'], name='Q25 (25th)', line=dict(color='#99e699', width=0.8)), row=1, col=1)
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q10'], name='Q10 (10th)', line=dict(color='#4dff88', width=1), fill='tonexty', fillcolor='rgba(77, 255, 136, 0.06)'), row=1, col=1)
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q1'], name='Q1 (1st)', line=dict(color='#00cc44', width=1.2), fill='tonexty', fillcolor='rgba(77, 255, 136, 0.14)'), row=1, col=1)

# Tail Risk Wicks
wicks = [
    ('Wick_Nov22', 'Q1 - 7.35% (Nov 22)', '#ffd11a'),
    ('Wick_Mar20', 'Q1 - 17.4% (Mar 20)', '#ffaa00'),
    ('Wick_Aug15', 'Q1 - 22.6% (Aug 15)', '#ff8000'),
    ('Wick_Aug10', 'Q1 - 34.6% (Aug 10)', '#cc5200')
]
for col, label, color in wicks:
    fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df[col], name=label, line=dict(color=color, width=0.9, dash='dash'), visible='legendonly'), row=1, col=1)

# Bull Market Support Band (20W SMA + 21W EMA)
if show_bmsb:
    fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['SMA_20W'], name='20W SMA (BMSB)', line=dict(color='#ff3333', width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['EMA_21W'], name='21W EMA (BMSB)', line=dict(color='#33cc33', width=1.5), fill='tonexty', fillcolor='rgba(255, 200, 0, 0.18)'), row=1, col=1)

# Preço do Bitcoin
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Close'], name='Bitcoin Price', line=dict(color='#5c9aff', width=2)), row=1, col=1)

# --- PAINEL 2: MÉTRICA DE RISCO (0 a 1) ---
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Risk'], name='Risk Metric', line=dict(color='#00d4ff', width=1.8)), row=2, col=1)

# Zonas horizontais de referência no gráfico de risco
fig.add_hrect(y0=0.0, y1=0.30, fillcolor="rgba(0, 255, 100, 0.12)", line_width=0, row=2, col=1)
fig.add_hrect(y0=0.70, y1=1.0, fillcolor="rgba(255, 50, 50, 0.12)", line_width=0, row=2, col=1)
fig.add_hline(y=0.30, line_dash="dot", line_color="#00cc44", line_width=1, row=2, col=1)
fig.add_hline(y=0.70, line_dash="dot", line_color="#ff4d4d", line_width=1, row=2, col=1)

# Layout Geral
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0b0e11",
    plot_bgcolor="#0b0e11",
    height=820,
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    margin=dict(l=20, r=20, t=40, b=20)
)

fig.update_yaxes(type="log", title_text="Preço ($)", gridcolor='#1e2229', tickprefix="$", row=1, col=1)
fig.update_yaxes(range=[0, 1], title_text="Risco (0-1)", gridcolor='#1e2229', tickvals=[0, 0.2, 0.3, 0.5, 0.7, 0.8, 1.0], row=2, col=1)
fig.update_xaxes(gridcolor='#1e2229')

st.plotly_chart(fig, use_container_width=True)
