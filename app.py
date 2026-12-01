import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import plotly.graph_objects as go
import yfinance as yf
import requests

# Configuração da página
st.set_page_config(page_title="BTC Asymmetric Quantile Fan", layout="wide", initial_sidebar_state="collapsed")

# Estilo Dark Mode limpo
st.markdown("""
    <style>
    .stApp { background-color: #0b0e11; color: #e0e0e0; }
    </style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=3600)  # Atualiza os dados a cada 1 hora
def load_btc_data():
    # 1. Histórico antigo (2010-2014) via Blockchain.info API (gratuita e sem chave)
    url = "https://api.blockchain.info/charts/market-price?timespan=all&format=json&sampled=false"
    resp = requests.get(url).json()
    df_old = pd.DataFrame(resp['values'])
    df_old['Date'] = pd.to_datetime(df_old['x'], unit='s').dt.normalize()
    df_old = df_old[['Date', 'y']].rename(columns={'y': 'Close'})
    df_old = df_old[df_old['Close'] > 0]

    # 2. Dados recentes até ao minuto atual via Yahoo Finance
    btc_yf = yf.download("BTC-USD", start="2014-09-17", progress=False)
    if isinstance(btc_yf.columns, pd.MultiIndex):
        btc_yf.columns = btc_yf.columns.get_level_values(0)
    df_new = btc_yf[['Close']].reset_index()
    df_new['Date'] = pd.to_datetime(df_new['Date']).dt.tz_localize(None).dt.normalize()

    # Juntar os dois datasets sem duplicados
    df = pd.concat([df_old[df_old['Date'] < '2014-09-17'], df_new]).drop_duplicates(subset=['Date']).sort_values('Date')
    df = df.dropna().reset_index(drop=True)
    
    # Dias desde o início (t) e transformações logarítmicas
    df['days'] = (df['Date'] - df['Date'].min()).dt.days + 1
    df['log_t'] = np.log(df['days'])
    df['log_p'] = np.log(df['Close'])
    return df

@st.cache_data(ttl=3600)
def calculate_quantiles(df, future_days=365):
    quantiles = [0.01, 0.10, 0.25, 0.50, 0.75, 0.95, 0.99]
    
    # Criar dataframe estendido para projetar o leque no futuro
    last_date = df['Date'].max()
    last_day_num = df['days'].max()
    
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=future_days)
    df_future = pd.DataFrame({
        'Date': future_dates,
        'days': np.arange(last_day_num + 1, last_day_num + future_days + 1)
    })
    df_future['log_t'] = np.log(df_future['days'])
    
    df_all = pd.concat([df[['Date', 'Close', 'days', 'log_t']], df_future], ignore_index=True)
    
    # Ajustar Regressão Quantílica Quadrática para cada percentil
    preds = {}
    for q in quantiles:
        mod = smf.quantreg('log_p ~ log_t + I(log_t**2)', df)
        res = mod.fit(q=q, max_iter=2000)
        preds[q] = res.predict(df_all)
        
    pred_df = pd.DataFrame(preds)
    
    # Reordenação dos Quantis (Rearranged Quantile Estimates) para evitar cruzamento de linhas
    sorted_vals = np.sort(pred_df.values, axis=1)
    for i, q in enumerate(quantiles):
        df_all[f'Q{int(q*100)}'] = np.exp(sorted_vals[:, i])
        
    # Calcular as 4 linhas de Tail Risk (pavios históricos abaixo de Q1)
    df_all['Wick_Nov22'] = df_all['Q1'] * (1 - 0.0735)
    df_all['Wick_Mar20'] = df_all['Q1'] * (1 - 0.1740)
    df_all['Wick_Aug15'] = df_all['Q1'] * (1 - 0.2260)
    df_all['Wick_Aug10'] = df_all['Q1'] * (1 - 0.3460)
    
    return df_all

# Carregar e calcular
with st.spinner("A calcular modelos quantílicos do Bitcoin..."):
    df_raw = load_btc_data()
    df_model = calculate_quantiles(df_raw, future_days=365)

# Métricas atuais no topo (estilo o cabeçalho da imagem)
latest = df_model.dropna(subset=['Close']).iloc[-1]
st.markdown(f"### Bitcoin Asymmetric Quantile Regression Fan")
st.caption(
    f"**Latest BTC:** ${latest['Close']:,.2f} | "
    f"**Q1:** ${latest['Q1']:,.2f} | "
    f"**Q50 (Median):** ${latest['Q50']:,.2f} | "
    f"**Q99:** ${latest['Q99']:,.2f}"
)

# Seletor de janela temporal
timeframe = st.radio("Janela de visualização:", ["Últimos 18 Meses + Projeção", "Desde 2017", "Histórico Completo (2010+)"], horizontal=True)

if timeframe == "Últimos 18 Meses + Projeção":
    plot_df = df_model[df_model['Date'] >= (pd.Timestamp.now() - pd.DateOffset(months=18))]
elif timeframe == "Desde 2017":
    plot_df = df_model[df_model['Date'] >= '2017-01-01']
else:
    plot_df = df_model

# Construir o gráfico Plotly
fig = go.Figure()

# Bandas superiores (Vermelho/Rosa translúcido)
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q99'], name='99th percentile', line=dict(color='#ff4d4d', width=1.5)))
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q95'], name='95th percentile', line=dict(color='#ff8080', width=1.2), fill='tonexty', fillcolor='rgba(255, 77, 77, 0.15)'))
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q75'], name='75th percentile', line=dict(color='#cccccc', width=1), fill='tonexty', fillcolor='rgba(255, 128, 128, 0.08)'))

# Mediana
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q50'], name='Median (50th)', line=dict(color='#ffffff', width=1.5)))

# Bandas inferiores (Verde translúcido)
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q25'], name='25th percentile', line=dict(color='#99e699', width=1)))
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q10'], name='10th percentile', line=dict(color='#4dff88', width=1.2), fill='tonexty', fillcolor='rgba(77, 255, 136, 0.08)'))
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Q1'], name='1st percentile (Q1)', line=dict(color='#00cc44', width=1.5), fill='tonexty', fillcolor='rgba(77, 255, 136, 0.15)'))

# Linhas tracejadas de Tail Risk (Amarelo/Laranja)
wicks = [
    ('Wick_Nov22', 'Q1 - 7.35% (Nov 2022 wick)', '#ffd11a'),
    ('Wick_Mar20', 'Q1 - 17.4% (Mar 2020 wick)', '#ffaa00'),
    ('Wick_Aug15', 'Q1 - 22.6% (Aug 2015 wick)', '#ff8000'),
    ('Wick_Aug10', 'Q1 - 34.6% (Aug 2010 wick)', '#cc5200')
]
for col, label, color in wicks:
    fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df[col], name=label, line=dict(color=color, width=1, dash='dash')))

# Preço do Bitcoin
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Close'], name='Bitcoin Price', line=dict(color='#5c85d6', width=1.8)))

fig.update_layout(
    yaxis_type="log",
    yaxis_title="Price ($)",
    template="plotly_dark",
    paper_bgcolor="#0b0e11",
    plot_bgcolor="#0b0e11",
    height=680,
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    yaxis=dict(gridcolor='#1e2229', tickprefix="$"),
    xaxis=dict(gridcolor='#1e2229')
)

st.plotly_chart(fig, use_container_width=True)