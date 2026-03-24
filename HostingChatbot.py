from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import yfinance as yf
import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq
#%%
# ─────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────
st.set_page_config(
    page_title="Stock Intelligence AI",
    page_icon="📈",
    layout="wide"
)
#%%
# ─────────────────────────────────────
# STYLING
# ─────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

* { font-family: 'Syne', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0a0a0f 0%, #0d1117 50%, #0a0f1a 100%);
    color: #e0e0e0;
}

section[data-testid="stSidebar"] {
    background: #0d1117;
    border-right: 1px solid #1e2d3d;
}

.stChatMessage {
    background: #0d1117 !important;
    border: 1px solid #1e2d3d;
    border-radius: 12px;
    margin-bottom: 8px;
}

.stChatInput textarea {
    background: #0d1117 !important;
    border: 1px solid #1e2d3d !important;
    color: white !important;
    font-family: 'Space Mono', monospace !important;
}

.metric-card {
    background: linear-gradient(135deg, #0d1117, #111827);
    border: 1px solid #1e2d3d;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    margin: 4px;
}

.metric-value {
    font-size: 1.6rem;
    font-weight: 800;
    color: #58a6ff;
    font-family: 'Space Mono', monospace;
}

.metric-label {
    font-size: 0.75rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

.metric-delta-pos { color: #3fb950; font-size: 0.85rem; }
.metric-delta-neg { color: #f85149; font-size: 0.85rem; }

.report-card {
    background: #0d1117;
    border: 1px solid #1e2d3d;
    border-radius: 16px;
    padding: 24px;
    margin: 12px 0;
}

.report-header {
    font-size: 1.4rem;
    font-weight: 800;
    color: #58a6ff;
    border-bottom: 1px solid #1e2d3d;
    padding-bottom: 12px;
    margin-bottom: 16px;
}

.headline-neg {
    background: rgba(248, 81, 73, 0.1);
    border-left: 3px solid #f85149;
    padding: 8px 12px;
    border-radius: 0 8px 8px 0;
    margin: 4px 0;
    font-size: 0.85rem;
    color: #e0e0e0;
}

.headline-pos {
    background: rgba(63, 185, 80, 0.1);
    border-left: 3px solid #3fb950;
    padding: 8px 12px;
    border-radius: 0 8px 8px 0;
    margin: 4px 0;
    font-size: 0.85rem;
    color: #e0e0e0;
}

.risk-badge-low    { background: rgba(63,185,80,0.15);  color: #3fb950; border: 1px solid #3fb950;  border-radius: 8px; padding: 6px 14px; font-weight: 700; display: inline-block; }
.risk-badge-med    { background: rgba(210,153,34,0.15); color: #d29922; border: 1px solid #d29922;  border-radius: 8px; padding: 6px 14px; font-weight: 700; display: inline-block; }
.risk-badge-high   { background: rgba(248,81,73,0.15);  color: #f85149; border: 1px solid #f85149;  border-radius: 8px; padding: 6px 14px; font-weight: 700; display: inline-block; }

.sidebar-ticker {
    background: #111827;
    border: 1px solid #1e2d3d;
    border-radius: 8px;
    padding: 10px 14px;
    margin: 4px 0;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    color: #58a6ff;
    cursor: pointer;
}

.app-title {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #58a6ff, #79c0ff, #a5d6ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
}

.app-subtitle {
    color: #8b949e;
    font-size: 0.9rem;
    margin-top: 4px;
    font-family: 'Space Mono', monospace;
}

.stButton > button {
    background: linear-gradient(135deg, #1f6feb, #388bfd) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    padding: 8px 20px !important;
    font-family: 'Syne', sans-serif !important;
    transition: all 0.2s !important;
}

.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 15px rgba(88, 166, 255, 0.3) !important;
}

hr { border-color: #1e2d3d !important; }

.stSelectbox > div > div {
    background: #0d1117 !important;
    border-color: #1e2d3d !important;
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

#%%
# ─────────────────────────────────────
# INIT
# ─────────────────────────────────────
analyzer = SentimentIntensityAnalyzer()
client = Groq(api_key=st.secrets["GROQ_API_KEY"])


PORTFOLIO_TICKERS = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN', 'NVDA']
COMPANY_TO_TICKER = {
    'apple': 'AAPL', 'google': 'GOOGL', 'alphabet': 'GOOGL',
    'microsoft': 'MSFT', 'tesla': 'TSLA', 'amazon': 'AMZN',
    'nvidia': 'NVDA', 'aapl': 'AAPL', 'googl': 'GOOGL',
    'msft': 'MSFT', 'tsla': 'TSLA', 'amzn': 'AMZN', 'nvda': 'NVDA',
}

KEYWORD_WEIGHTS = {
    'earnings beat': +0.85, 'record revenue': +0.90, 'profit surge': +0.85,
    'dividend increase': +0.75, 'stock buyback': +0.80, 'guidance raised': +0.80,
    'ai breakthrough': +0.90, 'product launch': +0.75, 'patent approved': +0.65,
    'government contract': +0.85, 'partnership': +0.75, 'acquisition': +0.70,
    'rate cut': +0.80, 'gdp growth': +0.75, 'trade deal': +0.80,
    'peace deal': +0.85, 'ceasefire': +0.75, 'sanctions lifted': +0.80,
    'market share gain': +0.75, 'expansion': +0.70, 'price target raised': +0.80,
    'upgrade': +0.70, 'inflation cooling': +0.70, 'bull market': +0.80,
    'earnings miss': -0.85, 'profit warning': -0.80, 'guidance cut': -0.80,
    'chip shortage': -0.80, 'data breach': -0.85, 'hack': -0.80,
    'antitrust': -0.75, 'lawsuit': -0.80, 'rate hike': -0.65,
    'recession': -0.85, 'inflation': -0.60, 'bankruptcy': -0.95,
    'war': -0.90, 'invasion': -0.90, 'sanctions': -0.75,
    'tariff': -0.70, 'trade war': -0.85, 'layoffs': -0.75,
    'ceo resign': -0.80, 'investigation': -0.70, 'recall': -0.70,
    'supply chain': -0.50, 'shortage': -0.65,
}

CATEGORY_MAP = {
    'war': ['war', 'conflict', 'invasion', 'military', 'missile', 'nuclear'],
    'trade': ['tariff', 'trade war', 'sanctions', 'embargo', 'export control', 'trade deal'],
    'supply_chain': ['chip shortage', 'shortage', 'supply chain', 'disruption', 'recall'],
    'political': ['antitrust', 'regulation', 'lawsuit', 'investigation', 'ban', 'election'],
    'financial': ['recession', 'inflation', 'rate hike', 'rate cut', 'bankruptcy', 'gdp growth'],
    'company': ['layoffs', 'earnings beat', 'earnings miss', 'ceo resign', 'acquisition', 'merger'],
    'technology': ['ai breakthrough', 'chip shortage', 'data breach', 'product launch', 'patent'],
    'geopolitical': ['war', 'sanctions', 'peace deal', 'ceasefire', 'invasion', 'diplomatic'],
}
#%%
# ─────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────
for key, val in {
    'messages': [],
    'conversation_history': [],
    'current_ticker': None,
    'current_trend': None,
    'current_news': None,
    'current_risk': None,
    'current_label': None,
    'report_shown': False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

#%%
# ─────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────
@st.cache_data(ttl=900)
def analyze_trend(ticker):
    data  = yf.download(ticker, period='3mo', interval='1d', progress=False)
    close = data['Close']
    price_now  = float(close.iloc[-1])
    price_7d   = float(close.iloc[-7])
    price_30d  = float(close.iloc[-30])
    price_90d  = float(close.iloc[0])
    change_7d  = ((price_now - price_7d)  / price_7d)  * 100
    change_30d = ((price_now - price_30d) / price_30d) * 100
    change_90d = ((price_now - price_90d) / price_90d) * 100
    returns    = close.pct_change().dropna()
    volatility = float(returns.std()) * np.sqrt(252) * 100
    ma20       = float(close.rolling(20).mean().iloc[-1])
    ma50       = float(close.rolling(50).mean().iloc[-1])
    if price_now > ma20 > ma50:   trend = 'Strong Bullish 📈'
    elif price_now > ma20:        trend = 'Mildly Bullish 📈'
    elif price_now < ma20 < ma50: trend = 'Strong Bearish 📉'
    elif price_now < ma20:        trend = 'Mildly Bearish 📉'
    else:                         trend = 'Neutral ➡️'
    vol_label = 'Low' if volatility < 20 else 'Medium' if volatility < 35 else 'High'
    return {
        'price': round(price_now, 2), 'change_7d': round(change_7d, 2),
        'change_30d': round(change_30d, 2), 'change_90d': round(change_90d, 2),
        'trend': trend, 'volatility': round(volatility, 2),
        'vol_label': vol_label, 'ma20': round(ma20, 2), 'ma50': round(ma50, 2),
    }

@st.cache_data(ttl=900)
def analyze_news(ticker):
    stock = yf.Ticker(ticker)
    news  = stock.news
    scores, positive_news, negative_news, neutral_news = [], [], [], []
    all_keywords, all_categories = [], []
    for article in news[:10]:
        content  = article.get('content', {})
        headline = content.get('title') or article.get('title') or ''
        if not headline: continue
        headline_low  = headline.lower()
        vader_score   = analyzer.polarity_scores(headline)['compound']
        keyword_score = 0.0
        matched       = []
        for kw, weight in KEYWORD_WEIGHTS.items():
            if kw in headline_low:
                keyword_score += weight
                matched.append((kw, weight))
                all_keywords.append(kw)
        if matched:
            keyword_score = np.clip(keyword_score / len(matched), -1, 1)
        final_score = np.clip(0.50 * vader_score + 0.50 * keyword_score, -1, 1)
        scores.append(final_score)
        for category, words in CATEGORY_MAP.items():
            for kw in all_keywords:
                if kw in words and category not in all_categories:
                    all_categories.append(category)
        if final_score > 0.2:   positive_news.append(headline)
        elif final_score < -0.2: negative_news.append(headline)
        else:                    neutral_news.append(headline)
    return {
        'avg_score': round(np.mean(scores), 3) if scores else 0.0,
        'positive': positive_news, 'negative': negative_news,
        'neutral': neutral_news, 'keywords': list(set(all_keywords)),
        'categories': list(set(all_categories)),
    }

def calculate_risk(sentiment_score, volatility):
    sentiment_pts = (sentiment_score + 1) / 2 * 50
    vol_pts       = max(0, 50 - volatility)
    risk_index    = round(sentiment_pts + vol_pts, 2)
    if risk_index >= 75:   label, action = '🟢 LOW RISK',       'Safe to invest'
    elif risk_index >= 50: label, action = '🟡 MEDIUM RISK',    'Invest with caution'
    elif risk_index >= 25: label, action = '🟠 HIGH RISK',      'Think twice before investing'
    else:                  label, action = '🔴 VERY HIGH RISK', 'Avoid investing now'
    return risk_index, label, action

def extract_ticker(user_input):
    text  = user_input.lower()
    words = text.upper().split()
    for word in words:
        clean = word.strip('.,?!')
        if clean in PORTFOLIO_TICKERS:
            return clean
    for company, ticker in COMPANY_TO_TICKER.items():
        if company in text:
            return ticker
    return None

def generate_ai_response(user_question, ticker, trend_data, news_data, risk_index, label):
    system_prompt = f"""
    You are an expert stock market analyst chatbot.
    Current Stock Data for {ticker}:
    - Price      : ${trend_data['price']}
    - 7D Change  : {trend_data['change_7d']}%
    - Trend      : {trend_data['trend']}
    - Volatility : {trend_data['volatility']}%
    - Risk Index : {risk_index} / 100
    - Risk Level : {label}
    - Sentiment  : {news_data['avg_score']}
    - Pos News   : {news_data['positive'][:2]}
    - Neg News   : {news_data['negative'][:2]}
    - Risk Cats  : {news_data['categories']}
    Answer conversationally. Keep under 150 words. End with a one line verdict.
    """
    st.session_state.conversation_history.append({"role": "user", "content": user_question})
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "system", "content": system_prompt}, *st.session_state.conversation_history],
        max_tokens=300
    )
    ai_reply = response.choices[0].message.content
    st.session_state.conversation_history.append({"role": "assistant", "content": ai_reply})
    return ai_reply

def generate_general_response(user_question):
    st.session_state.conversation_history.append({"role": "user", "content": user_question})
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are an expert stock market analyst chatbot. Answer stock market related questions clearly and concisely."},
            *st.session_state.conversation_history
        ],
        max_tokens=300
    )
    ai_reply = response.choices[0].message.content
    st.session_state.conversation_history.append({"role": "assistant", "content": ai_reply})
    return ai_reply

#%%
# ─────────────────────────────────────
# GENERATE INSIGHT — same as Chatbot.py
# ─────────────────────────────────────
def generate_insight(ticker, trend_data, news_data, risk_index):
    price     = trend_data['price']
    change_7d = trend_data['change_7d']
    trend     = trend_data['trend']
    vol       = trend_data['vol_label']
    pos_count = len(news_data['positive'])
    neg_count = len(news_data['negative'])
    neu_count = len(news_data['neutral'])
    categories= news_data['categories']
    keywords  = news_data['keywords']

    direction = 'gained' if change_7d > 0 else 'fallen'
    snapshot  = (
        f"{ticker} has {direction} {abs(change_7d)}% over the last 7 days "
        f"and is currently trading at ${price}. "
        f"The overall trend is {trend} with {vol.lower()} volatility."
    )

    if neg_count > pos_count:
        climate = (
            f"Out of 10 recent headlines, {neg_count} were negative, "
            f"{neu_count} neutral and {pos_count} positive. "
            f"News sentiment is currently bearish, which may "
            f"create short term selling pressure."
        )
    elif pos_count > neg_count:
        climate = (
            f"Out of 10 recent headlines, {pos_count} were positive, "
            f"{neu_count} neutral and {neg_count} negative. "
            f"News sentiment is bullish, suggesting positive "
            f"momentum in the near term."
        )
    else:
        climate = (
            f"News sentiment is mixed with equal positive "
            f"and negative signals. Market direction is uncertain."
        )

    category_explanations = {
        'war'         : f"Active geopolitical conflict detected — historically causes 10-15% market drops",
        'trade'       : f"Trade tensions present — tariffs can directly impact {ticker} supply chain costs",
        'supply_chain': f"Supply chain disruption signals detected — may affect production and delivery timelines",
        'political'   : f"Regulatory/legal pressure detected — could result in fines or operational restrictions",
        'financial'   : f"Macroeconomic risk signals present — broader market conditions may impact stock",
        'technology'  : f"Technology risk or opportunity detected — could significantly affect competitive position",
        'geopolitical': f"International relations under strain — cross border operations may be affected",
    }
    positive_explanations = {
        'earnings beat'      : "Recent earnings beat expectations",
        'ai breakthrough'    : "AI innovation driving growth opportunity",
        'government contract': "New government contract secured",
        'trade deal'         : "Favorable trade agreement in place",
        'rate cut'           : "Interest rate cut boosting market",
        'partnership'        : "New strategic partnership announced",
        'expansion'          : "Business expansion underway",
        'product launch'     : "New product generating market interest",
    }

    risk_factors = []
    pos_factors  = []

    for cat in categories:
        if cat in category_explanations:
            risk_factors.append(f"→ {cat.replace('_',' ').title()}: {category_explanations[cat]}")

    for kw in keywords:
        if kw in positive_explanations:
            pos_factors.append(f"→ {positive_explanations[kw]}")

    if risk_index >= 75:
        suitability = "Suitable for all investor profiles"
        outlook = (
            f"{ticker} shows strong fundamentals with positive "
            f"news momentum. Low volatility and bullish trend "
            f"suggest a favorable entry point."
        )
    elif risk_index >= 50:
        suitability = "Suitable for moderate risk investors"
        outlook = (
            f"{ticker} shows mixed signals. While fundamentals "
            f"remain intact, short term headwinds from news "
            f"sentiment suggest waiting for clarity before "
            f"investing large amounts."
        )
    elif risk_index >= 25:
        suitability = "Suitable only for high risk investors"
        outlook = (
            f"{ticker} is under significant pressure from "
            f"multiple risk factors. Consider waiting for "
            f"stabilization before entering a position."
        )
    else:
        suitability = "Avoid for all investor profiles"
        outlook = (
            f"{ticker} faces severe headwinds from geopolitical, "
            f"financial and news factors. Strong recommendation "
            f"to avoid investment until conditions improve."
        )

    return snapshot, climate, risk_factors, pos_factors, outlook, suitability

#%%
# ─────────────────────────────────────
# STOCK REPORT CARD — renders in UI
# ─────────────────────────────────────
def render_stock_card(ticker, trend_data, news_data, risk_index, label, action):
    direction_7d  = "+" if trend_data['change_7d'] > 0 else ""
    direction_30d = "+" if trend_data['change_30d'] > 0 else ""

    st.markdown(f"""
    <div class="report-card">
        <div class="report-header">📊 {ticker} — Stock Intelligence Report</div>
    </div>
    """, unsafe_allow_html=True)

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">${trend_data['price']}</div>
            <div class="metric-label">Current Price</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        color = "metric-delta-pos" if trend_data['change_7d'] > 0 else "metric-delta-neg"
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value {color}">{direction_7d}{trend_data['change_7d']}%</div>
            <div class="metric-label">7 Day Change</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        color = "metric-delta-pos" if trend_data['change_30d'] > 0 else "metric-delta-neg"
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value {color}">{direction_30d}{trend_data['change_30d']}%</div>
            <div class="metric-label">30 Day Change</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{risk_index}/100</div>
            <div class="metric-label">Risk Index</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Trend info
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(f"""<div class="report-card">
            <b>🧠 Market Trend</b><br><br>
            <span style="color:#8b949e">Trend:</span> {trend_data['trend']}<br>
            <span style="color:#8b949e">Volatility:</span> {trend_data['volatility']}% ({trend_data['vol_label']})<br>
            <span style="color:#8b949e">MA20:</span> {trend_data['ma20']} &nbsp;|&nbsp;
            <span style="color:#8b949e">MA50:</span> {trend_data['ma50']}
        </div>""", unsafe_allow_html=True)
    with col_r:
        badge_class = (
            "risk-badge-low"  if risk_index >= 75 else
            "risk-badge-med"  if risk_index >= 50 else
            "risk-badge-high"
        )
        st.markdown(f"""<div class="report-card">
            <b>🎯 Risk Assessment</b><br><br>
            <span class="{badge_class}">{label}</span><br><br>
            <span style="color:#8b949e">Action:</span> {action}<br>
            <span style="color:#8b949e">Sentiment Score:</span> {news_data['avg_score']}
        </div>""", unsafe_allow_html=True)

    # Headlines
    col_neg, col_pos = st.columns(2)
    with col_neg:
        st.markdown("<b>⚠️ Negative Headlines</b>", unsafe_allow_html=True)
        if news_data['negative']:
            for h in news_data['negative'][:3]:
                st.markdown(f'<div class="headline-neg">📉 {h[:70]}...</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="headline-pos">No negative headlines found</div>', unsafe_allow_html=True)
    with col_pos:
        st.markdown("<b>✅ Positive Headlines</b>", unsafe_allow_html=True)
        if news_data['positive']:
            for h in news_data['positive'][:3]:
                st.markdown(f'<div class="headline-pos">📈 {h[:70]}...</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="headline-neg">No positive headlines found</div>', unsafe_allow_html=True)

    # Categories
    if news_data['categories']:
        cats = " &nbsp;|&nbsp; ".join([f"<code>{c.replace('_',' ').title()}</code>" for c in news_data['categories']])
        st.markdown(f"<br><b>🏷️ Detected Risk Categories:</b> {cats}", unsafe_allow_html=True)

    # Generate insight — same logic as chatbot.py
    snapshot, climate, risk_factors, pos_factors, outlook, suitability = generate_insight(
        ticker, trend_data, news_data, risk_index
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Market Intelligence
    st.markdown(f"""<div class="report-card">
        <b>🧠 Market Intelligence</b><br><br>
        <span style="color:#c9d1d9">{snapshot}</span><br><br>
        <span style="color:#c9d1d9">{climate}</span>
    </div>""", unsafe_allow_html=True)

    # Risk + Positive Factors
    col_rf, col_pf = st.columns(2)
    with col_rf:
        if risk_factors:
            factors_html = "<br>".join([f'<span style="color:#f85149">{r}</span>' for r in risk_factors])
            st.markdown(f'''<div class="report-card">
                <b>⚠️ Risk Factors Detected</b><br><br>
                {factors_html}
            </div>''', unsafe_allow_html=True)
    with col_pf:
        if pos_factors:
            factors_html = "<br>".join([f'<span style="color:#3fb950">{p}</span>' for p in pos_factors])
            st.markdown(f'''<div class="report-card">
                <b>✅ Positive Factors</b><br><br>
                {factors_html}
            </div>''', unsafe_allow_html=True)

    # Analyst View
    st.markdown(f"""<div class="report-card">
        <b>💬 Analyst View</b><br><br>
        <span style="color:#c9d1d9">{outlook}</span><br><br>
        <span style="color:#8b949e">⏳ Best Horizon: </span>
        <span style="color:#c9d1d9">{suitability}</span>
    </div>""", unsafe_allow_html=True)

#%%
# ─────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 20px 0 10px 0;">
        <div style="font-size:2rem">📈</div>
        <div style="font-size:1.1rem; font-weight:800; color:#58a6ff;">Stock Intelligence</div>
        <div style="font-size:0.75rem; color:#8b949e; font-family:'Space Mono',monospace;">AI · Sentiment · Risk</div>
    </div>
    <hr>
    """, unsafe_allow_html=True)

    st.markdown("**Quick Select**")
    for t in PORTFOLIO_TICKERS:
        if st.button(f"📊 {t}", key=f"btn_{t}", use_container_width=True):
            st.session_state.quick_select = t
            st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("**How to use**", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.8rem; color:#8b949e; line-height:1.8;">
    → Ask about any stock naturally<br>
    → <code>Is Apple safe to invest?</code><br>
    → <code>Why is NVDA risky?</code><br>
    → <code>Compare AAPL and MSFT</code><br>
    → <code>What does rate cut mean?</code>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.conversation_history = []
        st.session_state.current_ticker = None
        st.session_state.report_shown   = False
        st.rerun()

#%%
# ─────────────────────────────────────
# MAIN LAYOUT
# ─────────────────────────────────────
st.markdown("""
<div style="padding: 20px 0 10px 0;">
    <div class="app-title">Stock Intelligence AI</div>
    <div class="app-subtitle">// Powered by Sentiment Analysis + Groq LLM</div>
</div>
<hr>
""", unsafe_allow_html=True)

# Handle quick select from sidebar
if 'quick_select' in st.session_state and st.session_state.quick_select:
    qs = st.session_state.quick_select
    st.session_state.quick_select = None

    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": f"Tell me about {qs}"
    })

    # Fetch data immediately
    trend_data              = analyze_trend(qs)
    news_data               = analyze_news(qs)
    risk_index, label, action = calculate_risk(
        news_data['avg_score'],
        news_data['avg_score'] if False else trend_data['volatility']
    )
    st.session_state.current_ticker = qs
    st.session_state.current_trend  = trend_data
    st.session_state.current_news   = news_data
    st.session_state.current_risk   = risk_index
    st.session_state.current_label  = label
    st.session_state.current_action = action
    st.session_state.conversation_history = []

    # Add report to messages
    st.session_state.messages.append({
        "role"      : "assistant",
        "type"      : "report",
        "ticker"    : qs,
        "trend_data": trend_data,
        "news_data" : news_data,
        "risk_index": risk_index,
        "label"     : label,
        "action"    : action
    })

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("type") == "report":
            render_stock_card(
                msg["ticker"],
                msg["trend_data"],
                msg["news_data"],
                msg["risk_index"],
                msg["label"],
                msg["action"]
            )
        else:
            st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Ask me anything about stocks..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        ticker = extract_ticker(prompt)

        if not ticker:
            # General question — Groq handles it
            with st.spinner("Thinking..."):
                reply = generate_general_response(prompt)
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})

        else:
            # New ticker — fetch data and show report
            if ticker != st.session_state.current_ticker:
                st.session_state.current_ticker = ticker
                st.session_state.report_shown   = False
                st.session_state.conversation_history = []

                with st.spinner(f"Fetching data for {ticker}..."):
                    trend_data             = analyze_trend(ticker)
                    news_data              = analyze_news(ticker)
                    risk_index, label, action = calculate_risk(
                        news_data['avg_score'],
                        trend_data['volatility']
                    )
                st.session_state.current_trend  = trend_data
                st.session_state.current_news   = news_data
                st.session_state.current_risk   = risk_index
                st.session_state.current_label  = label
                st.session_state.current_action = action

                # Show report card
                render_stock_card(ticker, trend_data, news_data, risk_index, label, action)
                st.session_state.messages.append({
                    "role": "assistant", "type": "report",
                    "ticker": ticker, "trend_data": trend_data,
                    "news_data": news_data, "risk_index": risk_index,
                    "label": label, "action": action
                })
                st.session_state.report_shown = True

            # AI commentary
            with st.spinner("Analyzing..."):
                reply = generate_ai_response(
                    prompt, ticker,
                    st.session_state.current_trend,
                    st.session_state.current_news,
                    st.session_state.current_risk,
                    st.session_state.current_label
                )

            st.markdown(f"🤖 **AI Commentary**\n\n{reply}")
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"🤖 **AI Commentary**\n\n{reply}"
            })
