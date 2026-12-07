
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Supply Chain Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"


# ============================================================
# DESIGN SYSTEM
# ============================================================

BG = "#F7F6F2"
NAVY = "#17182D"
NAVY_LIGHT = "#252744"
TEXT = "#252638"
MUTED = "#77788D"
PURPLE = "#9875E8"
MINT = "#6BBFA5"
AMBER = "#E6A84B"
CORAL = "#E58A83"
WHITE = "#FFFFFF"

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap'
    );

    .stApp {
        background: #F7F6F2;
        color: #252638;
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stSidebar"] {
        background: #17182D;
        border-right: 1px solid #30314A;
    }

    [data-testid="stSidebar"] * {
        color: #F4F2FF;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: transparent;
        padding: 10px 13px;
        border-radius: 10px;
        margin-bottom: 5px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #252744;
    }

    [data-testid="stSidebar"] hr {
        border-color: #393A55;
    }

    .block-container {
    padding-top: 4rem;
    padding-bottom: 5rem;
    max-width: 1500px;
}

[data-testid="stHeader"] {
    background: #F7F6F2;
}
    h1, h2, h3 {
        font-family: 'Manrope', sans-serif;
        color: #252638;
        letter-spacing: -0.7px;
    }

    .hero-eyebrow {
        color: #9875E8;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2.2px;
        text-transform: uppercase;
        margin-bottom: 9px;
    }

    .hero-title {
        font-family: 'Manrope', sans-serif;
        font-size: 34px;
        font-weight: 800;
        color: #252638;
        letter-spacing: -1.5px;
        line-height: 1.2;
    }

    .hero-subtitle {
        color: #77788D;
        font-size: 14px;
        margin-top: 8px;
        margin-bottom: 25px;
    }

    .section-label {
        color: #77788D;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.7px;
        text-transform: uppercase;
        margin-top: 22px;
        margin-bottom: 12px;
    }

    .metric-card {
        background: #FFFFFF;
        border: 1px solid #EAE8E2;
        border-radius: 15px;
        padding: 19px 20px;
        min-height: 120px;
        box-shadow: 0 3px 12px rgba(35, 35, 55, 0.025);
    }

    .metric-label {
        font-size: 11px;
        color: #77788D;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .metric-value {
        font-family: 'Manrope', sans-serif;
        font-size: 27px;
        font-weight: 800;
        color: #252638;
        margin-top: 11px;
        line-height: 1.15;
    }

    .metric-note {
        color: #9292A2;
        font-size: 11px;
        margin-top: 7px;
    }

    .panel {
        background: #FFFFFF;
        border: 1px solid #EAE8E2;
        border-radius: 15px;
        padding: 20px;
        margin-bottom: 16px;
    }

    .panel-title {
        font-family: 'Manrope', sans-serif;
        font-size: 16px;
        font-weight: 800;
        color: #252638;
        margin-bottom: 4px;
    }

    .panel-caption {
        font-size: 12px;
        color: #858599;
        margin-bottom: 15px;
    }

    .status-pill {
        display: inline-block;
        background: #E9F5EF;
        color: #287B5A;
        padding: 6px 11px;
        border-radius: 20px;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 0.6px;
    }

    .insight-card {
        background: #FFFFFF;
        border: 1px solid #EAE8E2;
        border-left: 4px solid #9875E8;
        border-radius: 12px;
        padding: 15px 17px;
        margin-bottom: 12px;
    }

    .insight-card p {
        color: #77788D;
        font-size: 12px;
        margin-bottom: 0;
    }

    .insight-card strong {
        color: #252638;
        font-size: 14px;
    }

    .sidebar-brand {
        font-family: 'Manrope', sans-serif;
        font-size: 19px;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.3;
    }

    .sidebar-caption {
        color: #A7A8C3;
        font-size: 10px;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-top: 5px;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #EAE8E2;
        padding: 15px;
        border-radius: 13px;
    }

    div[data-testid="stMetricLabel"] {
        color: #77788D;
    }

    div[data-testid="stMetricValue"] {
        color: #252638;
    }

    .stSelectbox label, .stDateInput label {
        color: #45465B;
        font-weight: 700;
    }

    .stTabs [data-baseweb="tab"] {
        color: #77788D;
        font-weight: 700;
    }

    .stTabs [aria-selected="true"] {
        color: #9875E8 !important;
    }

    /* Make radio button names visible */
div[data-testid="stRadio"] label,
div[data-testid="stRadio"] label p {
    color: #252638 !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* Radio button background */
div[data-testid="stRadio"] label {
    background: #FFFFFF !important;
    border: 1px solid #EAE8E2;
    border-radius: 9px;
    padding: 8px 14px;
}

/* Make warning and information text readable */
div[data-testid="stAlert"] p {
    color: #35364A !important;
    font-weight: 500 !important;
}

    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner="Loading supply chain data...")
def load_data():

    daily = pd.read_csv(
        DATA_DIR / "dashboard_daily_sales.csv",
        parse_dates=["date"]
    )

    family = pd.read_csv(
        DATA_DIR / "dashboard_daily_family_sales.csv",
        parse_dates=["date"]
    )

    store = pd.read_csv(
        DATA_DIR / "dashboard_daily_store_sales.csv",
        parse_dates=["date"]
    )

    forecasts = pd.read_csv(
        DATA_DIR / "recursive_forecasts.csv",
        parse_dates=["date"]
    )

    comparison = pd.read_csv(
        MODEL_DIR / "model_comparison.csv"
    )

    validation = pd.read_csv(
        DATA_DIR / "recursive_validation_metrics.csv"
    )

    return daily, family, store, forecasts, comparison, validation


try:
    (
        daily,
        family,
        store,
        forecasts,
        comparison,
        validation
    ) = load_data()

except Exception as error:
    st.error(
        "Unable to load dashboard data. "
        "Please check that the forecasting and dashboard "
        "data preparation scripts have completed successfully."
    )
    st.exception(error)
    st.stop()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def format_number(value):
    return f"{value:,.0f}"


def format_compact(value):

    value = float(value)

    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"

    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"

    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}K"

    return f"{value:,.1f}"


def metric_card(label, value, note):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def page_header(eyebrow, title, subtitle):

    st.markdown(
        f"""
        <div class="hero-eyebrow">{eyebrow}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def panel_header(title, caption=""):

    st.markdown(
        f"""
        <div class="panel-title">{title}</div>
        <div class="panel-caption">{caption}</div>
        """,
        unsafe_allow_html=True
    )



def chart_layout(fig, height=400):

    fig.update_layout(
        height=height,
        autosize=True,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="DM Sans",
            color="#35364A",
            size=13
        ),
        margin=dict(l=20, r=35, t=45, b=65),
        hoverlabel=dict(
            bgcolor="#17182D",
            font_color="#FFFFFF",
            font_size=13
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="left",
            x=0,
            font=dict(size=12, color="#35364A")
        )
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor="#D9D8E0",
        tickfont=dict(size=12, color="#45465B"),
        title_font=dict(size=13, color="#35364A"),
        automargin=True
    )

    fig.update_yaxes(
        gridcolor="#EAE8EF",
        zeroline=False,
        tickfont=dict(size=12, color="#45465B"),
        title_font=dict(size=13, color="#35364A"),
        automargin=True
    )

    return fig


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 15px 5px 20px 5px;">
            <div style="font-size:30px;">◈</div>
            <div class="sidebar-brand">
                SUPPLY CHAIN<br>INTELLIGENCE
            </div>
            <div class="sidebar-caption">
                Forecasting & Decision Platform
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(
        "<div class='sidebar-caption'>WORKSPACE</div>",
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Command Centre",
            "Demand Explorer",
            "Forecast Studio",
            "Model Laboratory",
            "Decision Intelligence"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        """
        <div class="sidebar-caption">DATASET</div>
        <p style="font-size:13px;font-weight:700;">
            Corporación Favorita
        </p>
        <p style="font-size:11px;color:#A7A8C3;">
            Historical data: 2013 – 2017<br>
            Stores: 54<br>
            Product families: 33
        </p>
        <hr>
        <div class="sidebar-caption">MODEL STATUS</div>
        <p style="color:#83D9B6;font-size:12px;">
            ● Forecast engine ready
        </p>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# SHARED DATA
# ============================================================

historical_total = daily["total_sales"].sum()

store_count = int(store["store_nbr"].nunique())

family_count = int(family["family"].nunique())

historical_days = int(daily["date"].nunique())

forecast_total = forecasts["predicted_sales"].sum()

forecast_days = int(forecasts["date"].nunique())

backtest = validation.iloc[0]

backtest_mae = float(backtest["MAE"])

backtest_rmse = float(backtest["RMSE"])

backtest_r2 = float(backtest["R2"])

best_model = comparison.sort_values("mae").iloc[0]

historical_daily = (
    daily.groupby("date", as_index=False)["total_sales"]
    .sum()
)

forecast_daily = (
    forecasts.groupby("date", as_index=False)["predicted_sales"]
    .sum()
)


# ============================================================
# PAGE 1: COMMAND CENTRE
# ============================================================

if page == "Command Centre":

    page_header(
        "SUPPLY CHAIN / OVERVIEW",
        "Command Centre",
        "A consolidated view of historical demand, forecasting "
        "performance and future demand signals."
    )

    st.markdown(
        '<div class="section-label">NETWORK OVERVIEW</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Historical Sales",
            format_compact(historical_total),
            f"{historical_days:,} historical days"
        )

    with c2:
        metric_card(
            "Store Network",
            str(store_count),
            "Retail locations"
        )

    with c3:
        metric_card(
            "Product Families",
            str(family_count),
            "Distinct product categories"
        )

    with c4:
        metric_card(
            "Forecast Horizon",
            f"{forecast_days} days",
            "16–31 August 2017"
        )

    st.markdown(
        '<div class="section-label">DEMAND PULSE</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.8, 1])

    with left:

        

        panel_header(
            "Historical Demand Trend",
            "Daily recorded sales across the entire store network"
        )

        history_recent = historical_daily.tail(120)

        fig = px.area(
            history_recent,
            x="date",
            y="total_sales"
        )

        fig.update_traces(
            line_color=PURPLE,
            fillcolor="rgba(152,117,232,0.13)"
        )

        fig = chart_layout(fig, 330)

        st.plotly_chart(fig, use_container_width=True)

        

    with right:

    

        panel_header(
            "Forecast Snapshot",
            "Recursive forecast for the upcoming 16 days"
        )

        metric_card(
            "Forecast Sales Volume",
            format_compact(forecast_total),
            "Predicted across all stores and families"
        )

        st.markdown("<br>", unsafe_allow_html=True)
        metric_card(
            "15-Day Backtest MAE",
            f"{backtest_mae:.2f}",
            "Recursive validation error"
        )

        
    st.markdown(
        '<div class="section-label">FORECAST PULSE</div>',
        unsafe_allow_html=True
    )

    

    panel_header(
        "Historical vs Forecast Demand",
        "The historical series ends on 15 August 2017. "
        "The forecast begins on 16 August 2017."
    )

    history_tail = historical_daily.tail(45)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history_tail["date"],
            y=history_tail["total_sales"],
            name="Historical demand",
            mode="lines",
            line=dict(color=PURPLE, width=2.5)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=forecast_daily["date"],
            y=forecast_daily["predicted_sales"],
            name="Predicted demand",
            mode="lines+markers",
            line=dict(color=MINT, width=2.5, dash="dot"),
            marker=dict(size=6)
        )
    )

    fig = chart_layout(fig, 350)

    st.plotly_chart(fig, use_container_width=True)

    

    st.markdown(
        '<div class="section-label">MODEL HEALTH</div>',
        unsafe_allow_html=True
    )

    m1, m2, m3 = st.columns(3)

    with m1:
        metric_card(
            "Best Model",
            "Random Forest",
            "With historical lag features"
        )

    with m2:
        metric_card(
            "Backtest R²",
            f"{backtest_r2:.4f}",
            "15-day recursive backtest"
        )

    with m3:
        metric_card(
            "Forecast Records",
            format_number(len(forecasts)),
            "Store-family-date predictions"
        )


# ============================================================
# PAGE 2: DEMAND EXPLORER
# ============================================================

elif page == "Demand Explorer":

    page_header(
        "SUPPLY CHAIN / ANALYTICS",
        "Demand Explorer",
        "Investigate demand patterns across product families "
        "and individual retail stores."
    )

    mode = st.radio(
        "Explore by",
        ["Product Family", "Store"],
        horizontal=True
    )

    if mode == "Product Family":

        selected_family = st.selectbox(
            "Choose product family",
            sorted(family["family"].unique())
        )

        filtered = family[
            family["family"] == selected_family
        ].copy()

        chart_title = selected_family.title()

    else:

        selected_store = st.selectbox(
            "Choose store",
            sorted(store["store_nbr"].unique())
        )

        filtered = store[
            store["store_nbr"] == selected_store
        ].copy()

        chart_title = f"Store {selected_store}"

    date_min = filtered["date"].min().date()
    date_max = filtered["date"].max().date()

    selected_dates = st.date_input(
        "Select historical date range",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max
    )

    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:

        start_date, end_date = selected_dates

        filtered = filtered[
            (filtered["date"].dt.date >= start_date)
            & (filtered["date"].dt.date <= end_date)
        ]

    if filtered.empty:

        st.warning("No data available for this selection.")

    else:

        total = filtered["total_sales"].sum()

        average = filtered["total_sales"].mean()

        peak = filtered["total_sales"].max()

        a, b, c = st.columns(3)

        with a:
            metric_card(
                "Total Sales",
                format_compact(total),
                chart_title
            )

        with b:
            metric_card(
                "Average Daily Sales",
                format_compact(average),
                "Within selected period"
            )

        with c:
            metric_card(
                "Peak Daily Sales",
                format_compact(peak),
                "Highest recorded day"
            )

        st.markdown(
            '<div class="section-label">DEMAND BEHAVIOUR</div>',
            unsafe_allow_html=True
        )

        

        panel_header(
            f"{chart_title} — Demand Timeline",
            "Daily sales volume over the selected period"
        )

        fig = px.line(
            filtered.sort_values("date"),
            x="date",
            y="total_sales",
            markers=False
        )

        fig.update_traces(
            line_color=PURPLE,
            line_width=2.5
        )

        fig = chart_layout(fig, 380)

        st.plotly_chart(fig, use_container_width=True)

        

        st.markdown(
            '<div class="section-label">DATA RECORDS</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            filtered.sort_values("date", ascending=False),
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# PAGE 3: FORECAST STUDIO
# ============================================================

elif page == "Forecast Studio":

    page_header(
        "SUPPLY CHAIN / PREDICTIONS",
        "Forecast Studio",
        "Explore the model's actual recursive demand predictions "
        "for each store and product family."
    )

    col1, col2 = st.columns(2)

    with col1:

        selected_store = st.selectbox(
            "Select store",
            sorted(forecasts["store_nbr"].unique())
        )

    available_families = sorted(
        forecasts[
            forecasts["store_nbr"] == selected_store
        ]["family"].unique()
    )

    with col2:

        selected_family = st.selectbox(
            "Select product family",
            available_families
        )

    selected_forecast = forecasts[
        (forecasts["store_nbr"] == selected_store)
        & (forecasts["family"] == selected_family)
    ].sort_values("date").copy()

    if selected_forecast.empty:

        st.warning("No forecast found for this selection.")

    else:

        total_prediction = selected_forecast[
            "predicted_sales"
        ].sum()

        average_prediction = selected_forecast[
            "predicted_sales"
        ].mean()

        peak_prediction = selected_forecast[
            "predicted_sales"
        ].max()

        f1, f2, f3 = st.columns(3)

        with f1:
            metric_card(
                "16-Day Forecast",
                format_compact(total_prediction),
                "Total predicted sales"
            )

        with f2:
            metric_card(
                "Daily Average",
                format_compact(average_prediction),
                "Predicted daily sales"
            )

        with f3:
            metric_card(
                "Peak Prediction",
                format_compact(peak_prediction),
                "Highest predicted day"
            )

        st.markdown(
            '<div class="section-label">FORECAST VISUALIZATION</div>',
            unsafe_allow_html=True
        )

        

        panel_header(
            f"Store {selected_store} / {selected_family}",
            "Recursive predictions for 16–31 August 2017"
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=selected_forecast["date"],
                y=selected_forecast["predicted_sales"],
                mode="lines+markers",
                name="Predicted sales",
                line=dict(color=MINT, width=3),
                marker=dict(size=7)
            )
        )

        fig = chart_layout(fig, 370)

        st.plotly_chart(fig, use_container_width=True)

        

        st.markdown(
            '<div class="section-label">DAILY PREDICTIONS</div>',
            unsafe_allow_html=True
        )

        display_forecast = selected_forecast[
            ["date", "onpromotion", "predicted_sales"]
        ].copy()

        display_forecast["predicted_sales"] = (
            display_forecast["predicted_sales"].round(2)
        )

        st.dataframe(
            display_forecast,
            use_container_width=True,
            hide_index=True
        )

    st.info(
        "These are recursive forecasts: each day's prediction "
        "is used as part of the historical input for later days. "
        "The test-period actual sales are not available here, "
        "so these predictions do not have test accuracy scores."
    )


# ============================================================
# PAGE 4: MODEL LABORATORY
# ============================================================

elif page == "Model Laboratory":

    page_header(
        "SUPPLY CHAIN / MODEL EVALUATION",
        "Model Laboratory",
        "Compare forecasting approaches and inspect performance "
        "under both one-day-ahead and recursive validation."
    )

    sorted_models = comparison.sort_values("mae")

    st.markdown(
        '<div class="section-label">MODEL COMPARISON</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:

        

        panel_header(
            "Mean Absolute Error",
            "Lower MAE indicates smaller average prediction errors"
        )

        fig = px.bar(
            sorted_models,
            x="mae",
            y="model",
            orientation="h",
            text="mae"
        )

        fig.update_traces(
            marker_color=PURPLE,
            texttemplate="%{text:.2f}",
            textposition="outside"
        )

        fig.update_layout(
            yaxis=dict(autorange="reversed")
        )

        fig = chart_layout(fig, 320)

        st.plotly_chart(fig, use_container_width=True)

        

    with c2:

        

        panel_header(
            "Root Mean Squared Error",
            "Lower RMSE indicates smaller squared prediction errors"
        )

        fig = px.bar(
            sorted_models.sort_values("rmse"),
            x="rmse",
            y="model",
            orientation="h",
            text="rmse"
        )

        fig.update_traces(
            marker_color=MINT,
            texttemplate="%{text:.2f}",
            textposition="outside"
        )

        fig.update_layout(
            yaxis=dict(autorange="reversed")
        )

        fig = chart_layout(fig, 320)

        st.plotly_chart(fig, use_container_width=True)

        

    st.markdown(
        '<div class="section-label">MODEL SCORECARD</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        comparison.sort_values("mae"),
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        '<div class="section-label">VALIDATION DEEP DIVE</div>',
        unsafe_allow_html=True
    )

    v1, v2, v3 = st.columns(3)

    with v1:
        metric_card(
            "Recursive MAE",
            f"{backtest_mae:.2f}",
            "15-day backtest"
        )

    with v2:
        metric_card(
            "Recursive RMSE",
            f"{backtest_rmse:.2f}",
            "15-day backtest"
        )

    with v3:
        metric_card(
            "Recursive R²",
            f"{backtest_r2:.4f}",
            "15-day backtest"
        )

    

    panel_header(
        "Understanding the validation results",
        "Two different evaluation methods test different forecasting conditions"
    )

    st.markdown(
        """
        **One-day-ahead validation**

        - MAE: 69.04
        - RMSE: 231.50
        - The model receives actual previous-day sales when predicting
          each next validation day.

        **15-day recursive backtest**

        - MAE: 95.70
        - RMSE: 323.57
        - The model uses its own previous predictions when forecasting
          later days.

        **Why are the errors different?**

        Recursive forecasting is more challenging because prediction
        errors can accumulate over multiple future days. The recursive
        backtest is therefore a more realistic test of the 16-day
        forecasting approach used in this project.
        """
    )

    


# ============================================================
# PAGE 5: DECISION INTELLIGENCE
# ============================================================

elif page == "Decision Intelligence":

    page_header(
        "SUPPLY CHAIN / BUSINESS INSIGHTS",
        "Decision Intelligence",
        "Convert demand forecasts into useful signals for "
        "store-level and product-level planning."
    )

    st.markdown(
        '<div class="section-label">HISTORICAL DEMAND LEADERS</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    top_families = (
        family.groupby("family", as_index=False)["total_sales"]
        .sum()
        .sort_values("total_sales", ascending=False)
        .head(10)
    )

    top_stores = (
        store.groupby("store_nbr", as_index=False)["total_sales"]
        .sum()
        .sort_values("total_sales", ascending=False)
        .head(10)
    )

    with left:

        

        panel_header(
            "Top 10 Product Families",
            "Ranked by total historical sales"
        )

        fig = px.bar(
            top_families.sort_values("total_sales"),
            x="total_sales",
            y="family",
            orientation="h"
        )

        fig.update_traces(marker_color=PURPLE)

        fig = chart_layout(fig, 390)

        st.plotly_chart(fig, use_container_width=True)

        

    with right:

        

        panel_header(
            "Top 10 Stores",
            "Ranked by total historical sales"
        )

        fig = px.bar(
            top_stores.sort_values("total_sales"),
            x="total_sales",
            y="store_nbr",
            orientation="h"
        )

        fig.update_traces(marker_color=MINT)

        fig = chart_layout(fig, 390)

        st.plotly_chart(fig, use_container_width=True)

        

    st.markdown(
        '<div class="section-label">FUTURE DEMAND OPPORTUNITIES</div>',
        unsafe_allow_html=True
    )

    forecast_leaders = (
        forecasts.groupby(
            ["store_nbr", "family"],
            as_index=False
        )["predicted_sales"]
        .sum()
        .sort_values("predicted_sales", ascending=False)
        .head(10)
    )

    

    panel_header(
        "Highest Forecasted Store–Family Combinations",
        "Top 10 combinations by total predicted sales over 16 days"
    )

    fig = px.bar(
        forecast_leaders.sort_values("predicted_sales"),
        x="predicted_sales",
        y="family",
        color="store_nbr",
        orientation="h",
        hover_data=["store_nbr"]
    )

    fig = chart_layout(fig, 390)

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        forecast_leaders,
        use_container_width=True,
        hide_index=True
    )

    

    st.markdown(
        """
        <div class="insight-card">
            <strong>Demand-based prioritization</strong>
            <p>
                High forecasted demand combinations can help identify
                products and stores that deserve closer planning attention.
            </p>
        </div>

        <div class="insight-card">
            <strong>Product portfolio analysis</strong>
            <p>
                Historical product-family rankings help identify categories
                contributing strongly to recorded sales.
            </p>
        </div>

        <div class="insight-card">
            <strong>Forecast-aware planning</strong>
            <p>
                Recursive predictions provide a forward-looking demand
                signal that can support future replenishment planning.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.warning(
        "This dataset does not contain actual inventory or stock-on-hand "
        "records. These are demand-planning insights, not verified "
        "stockout alerts or inventory recommendations."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#9292A2;
        font-size:11px;
        padding:10px;
    ">
        SUPPLY CHAIN INTELLIGENCE · DEMAND FORECASTING PLATFORM
        <br>
        Built with Python, Pandas, Scikit-learn, Plotly and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
