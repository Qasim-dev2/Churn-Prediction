from pathlib import Path
import html
import pickle
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "churn_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

APP_TITLE = "Customer Behavior Analytics & Churn Prediction Dashboard"

PRIMARY = "#0F766E"
SECONDARY = "#243B53"
ACCENT = "#B7791F"
CHURN = "#B91C1C"
RETAINED = "#059669"
BACKGROUND = "#EEF3F7"
SURFACE = "#F9FBFC"
TEXT = "#111827"
MUTED = "#64748B"
BORDER = "#CBD5E1"

EXPECTED_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "AvgSpend",
    "TenureGroup",
    "IsLongTerm",
]

CATEGORY_ORDER = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

MODEL_METRICS = pd.DataFrame(
    [
        {
            "Model": "Logistic Regression",
            "Accuracy": 0.803,
            "Precision": 0.660,
            "Recall": 0.529,
            "F1 Score": 0.588,
            "ROC-AUC": 0.846,
        },
        {
            "Model": "Random Forest",
            "Accuracy": 0.783,
            "Precision": 0.616,
            "Recall": 0.484,
            "F1 Score": 0.542,
            "ROC-AUC": 0.821,
        },
    ]
)

st.set_page_config(page_title=APP_TITLE, layout="wide")
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [PRIMARY, ACCENT, CHURN, SECONDARY, RETAINED]


def apply_theme() -> None:
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700;800&display=swap');

            html, body, .stApp, [class*="css"] {{
                font-family: "IBM Plex Sans", "Segoe UI Variable", "Segoe UI", sans-serif;
            }}

            .stApp {{
                background: {BACKGROUND};
                color: {TEXT};
                font-size: 16px;
            }}

            [data-testid="stAppViewContainer"],
            [data-testid="stMain"],
            section.main,
            .main {{
                background: {BACKGROUND} !important;
                color: {TEXT} !important;
            }}

            .main .block-container,
            [data-testid="stMainBlockContainer"] {{
                background: {BACKGROUND} !important;
                color: {TEXT} !important;
            }}

            [data-testid="stHeader"] {{
                background: rgba(226, 232, 240, 0.96);
                border-bottom: 1px solid {BORDER};
                box-shadow: 0 8px 22px rgba(15, 23, 42, 0.08);
                backdrop-filter: blur(12px);
            }}

            [data-testid="stToolbar"] {{
                background: transparent;
                color: {TEXT};
            }}

            [data-testid="stToolbar"] button,
            [data-testid="stToolbar"] a,
            [data-testid="stDecoration"] {{
                color: {TEXT} !important;
            }}

            [data-testid="stDecoration"] {{
                background: linear-gradient(90deg, {PRIMARY}, {SECONDARY});
                height: 0.18rem;
            }}

            [data-testid="stSidebar"] {{
                background: #0F172A;
                border-right: 1px solid rgba(255, 255, 255, 0.08);
            }}

            [data-testid="stSidebar"] * {{
                color: #F8FAFC;
            }}

            [data-testid="stSidebar"] h1 {{
                font-size: 1.5rem;
                font-weight: 800;
                line-height: 1.15;
                margin-bottom: 0.25rem;
            }}

            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
                color: #CBD5E1;
                font-size: 0.96rem;
            }}

            [data-testid="stSidebar"] [role="radiogroup"] label {{
                border-radius: 8px;
                border: 1px solid transparent;
                margin: 0.3rem 0;
                padding: 0.62rem 0.7rem;
                transition: background 140ms ease, border-color 140ms ease;
            }}

            [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
                background: rgba(255, 255, 255, 0.08);
                border-color: rgba(255, 255, 255, 0.12);
            }}

            [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
                background: rgba(15, 118, 110, 0.22);
                border-color: rgba(94, 234, 212, 0.45);
            }}

            [data-testid="stSidebar"] [role="radiogroup"] p {{
                font-size: 1.03rem;
                font-weight: 700;
            }}

            .main .block-container {{
                max-width: 1240px;
                padding-top: 1.45rem;
                padding-bottom: 1.25rem;
            }}

            h1, h2, h3, h4 {{
                color: {TEXT};
                letter-spacing: 0;
            }}

            h2 {{
                font-size: 1.48rem;
                font-weight: 800;
            }}

            h3 {{
                font-size: 1.22rem;
                font-weight: 750;
            }}

            .page-title {{
                background: {SURFACE};
                border: 1px solid {BORDER};
                border-left: 4px solid {PRIMARY};
                border-radius: 8px;
                box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
                margin-bottom: 1.1rem;
                padding: 1.15rem 1.25rem;
            }}

            .page-title h1 {{
                font-size: clamp(1.72rem, 2.6vw, 2.35rem);
                font-weight: 800;
                line-height: 1.15;
                margin: 0;
            }}

            .page-title p {{
                color: {MUTED};
                font-size: 1rem;
                margin: 0.45rem 0 0;
            }}

            .metric-card, .insight-card, .selected-card, .risk-card, .section-panel, .status-card {{
                background: {SURFACE};
                border: 1px solid {BORDER};
                border-radius: 8px;
                box-shadow: 0 8px 20px rgba(15, 23, 42, 0.045);
            }}

            .metric-card {{
                border-top: 3px solid {PRIMARY};
                min-height: 120px;
                padding: 0.95rem 1rem;
            }}

            .metric-label {{
                color: {MUTED};
                display: block;
                font-size: 0.8rem;
                font-weight: 800;
                letter-spacing: 0.02em;
                text-transform: uppercase;
            }}

            .metric-value {{
                color: {TEXT};
                font-size: clamp(1.58rem, 2.5vw, 2.2rem);
                font-weight: 800;
                line-height: 1.05;
                margin-top: 0.45rem;
            }}

            .metric-helper {{
                color: {MUTED};
                display: block;
                font-size: 0.9rem;
                margin-top: 0.55rem;
            }}

            .section-panel {{
                border-left: 4px solid {SECONDARY};
                margin: 1.15rem 0 0.78rem;
                padding: 0.85rem 1rem;
            }}

            .section-panel h3 {{
                color: {TEXT};
                margin: 0;
                font-size: 1.18rem;
                font-weight: 800;
            }}

            .section-panel p {{
                color: {MUTED};
                font-size: 0.94rem;
                margin: 0.25rem 0 0;
            }}

            .section-kicker {{
                color: {PRIMARY};
                font-size: 0.84rem;
                font-weight: 800;
                margin-top: 0.3rem;
                text-transform: uppercase;
            }}

            .insight-card {{
                border-left: 3px solid {ACCENT};
                min-height: 148px;
                padding: 0.95rem;
            }}

            .insight-card h4 {{
                color: {TEXT};
                font-size: 1.03rem;
                font-weight: 800;
                margin: 0 0 0.45rem;
            }}

            .insight-card p {{
                color: #475569;
                font-size: 0.94rem;
                line-height: 1.5;
                margin: 0;
            }}

            .selected-card {{
                border-left: 4px solid {PRIMARY};
                padding: 1rem 1.1rem;
            }}

            .risk-card {{
                border-left: 4px solid {PRIMARY};
                margin-top: 0.8rem;
                padding: 1rem;
            }}

            .risk-label {{
                color: {TEXT};
                font-size: 1.08rem;
                font-weight: 800;
            }}

            .status-card {{
                border-left: 4px solid {PRIMARY};
                min-height: 106px;
                padding: 0.95rem;
            }}

            .status-card strong {{
                color: {TEXT};
                display: block;
                font-size: 1rem;
                font-weight: 800;
                margin-bottom: 0.25rem;
            }}

            .status-card span {{
                color: {MUTED};
                font-size: 0.92rem;
            }}

            [data-testid="stWidgetLabel"],
            [data-testid="stWidgetLabel"] p,
            .stSelectbox label,
            .stNumberInput label {{
                color: {TEXT} !important;
                font-size: 0.98rem !important;
                font-weight: 800 !important;
            }}

            div[data-baseweb="select"] > div,
            div[data-baseweb="input"] > div {{
                background-color: #FBFDFF !important;
                border: 1px solid {BORDER} !important;
                border-radius: 8px !important;
                color: {TEXT} !important;
                min-height: 44px;
            }}

            div[data-baseweb="select"] span,
            div[data-baseweb="select"] svg,
            div[data-baseweb="input"] input {{
                color: {TEXT} !important;
                font-size: 0.96rem !important;
                font-weight: 600;
            }}

            div[data-baseweb="select"]:focus-within > div,
            div[data-baseweb="input"]:focus-within > div {{
                border-color: {PRIMARY} !important;
                box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.12) !important;
            }}

            div[data-testid="stDataFrame"] {{
                border: 1px solid {BORDER};
                border-radius: 8px;
                overflow: hidden;
            }}

            .risk-track {{
                background: #E5E7EB;
                border-radius: 999px;
                height: 12px;
                margin-top: 0.85rem;
                overflow: hidden;
                width: 100%;
            }}

            .risk-fill {{
                border-radius: 999px;
                height: 100%;
            }}

            .footer {{
                border-top: 1px solid {BORDER};
                color: {MUTED};
                font-size: 0.84rem;
                margin-top: 1.25rem;
                padding: 1rem 0 0.35rem;
                text-align: center;
            }}

            .stButton > button, .stFormSubmitButton > button {{
                background: {PRIMARY};
                border: 0;
                border-radius: 8px;
                color: white;
                font-size: 1rem;
                font-weight: 800;
                min-height: 44px;
            }}

            .stButton > button:hover, .stFormSubmitButton > button:hover {{
                background: #0B635D;
                color: white;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def scroll_to_top_on_page_change(selected_page: str) -> None:
    last_page = st.session_state.get("_last_selected_page")
    if last_page == selected_page:
        return

    st.session_state["_last_selected_page"] = selected_page
    components.html(
        """
        <script>
            window.parent.history.scrollRestoration = "manual";

            const scrollToTop = () => {
                const doc = window.parent.document;
                const fixedTargets = [
                    window.parent,
                    doc.scrollingElement,
                    doc.documentElement,
                    doc.body,
                    doc.querySelector("main"),
                    doc.querySelector("section.main"),
                    doc.querySelector("[data-testid='stAppViewContainer']"),
                    doc.querySelector("[data-testid='stMain']"),
                    doc.querySelector("[data-testid='stMainBlockContainer']")
                ];

                const scrollableTargets = Array.from(doc.querySelectorAll("*")).filter((element) => {
                    try {
                        const style = window.parent.getComputedStyle(element);
                        const canScroll = /(auto|scroll)/.test(style.overflowY + style.overflow);
                        return canScroll && element.scrollHeight > element.clientHeight + 8;
                    } catch (error) {
                        return false;
                    }
                });

                [...fixedTargets, ...scrollableTargets].forEach((target) => {
                    try {
                        if (!target) return;
                        if (typeof target.scrollTo === "function") {
                            target.scrollTo({ top: 0, left: 0, behavior: "auto" });
                        } else {
                            target.scrollTop = 0;
                        }
                        target.scrollTop = 0;
                    } catch (error) {}
                });
            };

            const pageToken = "page-change";
            scrollToTop();
            window.parent.requestAnimationFrame(scrollToTop);
            [50, 120, 250, 500, 900, 1300].forEach((delay) => {
                setTimeout(scrollToTop, delay);
            });
        </script>
        """,
        height=0,
        width=0,
    )


@st.cache_data(show_spinner=False)
def load_dataset(path: str) -> tuple[pd.DataFrame | None, str | None]:
    file_path = Path(path)
    if not file_path.exists():
        return None, f"Dataset file not found: {file_path.name}"

    try:
        return pd.read_csv(file_path), None
    except Exception as exc:
        return None, f"Unable to read dataset: {exc}"


@st.cache_resource(show_spinner=False)
def load_pickle(path: str):
    file_path = Path(path)
    if not file_path.exists():
        return None, f"File not found: {file_path.name}"

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with file_path.open("rb") as file:
                return pickle.load(file), None
    except Exception as exc:
        return None, f"Unable to load {file_path.name}: {exc}"


def prepare_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    # Match the notebook's TotalCharges cleaning and feature engineering.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    median_total = df["TotalCharges"].median()
    df["TotalCharges"] = df["TotalCharges"].fillna(0 if pd.isna(median_total) else median_total)
    df["AvgSpend"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["New", "Regular", "Loyal", "Very Loyal"],
    )
    df["IsLongTerm"] = (df["Contract"] != "Month-to-month").astype(int)
    return df


def build_label_maps(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    maps: dict[str, dict[str, int]] = {}
    for column in df.columns:
        if df[column].dtype == "object":
            values = sorted(df[column].dropna().astype(str).unique())
            maps[column] = {value: index for index, value in enumerate(values)}
    return maps


def encode_training_like(df: pd.DataFrame) -> pd.DataFrame:
    encoded = df.copy()
    for column, mapping in build_label_maps(encoded).items():
        encoded[column] = encoded[column].astype(str).map(mapping)

    for column in encoded.columns:
        if str(encoded[column].dtype) == "category":
            encoded[column] = encoded[column].cat.codes

    return encoded


def expected_features(model, scaler) -> list[str]:
    for artifact in (scaler, model):
        names = getattr(artifact, "feature_names_in_", None)
        if names is not None:
            return list(names)
    return EXPECTED_FEATURES


def feature_defaults(df: pd.DataFrame | None, features: list[str]) -> dict[str, float]:
    if df is None:
        return {feature: 0.0 for feature in features}

    encoded = encode_training_like(df)
    defaults = {}
    for feature in features:
        if feature in encoded.columns:
            value = encoded[feature].median()
            defaults[feature] = 0.0 if pd.isna(value) else float(value)
        else:
            defaults[feature] = 0.0
    return defaults


def tenure_group_code(tenure: int | float) -> int:
    if tenure <= 0:
        return -1
    if tenure <= 12:
        return 0
    if tenure <= 24:
        return 1
    if tenure <= 48:
        return 2
    return 3


def encode_prediction_input(
    raw_input: dict[str, object],
    df: pd.DataFrame | None,
    features: list[str],
    defaults: dict[str, float],
) -> pd.DataFrame:
    label_maps = build_label_maps(df) if df is not None else {}
    row = {}

    for feature in features:
        value = raw_input.get(feature, defaults.get(feature, 0.0))
        if feature in label_maps:
            row[feature] = float(label_maps[feature].get(str(value), defaults.get(feature, 0.0)))
        else:
            try:
                row[feature] = float(value)
            except (TypeError, ValueError):
                row[feature] = defaults.get(feature, 0.0)

    return pd.DataFrame([row], columns=features)


def predict_churn(model, scaler, features: pd.DataFrame) -> tuple[float, str]:
    scaled = scaler.transform(features)

    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(scaled)[0][1])
    elif hasattr(model, "decision_function"):
        score = float(model.decision_function(scaled)[0])
        probability = 1 / (1 + np.exp(-score))
    else:
        probability = float(model.predict(scaled)[0])

    return probability, "Churn" if probability >= 0.5 else "No Churn"


def add_customer_segments(df: pd.DataFrame) -> pd.DataFrame:
    segmented = df.copy()
    low_cut = segmented["TotalCharges"].quantile(0.33)
    high_cut = segmented["TotalCharges"].quantile(0.66)
    segmented["CustomerSegment"] = np.select(
        [
            segmented["TotalCharges"] <= low_cut,
            segmented["TotalCharges"] <= high_cut,
        ],
        ["Low Value", "Medium Value"],
        default="High Value",
    )
    return segmented


def ordered_options(df: pd.DataFrame | None, column: str) -> list[str]:
    preferred = CATEGORY_ORDER.get(column, [])
    if df is None or column not in df.columns:
        return preferred

    values = [str(value) for value in df[column].dropna().unique()]
    ordered = [value for value in preferred if value in values]
    ordered.extend(sorted(value for value in values if value not in ordered))
    return ordered or preferred


def format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def page_title(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-title">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str, color: str = SECONDARY) -> None:
    st.markdown(
        f"""
        <div class="section-panel" style="border-left-color:{color};">
            <h3>{html.escape(title)}</h3>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, helper: str = "", color: str = PRIMARY) -> None:
    st.markdown(
        f"""
        <div class="metric-card" style="border-top-color:{color};">
            <span class="metric-label">{html.escape(label)}</span>
            <div class="metric-value">{html.escape(value)}</div>
            <span class="metric-helper">{html.escape(helper)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_card(title: str, detail: str, color: str = PRIMARY) -> None:
    st.markdown(
        f"""
        <div class="status-card" style="border-left-color:{color};">
            <strong>{html.escape(title)}</strong>
            <span>{html.escape(detail)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight_card(title: str, detail: str, color: str = ACCENT) -> None:
    st.markdown(
        f"""
        <div class="insight-card" style="border-left-color:{color};">
            <h4>{html.escape(title)}</h4>
            <p>{html.escape(detail)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_figure(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=25, r=25, t=55, b=25),
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
        legend_title_text="",
        font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", color=TEXT, size=13),
        title=dict(font=dict(size=18, color=TEXT)),
        hoverlabel=dict(bgcolor="#0B1F33", font_color="#FFFFFF"),
    )
    fig.update_xaxes(
        title_font=dict(size=14, color=TEXT),
        tickfont=dict(size=12, color=TEXT),
        gridcolor="rgba(148, 163, 184, 0.20)",
        zerolinecolor="rgba(148, 163, 184, 0.30)",
    )
    fig.update_yaxes(
        title_font=dict(size=14, color=TEXT),
        tickfont=dict(size=12, color=TEXT),
        gridcolor="rgba(148, 163, 184, 0.22)",
        zerolinecolor="rgba(148, 163, 184, 0.30)",
    )
    return fig


def churn_distribution_chart(df: pd.DataFrame) -> go.Figure:
    counts = df["Churn"].value_counts().rename_axis("Churn").reset_index(name="Customers")
    fig = px.pie(
        counts,
        names="Churn",
        values="Customers",
        title="Churn Distribution",
        hole=0.48,
        color="Churn",
        color_discrete_map={"No": RETAINED, "Yes": CHURN},
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return style_figure(fig)


def contract_distribution_chart(df: pd.DataFrame) -> go.Figure:
    counts = df["Contract"].value_counts().rename_axis("Contract").reset_index(name="Customers")
    fig = px.bar(
        counts,
        x="Contract",
        y="Customers",
        title="Contract Type Distribution",
        color="Contract",
        color_discrete_sequence=[PRIMARY, ACCENT, SECONDARY],
    )
    return style_figure(fig)


def grouped_churn_chart(df: pd.DataFrame, column: str, title: str) -> go.Figure:
    grouped = df.groupby([column, "Churn"], observed=False).size().reset_index(name="Customers")
    fig = px.bar(
        grouped,
        x=column,
        y="Customers",
        color="Churn",
        barmode="group",
        title=title,
        color_discrete_map={"No": RETAINED, "Yes": CHURN},
    )
    return style_figure(fig)


def box_chart(df: pd.DataFrame, y_column: str, title: str) -> go.Figure:
    fig = px.box(
        df,
        x="Churn",
        y=y_column,
        color="Churn",
        title=title,
        color_discrete_map={"No": RETAINED, "Yes": CHURN},
        points=False,
    )
    return style_figure(fig)


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    encoded = encode_training_like(df).drop(columns=["customerID"], errors="ignore")
    corr = encoded.corr(numeric_only=True)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            zmid=0,
            colorbar=dict(title="Correlation"),
        )
    )
    fig.update_layout(title="Correlation Heatmap")
    return style_figure(fig, height=720)


def churn_rate_by_category_chart(df: pd.DataFrame, column: str, title: str) -> go.Figure:
    grouped = (
        df.groupby(column, observed=False)
        .agg(
            Customers=("Churn", "size"),
            ChurnRate=("Churn", lambda values: (values == "Yes").mean()),
        )
        .reset_index()
        .sort_values("ChurnRate", ascending=False)
    )
    grouped["RateLabel"] = grouped["ChurnRate"].map(format_percent)

    fig = px.bar(
        grouped,
        x=column,
        y="ChurnRate",
        text="RateLabel",
        color="ChurnRate",
        title=title,
        color_continuous_scale=[RETAINED, ACCENT, CHURN],
        hover_data={"Customers": True, "ChurnRate": ":.1%"},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(tickformat=".0%", range=[0, max(grouped["ChurnRate"].max() * 1.25, 0.10)])
    return style_figure(fig)


def distribution_chart(df: pd.DataFrame, column: str, title: str) -> go.Figure:
    fig = px.histogram(
        df,
        x=column,
        color="Churn",
        nbins=32,
        barmode="overlay",
        opacity=0.78,
        title=title,
        color_discrete_map={"No": RETAINED, "Yes": CHURN},
    )
    return style_figure(fig)


def charges_tenure_scatter(df: pd.DataFrame) -> go.Figure:
    sample = df.sample(min(len(df), 2500), random_state=42) if len(df) > 2500 else df
    fig = px.scatter(
        sample,
        x="tenure",
        y="MonthlyCharges",
        color="Churn",
        size="TotalCharges",
        size_max=18,
        opacity=0.72,
        title="Tenure vs Monthly Charges by Churn",
        color_discrete_map={"No": RETAINED, "Yes": CHURN},
        hover_data=["Contract", "InternetService", "PaymentMethod"],
    )
    return style_figure(fig, height=470)


def segment_churn_rate_chart(df: pd.DataFrame) -> go.Figure:
    segmented = add_customer_segments(df)
    grouped = (
        segmented.groupby("CustomerSegment", observed=False)
        .agg(
            Customers=("Churn", "size"),
            ChurnRate=("Churn", lambda values: (values == "Yes").mean()),
        )
        .reindex(["Low Value", "Medium Value", "High Value"])
        .reset_index()
    )
    grouped["RateLabel"] = grouped["ChurnRate"].map(format_percent)
    fig = px.bar(
        grouped,
        x="CustomerSegment",
        y="ChurnRate",
        text="RateLabel",
        color="CustomerSegment",
        title="Churn Rate by Customer Value Segment",
        color_discrete_map={"Low Value": CHURN, "Medium Value": ACCENT, "High Value": PRIMARY},
        hover_data={"Customers": True, "ChurnRate": ":.1%"},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(tickformat=".0%", range=[0, max(grouped["ChurnRate"].max() * 1.25, 0.10)])
    return style_figure(fig)


def model_radar_chart() -> go.Figure:
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    fig = go.Figure()

    for _, row in MODEL_METRICS.iterrows():
        fig.add_trace(
            go.Scatterpolar(
                r=[row[metric] for metric in metrics],
                theta=metrics,
                fill="toself",
                name=row["Model"],
            )
        )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickformat=".0%",
                gridcolor="rgba(148, 163, 184, 0.35)",
            )
        ),
        title="Model Quality Radar",
    )
    return style_figure(fig, height=500)


def logistic_coefficient_chart(model, scaler) -> go.Figure | None:
    if model is None or not hasattr(model, "coef_"):
        return None

    features = expected_features(model, scaler)
    coefficients = np.asarray(model.coef_[0])
    if len(features) != len(coefficients):
        return None

    coefficient_df = pd.DataFrame(
        {
            "Feature": features,
            "Coefficient": coefficients,
            "AbsCoefficient": np.abs(coefficients),
        }
    )
    coefficient_df["Direction"] = np.where(coefficient_df["Coefficient"] >= 0, "Raises Churn Risk", "Lowers Churn Risk")
    top_features = coefficient_df.nlargest(12, "AbsCoefficient").sort_values("Coefficient")

    fig = px.bar(
        top_features,
        x="Coefficient",
        y="Feature",
        color="Direction",
        orientation="h",
        title="Top Logistic Regression Signals",
        color_discrete_map={"Raises Churn Risk": CHURN, "Lowers Churn Risk": RETAINED},
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=MUTED)
    return style_figure(fig, height=520)


def render_overview(df: pd.DataFrame) -> None:
    page_title(
        "Dashboard Overview",
        "Executive command center for churn volume, retention health, and high-risk customer patterns.",
    )
    total = len(df)
    churned = int((df["Churn"] == "Yes").sum())
    retained = total - churned
    churn_rate = churned / total if total else 0

    section_header("1. Customer Portfolio KPIs", "Top-level business health metrics from the IBM Telco customer dataset.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total Customers", f"{total:,}", "Records in dataset", PRIMARY)
    with c2:
        metric_card("Churned Customers", f"{churned:,}", "Customers marked Yes", CHURN)
    with c3:
        metric_card("Retained Customers", f"{retained:,}", "Customers marked No", RETAINED)
    with c4:
        metric_card("Churn Rate", format_percent(churn_rate), "Share of churned customers", ACCENT)

    section_header("2. Portfolio Mix", "Distribution of churn outcomes and customer contract preferences.", PRIMARY)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(churn_distribution_chart(df), use_container_width=True)
    with right:
        st.plotly_chart(contract_distribution_chart(df), use_container_width=True)

    section_header("3. Risk Pattern Snapshot", "Fast visual scan of the customer groups most associated with churn.", CHURN)
    risk_left, risk_right = st.columns(2)
    with risk_left:
        st.plotly_chart(churn_rate_by_category_chart(df, "Contract", "Churn Rate by Contract Type"), use_container_width=True)
    with risk_right:
        st.plotly_chart(churn_rate_by_category_chart(df, "TenureGroup", "Churn Rate by Tenure Group"), use_container_width=True)
    st.plotly_chart(charges_tenure_scatter(df), use_container_width=True)


def render_data_analysis(raw_df: pd.DataFrame, df: pd.DataFrame) -> None:
    page_title("Data Analysis", "Explore customer attributes, churn patterns, and feature relationships.")

    section_header("1. Dataset Health", "Shape, preview rows, missing values, and descriptive statistics.")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Rows", f"{df.shape[0]:,}", "Dataset observations", PRIMARY)
    with c2:
        metric_card("Columns", f"{df.shape[1]:,}", "Including engineered fields", SECONDARY)
    with c3:
        metric_card("Numeric Features", f"{df.select_dtypes(include=np.number).shape[1]:,}", "Ready for profiling", ACCENT)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(12), use_container_width=True, hide_index=True)

    missing_df = raw_df.copy()
    missing_df["TotalCharges"] = pd.to_numeric(missing_df["TotalCharges"], errors="coerce")
    missing = missing_df.isna().sum().reset_index()
    missing.columns = ["Column", "Missing Values"]
    missing["Missing %"] = (missing["Missing Values"] / len(missing_df) * 100).round(2)

    left, right = st.columns([0.95, 1.05])
    with left:
        st.subheader("Missing Value Summary")
        st.dataframe(missing, use_container_width=True, hide_index=True)
    with right:
        st.subheader("Summary Statistics")
        st.dataframe(df.describe().T.round(2), use_container_width=True)

    section_header("2. Categorical Churn Drivers", "How contract, service, payment, and billing choices relate to churn.")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(churn_distribution_chart(df), use_container_width=True)
        st.plotly_chart(grouped_churn_chart(df, "InternetService", "Internet Service vs Churn"), use_container_width=True)
        st.plotly_chart(grouped_churn_chart(df, "PaymentMethod", "Payment Method vs Churn"), use_container_width=True)
    with col2:
        st.plotly_chart(grouped_churn_chart(df, "Contract", "Contract vs Churn"), use_container_width=True)
        st.plotly_chart(grouped_churn_chart(df, "PaperlessBilling", "Paperless Billing vs Churn"), use_container_width=True)
        st.plotly_chart(grouped_churn_chart(df, "SeniorCitizen", "Senior Citizen vs Churn"), use_container_width=True)

    section_header("3. Numeric Behavior Patterns", "Charge and tenure distributions that show how churn risk changes over time.")
    num_left, num_right = st.columns(2)
    with num_left:
        st.plotly_chart(box_chart(df, "MonthlyCharges", "Monthly Charges vs Churn"), use_container_width=True)
        st.plotly_chart(distribution_chart(df, "MonthlyCharges", "Monthly Charges Distribution by Churn"), use_container_width=True)
    with num_right:
        st.plotly_chart(box_chart(df, "tenure", "Tenure vs Churn"), use_container_width=True)
        st.plotly_chart(distribution_chart(df, "tenure", "Tenure Distribution by Churn"), use_container_width=True)

    st.plotly_chart(charges_tenure_scatter(df), use_container_width=True)

    section_header("4. Correlation Diagnostics", "Encoded feature relationships used to understand model-friendly signal strength.")
    st.plotly_chart(correlation_heatmap(df), use_container_width=True)


def render_customer_segmentation(df: pd.DataFrame) -> None:
    page_title("Customer Segmentation", "Value-based customer groups built from TotalCharges.")
    segmented = add_customer_segments(df)
    order = ["Low Value", "Medium Value", "High Value"]
    counts = segmented["CustomerSegment"].value_counts().reindex(order).fillna(0).astype(int).reset_index()
    counts.columns = ["Segment", "Customers"]

    summary = (
        segmented.groupby("CustomerSegment", observed=False)
        .agg(
            Customers=("customerID", "count"),
            AvgTenure=("tenure", "mean"),
            AvgMonthlyCharges=("MonthlyCharges", "mean"),
            AvgTotalCharges=("TotalCharges", "mean"),
            ChurnRate=("Churn", lambda values: (values == "Yes").mean()),
        )
        .reindex(order)
        .reset_index()
    )

    section_header("1. Segment Size", "Customers are grouped into Low, Medium, and High Value bands using TotalCharges.")
    columns = st.columns(3)
    for column, segment, color in zip(columns, order, [SECONDARY, ACCENT, PRIMARY]):
        value = int(counts.loc[counts["Segment"] == segment, "Customers"].iloc[0])
        with column:
            metric_card(segment, f"{value:,}", "Customers in segment", color)

    section_header("2. Segment Visualization", "Segment share, customer count, and churn-rate comparison.")
    left, right = st.columns(2)
    color_map = {"Low Value": SECONDARY, "Medium Value": ACCENT, "High Value": PRIMARY}
    with left:
        fig = px.pie(
            counts,
            names="Segment",
            values="Customers",
            title="Segment Share",
            hole=0.45,
            color="Segment",
            color_discrete_map=color_map,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_figure(fig), use_container_width=True)
    with right:
        fig = px.bar(
            counts,
            x="Segment",
            y="Customers",
            title="Segment Counts",
            color="Segment",
            color_discrete_map=color_map,
        )
        st.plotly_chart(style_figure(fig), use_container_width=True)

    st.plotly_chart(segment_churn_rate_chart(df), use_container_width=True)

    section_header("3. Segment Summary and Observations", "Average tenure, charge behavior, and practical retention observations.")
    st.subheader("Segment Summary")
    display = summary.copy()
    display["AvgTenure"] = display["AvgTenure"].round(1)
    display["AvgMonthlyCharges"] = display["AvgMonthlyCharges"].round(2)
    display["AvgTotalCharges"] = display["AvgTotalCharges"].round(2)
    display["ChurnRate"] = display["ChurnRate"].map(format_percent)
    st.dataframe(display, use_container_width=True, hide_index=True)

    obs1, obs2, obs3 = st.columns(3)
    with obs1:
        low_rate = summary.loc[summary["CustomerSegment"] == "Low Value", "ChurnRate"].iloc[0]
        insight_card("Low Value Watchlist", f"Low Value customers show a churn rate of {format_percent(low_rate)}.", CHURN)
    with obs2:
        high_tenure = summary.loc[summary["CustomerSegment"] == "High Value", "AvgTenure"].iloc[0]
        insight_card("High Value Stability", f"High Value customers average {high_tenure:.1f} months of tenure.", PRIMARY)
    with obs3:
        medium_count = int(summary.loc[summary["CustomerSegment"] == "Medium Value", "Customers"].iloc[0])
        insight_card("Medium Value Growth", f"{medium_count:,} customers can be moved upward through bundles.", ACCENT)


def render_model_performance() -> None:
    page_title("Model Performance", "Notebook evaluation metrics for the trained classifiers.")
    model, model_error = load_pickle(str(MODEL_PATH))
    scaler, scaler_error = load_pickle(str(SCALER_PATH))
    features = expected_features(model, scaler)

    section_header("1. Model Artifact Status", "Confirms the trained model and scaler are connected to the dashboard frontend.")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        status_card("Final Model", type(model).__name__ if model is not None else model_error, RETAINED if model is not None else CHURN)
    with s2:
        status_card("Scaler", type(scaler).__name__ if scaler is not None else scaler_error, RETAINED if scaler is not None else CHURN)
    with s3:
        status_card("Feature Inputs", f"{len(features)} features expected by scaler/model", PRIMARY)
    with s4:
        status_card("Frontend Pipeline", "Encoding, scaling, and prediction functions are wired", ACCENT)

    section_header("2. Evaluation Metrics", "Comparison table from the notebook evaluation results.")
    display = MODEL_METRICS.copy()
    for column in display.columns[1:]:
        display[column] = display[column].map(format_percent)

    st.subheader("Comparison Table")
    st.dataframe(display, use_container_width=True, hide_index=True)

    section_header("3. Model Comparison Visuals", "Bar and radar charts compare Logistic Regression with Random Forest.")
    long_metrics = MODEL_METRICS.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(
        long_metrics,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="Model Metric Comparison",
        color_discrete_map={"Logistic Regression": PRIMARY, "Random Forest": ACCENT},
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    left, right = st.columns(2)
    with left:
        st.plotly_chart(style_figure(fig, height=500), use_container_width=True)
    with right:
        st.plotly_chart(model_radar_chart(), use_container_width=True)

    st.markdown(
        """
        <div class="selected-card">
            <span class="metric-label">Final Selected Model</span>
            <div class="metric-value" style="font-size:1.65rem;">Logistic Regression</div>
            <span class="metric-helper">
                Selected for stronger Accuracy, F1 Score, ROC-AUC, and clear business interpretability.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    coefficient_fig = logistic_coefficient_chart(model, scaler)
    if coefficient_fig is not None:
        section_header("4. Final Model Signals", "Top positive and negative Logistic Regression coefficients from the saved model.")
        st.plotly_chart(coefficient_fig, use_container_width=True)


def risk_category(probability: float) -> tuple[str, str, str]:
    if probability < 0.30:
        return "Low Risk", RETAINED, "Customer is likely to remain active."
    if probability <= 0.70:
        return "Medium Risk", ACCENT, "Customer needs proactive retention attention."
    return "High Risk", CHURN, "Customer has a strong likelihood of churn."


def render_prediction_result(probability: float, prediction: str) -> None:
    label, color, detail = risk_category(probability)

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Churn Probability", format_percent(probability), "Model probability", color)
    with c2:
        metric_card("Prediction", prediction, "Threshold set at 50%", color)
    with c3:
        metric_card("Risk Category", label, detail, color)

    if label == "Low Risk":
        st.success(f"{label}: {detail}")
    elif label == "Medium Risk":
        st.warning(f"{label}: {detail}")
    else:
        st.error(f"{label}: {detail}")

    st.progress(min(max(int(probability * 100), 0), 100))
    st.markdown(
        f"""
        <div class="risk-card" style="border-left-color:{color};">
            <div class="risk-label">{html.escape(label)} - {format_percent(probability)}</div>
            <div style="color:#475569;">{html.escape(detail)}</div>
            <div class="risk-track">
                <div class="risk-fill" style="width:{probability * 100:.1f}%; background:{color};"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_churn_prediction(df: pd.DataFrame | None) -> None:
    page_title("Churn Prediction", "Score an individual customer using the saved model and scaler.")
    model, model_error = load_pickle(str(MODEL_PATH))
    scaler, scaler_error = load_pickle(str(SCALER_PATH))
    features = expected_features(model, scaler)
    defaults = feature_defaults(df, features)

    section_header("1. Model Integration Status", "Live check that the frontend can load the saved model, scaler, and feature schema.")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        status_card("Model File", type(model).__name__ if model is not None else model_error, RETAINED if model is not None else CHURN)
    with s2:
        status_card("Scaler File", type(scaler).__name__ if scaler is not None else scaler_error, RETAINED if scaler is not None else CHURN)
    with s3:
        status_card("Feature Count", f"{len(features)} features loaded", PRIMARY)
    with s4:
        pipeline_status = "Ready for prediction" if model is not None and scaler is not None else "Prediction blocked"
        status_card("Pipeline", pipeline_status, RETAINED if model is not None and scaler is not None else CHURN)

    if model_error:
        st.warning(model_error)
    if scaler_error:
        st.warning(scaler_error)
    if df is None:
        st.warning("Dataset is unavailable, so categorical encodings will use fallback defaults.")
    if model is not None and scaler is not None:
        st.success("Model integration is active: user inputs are encoded, scaled, and sent to the saved Logistic Regression model.")

    with st.expander("View model feature order used for prediction"):
        st.write(", ".join(features))

    known_inputs = set(EXPECTED_FEATURES)
    extra_features = [feature for feature in features if feature not in known_inputs]

    section_header("2. Customer Input Form", "Enter account, service, contract, and billing values to generate churn probability.")
    with st.form("prediction_form"):
        st.subheader("Customer Profile Inputs")
        demo_col, service_col, billing_col = st.columns(3)

        with demo_col:
            st.markdown("#### Demographic & Account Details")
            gender = st.selectbox("Gender", ordered_options(df, "gender"))
            senior_label = st.selectbox("Senior Citizen Status", ["No", "Yes"])
            partner = st.selectbox("Has Partner", ordered_options(df, "Partner"))
            dependents = st.selectbox("Has Dependents", ordered_options(df, "Dependents"))
            tenure = st.number_input(
                "Tenure in Months",
                min_value=0,
                max_value=100,
                value=int(defaults.get("tenure", 12)),
                step=1,
            )

        with service_col:
            st.markdown("#### Service Subscription Details")
            phone_service = st.selectbox("Phone Service", ordered_options(df, "PhoneService"))
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No phone service"] if phone_service == "No" else ["No", "Yes"],
            )
            internet_service = st.selectbox("Internet Service", ordered_options(df, "InternetService"))
            internet_options = ["No internet service"] if internet_service == "No" else ["No", "Yes"]
            online_security = st.selectbox("Online Security", internet_options)
            online_backup = st.selectbox("Online Backup", internet_options)
            device_protection = st.selectbox("Device Protection", internet_options)

        with billing_col:
            st.markdown("#### Contract & Billing Details")
            support_options = ["No internet service"] if internet_service == "No" else ["No", "Yes"]
            tech_support = st.selectbox("Tech Support", support_options)
            streaming_tv = st.selectbox("Streaming TV", support_options)
            streaming_movies = st.selectbox("Streaming Movies", support_options)
            contract = st.selectbox("Contract", ordered_options(df, "Contract"))
            paperless_billing = st.selectbox("Paperless Billing", ordered_options(df, "PaperlessBilling"))
            payment_method = st.selectbox("Payment Method", ordered_options(df, "PaymentMethod"))

        charge_col1, charge_col2 = st.columns(2)
        with charge_col1:
            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=500.0,
                value=round(float(defaults.get("MonthlyCharges", 70.0)), 2),
                step=1.0,
            )
        with charge_col2:
            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                max_value=20000.0,
                value=round(float(defaults.get("TotalCharges", 1400.0)), 2),
                step=50.0,
            )

        extra_inputs = {}
        if extra_features:
            st.subheader("Additional Model Features")
            extra_cols = st.columns(min(3, len(extra_features)))
            for index, feature in enumerate(extra_features):
                with extra_cols[index % len(extra_cols)]:
                    extra_inputs[feature] = st.number_input(feature, value=float(defaults.get(feature, 0.0)))

        submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

    if not submitted:
        st.info("Complete the customer profile and select Predict Churn Risk to view probability, prediction, and risk category.")
        return

    if model is None or scaler is None:
        st.error("Prediction is unavailable until both churn_model.pkl and scaler.pkl load successfully.")
        return

    raw_input = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_label == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "AvgSpend": total_charges / (tenure + 1),
        "TenureGroup": tenure_group_code(tenure),
        "IsLongTerm": 1 if contract != "Month-to-month" else 0,
        **extra_inputs,
    }

    try:
        encoded = encode_prediction_input(raw_input, df, features, defaults)
        probability, prediction = predict_churn(model, scaler, encoded)
        section_header("3. Prediction Output", "The final result comes from the saved scaler and Logistic Regression model.", PRIMARY)
        render_prediction_result(probability, prediction)
    except Exception as exc:
        st.error(f"Unable to generate prediction: {exc}")


def render_business_insights() -> None:
    page_title("Business Insights", "EDA-backed actions for contracts, charges, tenure, and support services.")
    section_header("1. Key Churn Insights", "Business-readable findings discovered during exploratory data analysis.")
    insights = [
        (
            "Month-to-Month Risk",
            "Month-to-month contracts have the highest churn rate. Incentivize annual plans with loyalty pricing.",
            CHURN,
        ),
        (
            "Monthly Charge Pressure",
            "Higher monthly charges increase churn risk. Monitor high-bill customers before renewal points.",
            ACCENT,
        ),
        (
            "Early Tenure Fragility",
            "Customers with low tenure churn more frequently. Strengthen onboarding during the first year.",
            CHURN,
        ),
        (
            "Gender Is Not a Driver",
            "Gender has minimal effect on churn. Focus campaigns on behavior and service attributes.",
            SECONDARY,
        ),
        (
            "Long-Term Retention",
            "Long-term customers are more likely to stay. Reward tenure with upgrades and loyalty benefits.",
            PRIMARY,
        ),
        (
            "Support Improves Retention",
            "Online Security and Tech Support improve retention. Promote these services to internet customers.",
            RETAINED,
        ),
    ]

    row1 = st.columns(3)
    row2 = st.columns(3)
    for index, (title, detail, color) in enumerate(insights):
        with (row1 + row2)[index]:
            insight_card(title, detail, color)

    section_header("2. Retention Action Matrix", "Recommended business actions mapped to the most important churn drivers.", PRIMARY)
    action_matrix = pd.DataFrame(
        [
            {
                "Driver": "Month-to-month contract",
                "Risk Signal": "High churn exposure",
                "Recommended Action": "Offer annual-plan migration discounts and loyalty bundles.",
            },
            {
                "Driver": "High monthly charges",
                "Risk Signal": "Price sensitivity",
                "Recommended Action": "Trigger bill review campaigns for high-charge customers.",
            },
            {
                "Driver": "Low tenure",
                "Risk Signal": "Early lifecycle churn",
                "Recommended Action": "Improve onboarding in the first 3 to 12 months.",
            },
            {
                "Driver": "No security or support add-ons",
                "Risk Signal": "Lower perceived service value",
                "Recommended Action": "Promote Online Security and Tech Support packages.",
            },
            {
                "Driver": "Electronic check payment",
                "Risk Signal": "Higher observed churn concentration",
                "Recommended Action": "Encourage automatic payment methods with service credits.",
            },
        ]
    )
    st.dataframe(action_matrix, use_container_width=True, hide_index=True)


def render_missing_data(error: str | None) -> None:
    page_title("Data Unavailable", "The dashboard needs the IBM Telco CSV file to render analytics pages.")
    st.error(error or "Dataset could not be loaded.")
    st.info("Place WA_Fn-UseC_-Telco-Customer-Churn.csv in the same folder as app.py.")


def render_footer() -> None:
    st.markdown(
        """
        <div class="footer">
            Customer Behavior Analytics & Churn Prediction Dashboard | Streamlit, Python, Scikit-Learn, Plotly
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    apply_theme()

    raw_df, data_error = load_dataset(str(DATA_PATH))
    df = prepare_dataset(raw_df) if raw_df is not None else None

    st.sidebar.title("Customer Churn Analytics")
    st.sidebar.caption("IBM Telco Customer Churn")

    page_options = {
        "1. Dashboard Overview": "Dashboard Overview",
        "2. Data Analysis": "Data Analysis",
        "3. Customer Segmentation": "Customer Segmentation",
        "4. Model Performance": "Model Performance",
        "5. Churn Prediction": "Churn Prediction",
        "6. Business Insights": "Business Insights",
    }
    selected_label = st.sidebar.radio("Navigation", list(page_options.keys()))
    selected_page = page_options[selected_label]
    scroll_to_top_on_page_change(selected_page)

    if selected_page in {"Dashboard Overview", "Data Analysis", "Customer Segmentation"} and df is None:
        render_missing_data(data_error)
        render_footer()
        return

    if selected_page == "Dashboard Overview":
        render_overview(df)
    elif selected_page == "Data Analysis":
        render_data_analysis(raw_df, df)
    elif selected_page == "Customer Segmentation":
        render_customer_segmentation(df)
    elif selected_page == "Model Performance":
        render_model_performance()
    elif selected_page == "Churn Prediction":
        render_churn_prediction(df)
    elif selected_page == "Business Insights":
        render_business_insights()

    render_footer()


if __name__ == "__main__":
    main()
