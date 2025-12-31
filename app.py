import streamlit as st
import pandas as pd
import numpy as np
import joblib as jb

model = jb.load('model.pkl')

# ------------------ Page Config ------------------
st.set_page_config(
    page_title="Financial Distress Predictor",
    layout="wide"
)
st.markdown(
    """
    <style>
    /* ---- Global Background ---- */
    .stApp {
        background-color: #f4f7fb;
    }

    /* ---- Main content padding ---- */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        padding-left: 3rem;
        padding-right: 3rem;
    }

    /* ---- Section Containers (Cards) ---- */
    div[data-testid="stContainer"] {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }

    /* ---- Headers ---- */
    h1, h2, h3 {
        color: #1f2a44;
        font-weight: 600;
    }

    /* ---- Subheaders ---- */
    h4 {
        color: #3a4f7a;
        font-weight: 500;
    }

    /* ---- Metrics ---- */
    div[data-testid="stMetric"] {
        background-color: #f0f4fa;
        border-radius: 10px;
        padding: 1rem;
    }

    /* ---- Dataframe ---- */
    .stDataFrame {
        background-color: #ffffff;
        border-radius: 10px;
    }

    /* ---- Buttons ---- */
    button[kind="primary"] {
        background-color: #4a6fa5;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 1.2rem;
        font-weight: 500;
    }

    button[kind="primary"]:hover {
        background-color: #3c5f91;
    }

    /* ---- Expander ---- */
    details {
        background-color: #f7f9fc;
        border-radius: 8px;
        padding: 0.5rem;
    }

    </style>
    """,
    unsafe_allow_html=True
)
st.title("Financial Distress Prediction Dashboard")
st.caption("Altman Z-Score inspired model using financial statement inputs")

# ------------------ Sidebar ------------------
st.sidebar.header("Display Options")
show_z_breakdown = st.sidebar.checkbox("Show Z-Score Breakdown", value=True)
show_probabilities = st.sidebar.checkbox("Show Class Probabilities", value=True)

# ------------------ Form ------------------
with st.form("financial_form"):

    # ---------- Common Inputs ----------
    st.subheader("Common Financial Inputs")

    with st.container():
        col1, col2 = st.columns(2)
        total_assets = col1.number_input("Total Assets", min_value=0.0, key="total_assets")
        total_liabilities = col2.number_input("Total Liabilities", min_value=0.0, key="total_liabilities")

    st.divider()

    # ---------- X1 ----------
    with st.container():
        st.subheader("X₁ – Liquidity Ratio")
        ca_break = st.columns(5)
        inventories = ca_break[0].number_input("Inventory", key="x1_inventory")
        trade_receivables = ca_break[1].number_input("Trade Receivables", key="x1_tr")
        cash_equivalents = ca_break[2].number_input("Cash Equivalents", key="x1_ce")
        loans_n_advances = ca_break[3].number_input("Loans & advances", key="x1_lna")
        other_asset_items = ca_break[4].number_input("Other Asset Items", key="x1_oti")
        cl_break = st.columns(4)
        short_term_borrowings = cl_break[0].number_input("Short Term Borrowings", key="x1_stb")
        trade_payables = cl_break[1].number_input("Trade Payables", key="x1_tpay")
        advance_from_customers = cl_break[2].number_input("Advance from Customers", key="x1_afc")
        other_liability_items = cl_break[3].number_input("Other Liability Items", key="x1_oli")

        current_assets = inventories+ trade_receivables+cash_equivalents+loans_n_advances+other_asset_items
        current_liabilities = short_term_borrowings+trade_payables+advance_from_customers+other_liability_items
        ca, cl = st.columns(2)
        current_assets_text = ca.text(f"Current Assets: {current_assets}")
        current_liabilities_text = cl.text(f"Current Liabilities: {current_liabilities}")

            
        with st.expander("Formula"):
            st.latex(r"""
            X_1 = \frac{(\text{Current Assets} - \text{Current Liabilities})}
            {\text{Total Assets}}
            """)

    # ---------- X2 ----------
    with st.container():
        st.subheader("X₂ – Retained Earnings Ratio")
        re_break = st.columns(3)
        reserves = re_break[0].number_input("Reserves", key="x2_res")
        net_profit = re_break[1].number_input("Net Profit", key="x2_np")
        dividends_paid = re_break[2].number_input("Dividends Paid", key="x2_dp")
        retained_earnings = reserves+net_profit-dividends_paid
        retained_earnings_text = st.text(f"Retained Earnings: {reserves+net_profit-dividends_paid}")

        with st.expander("Formula"):
            st.latex(r"""
            X_2 = \frac{\text{Retained Earnings}}{\text{Total Assets}}
            """)

    # ---------- X3 ----------
    with st.container():
        st.subheader("X₃ – Profitability Ratio")
        operating_profit = st.number_input("Operating Profit", key="x3_ebit")

        with st.expander("Formula"):
            st.latex(r"""
            X_3 = \frac{\text{EBIT}}{\text{Total Assets}}
            """)

    # ---------- X4 ----------
    with st.container():
        st.subheader("X₄ – Market Leverage (Solvency) Ratio")

        market_value = st.number_input("Market Value of Equity", key="x4_mve")

        with st.expander("Formula"):
            st.latex(r"""
            X_4 = \frac{\text{Market Value of Equity}}
            {\text{Total Liabilities}}
            """)

    # ---------- X5 ----------
    with st.container():
        st.subheader("X₅ – Asset Turnover Ratio")

        sales = st.number_input("Sales", key="x5_sales")

        with st.expander("Formula"):
            st.latex(r"""
            X_5 = \frac{\text{Sales}}{\text{Total Assets}}
            """)

    st.divider()

    # ---------- Final Formula ----------
    with st.expander("Altman Z-Score Formula"):
        st.latex(r"""
        Z = 1.2X_1 + 1.4X_2 + 3.3X_3 + 0.6X_4 + 1.0X_5
        """)

    submitted = st.form_submit_button("Predict Financial Health")

# ------------------ Results ------------------
if submitted:

    if total_assets <= 0 or total_liabilities <= 0:
        st.error("Total Assets and Total Liabilities must be greater than zero.")
        st.stop()

    # ---------- Compute X values ----------
    x1 = (current_assets - current_liabilities) / total_assets
    x2 = retained_earnings / total_assets
    x3 = operating_profit / total_assets
    x4 = market_value / total_liabilities
    x5 = sales / total_assets

    z_score = 1.2*x1 + 1.4*x2 + 3.3*x3 + 0.6*x4 + 1.0*x5

    # ---------- Dummy Model Output (replace with real model) ----------
    X = np.array([[inventories, trade_receivables, cash_equivalents, loans_n_advances, other_asset_items, short_term_borrowings, trade_payables, advance_from_customers, other_liability_items, reserves, net_profit, dividends_paid, total_assets, total_liabilities, operating_profit, sales]])
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)

    # ---------- Executive Summary ----------
    st.subheader("Executive Summary")

    c1, c2, c3 = st.columns(3)

    if prediction == 2:
        c1.metric("Risk Zone", "SAFE 🟢")
    elif prediction == 1:
        c1.metric("Risk Zone", "GREY 🟡")
    else:
        c1.metric("Risk Zone", "DISTRESS 🔴")

    c2.metric("Altman Z-Score", round(z_score, 3))
    c3.metric("Model Confidence", f"{round(probabilities[0].max()*100, 1)}%")

    # ---------- Probabilities ----------
    if show_probabilities:
        st.subheader("Class Probabilities")

        prob_df = pd.DataFrame({
            "Zone": ["Distress", "Grey", "Safe"],
            "Probability": probabilities[0]
        })

        st.bar_chart(prob_df.set_index("Zone"))

    # ---------- Z Breakdown ----------
    if show_z_breakdown:
        st.subheader("Z-Score Breakdown")

        z_df = pd.DataFrame({
            "Component": ["X₁", "X₂", "X₃", "X₄", "X₅"],
            "Value": [x1, x2, x3, x4, x5],
            "Weight": [1.2, 1.4, 3.3, 0.6, 1.0],
            "Contribution": [
                1.2*x1, 1.4*x2, 3.3*x3, 0.6*x4, 1.0*x5
            ]
        })

        st.dataframe(z_df, use_container_width=True)