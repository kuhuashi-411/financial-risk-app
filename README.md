# 📊 Financial Distress Prediction Dashboard

A **Streamlit-based interactive dashboard** for predicting a firm's
financial health using balance sheet, P&L, and cash flow inputs.\
The model is inspired by the **Altman Z-Score framework** and uses a
**trained Logistic Regression classifier** to categorize firms into risk
zones.

------------------------------------------------------------------------

## 🚀 Live Demo

🔗 **Deployed App:**\
\> https://your-app-name.streamlit.app

*(Replace with your actual Streamlit Cloud URL)*

------------------------------------------------------------------------

## 🧠 Problem Statement

Financial distress prediction is critical for: - Credit risk
assessment - Investment analysis - Early warning systems

Traditional models like **Altman Z-Score** provide interpretability but
limited flexibility.\
This project combines: - **Financial ratio intuition** - **Machine
learning classification** - **Interactive analytics**

------------------------------------------------------------------------

## 🏗️ App Features

### 🔹 User Inputs

-   17 financial statement line items
-   Grouped logically into **X₁ -- X₅ components**
-   Shared inputs (e.g., Total Assets) handled centrally

### 🔹 Model Output

-   **Risk Classification**
    -   🟢 Safe
    -   🟡 Grey
    -   🔴 Distress
-   **Class probabilities (animated)**
-   **Model confidence**

### 🔹 Interpretability

-   Altman **X₁--X₅ formulas displayed using LaTeX**
-   Final **Z-Score formula**
-   Z-Score contribution breakdown table

------------------------------------------------------------------------

## 📐 Model Overview

-   **Algorithm:** Logistic Regression\
-   **Target Classes:**
    -   0 → Distress\
    -   1 → Grey\
    -   2 → Safe\
-   **Inputs:** Raw financial statement values\
-   **Ratios:** Displayed for interpretability only

> ⚠️ The model prediction is based on raw inputs, not on manually
> calculated ratios.

------------------------------------------------------------------------

## 🧮 Altman Z-Score Formula

Z = 1.2X₁ + 1.4X₂ + 3.3X₃ + 0.6X₄ + 1.0X₅

------------------------------------------------------------------------

## 🛠️ Tech Stack

-   Python
-   Streamlit
-   scikit-learn
-   Pandas
-   NumPy
-   Altair

------------------------------------------------------------------------

## 📁 Project Structure

financial-distress-dashboard/ │ ├── app.py ├── model.pkl ├── scaler.pkl
├── requirements.txt └── README.md

------------------------------------------------------------------------

## ⚙️ Local Setup

``` bash
git clone https://github.com/yourusername/financial-distress-dashboard.git
cd financial-distress-dashboard
pip install -r requirements.txt
streamlit run app.py
```

------------------------------------------------------------------------

## ⚠️ Disclaimer

This tool is intended for **educational and demonstration purposes
only**.

------------------------------------------------------------------------

## 👤 Author

Your Name\
LinkedIn / GitHub
