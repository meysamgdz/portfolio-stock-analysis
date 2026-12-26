import streamlit as st
import pandas as pd
import yfinance as yf
from datetime import date
from modules.ModernPortfolioTheory import ModernPortfolioTheory as mpt
from pages.utils import load_ticker_data

st.title("🧠 Markowitz Portfolio Analysis")

st.markdown("""
We run Markowitz-based portfolio optimization for distribution-aware investment, In particular, we solve:
""")
c1, c2 = st.columns(2)
with c1:
    st.write("For Normally-distributed Assets:")
    st.latex(r"""
    \begin{aligned}
        &\text{minimize}\ && w^T\mathbf{C} w \\
        &\text{subject to}\ && \bar{r}w\geq r_{\min}, \\
        &&& \mathbf{1}^T w = 1,\quad w \succeq 0
    \end{aligned}
    """)
with c2:
    st.write("For Powerlaw-distributed Assets:")
    st.latex(r"""
    \begin{aligned}
        & \text{minimize} && \sum_{i^=1}^n w_i^{\mu}A_i^{\mu} + \sum_{i,j} w_i^{\mu/2}\mathbf{C}_{t, ij}w_j^{\mu/2}\\
        &\text{subject to}\ &&\bar{r}w\geq r_{min}, \\
        &&& \mathbf{1}^Tw = 1,\ w\succeq  0.
    \end{aligned}
    """)
st.markdown("""
**REMARK**: In the implementation, we have used covariance matrix of the past as an estimate of the future, which is 
questionable as the estimating covariance is very difficult.
""")
company_ticker, _, _, tickers = load_ticker_data()

st.sidebar.header("Simulation Parameters")
# Fetch Stock Data
train_start_date = st.sidebar.date_input(label="Training start", value=date(2020, 1, 1))
train_end_date = st.sidebar.date_input(label="Training end/Test start", value=date(2024, 1, 1))
test_end_date = st.sidebar.date_input(label="Test end", value=date(2025, 1, 1))
if train_end_date <= train_start_date:
    st.error("Training end date must be after training start date.")
n_paths = st.sidebar.slider("Number of Paths", min_value=500, max_value=10000, value=1000, step=500)
n_portfolios = st.sidebar.slider("Number of Portfolios", min_value=1000, max_value=25000, value=10000, step=1000)
big_loss = st.sidebar.slider("Portfolio Loss Tolerance (%)", min_value=10, max_value=80, value=20, step=1,
                             help="Loss size used for the reported tail probability. "
                                  "It does not change the optimal weights.")
min_return = st.sidebar.slider("Minimum Annual Return (%)", min_value=-50, max_value=100, value=0, step=1,
                               help="r_min in the formulas above: only portfolios with at least this "
                                    "expected return are considered.")

# Load data based on the input
stock_data = pd.DataFrame()
try:
    stock_data = yf.download(tickers, start=train_start_date.strftime('%Y-%m-%d'),
                             end=test_end_date.strftime('%Y-%m-%d'))["Close"]
except Exception as e:
    st.warning(f"⚠️ Failed to download data: {e}")

# One ticker without any data must not wipe out every row in dropna() below
missing = [ticker for ticker in tickers if ticker not in stock_data or stock_data[ticker].isna().all()]
stock_data = stock_data.drop(columns=missing, errors="ignore").dropna()
if stock_data.empty:
    st.error("❌ No data available for the selected tickers and dates.")
    st.stop()
if missing:
    st.warning(f"⚠️ No data for {', '.join(missing)}; excluded from the analysis.")

data_train = stock_data.loc[train_start_date: train_end_date]
data_test = stock_data.loc[train_end_date: test_end_date]


def show_analysis(asset_type: str) -> None:
    """Optimizes the portfolio for one asset type and shows the results."""
    with st.spinner("🔄 Running the analysis, please wait..."):
        try:
            my_portfolio = mpt(data=data_train, asset_type=asset_type, big_loss=big_loss / 100)
            my_portfolio.compute_mpt_params(n_portfolios=n_portfolios, n_paths=n_paths,
                                            min_return=min_return / 100)
        except ValueError as e:
            st.error(f"❌ {e}")
            return
        fig, _ = my_portfolio.plot_frontier()
        st.write(f"Training data results for {asset_type} assets:")
        st.pyplot(fig)
        st.write(f"Return of {asset_type} (test data): {my_portfolio.compute_test_return(data_test): .3f}")
        # Match weights by ticker: the downloaded columns are not in the order of the company list
        weights = pd.Series(my_portfolio.w_opt, index=my_portfolio.tickers).round(3)
        table = company_ticker[["company", "ticker"]].assign(opt_weights=company_ticker["ticker"].map(weights))
        st.write(table)
        st.success("✅ Analysis Complete")


if st.button("Run Markowitz Portfolio Analysis"):
    for column, asset_type in zip(st.columns(2), ["normal", "powerlaw"]):
        with column:
            show_analysis(asset_type)
