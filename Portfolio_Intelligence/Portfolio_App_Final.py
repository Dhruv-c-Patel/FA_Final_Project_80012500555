
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from datetime import date, timedelta
from scipy.optimize import minimize
from pathlib import Path


# =========================================================
# 1. MAIN APPLICATION
# =========================================================

def run_app():

    DATA_FILE = Path(__file__).resolve().parent / "Data_Portfolio.csv"

    DATE_COLUMN = "Date"
    BENCHMARK_COLUMN = "Nifty_50"

    RETURN_SCALE = "decimal"
    RETURN_TYPE = "simple"
    TRADING_DAYS = 252

    # -----------------------------------------------------
    # RESET CALLBACK
    # -----------------------------------------------------

    def clear_run():
        st.session_state["portfolio_run"] = False

    # -----------------------------------------------------
    # DATA LOADING
    # -----------------------------------------------------

    @st.cache_data
    def load_data():

        if not DATA_FILE.exists():
            raise FileNotFoundError(
                f"Local dataset not found: {DATA_FILE}"
            )

        df = pd.read_csv(DATA_FILE)

        if DATE_COLUMN not in df.columns:
            raise ValueError(
                f"Date column '{DATE_COLUMN}' not found."
            )

        if BENCHMARK_COLUMN not in df.columns:
            raise ValueError(
                f"Benchmark column '{BENCHMARK_COLUMN}' not found."
            )

        df[DATE_COLUMN] = pd.to_datetime(
            df[DATE_COLUMN],
            errors="coerce"
        )

        df = df.dropna(subset=[DATE_COLUMN])
        df = df.sort_values(DATE_COLUMN)

        return_columns = [
            col for col in df.columns
            if col != DATE_COLUMN
        ]

        for col in return_columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

        if RETURN_SCALE == "percent":
            df[return_columns] /= 100

        if RETURN_TYPE == "log":
            df[return_columns] = np.expm1(
                df[return_columns]
            )

        df = df.dropna(subset=return_columns)

        if df.empty:
            raise ValueError(
                "No complete observations are available."
            )

        return df

    @st.cache_data(show_spinner=False)
    def download_yahoo_data(tickers):

        try:
            import yfinance as yf

        except ImportError:
            raise ImportError(
                "Please install yfinance using: pip install yfinance"
            )

        # Automatically download the last five years
        end_date = date.today()
        start_date = end_date - timedelta(days=365 * 5)

        price_frames = []

        for ticker in tickers:

            hist = yf.download(
                ticker,
                start=start_date,
                end=end_date + timedelta(days=1),
                auto_adjust=True,
                progress=False
            )

            if hist.empty:
                raise ValueError(
                    f"No Yahoo Finance data found for {ticker}."
                )

            close = hist["Close"]

            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]

            price_frames.append(close.rename(ticker))

        # Download Nifty 50 benchmark
        nifty = yf.download(
            "^NSEI",
            start=start_date,
            end=end_date + timedelta(days=1),
            auto_adjust=True,
            progress=False
        )

        if nifty.empty:
            raise ValueError(
                "Unable to download Nifty 50 data."
            )

        nifty_close = nifty["Close"]

        if isinstance(nifty_close, pd.DataFrame):
            nifty_close = nifty_close.iloc[:, 0]

        nifty_close = nifty_close.rename(BENCHMARK_COLUMN)

        prices = pd.concat(
            price_frames + [nifty_close],
            axis=1
        ).sort_index()

        prices.index = pd.to_datetime(prices.index)

        prices = prices.dropna(how="any")

        # Convert adjusted closing prices into daily returns
        returns = prices.pct_change(
            fill_method=None
        ).dropna(how="any")

        returns.index.name = DATE_COLUMN

        return returns.reset_index()

    # =====================================================
    # 2. PAGE HEADER
    # =====================================================

    st.title("📊 Bank Portfolio Intelligence")

    st.write(
        "Comprehensive financial analysis of selected bank "
        "stocks with Nifty 50 as the benchmark."
    )

    st.divider()

    # =====================================================
    # 3. SIDEBAR INPUTS
    # =====================================================

    st.sidebar.title("Portfolio Settings")

    st.sidebar.caption(
        "Configure your dataset and portfolio before running "
        "the financial analysis."
    )

    st.sidebar.info(
        "Nifty 50 is automatically downloaded and used as "
        "the benchmark when Yahoo Finance is selected."
    )

    # -----------------------------------------------------
    # DATA SOURCE
    # -----------------------------------------------------

    data_source = st.sidebar.radio(
        "Select Data Source",
        [
            "Local CSV Dataset",
            "Download Data from Yahoo Finance"
        ],
        index=None,
        key="portfolio_data_source",
        on_change=clear_run
    )

    df = None
    yahoo_tickers = []

    available_stocks = []

    # -----------------------------------------------------
    # LOCAL DATASET
    # -----------------------------------------------------

    if data_source == "Local CSV Dataset":

        st.sidebar.caption(
            "Using your existing Data_Portfolio.csv file."
        )

        try:
            df = load_data()

            available_stocks = [
                col for col in df.columns
                if col not in [
                    DATE_COLUMN,
                    BENCHMARK_COLUMN
                ]
            ]

        except Exception as e:
            st.sidebar.error(str(e))

    # -----------------------------------------------------
    # YAHOO FINANCE
    # -----------------------------------------------------

    elif data_source == "Download Data from Yahoo Finance":

        st.sidebar.markdown("### Yahoo Finance Settings")

        st.sidebar.info(
            "The application will download the **last 5 years "
            "of daily adjusted closing price data** for your "
            "selected stocks and Nifty 50. Daily returns will "
            "be calculated automatically."
        )

        number_of_stocks = st.sidebar.number_input(
            "How many stocks do you want?",
            min_value=1,
            max_value=20,
            value=None,
            step=1,
            key="yahoo_number_stocks",
            on_change=clear_run,
            placeholder="Enter number of stocks"
        )

        if number_of_stocks is not None:

            for i in range(int(number_of_stocks)):

                ticker = st.sidebar.text_input(
                    f"Stock {i + 1} ticker",
                    value="",
                    key=f"yahoo_ticker_{i}",
                    placeholder="Example: HDFCBANK.NS",
                    on_change=clear_run
                ).strip().upper()

                yahoo_tickers.append(ticker)

    # -----------------------------------------------------
    # STOCK SELECTION
    # -----------------------------------------------------

    selected_stocks = []

    if data_source == "Local CSV Dataset" and df is not None:

        selected_stocks = st.sidebar.multiselect(
            "Select Bank Stocks",
            options=available_stocks,
            default=[],
            key="portfolio_selected_stocks",
            on_change=clear_run
        )

    elif data_source == "Download Data from Yahoo Finance":

        st.sidebar.caption(
            "Enter the ticker symbols above. "
            "For Indian stocks, use the .NS suffix where applicable."
        )

    # -----------------------------------------------------
    # WEIGHTING METHOD
    # -----------------------------------------------------

    weighting_method = st.sidebar.radio(
        "Portfolio Weighting Method",
        ["Equal Weight", "Custom Weight"],
        index=None,
        key="portfolio_weighting",
        on_change=clear_run
    )

    # -----------------------------------------------------
    # CUSTOM WEIGHTS
    # -----------------------------------------------------

    raw_weights = {}

    if weighting_method == "Custom Weight":

        if selected_stocks:

            st.sidebar.subheader("Custom Allocation")

            for stock in selected_stocks:

                raw_weights[stock] = st.sidebar.number_input(
                    f"{stock} (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=None,
                    step=1.0,
                    key=f"weight_{stock}",
                    placeholder="Enter weight",
                    on_change=clear_run
                )

    # -----------------------------------------------------
    # OTHER INPUTS
    # -----------------------------------------------------

    st.sidebar.subheader("Additional Settings")

    risk_free_rate_input = st.sidebar.number_input(
        "Annual Risk-Free Rate (%)",
        min_value=0.0,
        max_value=20.0,
        value=6.5,
        step=0.25,
        key="portfolio_risk_free",
        on_change=clear_run
    )

    risk_free_rate = risk_free_rate_input / 100

    investment_amount = st.sidebar.number_input(
        "Initial Investment Amount (₹)",
        min_value=1000,
        value=100000,
        step=10000,
        key="portfolio_investment",
        on_change=clear_run
    )

    # =====================================================
    # 4. RUN AND RESET BUTTONS
    # =====================================================

    st.sidebar.divider()

    if "portfolio_run" not in st.session_state:
        st.session_state["portfolio_run"] = False

    run_button = st.sidebar.button(
        "▶ Run Model",
        type="primary",
        use_container_width=True
    )

    reset_button = st.sidebar.button(
        "↻ Reset Application",
        use_container_width=True
    )

    if reset_button:

        # Clear all application widget states
        for key in list(st.session_state.keys()):
            if (
                key.startswith("portfolio_")
                or key.startswith("yahoo_")
                or key.startswith("weight_")
                or key.startswith("rolling_")
            ):
                del st.session_state[key]

        st.cache_data.clear()

        st.rerun()

    if run_button:
        st.session_state["portfolio_run"] = True

    # -----------------------------------------------------
    # DO NOT DISPLAY RESULTS BEFORE RUN BUTTON
    # -----------------------------------------------------

    if not st.session_state["portfolio_run"]:

        st.info(
            "Select your data source and configure the portfolio "
            "settings from the sidebar. Click **Run Model** to "
            "generate your portfolio analysis."
        )

        st.stop()

    # =====================================================
    # 5. VALIDATE INPUTS AND LOAD DATA
    # =====================================================

    if data_source is None:

        st.error("Please select a data source.")
        st.stop()

    if weighting_method is None:

        st.error("Please select a portfolio weighting method.")
        st.stop()

    try:

        if data_source == "Local CSV Dataset":

            if df is None:
                df = load_data()

            selected_data_source = (
                f"Local CSV Dataset: {DATA_FILE.name}"
            )

        else:

            if not yahoo_tickers:
                st.error("Please enter the number of stocks and ticker symbols.")
                st.stop()

            if not all(yahoo_tickers):
                st.error("Please enter all stock ticker symbols.")
                st.stop()

            if len(set(yahoo_tickers)) != len(yahoo_tickers):
                st.error("Each ticker symbol must be unique.")
                st.stop()

            with st.spinner(
                "Downloading the last 5 years of daily stock and "
                "Nifty 50 data from Yahoo Finance..."
            ):

                df = download_yahoo_data(
                    tuple(yahoo_tickers)
                )

            selected_stocks = list(yahoo_tickers)

            selected_data_source = (
                "Yahoo Finance - Last 5 Years of Daily Data"
            )

    except Exception as e:

        st.error(f"Dataset loading error: {e}")
        st.stop()

    if not selected_stocks:

        st.error("Please select or enter at least one stock.")
        st.stop()

    missing_stocks = [
        s for s in selected_stocks
        if s not in df.columns
    ]

    if missing_stocks:

        st.error(
            f"Stocks missing from the dataset: {missing_stocks}"
        )
        st.stop()

    if weighting_method == "Equal Weight":

        weights = np.repeat(
            1 / len(selected_stocks),
            len(selected_stocks)
        )

    else:

        if not raw_weights or any(
            value is None for value in raw_weights.values()
        ):

            st.error(
                "Please enter the allocation for every selected stock."
            )
            st.stop()

        weight_total = sum(raw_weights.values())

        if not np.isclose(weight_total, 100, atol=0.01):

            st.error(
                f"Total allocation is {weight_total:.2f}%. "
                "Please ensure that total allocation equals 100%."
            )
            st.stop()

        weights = np.array([
            raw_weights[s] / 100
            for s in selected_stocks
        ])

    if len(df) < 2:

        st.error("Insufficient observations to perform analysis.")
        st.stop()

    # =====================================================
    # 6. PREPARE SELECTED DATA
    # =====================================================

    data = df[
        [DATE_COLUMN] + selected_stocks + [BENCHMARK_COLUMN]
    ].copy()

    stock_returns = data[selected_stocks].astype(float)

    benchmark_returns = data[BENCHMARK_COLUMN].astype(float)

    portfolio_returns = pd.Series(
        stock_returns.to_numpy() @ weights,
        index=data.index,
        name="Portfolio"
    )

    # =====================================================
    # 7. FINANCIAL FUNCTIONS
    # =====================================================

    def annual_return(returns):
        return returns.mean() * TRADING_DAYS

    def annual_risk(returns):
        return returns.std() * np.sqrt(TRADING_DAYS)

    def sharpe_ratio(returns):

        daily_rf = risk_free_rate / TRADING_DAYS

        excess = returns - daily_rf

        if excess.std() == 0:
            return np.nan

        return (
            excess.mean() / excess.std()
        ) * np.sqrt(TRADING_DAYS)

    def cumulative_returns(returns):
        return (1 + returns).cumprod() - 1

    def max_drawdown(returns):

        wealth = (1 + returns).cumprod()

        running_max = wealth.cummax()

        return (wealth / running_max - 1).min()

    def beta_value(portfolio, benchmark):

        benchmark_variance = np.var(
            benchmark,
            ddof=1
        )

        if benchmark_variance == 0:
            return np.nan

        return np.cov(
            portfolio,
            benchmark
        )[0, 1] / benchmark_variance

    def portfolio_stats(returns):

        return {
            "Expected Return": annual_return(returns),
            "Annualized Risk": annual_risk(returns),
            "Sharpe Ratio": sharpe_ratio(returns)
        }

    def risk_reduction(before, after):

        if pd.isna(before) or pd.isna(after) or before == 0:
            return np.nan

        return (before - after) / before * 100

    def format_percent(value):

        if pd.isna(value):
            return "N/A"

        return f"{value:.2%}"

    def format_ratio(value):

        if pd.isna(value):
            return "N/A"

        return f"{value:.3f}"

    # =====================================================
    # 8. PORTFOLIO OPTIMIZATION FUNCTIONS
    # =====================================================

    number_of_stocks = len(selected_stocks)

    returns_mean = (
        stock_returns.mean().to_numpy() * TRADING_DAYS
    )

    returns_cov = (
        stock_returns.cov().to_numpy() * TRADING_DAYS
    )

    initial_weights = weights.copy()

    bounds = tuple(
        (0, 1) for _ in range(number_of_stocks)
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1
        }
    ]

    def portfolio_expected_return(w):
        return np.dot(w, returns_mean)

    def portfolio_risk(w):

        variance = np.dot(
            w.T,
            np.dot(returns_cov, w)
        )

        return np.sqrt(max(variance, 0))

    def portfolio_sharpe(w):

        risk = portfolio_risk(w)

        if risk <= 0:
            return -1e10

        return (
            portfolio_expected_return(w) - risk_free_rate
        ) / risk

    def minimum_variance_optimization():

        result = minimize(
            portfolio_risk,
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints
        )

        if not result.success:
            raise ValueError(result.message)

        return result.x

    def maximum_sharpe_optimization():

        result = minimize(
            lambda w: -portfolio_sharpe(w),
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints
        )

        if not result.success:
            raise ValueError(result.message)

        return result.x

    # =====================================================
    # 9. EFFICIENT FRONTIER
    # =====================================================

    def calculate_efficient_frontier():

        min_variance_weights = minimum_variance_optimization()

        min_variance_return = portfolio_expected_return(
            min_variance_weights
        )

        maximum_asset_return = np.max(returns_mean)

        target_returns = np.linspace(
            min_variance_return,
            maximum_asset_return,
            35
        )

        frontier_risks = []
        frontier_returns = []
        frontier_weights = []

        for target in target_returns:

            target_constraints = [
                {
                    "type": "eq",
                    "fun": lambda w: np.sum(w) - 1
                },
                {
                    "type": "eq",
                    "fun": lambda w, target=target:
                        portfolio_expected_return(w) - target
                }
            ]

            result = minimize(
                portfolio_risk,
                min_variance_weights,
                method="SLSQP",
                bounds=bounds,
                constraints=target_constraints,
                options={
                    "maxiter": 1000,
                    "ftol": 1e-10
                }
            )

            if result.success:

                frontier_risks.append(
                    portfolio_risk(result.x)
                )

                frontier_returns.append(
                    portfolio_expected_return(result.x)
                )

                frontier_weights.append(result.x)

        return (
            np.array(frontier_risks),
            np.array(frontier_returns),
            np.array(frontier_weights)
        )

    # =====================================================
    # 10. HEADER AND DATA INFORMATION
    # =====================================================

    st.success("Portfolio model executed successfully.")

    st.caption(
        f"Data source: {selected_data_source} | "
        f"Data period: {data[DATE_COLUMN].min().date()} "
        f"to {data[DATE_COLUMN].max().date()} | "
        f"Observations: {len(data)} | "
        f"Benchmark: Nifty 50"
    )

    st.divider()

    # =====================================================
    # 11. DASHBOARD TABS
    # =====================================================

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Performance",
        "Portfolio Analysis",
        "Risk Analysis",
        "Correlation Matrix",
        "Portfolio Optimization"
    ])

    # =====================================================
    # TAB 1: PERFORMANCE
    # =====================================================

    with tab1:

        st.header("Stock Performance Analysis")

        st.subheader("Daily Returns of Selected Stocks")

        daily_df = data.melt(
            id_vars=[DATE_COLUMN],
            value_vars=selected_stocks,
            var_name="Stock",
            value_name="Daily Return"
        )

        fig = px.line(
            daily_df,
            x=DATE_COLUMN,
            y="Daily Return",
            color="Stock",
            title="Daily Returns of Selected Bank Stocks"
        )

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Daily Return",
            hovermode="x unified"
        )

        st.plotly_chart(fig, use_container_width=True)

        # ASSET RETURNS BOXPLOT

        st.subheader("Asset Returns Boxplot (Sorted by Variance)")

        variance_order = (
            stock_returns.var()
            .sort_values(ascending=False)
            .index.tolist()
        )

        boxplot_df = stock_returns[
            variance_order
        ].melt(
            var_name="Asset",
            value_name="Daily Return"
        )

        fig = px.box(
            boxplot_df,
            x="Daily Return",
            y="Asset",
            color="Asset",
            category_orders={"Asset": variance_order},
            points="outliers",
            title="Asset Returns Boxplot (Sorted by Variance)"
        )

        fig.update_layout(
            xaxis_title="Daily Return",
            yaxis_title="Asset",
            xaxis_tickformat=".0%",
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Assets are ordered from highest to lowest daily return variance. "
            "The box shows the interquartile range, the centre line is the "
            "median, and points beyond the whiskers indicate potential outliers."
        )

        # CUMULATIVE RETURNS

        st.subheader("Cumulative Returns: Stocks vs Nifty 50")

        cumulative_df = pd.DataFrame(
            index=data[DATE_COLUMN]
        )

        for stock in selected_stocks:

            cumulative_df[stock] = (
                (1 + stock_returns[stock]).cumprod() - 1
            ).to_numpy()

        cumulative_df["Nifty 50"] = (
            (1 + benchmark_returns).cumprod() - 1
        ).to_numpy()

        fig = go.Figure()

        for column in cumulative_df.columns:

            fig.add_trace(
                go.Scatter(
                    x=cumulative_df.index,
                    y=cumulative_df[column],
                    mode="lines",
                    name=column
                )
            )

        fig.update_layout(
            title="Cumulative Returns of Bank Stocks and Nifty 50",
            xaxis_title="Date",
            yaxis_title="Cumulative Return",
            yaxis_tickformat=".0%",
            hovermode="x unified",
            legend_title="Assets"
        )

        st.plotly_chart(fig, use_container_width=True)

        # INDIVIDUAL STOCK METRICS

        st.subheader("Individual Stock Performance Metrics")

        stock_metrics = []

        for stock in selected_stocks:

            r = stock_returns[stock]

            stock_metrics.append({
                "Stock": stock,
                "Annual Return": annual_return(r),
                "Annual Risk": annual_risk(r),
                "Sharpe Ratio": sharpe_ratio(r),
                "Maximum Drawdown": max_drawdown(r)
            })

        stock_metrics_df = pd.DataFrame(stock_metrics)

        st.dataframe(
            stock_metrics_df.style.format({
                "Annual Return": "{:.2%}",
                "Annual Risk": "{:.2%}",
                "Sharpe Ratio": "{:.3f}",
                "Maximum Drawdown": "{:.2%}"
            }),
            use_container_width=True
        )

    # =====================================================
    # TAB 2: PORTFOLIO ANALYSIS
    # =====================================================

    with tab2:

        st.header("Portfolio Analysis")

        portfolio_cumulative = cumulative_returns(
            portfolio_returns
        )

        nifty_cumulative = cumulative_returns(
            benchmark_returns
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Portfolio Return",
            format_percent(portfolio_cumulative.iloc[-1])
        )

        col2.metric(
            "Nifty 50 Return",
            format_percent(nifty_cumulative.iloc[-1])
        )

        col3.metric(
            "Annualized Risk",
            format_percent(annual_risk(portfolio_returns))
        )

        col4.metric(
            "Sharpe Ratio",
            format_ratio(sharpe_ratio(portfolio_returns))
        )

        # PORTFOLIO VS NIFTY

        st.subheader("Portfolio vs Nifty 50")

        comparison_df = pd.DataFrame({
            "Portfolio": portfolio_cumulative.to_numpy(),
            "Nifty 50": nifty_cumulative.to_numpy()
        }, index=data[DATE_COLUMN])

        fig = px.line(
            comparison_df,
            title="Portfolio vs Nifty 50: Cumulative Returns"
        )

        fig.update_layout(
            yaxis_tickformat=".0%",
            hovermode="x unified"
        )

        st.plotly_chart(fig, use_container_width=True)

        # INVESTMENT GROWTH

        st.subheader("Growth of Initial Investment")

        growth_df = pd.DataFrame({
            "Portfolio": (
                investment_amount *
                (1 + portfolio_cumulative.to_numpy())
            ),
            "Nifty 50": (
                investment_amount *
                (1 + nifty_cumulative.to_numpy())
            )
        }, index=data[DATE_COLUMN])

        fig = px.line(
            growth_df,
            title="Growth of Investment in Portfolio vs Nifty 50"
        )

        fig.update_layout(
            yaxis_title="Investment Value (₹)",
            hovermode="x unified"
        )

        st.plotly_chart(fig, use_container_width=True)

        # PORTFOLIO ALLOCATION

        st.subheader("Portfolio Allocation")

        allocation_df = pd.DataFrame({
            "Stock": selected_stocks,
            "Weight": weights
        })

        fig = px.pie(
            allocation_df,
            names="Stock",
            values="Weight",
            title=f"Portfolio Allocation - {weighting_method}"
        )

        st.plotly_chart(fig, use_container_width=True)

        # ANNUAL RETURNS

        st.subheader("Annual Returns")

        annual_data = data.set_index(DATE_COLUMN)

        annual_stock_returns = (
            annual_data[
                selected_stocks + [BENCHMARK_COLUMN]
            ]
            .groupby(annual_data.index.year)
            .apply(lambda x: (1 + x).prod() - 1)
        )

        annual_portfolio_returns = (
            annual_data[selected_stocks]
            .mul(weights, axis=1)
            .sum(axis=1)
            .groupby(annual_data.index.year)
            .apply(lambda x: (1 + x).prod() - 1)
        )

        annual_comparison = pd.DataFrame({
            "Portfolio": annual_portfolio_returns,
            "Nifty 50": annual_stock_returns[BENCHMARK_COLUMN]
        })

        st.dataframe(
            annual_comparison.style.format("{:.2%}"),
            use_container_width=True
        )

    # =====================================================
    # TAB 3: RISK ANALYSIS
    # =====================================================

    with tab3:

        st.header("Portfolio Risk Analysis")

        daily_rf = risk_free_rate / TRADING_DAYS

        excess_returns = portfolio_returns - daily_rf

        benchmark_excess = benchmark_returns - daily_rf

        beta = beta_value(
            portfolio_returns.to_numpy(),
            benchmark_returns.to_numpy()
        )

        tracking_error = (
            (portfolio_returns - benchmark_returns).std()
            * np.sqrt(TRADING_DAYS)
        )

        information_ratio = (
            (portfolio_returns - benchmark_returns).mean()
            * TRADING_DAYS / tracking_error
            if tracking_error != 0 else np.nan
        )

        downside_returns = np.minimum(
            excess_returns,
            0
        )

        downside_deviation = (
            np.sqrt(np.mean(downside_returns ** 2))
            * np.sqrt(TRADING_DAYS)
        )

        sortino = (
            (
                annual_return(portfolio_returns)
                - risk_free_rate
            ) / downside_deviation
            if downside_deviation != 0 else np.nan
        )

        jensen_alpha = (
            (
                excess_returns.mean()
                - beta * benchmark_excess.mean()
            ) * TRADING_DAYS
        )

        treynor = (
            (
                annual_return(portfolio_returns)
                - risk_free_rate
            ) / beta
            if beta != 0 and not pd.isna(beta)
            else np.nan
        )

        daily_var_95 = np.percentile(
            portfolio_returns,
            5
        )

        daily_cvar_95 = portfolio_returns[
            portfolio_returns <= daily_var_95
        ].mean()

        metrics = {
            "Annualized Return": annual_return(portfolio_returns),
            "Annualized Volatility": annual_risk(portfolio_returns),
            "Sharpe Ratio": sharpe_ratio(portfolio_returns),
            "Sortino Ratio": sortino,
            "Treynor Ratio": treynor,
            "Jensen Alpha": jensen_alpha,
            "Beta": beta,
            "Tracking Error": tracking_error,
            "Information Ratio": information_ratio,
            "Maximum Drawdown": max_drawdown(portfolio_returns),
            "Daily Historical VaR (95%)": -daily_var_95,
            "Daily Historical CVaR (95%)": -daily_cvar_95
        }

        metrics_df = pd.DataFrame(
            list(metrics.items()),
            columns=["Risk Metric", "Value"]
        )

        st.dataframe(
            metrics_df,
            use_container_width=True
        )

        # DRAWDOWN

        st.subheader("Portfolio and Individual Stock Drawdown")

        drawdown_df = pd.DataFrame(
            index=data[DATE_COLUMN]
        )

        portfolio_wealth = (
            1 + portfolio_returns
        ).cumprod()

        drawdown_df["Portfolio"] = (
            portfolio_wealth /
            portfolio_wealth.cummax() - 1
        ).to_numpy()

        for stock in selected_stocks:

            stock_wealth = (
                1 + stock_returns[stock]
            ).cumprod()

            drawdown_df[stock] = (
                stock_wealth /
                stock_wealth.cummax() - 1
            ).to_numpy()

        fig = go.Figure()

        for col in drawdown_df.columns:

            fig.add_trace(
                go.Scatter(
                    x=drawdown_df.index,
                    y=drawdown_df[col],
                    mode="lines",
                    name=col
                )
            )

        fig.update_layout(
            title="Portfolio and Individual Stock Drawdown",
            xaxis_title="Date",
            yaxis_title="Drawdown",
            yaxis_tickformat=".0%",
            hovermode="x unified"
        )

        st.plotly_chart(fig, use_container_width=True)

        # ROLLING VOLATILITY

        st.subheader("Rolling Volatility")

        rolling_window = st.slider(
            "Rolling volatility window (trading days)",
            min_value=20,
            max_value=252,
            value=30,
            key="rolling_vol_window"
        )

        rolling_volatility = (
            portfolio_returns.rolling(
                rolling_window
            ).std() * np.sqrt(TRADING_DAYS)
        )

        fig = px.line(
            x=data[DATE_COLUMN],
            y=rolling_volatility,
            title=f"{rolling_window}-Day Rolling Annualized Volatility"
        )

        fig.update_layout(yaxis_tickformat=".0%")

        st.plotly_chart(fig, use_container_width=True)

    # =====================================================
    # TAB 4: CORRELATION MATRIX
    # =====================================================

    with tab4:

        st.header("Stock Correlation Analysis")

        correlation_matrix = stock_returns.corr()

        st.subheader("Correlation Matrix")

        fig = px.imshow(
            correlation_matrix,
            text_auto=".2f",
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title="Correlation Between Selected Bank Stocks"
        )

        st.plotly_chart(fig, use_container_width=True)

        # CORRELATION INTERPRETATION

        st.subheader("Correlation Interpretation")

        st.write(
            "The following interpretation is based on the absolute "
            "correlation coefficient between each pair of stocks."
        )

        correlation_pairs = []

        for i in range(len(selected_stocks)):

            for j in range(i + 1, len(selected_stocks)):

                stock_a = selected_stocks[i]
                stock_b = selected_stocks[j]

                corr_value = correlation_matrix.loc[
                    stock_a,
                    stock_b
                ]

                abs_corr = abs(corr_value)

                if abs_corr >= 0.70:
                    strength = "High"

                elif abs_corr >= 0.40:
                    strength = "Moderate"

                else:
                    strength = "Low"

                if corr_value > 0:
                    direction = "Positive"

                elif corr_value < 0:
                    direction = "Negative"

                else:
                    direction = "Neutral"

                correlation_pairs.append({
                    "Stock 1": stock_a,
                    "Stock 2": stock_b,
                    "Correlation": corr_value,
                    "Strength": strength,
                    "Direction": direction
                })

        if correlation_pairs:

            pair_df = pd.DataFrame(correlation_pairs)

            pair_df = pair_df.sort_values(
                "Correlation",
                key=lambda x: x.abs(),
                ascending=False
            )

            st.dataframe(
                pair_df.style.format({
                    "Correlation": "{:.3f}"
                }),
                use_container_width=True
            )

            high_pairs = pair_df[
                pair_df["Strength"] == "High"
            ]

            moderate_pairs = pair_df[
                pair_df["Strength"] == "Moderate"
            ]

            low_pairs = pair_df[
                pair_df["Strength"] == "Low"
            ]

            st.subheader("Key Findings")

            if not high_pairs.empty:

                st.markdown("**Highly correlated stock pairs**")

                for _, row in high_pairs.iterrows():

                    st.write(
                        f"- **{row['Stock 1']} and {row['Stock 2']}** "
                        f"have a {row['Direction'].lower()} correlation "
                        f"of {row['Correlation']:.2f}."
                    )

                st.info(
                    "Highly correlated stocks tend to move together "
                    "when correlation is positive. Adding both may "
                    "provide less diversification benefit."
                )

            else:

                st.success(
                    "No stock pair has an absolute correlation "
                    "of 0.70 or higher."
                )

            if not moderate_pairs.empty:

                st.markdown("**Moderately correlated stock pairs**")

                for _, row in moderate_pairs.iterrows():

                    st.write(
                        f"- {row['Stock 1']} and {row['Stock 2']}: "
                        f"{row['Direction']} correlation "
                        f"({row['Correlation']:.2f})."
                    )

            if not low_pairs.empty:

                st.markdown("**Weakly correlated stock pairs**")

                for _, row in low_pairs.iterrows():

                    st.write(
                        f"- {row['Stock 1']} and {row['Stock 2']}: "
                        f"{row['Direction']} correlation "
                        f"({row['Correlation']:.2f})."
                    )

            st.caption(
                "Interpretation thresholds: absolute correlation "
                ">= 0.70 = high; 0.40 to below 0.70 = moderate; "
                "below 0.40 = low. Correlation does not establish causation."
            )

        else:

            st.info(
                "Select at least two stocks to compare correlations."
            )

        # ROLLING CORRELATION

        st.divider()

        st.subheader("Rolling Correlation with Nifty 50")

        rolling_window = st.slider(
            "Rolling correlation window (trading days)",
            min_value=20,
            max_value=252,
            value=60,
            key="rolling_corr_window"
        )

        rolling_corr_df = pd.DataFrame(
            index=data[DATE_COLUMN]
        )

        for stock in selected_stocks:

            rolling_corr_df[stock] = (
                stock_returns[stock]
                .rolling(rolling_window)
                .corr(benchmark_returns)
                .to_numpy()
            )

        fig = px.line(
            rolling_corr_df,
            title=f"{rolling_window}-Day Rolling Correlation with Nifty 50"
        )

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Correlation",
            yaxis=dict(range=[-1, 1]),
            hovermode="x unified"
        )

        st.plotly_chart(fig, use_container_width=True)

    # =====================================================
    # TAB 5: PORTFOLIO OPTIMIZATION
    # =====================================================

    with tab5:

        st.header("Portfolio Optimization")

        st.write(
            "Compare the selected portfolio with minimum-variance "
            "and maximum-Sharpe optimized portfolios."
        )

        current_stats = portfolio_stats(portfolio_returns)

        # CURRENT PORTFOLIO

        st.subheader("Current Portfolio")

        st.write(
            f"Weighting method: **{weighting_method}**"
        )

        current_df = pd.DataFrame({
            "Metric": [
                "Expected Annual Return",
                "Annualized Risk",
                "Sharpe Ratio"
            ],
            "Current Portfolio": [
                current_stats["Expected Return"],
                current_stats["Annualized Risk"],
                current_stats["Sharpe Ratio"]
            ]
        })

        st.dataframe(
            current_df.style.format({
                "Current Portfolio": "{:.3f}"
            }),
            use_container_width=True
        )

        try:

            # MINIMUM VARIANCE

            min_var_weights = minimum_variance_optimization()

            min_var_returns = pd.Series(
                stock_returns.to_numpy() @ min_var_weights,
                index=stock_returns.index
            )

            min_var_stats = portfolio_stats(min_var_returns)

            st.divider()

            st.subheader("1. Minimum-Variance Optimization")

            st.write(
                "The objective is to minimize annualized portfolio "
                "volatility while keeping the portfolio fully invested "
                "and long-only."
            )

            min_var_comparison = pd.DataFrame({
                "Metric": [
                    "Expected Annual Return",
                    "Annualized Risk",
                    "Sharpe Ratio"
                ],
                "Before Optimization": [
                    current_stats["Expected Return"],
                    current_stats["Annualized Risk"],
                    current_stats["Sharpe Ratio"]
                ],
                "After Optimization": [
                    min_var_stats["Expected Return"],
                    min_var_stats["Annualized Risk"],
                    min_var_stats["Sharpe Ratio"]
                ]
            })

            st.dataframe(
                min_var_comparison.style.format({
                    "Before Optimization": "{:.3f}",
                    "After Optimization": "{:.3f}"
                }),
                use_container_width=True
            )

            min_risk_reduction = risk_reduction(
                current_stats["Annualized Risk"],
                min_var_stats["Annualized Risk"]
            )

            st.metric(
                "Risk Reduction after Minimum-Variance Optimization",
                (
                    f"{min_risk_reduction:.2f}%"
                    if not pd.isna(min_risk_reduction)
                    else "N/A"
                )
            )

            min_weights_df = pd.DataFrame({
                "Stock": selected_stocks,
                "Current Weight": weights,
                "Optimized Weight": min_var_weights
            })

            st.subheader("Minimum-Variance Portfolio Weights")

            st.dataframe(
                min_weights_df.style.format({
                    "Current Weight": "{:.2%}",
                    "Optimized Weight": "{:.2%}"
                }),
                use_container_width=True
            )

            # MAXIMUM SHARPE

            max_sharpe_weights = maximum_sharpe_optimization()

            max_sharpe_returns = pd.Series(
                stock_returns.to_numpy() @ max_sharpe_weights,
                index=stock_returns.index
            )

            max_sharpe_stats = portfolio_stats(max_sharpe_returns)

            st.divider()

            st.subheader("2. Maximum-Sharpe Optimization")

            st.write(
                "The objective is to maximize the portfolio's "
                "risk-adjusted return."
            )

            max_sharpe_comparison = pd.DataFrame({
                "Metric": [
                    "Expected Annual Return",
                    "Annualized Risk",
                    "Sharpe Ratio"
                ],
                "Before Optimization": [
                    current_stats["Expected Return"],
                    current_stats["Annualized Risk"],
                    current_stats["Sharpe Ratio"]
                ],
                "After Optimization": [
                    max_sharpe_stats["Expected Return"],
                    max_sharpe_stats["Annualized Risk"],
                    max_sharpe_stats["Sharpe Ratio"]
                ]
            })

            st.dataframe(
                max_sharpe_comparison.style.format({
                    "Before Optimization": "{:.3f}",
                    "After Optimization": "{:.3f}"
                }),
                use_container_width=True
            )

            max_risk_reduction = risk_reduction(
                current_stats["Annualized Risk"],
                max_sharpe_stats["Annualized Risk"]
            )

            st.metric(
                "Risk Reduction after Maximum-Sharpe Optimization",
                (
                    f"{max_risk_reduction:.2f}%"
                    if not pd.isna(max_risk_reduction)
                    else "N/A"
                )
            )

            st.caption(
                "A negative risk reduction means the optimized "
                "maximum-Sharpe portfolio has higher risk than "
                "the current portfolio."
            )

            max_weights_df = pd.DataFrame({
                "Stock": selected_stocks,
                "Current Weight": weights,
                "Optimized Weight": max_sharpe_weights
            })

            st.subheader("Maximum-Sharpe Portfolio Weights")

            st.dataframe(
                max_weights_df.style.format({
                    "Current Weight": "{:.2%}",
                    "Optimized Weight": "{:.2%}"
                }),
                use_container_width=True
            )

            # ALLOCATION COMPARISON

            st.subheader("Portfolio Allocation Comparison")

            allocation_comparison = pd.DataFrame({
                "Stock": selected_stocks,
                "Current Portfolio": weights,
                "Minimum Variance": min_var_weights,
                "Maximum Sharpe": max_sharpe_weights
            })

            allocation_long = allocation_comparison.melt(
                id_vars="Stock",
                var_name="Portfolio",
                value_name="Weight"
            )

            fig = px.bar(
                allocation_long,
                x="Stock",
                y="Weight",
                color="Portfolio",
                barmode="group",
                title="Current vs Optimized Portfolio Weights"
            )

            fig.update_layout(yaxis_tickformat=".0%")

            st.plotly_chart(fig, use_container_width=True)

            # EFFICIENT FRONTIER

            st.divider()

            st.subheader(
                "3. Efficient Frontier and Capital Allocation Line"
            )

            st.write(
                "The Efficient Frontier identifies portfolios that "
                "offer the highest expected return for each level of risk. "
                "The Capital Allocation Line (CAL) illustrates combinations "
                "of the risk-free asset and the maximum-Sharpe portfolio."
            )

            frontier_risks, frontier_returns, frontier_weights = (
                calculate_efficient_frontier()
            )

            if len(frontier_risks) < 2:

                st.warning(
                    "Not enough successful frontier solutions. "
                    "Try selecting more stocks or checking the data."
                )

            else:

                current_risk = portfolio_risk(weights)
                current_return = portfolio_expected_return(weights)

                min_risk = portfolio_risk(min_var_weights)
                min_return = portfolio_expected_return(min_var_weights)

                max_risk = portfolio_risk(max_sharpe_weights)
                max_return = portfolio_expected_return(max_sharpe_weights)

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=frontier_risks,
                        y=frontier_returns,
                        mode="lines+markers",
                        name="Efficient Frontier",
                        line=dict(width=3)
                    )
                )

                max_frontier_risk = max(
                    max(frontier_risks),
                    max_risk
                )

                cal_end_risk = max_frontier_risk * 1.25

                cal_end_return = (
                    risk_free_rate
                    + (
                        (max_return - risk_free_rate) / max_risk
                    ) * cal_end_risk
                    if max_risk > 0
                    else risk_free_rate
                )

                fig.add_trace(
                    go.Scatter(
                        x=[0, cal_end_risk],
                        y=[risk_free_rate, cal_end_return],
                        mode="lines",
                        name="Capital Allocation Line (CAL)",
                        line=dict(dash="dash", width=2)
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=[0],
                        y=[risk_free_rate],
                        mode="markers",
                        name="Risk-Free Asset",
                        marker=dict(size=11, symbol="diamond")
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=[current_risk],
                        y=[current_return],
                        mode="markers",
                        name="Current Portfolio",
                        marker=dict(size=13, symbol="circle")
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=[min_risk],
                        y=[min_return],
                        mode="markers",
                        name="Minimum-Variance Portfolio",
                        marker=dict(size=13, symbol="square")
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=[max_risk],
                        y=[max_return],
                        mode="markers",
                        name="Maximum-Sharpe Portfolio",
                        marker=dict(size=15, symbol="star")
                    )
                )

                fig.update_layout(
                    title="Efficient Frontier with Capital Allocation Line",
                    xaxis_title="Annualized Portfolio Risk (Volatility)",
                    yaxis_title="Expected Annual Portfolio Return",
                    xaxis_tickformat=".0%",
                    yaxis_tickformat=".0%",
                    hovermode="closest",
                    legend_title="Portfolio"
                )

                st.plotly_chart(fig, use_container_width=True)

                # ASSET WEIGHT STRUCTURE

                st.subheader(
                    "Efficient Frontier: Asset Weight Structure"
                )

                if len(frontier_weights) > 0:

                    order = np.argsort(frontier_returns)

                    sorted_returns = frontier_returns[order]
                    sorted_weights = frontier_weights[order]

                    structure_fig = go.Figure()

                    for stock_index, stock in enumerate(selected_stocks):

                        structure_fig.add_trace(
                            go.Scatter(
                                x=sorted_returns,
                                y=sorted_weights[:, stock_index],
                                mode="lines",
                                name=stock,
                                stackgroup="assets",
                                hovertemplate=(
                                    "Expected Mean Return: %{x:.2%}<br>"
                                    + stock
                                    + " Weight: %{y:.2%}<extra></extra>"
                                )
                            )
                        )

                    structure_fig.update_layout(
                        title="Efficient Frontier's Assets Structure",
                        xaxis_title="Expected Mean Return",
                        yaxis_title="Asset Weight",
                        xaxis_tickformat=".2%",
                        yaxis_tickformat=".0%",
                        yaxis=dict(range=[0, 1]),
                        hovermode="x unified",
                        legend_title="Selected Assets"
                    )

                    st.plotly_chart(
                        structure_fig,
                        use_container_width=True
                    )

                    st.caption(
                        "Each vertical slice represents an efficient portfolio. "
                        "The coloured areas show the proportion allocated to "
                        "each selected stock as the target expected return changes."
                    )

                st.caption(
                    "The CAL is drawn through the risk-free rate and "
                    "the estimated maximum-Sharpe portfolio. The efficient "
                    "frontier is estimated using long-only optimization."
                )

                frontier_table = pd.DataFrame({
                    "Portfolio Risk": frontier_risks,
                    "Expected Return": frontier_returns
                })

                with st.expander("View Efficient Frontier Data"):

                    st.dataframe(
                        frontier_table.style.format({
                            "Portfolio Risk": "{:.2%}",
                            "Expected Return": "{:.2%}"
                        }),
                        use_container_width=True
                    )

        except Exception as e:

            st.error(
                f"Portfolio optimization error: {e}"
            )

    # =====================================================
    # 12. FOOTER
    # =====================================================

    st.divider()

    st.caption(
        "Bank Portfolio Intelligence | "
        "Historical data-based financial analysis | "
        "For academic and analytical purposes"
    )


# =========================================================
# 13. STANDALONE EXECUTION
# =========================================================

if __name__ == "__main__":
    run_app()
