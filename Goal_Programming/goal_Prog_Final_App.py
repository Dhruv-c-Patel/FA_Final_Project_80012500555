
# ================================================================
# FINventure - GOAL PROGRAMMING
# Local Dataset + Market Data Download
# Integrated Module using run_app()
# ================================================================
#
# INSTALL:
# pip install streamlit pandas numpy scipy matplotlib openpyxl yfinance
#
# ================================================================

from pathlib import Path
from io import BytesIO
from datetime import timedelta

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import minimize


# ================================================================
# 1. MAIN APPLICATION FUNCTION
# ================================================================

def run_app():

    # ============================================================
    # 2. PAGE CONFIGURATION
    # ============================================================

    st.title("Goal Programming")

    st.markdown(
        "### Bank Portfolio Optimization using Goal Programming"
    )

    st.write(
        "Select your investment universe, define your financial goals, "
        "and calculate the optimal portfolio allocation."
    )

    # ============================================================
    # 3. CONSTANTS
    # ============================================================

    TRADING_DAYS = 252

    BANK_COLUMN_MAP = {
        "Karnataka Bank": "Karnataka_Bank",
        "Ujjivan SFB": "Ujjivan_SFB",
        "HDFC Bank": "HDFC_Bank",
        "AU Small Finance Bank": "AU_Small_Finance_Bank",
        "SBI": "SBI_Bank"
    }

    DATE_ALIASES = [
        "Date",
        "date",
        "DATE",
        "Datetime",
        "datetime",
        "Timestamp",
        "timestamp"
    ]

    BENCHMARK_ALIASES = [
        "Nifty_50",
        "Nifty 50",
        "NIFTY50",
        "Nifty50",
        "RET_Nifty_50"
    ]

    # ============================================================
    # 4. RESET APPLICATION
    # ============================================================

    def reset_application():

        keys_to_clear = [
            key for key in st.session_state
            if key.startswith("gp_")
        ]

        for key in keys_to_clear:
            del st.session_state[key]

    # ============================================================
    # 5. HELPER FUNCTIONS
    # ============================================================

    def normalize_name(name):

        return (
            str(name)
            .strip()
            .lower()
            .replace(" ", "")
            .replace("_", "")
            .replace("-", "")
        )

    def find_column(columns, candidates):

        normalized = {
            normalize_name(col): col
            for col in columns
        }

        for candidate in candidates:

            key = normalize_name(candidate)

            if key in normalized:
                return normalized[key]

        return None

    def detect_date_column(columns):

        return find_column(
            columns,
            DATE_ALIASES
        )

    def detect_benchmark_column(columns):

        return find_column(
            columns,
            BENCHMARK_ALIASES
        )

    def detect_bank_columns(columns):

        detected = {}

        for bank_name, expected_column in BANK_COLUMN_MAP.items():

            actual_column = find_column(
                columns,
                [expected_column]
            )

            if actual_column is not None:
                detected[bank_name] = actual_column

        return detected

    def load_default_data():

        current_folder = Path(__file__).resolve().parent

        possible_paths = [
            current_folder / "Data_Portfolio.csv",
            current_folder / "data" / "Data_Portfolio.csv",
            current_folder.parent / "Data_Portfolio.csv",
            current_folder.parent / "data" / "Data_Portfolio.csv"
        ]

        for path in possible_paths:

            if path.exists():
                return pd.read_csv(path)

        return None

    # ============================================================
    # 6. PREPARE LOCAL DATA
    # ============================================================

    def prepare_local_data(raw_data, selected_banks):

        date_column = detect_date_column(
            raw_data.columns
        )

        benchmark_column = detect_benchmark_column(
            raw_data.columns
        )

        detected_banks = detect_bank_columns(
            raw_data.columns
        )

        if date_column is None:
            raise ValueError(
                "Date column was not detected in the local dataset."
            )

        if benchmark_column is None:
            raise ValueError(
                "Nifty 50 benchmark column was not detected."
            )

        if not selected_banks:
            raise ValueError(
                "Please select at least one bank."
            )

        stock_columns = [
            detected_banks[bank]
            for bank in selected_banks
        ]

        required_columns = (
            [date_column]
            + stock_columns
            + [benchmark_column]
        )

        data = raw_data[required_columns].copy()

        data[date_column] = pd.to_datetime(
            data[date_column],
            errors="coerce"
        )

        data = data.dropna(
            subset=[date_column]
        )

        data = data.sort_values(
            date_column
        )

        data = data.set_index(
            date_column
        )

        for col in stock_columns + [benchmark_column]:

            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

        data = data.replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        returns = data[stock_columns].copy()

        benchmark = data[benchmark_column].copy()

        # Local returns are already in decimal format.
        # No pct_change() or percentage conversion required.

        returns.columns = selected_banks

        return returns, benchmark

    # ============================================================
    # 7. DOWNLOAD MARKET DATA FROM YAHOO FINANCE
    # ============================================================

    def download_price_series(
        ticker,
        start_date,
        end_date
    ):

        import yfinance as yf

        yahoo_end_date = end_date + timedelta(days=1)

        downloaded = yf.download(
            ticker,
            start=start_date,
            end=yahoo_end_date,
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if downloaded is None or downloaded.empty:

            raise ValueError(
                f"No historical price data found for {ticker}. "
                "Check the ticker symbol and date range."
            )

        close = downloaded["Close"]

        if isinstance(close, pd.DataFrame):

            if ticker in close.columns:
                close = close[ticker]
            else:
                close = close.iloc[:, 0]

        close = pd.to_numeric(
            close,
            errors="coerce"
        ).dropna()

        if close.empty:

            raise ValueError(
                f"No valid closing prices found for {ticker}."
            )

        close.index = pd.to_datetime(
            close.index
        )

        close = close[
            ~close.index.duplicated(keep="last")
        ]

        return close.sort_index()

    def download_market_returns(
        tickers,
        benchmark_ticker,
        start_date,
        end_date
    ):

        if not tickers:
            raise ValueError(
                "Enter at least one stock ticker."
            )

        if len(tickers) != len(set(tickers)):
            raise ValueError(
                "Duplicate stock ticker symbols are not allowed."
            )

        if benchmark_ticker in tickers:
            raise ValueError(
                "The benchmark ticker cannot also be selected "
                "as an investable stock."
            )

        price_data = {}

        for ticker in tickers:

            price_data[ticker] = download_price_series(
                ticker,
                start_date,
                end_date
            )

        benchmark_prices = download_price_series(
            benchmark_ticker,
            start_date,
            end_date
        )

        prices = pd.DataFrame(price_data)

        prices["Benchmark"] = benchmark_prices

        prices = prices.sort_index().dropna()

        if len(prices) < 11:

            raise ValueError(
                "Insufficient common price observations. "
                "Use a longer date range or check ticker symbols."
            )

        returns = prices.pct_change(
            fill_method=None
        ).dropna()

        stock_returns = returns[tickers].copy()

        benchmark_returns = returns["Benchmark"].copy()

        return stock_returns, benchmark_returns

    # ============================================================
    # 8. FINANCIAL METRICS
    # ============================================================

    def calculate_beta(
        portfolio_returns,
        benchmark_returns
    ):

        portfolio_returns = np.asarray(
            portfolio_returns,
            dtype=float
        )

        benchmark_returns = np.asarray(
            benchmark_returns,
            dtype=float
        )

        benchmark_variance = np.var(
            benchmark_returns,
            ddof=1
        )

        if benchmark_variance <= 0:
            return 0.0

        return float(
            np.cov(
                portfolio_returns,
                benchmark_returns,
                ddof=1
            )[0, 1] / benchmark_variance
        )

    def calculate_metrics(
        portfolio_returns,
        benchmark_returns,
        risk_free_rate
    ):

        portfolio_returns = np.asarray(
            portfolio_returns,
            dtype=float
        )

        benchmark_returns = np.asarray(
            benchmark_returns,
            dtype=float
        )

        mean_daily = np.mean(
            portfolio_returns
        )

        daily_volatility = np.std(
            portfolio_returns,
            ddof=1
        )

        annual_return = (
            mean_daily * TRADING_DAYS
        )

        annual_volatility = (
            daily_volatility * np.sqrt(TRADING_DAYS)
        )

        sharpe = (
            (annual_return - risk_free_rate)
            / annual_volatility
            if annual_volatility > 0
            else 0.0
        )

        beta = calculate_beta(
            portfolio_returns,
            benchmark_returns
        )

        tracking_error = (
            np.std(
                portfolio_returns - benchmark_returns,
                ddof=1
            ) * np.sqrt(TRADING_DAYS)
        )

        benchmark_annual_return = (
            np.mean(benchmark_returns) * TRADING_DAYS
        )

        jensen_alpha = (
            annual_return
            - (
                risk_free_rate
                + beta * (
                    benchmark_annual_return
                    - risk_free_rate
                )
            )
        )

        cumulative = np.cumprod(
            1 + portfolio_returns
        )

        running_max = np.maximum.accumulate(
            cumulative
        )

        drawdown = (
            cumulative / running_max
        ) - 1

        max_drawdown = np.min(
            drawdown
        )

        return {
            "Annual Return": annual_return,
            "Annual Volatility": annual_volatility,
            "Sharpe Ratio": sharpe,
            "Beta": beta,
            "Tracking Error": tracking_error,
            "Jensen Alpha": jensen_alpha,
            "Maximum Drawdown": max_drawdown
        }

    # ============================================================
    # 9. GOAL PROGRAMMING OPTIMIZATION
    # ============================================================

    def optimize_portfolio(
        returns,
        benchmark,
        risk_free_rate,
        max_weight,
        method,
        targets=None,
        priorities=None
    ):

        returns = np.asarray(
            returns,
            dtype=float
        )

        benchmark = np.asarray(
            benchmark,
            dtype=float
        )

        number_of_assets = returns.shape[1]

        if number_of_assets == 1:
            return np.array([1.0])

        equal_weights = np.repeat(
            1 / number_of_assets,
            number_of_assets
        )

        def get_metrics(weights):

            portfolio_returns = (
                returns @ weights
            )

            return calculate_metrics(
                portfolio_returns,
                benchmark,
                risk_free_rate
            )

        def minimum_variance_objective(weights):

            portfolio_returns = (
                returns @ weights
            )

            return (
                np.var(
                    portfolio_returns,
                    ddof=1
                ) * TRADING_DAYS
            )

        def maximum_sharpe_objective(weights):

            metrics = get_metrics(weights)

            return -metrics["Sharpe Ratio"]

        def goal_programming_objective(weights):

            metrics = get_metrics(weights)

            deviations = [

                priorities["return"] * (
                    (
                        metrics["Annual Return"]
                        - targets["return"]
                    ) / max(abs(targets["return"]), 0.01)
                ) ** 2,

                priorities["volatility"] * (
                    (
                        metrics["Annual Volatility"]
                        - targets["volatility"]
                    ) / max(abs(targets["volatility"]), 0.01)
                ) ** 2,

                priorities["beta"] * (
                    (
                        metrics["Beta"]
                        - targets["beta"]
                    ) / max(abs(targets["beta"]), 0.1)
                ) ** 2,

                priorities["tracking_error"] * (
                    (
                        metrics["Tracking Error"]
                        - targets["tracking_error"]
                    ) / max(abs(targets["tracking_error"]), 0.01)
                ) ** 2

            ]

            return sum(deviations)

        if method == "minimum_variance":

            objective = minimum_variance_objective

        elif method == "maximum_sharpe":

            objective = maximum_sharpe_objective

        else:

            objective = goal_programming_objective

        constraints = [
            {
                "type": "eq",
                "fun": lambda weights: np.sum(weights) - 1
            }
        ]

        bounds = [
            (0, max_weight)
            for _ in range(number_of_assets)
        ]

        result = minimize(
            objective,
            equal_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={
                "maxiter": 2000,
                "ftol": 1e-10
            }
        )

        if not result.success:

            raise ValueError(
                "Optimization failed: " + result.message
            )

        weights = np.clip(
            result.x,
            0,
            1
        )

        weights = weights / np.sum(weights)

        return weights

    # ============================================================
    # 10. EXCEL EXPORT
    # ============================================================

    def create_excel_file(results):

        output = BytesIO()

        with pd.ExcelWriter(
            output,
            engine="openpyxl"
        ) as writer:

            results["allocation"].to_excel(
                writer,
                sheet_name="Portfolio Allocation",
                index=False
            )

            results["comparison"].to_excel(
                writer,
                sheet_name="Strategy Comparison",
                index=False
            )

            results["goals"].to_excel(
                writer,
                sheet_name="Goal Achievement",
                index=False
            )

            results["returns"].to_excel(
                writer,
                sheet_name="Selected Returns"
            )

        output.seek(0)

        return output

    # ============================================================
    # 11. SIDEBAR - MAIN CONTROLS
    # ============================================================

    st.sidebar.title("FINventure Controls")

    st.sidebar.divider()

    data_source = st.sidebar.radio(
        "Select Data Method",
        [
            "Use Existing Portfolio Dataset",
            "Build Portfolio Using Market Data"
        ],
        key="gp_data_source"
    )

    # ============================================================
    # 12. LOCAL DATA INPUT
    # ============================================================

    raw_data = None

    selected_banks = []

    if data_source == "Use Existing Portfolio Dataset":

        st.sidebar.subheader("Existing Portfolio Dataset")

        raw_data = load_default_data()

        uploaded_file = st.sidebar.file_uploader(
            "Upload your portfolio CSV",
            type=["csv"],
            key="gp_local_upload"
        )

        if uploaded_file is not None:

            try:
                raw_data = pd.read_csv(uploaded_file)

            except Exception as error:

                st.sidebar.error(
                    f"Unable to read file: {error}"
                )

                raw_data = None

        if raw_data is not None:

            detected_banks = detect_bank_columns(
                raw_data.columns
            )

            if detected_banks:

                selected_banks = st.sidebar.multiselect(
                    "Select Bank(s)",
                    options=list(detected_banks.keys()),
                    default=[],
                    key="gp_local_bank_selection",
                    placeholder="Select one or more banks"
                )

            else:

                st.sidebar.error(
                    "No recognized bank columns were found "
                    "in the dataset."
                )

        else:

            st.sidebar.warning(
                "Upload your Data_Portfolio.csv file to continue."
            )

    # ============================================================
    # 13. MARKET DATA INPUT
    # ============================================================

    else:

        st.sidebar.subheader("Market Data Portfolio Builder")

        number_of_stocks = st.sidebar.number_input(
            "How many stocks do you want in your portfolio?",
            min_value=1,
            max_value=20,
            value=3,
            step=1,
            key="gp_number_of_stocks"
        )

        st.sidebar.markdown("**Enter Stock Ticker Symbols**")

        tickers = []

        for i in range(int(number_of_stocks)):

            ticker = st.sidebar.text_input(
                f"Stock {i + 1} Ticker",
                value="",
                placeholder="Example: HDFCBANK.NS",
                key=f"gp_ticker_{i}"
            ).strip().upper()

            tickers.append(ticker)

        benchmark_ticker = st.sidebar.text_input(
            "Benchmark Ticker",
            value="^NSEI",
            key="gp_benchmark",
            help="Example: ^NSEI for Nifty 50."
        ).strip().upper()

        st.sidebar.markdown("**Historical Data Period**")

        start_date = st.sidebar.date_input(
            "Start Date",
            value=pd.Timestamp("2021-01-01").date(),
            key="gp_start_date"
        )

        end_date = st.sidebar.date_input(
            "End Date",
            value=pd.Timestamp.today().date(),
            key="gp_end_date"
        )

        st.sidebar.caption(
            "The application downloads adjusted historical prices "
            "for all selected stocks and the benchmark, then calculates "
            "daily returns automatically."
        )

    # ============================================================
    # 14. FINANCIAL GOALS
    # ============================================================

    st.sidebar.divider()

    st.sidebar.subheader("Financial Goals")

    target_return_pct = st.sidebar.number_input(
        "Target Annual Return (%)",
        min_value=-100.0,
        max_value=200.0,
        value=15.0,
        step=1.0,
        key="gp_target_return"
    )

    target_volatility_pct = st.sidebar.number_input(
        "Target Annual Volatility (%)",
        min_value=0.0,
        max_value=200.0,
        value=20.0,
        step=1.0,
        key="gp_target_volatility"
    )

    target_beta = st.sidebar.number_input(
        "Target Beta",
        min_value=-5.0,
        max_value=5.0,
        value=1.0,
        step=0.1,
        key="gp_target_beta"
    )

    target_te_pct = st.sidebar.number_input(
        "Target Tracking Error (%)",
        min_value=0.0,
        max_value=200.0,
        value=5.0,
        step=0.5,
        key="gp_target_te"
    )

    risk_free_rate_pct = st.sidebar.number_input(
        "Risk-Free Rate (%)",
        min_value=0.0,
        max_value=50.0,
        value=6.0,
        step=0.5,
        key="gp_risk_free"
    )

    # ============================================================
    # 15. GOAL PRIORITIES
    # ============================================================

    st.sidebar.divider()

    st.sidebar.subheader("Goal Priorities")

    priority_mode = st.sidebar.selectbox(
        "Select Optimization Priority",
        [
            "Balanced",
            "Aggressive",
            "Conservative",
            "Custom"
        ],
        key="gp_priority"
    )

    if priority_mode == "Aggressive":

        priorities = {
            "return": 4,
            "volatility": 1,
            "beta": 1,
            "tracking_error": 1
        }

    elif priority_mode == "Conservative":

        priorities = {
            "return": 1,
            "volatility": 4,
            "beta": 2,
            "tracking_error": 2
        }

    elif priority_mode == "Custom":

        priorities = {
            "return": st.sidebar.slider(
                "Return Priority",
                1, 10, 5,
                key="gp_priority_return"
            ),

            "volatility": st.sidebar.slider(
                "Volatility Priority",
                1, 10, 5,
                key="gp_priority_volatility"
            ),

            "beta": st.sidebar.slider(
                "Beta Priority",
                1, 10, 3,
                key="gp_priority_beta"
            ),

            "tracking_error": st.sidebar.slider(
                "Tracking Error Priority",
                1, 10, 3,
                key="gp_priority_te"
            )
        }

    else:

        priorities = {
            "return": 1,
            "volatility": 1,
            "beta": 1,
            "tracking_error": 1
        }

    # ============================================================
    # 16. PORTFOLIO CONSTRAINTS
    # ============================================================

    st.sidebar.divider()

    st.sidebar.subheader("Portfolio Constraints")

    max_weight_pct = st.sidebar.slider(
        "Maximum Allocation per Stock (%)",
        min_value=10,
        max_value=100,
        value=60,
        step=5,
        key="gp_max_weight"
    )

    # ============================================================
    # 17. RUN MODEL BUTTON
    # ============================================================

    st.sidebar.divider()

    run_model = st.sidebar.button(
        "Run Model",
        type="primary",
        use_container_width=True,
        key="gp_run_model"
    )

    # ============================================================
    # 18. RESET BUTTON - MOVED BELOW RUN MODEL
    # ============================================================

    reset_clicked = st.sidebar.button(
        "Reset Application",
        use_container_width=True,
        key="gp_reset_button",
        on_click=reset_application
    )

    # ============================================================
    # 19. EXECUTE MODEL
    # ============================================================

    if run_model:

        try:

            # ----------------------------------------------------
            # A. LOCAL DATASET
            # ----------------------------------------------------

            if data_source == "Use Existing Portfolio Dataset":

                if raw_data is None:

                    raise ValueError(
                        "Please upload your existing portfolio dataset."
                    )

                if not selected_banks:

                    raise ValueError(
                        "Please select at least one bank in the sidebar."
                    )

                with st.spinner(
                    "Preparing your existing portfolio dataset..."
                ):

                    returns, benchmark_returns = prepare_local_data(
                        raw_data,
                        selected_banks
                    )

                asset_names = selected_banks

            # ----------------------------------------------------
            # B. MARKET DATA
            # ----------------------------------------------------

            else:

                if any(not ticker for ticker in tickers):

                    raise ValueError(
                        "Please enter a ticker symbol for every "
                        "selected stock."
                    )

                if not benchmark_ticker:

                    raise ValueError(
                        "Please enter a benchmark ticker."
                    )

                if start_date >= end_date:

                    raise ValueError(
                        "End date must be later than start date."
                    )

                if max_weight_pct / 100 * len(tickers) < 1:

                    raise ValueError(
                        "Maximum allocation is too restrictive. "
                        "Increase it so that the total allocation "
                        "can reach 100%."
                    )

                with st.spinner(
                    "Downloading stock and benchmark prices and "
                    "calculating daily returns..."
                ):

                    returns, benchmark_returns = download_market_returns(
                        tickers,
                        benchmark_ticker,
                        start_date,
                        end_date
                    )

                asset_names = tickers

            # ----------------------------------------------------
            # C. VALIDATE DATA
            # ----------------------------------------------------

            combined = pd.concat(
                [
                    returns,
                    benchmark_returns.rename("Benchmark")
                ],
                axis=1
            )

            combined = combined.replace(
                [np.inf, -np.inf],
                np.nan
            ).dropna()

            returns = combined[asset_names]

            benchmark_returns = combined["Benchmark"]

            if len(returns) < 10:

                raise ValueError(
                    "At least 10 valid daily return observations "
                    "are required."
                )

            if (returns <= -1).any().any():

                raise ValueError(
                    "A return of -100% or less was detected. "
                    "Please check your input data."
                )

            n_assets = len(asset_names)

            max_weight = (
                1.0 if n_assets == 1
                else max_weight_pct / 100
            )

            if n_assets > 1 and n_assets * max_weight < 1:

                raise ValueError(
                    "The maximum allocation constraint is infeasible. "
                    "Increase the maximum allocation per stock."
                )

            # ----------------------------------------------------
            # D. USE COMPLETE DATASET
            # ----------------------------------------------------

            # No training/testing split.
            # Entire available return history is used.

            return_array = returns.to_numpy()

            benchmark_array = benchmark_returns.to_numpy()

            risk_free_rate = risk_free_rate_pct / 100

            targets = {
                "return": target_return_pct / 100,
                "volatility": target_volatility_pct / 100,
                "beta": target_beta,
                "tracking_error": target_te_pct / 100
            }

            # ----------------------------------------------------
            # E. OPTIMIZATION
            # ----------------------------------------------------

            with st.spinner(
                "Running Goal Programming optimization..."
            ):

                if n_assets == 1:

                    equal_weights = np.array([1.0])

                    min_variance_weights = np.array([1.0])

                    max_sharpe_weights = np.array([1.0])

                    goal_weights = np.array([1.0])

                else:

                    equal_weights = np.repeat(
                        1 / n_assets,
                        n_assets
                    )

                    min_variance_weights = optimize_portfolio(
                        return_array,
                        benchmark_array,
                        risk_free_rate,
                        max_weight,
                        "minimum_variance"
                    )

                    max_sharpe_weights = optimize_portfolio(
                        return_array,
                        benchmark_array,
                        risk_free_rate,
                        max_weight,
                        "maximum_sharpe"
                    )

                    goal_weights = optimize_portfolio(
                        return_array,
                        benchmark_array,
                        risk_free_rate,
                        max_weight,
                        "goal",
                        targets,
                        priorities
                    )

            strategies = {
                "Equal Weight": equal_weights,
                "Minimum Variance": min_variance_weights,
                "Maximum Sharpe": max_sharpe_weights,
                "Goal Programming": goal_weights
            }

            # ----------------------------------------------------
            # F. PERFORMANCE COMPARISON
            # ----------------------------------------------------

            comparison_rows = []

            allocation_rows = []

            strategy_returns = {}

            for strategy_name, weights in strategies.items():

                portfolio_returns = (
                    return_array @ weights
                )

                metrics = calculate_metrics(
                    portfolio_returns,
                    benchmark_array,
                    risk_free_rate
                )

                comparison_rows.append({
                    "Strategy": strategy_name,
                    **metrics
                })

                strategy_returns[strategy_name] = portfolio_returns

                for asset, weight in zip(asset_names, weights):

                    allocation_rows.append({
                        "Strategy": strategy_name,
                        "Asset": asset,
                        "Weight": weight
                    })

            comparison_df = pd.DataFrame(
                comparison_rows
            )

            allocation_df = pd.DataFrame(
                allocation_rows
            )

            # ----------------------------------------------------
            # G. GOAL ACHIEVEMENT
            # ----------------------------------------------------

            goal_metrics = calculate_metrics(
                return_array @ goal_weights,
                benchmark_array,
                risk_free_rate
            )

            goal_definitions = [
                (
                    "Annual Return",
                    targets["return"],
                    goal_metrics["Annual Return"]
                ),
                (
                    "Annual Volatility",
                    targets["volatility"],
                    goal_metrics["Annual Volatility"]
                ),
                (
                    "Beta",
                    targets["beta"],
                    goal_metrics["Beta"]
                ),
                (
                    "Tracking Error",
                    targets["tracking_error"],
                    goal_metrics["Tracking Error"]
                )
            ]

            goal_df = pd.DataFrame([
                {
                    "Goal": name,
                    "Target": target,
                    "Achieved": achieved,
                    "Deviation": achieved - target,
                    "Absolute Deviation": abs(achieved - target)
                }
                for name, target, achieved in goal_definitions
            ])

            # ----------------------------------------------------
            # H. STORE RESULTS
            # ----------------------------------------------------

            st.session_state["gp_results"] = {
                "asset_names": asset_names,
                "returns": returns,
                "benchmark": benchmark_returns,
                "comparison": comparison_df,
                "allocation": allocation_df,
                "goals": goal_df,
                "strategy_returns": strategy_returns,
                "goal_weights": goal_weights,
                "priorities": priorities,
                "targets": targets,
                "data_source": data_source
            }

        except Exception as error:

            st.session_state.pop(
                "gp_results",
                None
            )

            st.error(
                f"Unable to run the model: {error}"
            )

            st.stop()

    # ============================================================
    # 20. RESULTS DISPLAY
    # ============================================================

    results = st.session_state.get(
        "gp_results"
    )

    if results is None:

        st.info(
            "Configure your inputs in the sidebar and click "
            "Run Model to view your portfolio results."
        )

        return

    st.success(
        "Portfolio optimization completed successfully."
    )

    # ============================================================
    # 21. STRATEGY PERFORMANCE COMPARISON
    # ============================================================

    st.divider()

    st.header("1. Strategy Performance Comparison")

    comparison_df = results["comparison"]

    st.dataframe(
        comparison_df.style.format({
            "Annual Return": "{:.2%}",
            "Annual Volatility": "{:.2%}",
            "Sharpe Ratio": "{:.3f}",
            "Beta": "{:.3f}",
            "Tracking Error": "{:.2%}",
            "Jensen Alpha": "{:.2%}",
            "Maximum Drawdown": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # ============================================================
    # 22. KPI CARDS
    # ============================================================

    goal_row = comparison_df[
        comparison_df["Strategy"] == "Goal Programming"
    ].iloc[0]

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Annual Return",
        f"{goal_row['Annual Return']:.2%}"
    )

    k2.metric(
        "Annual Volatility",
        f"{goal_row['Annual Volatility']:.2%}"
    )

    k3.metric(
        "Sharpe Ratio",
        f"{goal_row['Sharpe Ratio']:.3f}"
    )

    k4.metric(
        "Portfolio Beta",
        f"{goal_row['Beta']:.3f}"
    )

    # ============================================================
    # 23. OPTIMAL PORTFOLIO ALLOCATION
    # ============================================================

    st.divider()

    st.header("2. Goal Programming Portfolio Allocation")

    allocation = pd.DataFrame({
        "Asset": results["asset_names"],
        "Weight": results["goal_weights"]
    })

    allocation["Weight (%)"] = (
        allocation["Weight"] * 100
    )

    st.dataframe(
        allocation[["Asset", "Weight (%)"]].style.format({
            "Weight (%)": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        allocation["Asset"],
        allocation["Weight (%)"]
    )

    ax.set_title(
        "Optimal Portfolio Allocation"
    )

    ax.set_xlabel("Selected Assets")

    ax.set_ylabel("Allocation (%)")

    ax.tick_params(
        axis="x",
        rotation=25
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # ============================================================
    # 24. GOAL ACHIEVEMENT
    # ============================================================

    st.divider()

    st.header("3. Goal Achievement and Deviations")

    goal_df = results["goals"]

    st.dataframe(
        goal_df.style.format({
            "Target": "{:.4f}",
            "Achieved": "{:.4f}",
            "Deviation": "{:.4f}",
            "Absolute Deviation": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(goal_df))

    width = 0.35

    ax.bar(
        x - width / 2,
        goal_df["Target"],
        width,
        label="Target"
    )

    ax.bar(
        x + width / 2,
        goal_df["Achieved"],
        width,
        label="Achieved"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        goal_df["Goal"],
        rotation=15
    )

    ax.set_title(
        "Target vs Achieved Goals"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # ============================================================
    # 25. RISK-RETURN COMPARISON
    # ============================================================

    st.divider()

    st.header("4. Risk-Return Comparison")

    fig, ax = plt.subplots(figsize=(9, 6))

    for _, row in comparison_df.iterrows():

        ax.scatter(
            row["Annual Volatility"] * 100,
            row["Annual Return"] * 100,
            s=100,
            label=row["Strategy"]
        )

        ax.annotate(
            row["Strategy"],
            (
                row["Annual Volatility"] * 100,
                row["Annual Return"] * 100
            ),
            xytext=(5, 5),
            textcoords="offset points"
        )

    ax.set_xlabel("Annual Volatility (%)")

    ax.set_ylabel("Annual Return (%)")

    ax.set_title(
        "Risk vs Return - Portfolio Strategies"
    )

    ax.grid(alpha=0.3)

    ax.legend()

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # ============================================================
    # 26. CUMULATIVE PORTFOLIO RETURNS
    # ============================================================

    st.divider()

    st.header("5. Cumulative Portfolio Returns")

    returns = results["returns"]

    cumulative_df = pd.DataFrame(
        index=returns.index
    )

    for strategy_name, strategy_return in (
        results["strategy_returns"].items()
    ):

        cumulative_df[strategy_name] = (
            1 + pd.Series(
                strategy_return,
                index=returns.index
            )
        ).cumprod()

    cumulative_df["Benchmark"] = (
        1 + results["benchmark"]
    ).cumprod()

    fig, ax = plt.subplots(figsize=(11, 5))

    for col in cumulative_df.columns:

        ax.plot(
            cumulative_df.index,
            cumulative_df[col],
            label=col
        )

    ax.set_title(
        "Cumulative Growth of Portfolio Strategies"
    )

    ax.set_ylabel("Growth of ₹1")

    ax.set_xlabel("Date")

    ax.legend()

    ax.grid(alpha=0.3)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # ============================================================
    # 27. INDIVIDUAL ASSET RETURNS
    # ============================================================

    st.divider()

    st.header("6. Individual Selected Asset Returns")

    fig, ax = plt.subplots(figsize=(11, 5))

    for col in returns.columns:

        ax.plot(
            returns.index,
            returns[col],
            label=col,
            alpha=0.8
        )

    ax.set_title(
        "Daily Returns of Selected Assets"
    )

    ax.set_ylabel("Daily Return")

    ax.set_xlabel("Date")

    ax.legend()

    ax.grid(alpha=0.3)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # ============================================================
    # 28. CORRELATION MATRIX
    # ============================================================

    st.divider()

    st.header("7. Correlation Matrix")

    correlation_matrix = returns.corr()

    st.dataframe(
        correlation_matrix.style.format("{:.3f}"),
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        correlation_matrix,
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        range(len(correlation_matrix.columns))
    )

    ax.set_yticks(
        range(len(correlation_matrix.index))
    )

    ax.set_xticklabels(
        correlation_matrix.columns,
        rotation=35,
        ha="right"
    )

    ax.set_yticklabels(
        correlation_matrix.index
    )

    ax.set_title(
        "Asset Return Correlation"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # ============================================================
    # 29. DOWNLOAD RESULTS
    # ============================================================

    st.divider()

    st.header("8. Download Results")

    excel_file = create_excel_file(
        results
    )

    st.download_button(
        "Download Complete Analysis (Excel)",
        data=excel_file,
        file_name="FINventure_Goal_Programming.xlsx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        use_container_width=True
    )

    # ============================================================
    # 30. FOOTER
    # ============================================================

    st.divider()

    st.caption(
        "FINventure | Goal Programming | Portfolio Optimization"
    )


# ================================================================
# 31. STANDALONE EXECUTION
# ================================================================

if __name__ == "__main__":

    st.set_page_config(
        page_title="Goal Programming",
        page_icon="📊",
        layout="wide"
    )

    run_app()
