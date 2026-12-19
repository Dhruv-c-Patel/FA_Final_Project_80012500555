import re
from pathlib import Path
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "Daily_Data_Closing.csv"

BENCHMARK_TICKER = "^NSEI"
BENCHMARK_NAME = "NIFTY 50"

BANK_PALETTE = [
    "#00C2A8", "#FF9F1C", "#A78BFA",
    "#F472B6", "#38BDF8", "#EAB308"
]

DATE_CANDIDATES = [
    "date", "datetime", "timestamp", "trading_date"
]

NAME_CANDIDATES = [
    "bank", "stock", "ticker", "symbol", "company", "name"
]

PRICE_CANDIDATES = [
    "close", "closing_price", "close_price",
    "adj close", "adj_close"
]


# ============================================================
# 2. DATA LOADING
# ============================================================

def find_column(columns, candidates):

    lookup = {
        str(c).strip().lower(): c
        for c in columns
    }

    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]

    return None


def load_price_data(source):

    raw = pd.read_csv(source)

    if raw.empty:
        raise ValueError("The CSV file is empty.")

    raw.columns = [
        str(c).strip()
        for c in raw.columns
    ]

    date_col = find_column(
        raw.columns,
        DATE_CANDIDATES
    )

    if date_col is None:
        raise ValueError(
            "Date column not found. Use Date or Datetime."
        )

    raw[date_col] = pd.to_datetime(
        raw[date_col],
        errors="coerce",
        dayfirst=True
    )

    raw = raw.dropna(
        subset=[date_col]
    )

    name_col = find_column(
        raw.columns,
        NAME_CANDIDATES
    )

    price_col = find_column(
        raw.columns,
        PRICE_CANDIDATES
    )

    if name_col is not None and price_col is not None:

        temp = raw[
            [date_col, name_col, price_col]
        ].copy()

        temp[price_col] = pd.to_numeric(
            temp[price_col].astype(str).str.replace(
                ",", "", regex=False
            ),
            errors="coerce"
        )

        temp = temp.dropna(
            subset=[price_col]
        )

        wide = temp.pivot_table(
            index=date_col,
            columns=name_col,
            values=price_col,
            aggfunc="last"
        )

    else:

        columns = [
            c for c in raw.columns
            if c != date_col
        ]

        if not columns:
            raise ValueError(
                "No stock price columns found."
            )

        wide = raw.set_index(date_col)[columns].copy()

        for col in columns:

            wide[col] = pd.to_numeric(
                wide[col].astype(str).str.replace(
                    ",", "", regex=False
                ),
                errors="coerce"
            )

    wide.index.name = "Date"

    wide = wide.sort_index()

    wide = wide[
        ~wide.index.duplicated(keep="last")
    ]

    wide = wide.replace(
        [np.inf, -np.inf],
        np.nan
    )

    wide = wide.dropna(
        axis=1,
        how="all"
    ).ffill()

    wide = wide.where(
        wide > 0
    ).dropna(how="all")

    if wide.empty:
        raise ValueError(
            "No valid positive closing prices found."
        )

    return wide


def identify_benchmark(columns):

    for col in columns:

        name = str(col).lower()

        if "nifty" in name:
            return col

        if name == "^nsei":
            return col

    return None


# ============================================================
# 3. YAHOO FINANCE DATA DOWNLOAD
# ============================================================

@st.cache_data(
    show_spinner=False,
    ttl=3600
)
def download_yahoo_data(
    tickers,
    start_date,
    end_date
):

    """
    Downloads daily adjusted closing prices
    for the last 5 years by default.

    NIFTY 50 is automatically included.
    """

    tickers = list(
        dict.fromkeys(tickers)
    )

    raw = yf.download(
        tickers=tickers,
        start=str(start_date),
        end=str(end_date + timedelta(days=1)),
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True
    )

    if raw is None or raw.empty:
        raise ValueError(
            "Yahoo Finance returned no data. "
            "Check your ticker symbols and try again."
        )

    if isinstance(raw.columns, pd.MultiIndex):

        level0 = raw.columns.get_level_values(0)
        level1 = raw.columns.get_level_values(1)

        if "Close" in level0:

            prices = raw["Close"].copy()

        elif "Close" in level1:

            prices = raw.xs(
                "Close",
                axis=1,
                level=1
            ).copy()

        else:

            raise ValueError(
                "Closing price data was not returned."
            )

    else:

        if "Close" not in raw.columns:
            raise ValueError(
                "Closing price data was not returned."
            )

        prices = raw[["Close"]].copy()
        prices.columns = [tickers[0]]

    if isinstance(prices, pd.Series):
        prices = prices.to_frame()

    prices.index = pd.to_datetime(
        prices.index
    )

    if prices.index.tz is not None:
        prices.index = prices.index.tz_localize(None)

    prices.index.name = "Date"

    prices = prices.apply(
        pd.to_numeric,
        errors="coerce"
    )

    prices = prices.replace(
        [np.inf, -np.inf],
        np.nan
    )

    prices = prices.dropna(
        axis=1,
        how="all"
    )

    prices = prices.where(
        prices > 0
    ).dropna(how="all")

    prices = prices.sort_index()

    if prices.empty:
        raise ValueError(
            "No valid closing-price observations found."
        )

    # Calculate daily returns automatically.
    returns = prices.pct_change()

    return prices, returns


# ============================================================
# 4. TECHNICAL INDICATORS
# ============================================================

def calculate_indicators(
    close,
    fast_ma=20,
    slow_ma=50,
    ema_fast=12,
    ema_slow=26,
    macd_signal=9,
    rsi_period=14
):

    df = pd.DataFrame({
        "Close": close.astype(float)
    })

    df["SMA_Fast"] = df["Close"].rolling(
        fast_ma,
        min_periods=fast_ma
    ).mean()

    df["SMA_Slow"] = df["Close"].rolling(
        slow_ma,
        min_periods=slow_ma
    ).mean()

    df["SMA_100"] = df["Close"].rolling(
        100,
        min_periods=100
    ).mean()

    df["SMA_200"] = df["Close"].rolling(
        200,
        min_periods=200
    ).mean()

    df["EMA_Fast"] = df["Close"].ewm(
        span=ema_fast,
        adjust=False
    ).mean()

    df["EMA_Slow"] = df["Close"].ewm(
        span=ema_slow,
        adjust=False
    ).mean()

    df["EMA_50"] = df["Close"].ewm(
        span=50,
        adjust=False
    ).mean()

    ema12 = df["Close"].ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = df["Close"].ewm(
        span=26,
        adjust=False
    ).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_Signal"] = df["MACD"].ewm(
        span=macd_signal,
        adjust=False
    ).mean()

    df["MACD_Hist"] = (
        df["MACD"] - df["MACD_Signal"]
    )

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / rsi_period,
        adjust=False,
        min_periods=rsi_period
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / rsi_period,
        adjust=False,
        min_periods=rsi_period
    ).mean()

    rs = avg_gain / avg_loss.replace(
        0, np.nan
    )

    df["RSI"] = 100 - (
        100 / (1 + rs)
    )

    df.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    df.loc[
        (avg_gain == 0) & (avg_loss > 0),
        "RSI"
    ] = 0

    df["Daily_Return"] = df["Close"].pct_change()

    return df


# ============================================================
# 5. GENERATE TRADING SIGNALS
# ============================================================

def generate_signals(
    df,
    strategy,
    fast_ma,
    slow_ma,
    rsi_low,
    rsi_high
):

    out = df.copy()

    out["Signal"] = 0

    if strategy == "SMA Crossover":

        buy = (
            (out["SMA_Fast"].shift(1) <= out["SMA_Slow"].shift(1))
            & (out["SMA_Fast"] > out["SMA_Slow"])
        )

        sell = (
            (out["SMA_Fast"].shift(1) >= out["SMA_Slow"].shift(1))
            & (out["SMA_Fast"] < out["SMA_Slow"])
        )

    elif strategy == "EMA Crossover":

        buy = (
            (out["EMA_Fast"].shift(1) <= out["EMA_Slow"].shift(1))
            & (out["EMA_Fast"] > out["EMA_Slow"])
        )

        sell = (
            (out["EMA_Fast"].shift(1) >= out["EMA_Slow"].shift(1))
            & (out["EMA_Fast"] < out["EMA_Slow"])
        )

    elif strategy == "Price vs SMA":

        buy = (
            (out["Close"].shift(1) <= out["SMA_Fast"].shift(1))
            & (out["Close"] > out["SMA_Fast"])
        )

        sell = (
            (out["Close"].shift(1) >= out["SMA_Fast"].shift(1))
            & (out["Close"] < out["SMA_Fast"])
        )

    elif strategy == "MACD":

        buy = (
            (out["MACD"].shift(1) <= out["MACD_Signal"].shift(1))
            & (out["MACD"] > out["MACD_Signal"])
        )

        sell = (
            (out["MACD"].shift(1) >= out["MACD_Signal"].shift(1))
            & (out["MACD"] < out["MACD_Signal"])
        )

    elif strategy == "RSI":

        buy = (
            (out["RSI"].shift(1) < rsi_low)
            & (out["RSI"] >= rsi_low)
        )

        sell = (
            (out["RSI"].shift(1) > rsi_high)
            & (out["RSI"] <= rsi_high)
        )

    else:

        ma_up = (
            out["SMA_Fast"] > out["SMA_Slow"]
        )

        macd_up = (
            out["MACD"] > out["MACD_Signal"]
        )

        rsi_bullish = (
            (out["RSI"] > 50)
            & (out["RSI"] < rsi_high)
        )

        ma_down = (
            out["SMA_Fast"] < out["SMA_Slow"]
        )

        macd_down = (
            out["MACD"] < out["MACD_Signal"]
        )

        rsi_bearish = (
            (out["RSI"] < 50)
            & (out["RSI"] > rsi_low)
        )

        bullish = (
            ma_up & macd_up & rsi_bullish
        )

        bearish = (
            ma_down & macd_down & rsi_bearish
        )

        buy = (
            bullish
            & ~bullish.shift(1).fillna(False)
        )

        sell = (
            bearish
            | (
                (out["SMA_Fast"].shift(1) >= out["SMA_Slow"].shift(1))
                & (out["SMA_Fast"] < out["SMA_Slow"])
            )
        )

    out.loc[
        buy.fillna(False),
        "Signal"
    ] = 1

    out.loc[
        sell.fillna(False),
        "Signal"
    ] = -1

    return out


# ============================================================
# 6. BACKTESTING
# ============================================================

def run_backtest(
    df,
    initial_capital,
    transaction_cost_pct
):

    out = df.copy()

    target_position = (
        out["Signal"]
        .replace(0, np.nan)
        .ffill()
        .fillna(0)
        .clip(0, 1)
    )

    # Shift position to avoid look-ahead bias.
    out["Position"] = (
        target_position.shift(1).fillna(0)
    )

    out["Market_Return"] = (
        out["Close"].pct_change().fillna(0)
    )

    turnover = (
        out["Position"].diff().abs()
    )

    if len(turnover):
        turnover.iloc[0] = abs(
            out["Position"].iloc[0]
        )

    out["Transaction_Cost"] = (
        turnover.fillna(0)
        * transaction_cost_pct / 100
    )

    out["Strategy_Return"] = (
        out["Position"] * out["Market_Return"]
        - out["Transaction_Cost"]
    )

    out["BuyHold_Equity"] = (
        initial_capital
        * (1 + out["Market_Return"]).cumprod()
    )

    out["Strategy_Equity"] = (
        initial_capital
        * (1 + out["Strategy_Return"]).cumprod()
    )

    out["BuyHold_Cumulative"] = (
        out["BuyHold_Equity"] / initial_capital - 1
    )

    out["Strategy_Cumulative"] = (
        out["Strategy_Equity"] / initial_capital - 1
    )

    out["Strategy_Peak"] = (
        out["Strategy_Equity"].cummax()
    )

    out["Drawdown"] = (
        out["Strategy_Equity"]
        / out["Strategy_Peak"] - 1
    )

    return out


# ============================================================
# 7. TRADE LOG
# ============================================================

def build_trade_log(bt):

    trades = []

    entry_date = None
    entry_price = None

    for dt, row in bt.iterrows():

        signal = int(row["Signal"])

        if signal == 1 and entry_date is None:

            entry_date = dt
            entry_price = float(row["Close"])

        elif signal == -1 and entry_date is not None:

            exit_price = float(row["Close"])

            gross_return = (
                exit_price / entry_price - 1
            ) * 100

            trades.append({
                "Entry Date": entry_date,
                "Exit Date": dt,
                "Entry Price": entry_price,
                "Exit Price": exit_price,
                "Net Return %": gross_return
            })

            entry_date = None
            entry_price = None

    trade_df = pd.DataFrame(trades)

    if not trade_df.empty:

        trade_df["Net_PnL"] = (
            trade_df["Net Return %"]
        )

    return trade_df, entry_date


# ============================================================
# 8. PERFORMANCE METRICS
# ============================================================

def calculate_metrics(bt, initial_capital):

    returns = bt["Strategy_Return"].dropna()

    n = max(len(returns), 1)

    years = max(n / 252, 1 / 252)

    final_value = float(
        bt["Strategy_Equity"].iloc[-1]
    )

    buyhold_value = float(
        bt["BuyHold_Equity"].iloc[-1]
    )

    total_return = (
        final_value / initial_capital - 1
    )

    buyhold_return = (
        buyhold_value / initial_capital - 1
    )

    cagr = (
        final_value / initial_capital
    ) ** (1 / years) - 1

    volatility = (
        returns.std(ddof=1) * np.sqrt(252)
        if len(returns) > 1 else 0
    )

    daily_std = (
        returns.std(ddof=1)
        if len(returns) > 1 else np.nan
    )

    sharpe = (
        returns.mean() / daily_std * np.sqrt(252)
        if pd.notna(daily_std) and daily_std != 0
        else np.nan
    )

    downside = returns[
        returns < 0
    ]

    downside_std = (
        downside.std(ddof=1) * np.sqrt(252)
        if len(downside) > 1 else np.nan
    )

    sortino = (
        returns.mean() * 252 / downside_std
        if pd.notna(downside_std) and downside_std != 0
        else np.nan
    )

    max_drawdown = float(
        bt["Drawdown"].min()
    )

    trades, _ = build_trade_log(bt)

    win_rate = (
        (trades["Net_PnL"] > 0).mean() * 100
        if not trades.empty else np.nan
    )

    gross_profit = (
        trades.loc[
            trades["Net_PnL"] > 0,
            "Net_PnL"
        ].sum()
        if not trades.empty else 0
    )

    gross_loss = (
        abs(
            trades.loc[
                trades["Net_PnL"] < 0,
                "Net_PnL"
            ].sum()
        )
        if not trades.empty else 0
    )

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0 else np.nan
    )

    return {
        "Final Value": final_value,
        "Total Return": total_return,
        "Buy & Hold Return": buyhold_return,
        "CAGR": cagr,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Maximum Drawdown": max_drawdown,
        "Completed Trades": len(trades),
        "Win Rate": win_rate,
        "Profit Factor": profit_factor
    }


def latest_recommendation(bt):

    last = bt.iloc[-1]

    if int(last["Signal"]) == 1:
        return "BUY", "A new bullish entry signal has been triggered."

    if int(last["Signal"]) == -1:
        return "SELL", "A bearish exit signal has been triggered."

    if last["Position"] == 1:
        return "HOLD", "The strategy currently holds a long position."

    return "HOLD", "No new entry or exit signal is currently triggered."


def fmt_pct(value):

    return (
        "—"
        if pd.isna(value)
        else f"{value * 100:,.2f}%"
    )


def fmt_num(value):

    return (
        "—"
        if pd.isna(value)
        else f"{value:,.2f}"
    )


# ============================================================
# 9. MAIN STREAMLIT APPLICATION
# ============================================================

def run_app():

    st.markdown("""
    <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
        }

        div[data-testid="stMetric"] {
            background: rgba(120,120,120,0.08);
            border: 1px solid rgba(128,128,128,0.18);
            padding: 12px 14px;
            border-radius: 10px;
        }
    </style>
    """, unsafe_allow_html=True)

    st.title("📈 Bank Algorithmic Trading Analytics")

    st.caption(
        "Technical analysis • Algorithmic trading signals • "
        "Historical backtesting • Performance evaluation"
    )

    with st.sidebar:

        st.markdown("## Algo Trading Controls")

        st.divider()

        # ----------------------------------------------------
        # DATA SOURCE
        # ----------------------------------------------------

        st.header("1. Select Data Source")

        source_mode = st.radio(
            "How would you like to proceed?",
            [
                "Default Project Dataset",
                "Upload Your Own Dataset",
                "Yahoo Finance Data"
            ],
            index=None,
            key="source_mode"
        )

        uploaded_file = None

        if source_mode == "Upload Your Own Dataset":

            uploaded_file = st.file_uploader(
                "Upload closing-price CSV",
                type=["csv"]
            )

    if source_mode is None:

        st.info(
            "Welcome to Algo Trading Analytics. "
            "Please select a data source from the sidebar "
            "to proceed."
        )

        st.markdown("""
        **Available data sources**

        - Default Project Dataset
        - Upload Your Own Dataset
        - Yahoo Finance Data
        """)

        return

    # --------------------------------------------------------
    # LOAD DEFAULT OR UPLOADED DATA
    # --------------------------------------------------------

    prices = None
    benchmark_col = None
    stock_columns = []

    if source_mode == "Default Project Dataset":

        if not DEFAULT_CSV.exists():

            st.error(
                f"Default dataset not found: {DEFAULT_CSV}"
            )

            return

        try:

            prices = load_price_data(
                DEFAULT_CSV
            )

        except Exception as exc:

            st.error(
                f"Could not load default dataset: {exc}"
            )

            return

    elif source_mode == "Upload Your Own Dataset":

        if uploaded_file is None:

            st.info(
                "Please upload your closing-price CSV file."
            )

            return

        try:

            prices = load_price_data(
                uploaded_file
            )

        except Exception as exc:

            st.error(
                f"Could not load uploaded dataset: {exc}"
            )

            return

    # --------------------------------------------------------
    # YAHOO FINANCE INPUTS
    # --------------------------------------------------------

    yahoo_tickers = []

    if source_mode == "Yahoo Finance Data":

        with st.sidebar:

            st.header("2. Yahoo Finance Settings")

            st.info(
                "Historical Data Period: Last 5 Years\n\n"
                "Data Frequency: Daily (1-Day Interval)\n\n"
                "Daily adjusted closing prices will be downloaded "
                "for your selected stocks and NIFTY 50."
            )

            number_of_stocks = st.number_input(
                "Number of stocks to download",
                min_value=1,
                max_value=20,
                value=1,
                step=1,
                key="number_of_stocks"
            )

            st.caption(
                "Enter Yahoo Finance ticker symbols below."
            )

            for i in range(int(number_of_stocks)):

                ticker = st.text_input(
                    f"Stock {i + 1} ticker",
                    placeholder="Example: HDFCBANK.NS",
                    key=f"yahoo_ticker_{i}"
                )

                if ticker.strip():

                    yahoo_tickers.append(
                        ticker.strip().upper()
                    )

            st.divider()

            st.success(
                "NIFTY 50 (^NSEI) will be downloaded automatically."
            )

        if len(yahoo_tickers) != int(number_of_stocks):

            st.warning(
                "Please enter ticker symbols in all stock input fields."
            )

            return

        if len(set(yahoo_tickers)) != len(yahoo_tickers):

            st.error(
                "Duplicate ticker symbols found. "
                "Please enter unique stock tickers."
            )

            return

        # Automatically include NIFTY 50.

        yahoo_tickers.append(
            BENCHMARK_TICKER
        )

        stock_columns = [
            t for t in yahoo_tickers
            if t != BENCHMARK_TICKER
        ]

    # --------------------------------------------------------
    # STOCK SELECTION
    # --------------------------------------------------------

    if source_mode != "Yahoo Finance Data":

        benchmark_col = identify_benchmark(
            prices.columns
        )

        stock_columns = [
            c for c in prices.columns
            if c != benchmark_col
        ]

    if not stock_columns:

        st.error(
            "No stock columns were found in the dataset."
        )

        return

    with st.sidebar:

        st.header("3. Select Stock")

        selected_bank = st.selectbox(
            "Choose a stock to analyse",
            options=stock_columns,
            index=None,
            placeholder="Select a stock...",
            key="selected_bank"
        )

        # ----------------------------------------------------
        # TRADING STRATEGY
        # ----------------------------------------------------

        st.header("4. Trading Strategy")

        strategy = st.selectbox(
            "Trading strategy",
            [
                "Combined MA + MACD + RSI",
                "SMA Crossover",
                "EMA Crossover",
                "MACD",
                "RSI",
                "Price vs SMA"
            ],
            key="strategy"
        )

        # ----------------------------------------------------
        # INDICATOR SETTINGS
        # ----------------------------------------------------

        st.header("5. Indicator Parameters")

        fast_ma = st.number_input(
            "Fast SMA period",
            min_value=2,
            max_value=150,
            value=20,
            key="fast_ma"
        )

        slow_ma = st.number_input(
            "Slow SMA period",
            min_value=3,
            max_value=250,
            value=50,
            key="slow_ma"
        )

        ema_fast = st.number_input(
            "Fast EMA period",
            min_value=2,
            max_value=100,
            value=12,
            key="ema_fast"
        )

        ema_slow = st.number_input(
            "Slow EMA period",
            min_value=3,
            max_value=200,
            value=26,
            key="ema_slow"
        )

        rsi_period = st.number_input(
            "RSI period",
            min_value=2,
            max_value=50,
            value=14,
            key="rsi_period"
        )

        rsi_low = st.slider(
            "RSI oversold threshold",
            10, 45, 30,
            key="rsi_low"
        )

        rsi_high = st.slider(
            "RSI overbought threshold",
            55, 90, 70,
            key="rsi_high"
        )

        # ----------------------------------------------------
        # BACKTEST SETTINGS
        # ----------------------------------------------------

        st.header("6. Backtest Settings")

        initial_capital = st.number_input(
            "Initial capital (₹)",
            min_value=1000,
            max_value=100000000,
            value=100000,
            step=5000,
            key="initial_capital"
        )

        transaction_cost = st.number_input(
            "Transaction cost per side (%)",
            min_value=0.0,
            max_value=2.0,
            value=0.10,
            step=0.05,
            key="transaction_cost"
        )

        # ----------------------------------------------------
        # DATE RANGE
        # ----------------------------------------------------

        st.header("7. Date Range")

        if source_mode == "Yahoo Finance Data":

            # Last five years are the default download period.
            yahoo_end = date.today()

            yahoo_start = (
                yahoo_end - timedelta(days=365 * 5)
            )

            date_range = st.date_input(
                "Select analysis period",
                value=(yahoo_start, yahoo_end),
                min_value=yahoo_start,
                max_value=yahoo_end,
                key="analysis_date_range"
            )

        else:

            min_date = prices.index.min().date()
            max_date = prices.index.max().date()

            date_range = st.date_input(
                "Select analysis period",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="analysis_date_range"
            )

        st.divider()

        # ----------------------------------------------------
        # RUN MODEL BUTTON
        # ----------------------------------------------------

        run_model = st.button(
            "▶ Run Model",
            type="primary",
            use_container_width=True,
            key="run_model"
        )

        # ----------------------------------------------------
        # RESET APPLICATION BUTTON (MOVED BELOW RUN MODEL)
        # ----------------------------------------------------

        if st.button(
            "🔄 Reset Application",
            use_container_width=True,
            key="reset_application"
        ):

            st.cache_data.clear()

            for key in list(st.session_state.keys()):
                del st.session_state[key]

            st.rerun()

    if selected_bank is None:

        st.info(
            "Please select a stock from the sidebar."
        )

        return

    if not run_model:

        st.info(
            "Complete your inputs and click **Run Model** "
            "to display all analysis results."
        )

        return

    # ========================================================
    # VALIDATION
    # ========================================================

    if fast_ma >= slow_ma:

        st.error(
            "Fast SMA should be smaller than Slow SMA."
        )

        return

    if ema_fast >= ema_slow:

        st.error(
            "Fast EMA should be smaller than Slow EMA."
        )

        return

    if rsi_low >= rsi_high:

        st.error(
            "RSI oversold threshold must be below overbought threshold."
        )

        return

    if (
        not isinstance(date_range, (tuple, list))
        or len(date_range) != 2
    ):

        st.error(
            "Please select both start and end dates."
        )

        return

    start_date, end_date = date_range

    if start_date > end_date:

        st.error(
            "Start date cannot be after end date."
        )

        return

    # ========================================================
    # YAHOO FINANCE DOWNLOAD
    # ========================================================

    if source_mode == "Yahoo Finance Data":

        with st.spinner(
            "Downloading the last 5 years of daily stock "
            "and NIFTY 50 data..."
        ):

            try:

                prices, downloaded_returns = download_yahoo_data(
                    yahoo_tickers,
                    start_date,
                    end_date
                )

            except Exception as exc:

                st.error(
                    f"Yahoo Finance download failed: {exc}"
                )

                return

        # Rename the NIFTY ticker.

        if BENCHMARK_TICKER in prices.columns:

            prices = prices.rename(
                columns={
                    BENCHMARK_TICKER: BENCHMARK_NAME
                }
            )

        benchmark_col = BENCHMARK_NAME

        stock_columns = [
            c for c in prices.columns
            if c != benchmark_col
        ]

        missing_tickers = [
            ticker for ticker in yahoo_tickers
            if ticker not in downloaded_returns.columns
        ]

        if missing_tickers:

            st.warning(
                "The following tickers did not return data: "
                + ", ".join(missing_tickers)
            )

        if selected_bank not in prices.columns:

            st.error(
                f"Data could not be downloaded for {selected_bank}. "
                "Please verify the ticker symbol."
            )

            return

        if benchmark_col not in prices.columns:

            st.error(
                "NIFTY 50 data could not be downloaded. "
                "Please try again."
            )

            return

        st.success(
            f"Successfully downloaded data for "
            f"{len(stock_columns)} stock(s) and NIFTY 50."
        )

        with st.expander(
            "View downloaded Yahoo Finance data"
        ):

            st.write("Adjusted daily closing prices")

            st.dataframe(
                prices.tail(10),
                use_container_width=True
            )

            st.write("Calculated daily returns")

            st.dataframe(
                prices.pct_change().tail(10),
                use_container_width=True
            )

    # ========================================================
    # FILTER SELECTED STOCK
    # ========================================================

    selected_prices = prices[selected_bank].dropna()

    selected_prices = selected_prices.loc[
        (selected_prices.index.date >= start_date)
        & (selected_prices.index.date <= end_date)
    ]

    required_observations = (
        max(
            int(slow_ma),
            int(ema_slow),
            int(rsi_period)
        ) + 5
    )

    if len(selected_prices) < required_observations:

        st.error(
            f"Only {len(selected_prices)} observations are available. "
            f"At least {required_observations} are required. "
            "Select a wider date range or reduce indicator periods."
        )

        return

    # ========================================================
    # CALCULATE INDICATORS AND SIGNALS
    # ========================================================

    full_indicators = calculate_indicators(
        selected_prices,
        fast_ma=int(fast_ma),
        slow_ma=int(slow_ma),
        ema_fast=int(ema_fast),
        ema_slow=int(ema_slow),
        rsi_period=int(rsi_period)
    )

    full_signals = generate_signals(
        full_indicators,
        strategy,
        int(fast_ma),
        int(slow_ma),
        int(rsi_low),
        int(rsi_high)
    )

    analysis = full_signals.copy()

    if len(analysis) < 3:

        st.error(
            "Insufficient data for analysis."
        )

        return

    # ========================================================
    # BACKTEST
    # ========================================================

    bt = run_backtest(
        analysis,
        float(initial_capital),
        float(transaction_cost)
    )

    metrics = calculate_metrics(
        bt,
        float(initial_capital)
    )

    recommendation, recommendation_text = (
        latest_recommendation(bt)
    )

    last = bt.iloc[-1]

    # ========================================================
    # DISPLAY MAIN RESULTS
    # ========================================================

    st.divider()

    st.subheader(
        f"{selected_bank} | {strategy}"
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Latest Close",
        f"₹{last['Close']:,.2f}"
    )

    c2.metric(
        "Latest RSI",
        fmt_num(last["RSI"])
    )

    c3.metric(
        "Strategy Return",
        fmt_pct(metrics["Total Return"])
    )

    c4.metric(
        "Buy & Hold Return",
        fmt_pct(metrics["Buy & Hold Return"])
    )

    c5.metric(
        "Sharpe Ratio",
        fmt_num(metrics["Sharpe Ratio"])
    )

    if recommendation == "BUY":

        st.success(
            f"Recommendation: {recommendation} — "
            f"{recommendation_text}"
        )

    elif recommendation == "SELL":

        st.error(
            f"Recommendation: {recommendation} — "
            f"{recommendation_text}"
        )

    else:

        st.info(
            f"Recommendation: {recommendation} — "
            f"{recommendation_text}"
        )

    st.caption(
        f"Signal date: {bt.index[-1].date()} | "
        f"Observations: {len(bt):,}"
    )

    # ========================================================
    # RESULTS TABS
    # ========================================================

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Technical Analysis",
        "Backtesting",
        "Trade History",
        "Bank Comparison",
        "Recommendations"
    ])

    # ========================================================
    # TAB 1: TECHNICAL ANALYSIS
    # ========================================================

    with tab1:

        st.subheader(
            "Closing Price and Moving Averages"
        )

        fig_price = go.Figure()

        fig_price.add_trace(go.Scatter(
            x=bt.index,
            y=bt["Close"],
            name="Closing Price",
            line=dict(
                color="#E5E7EB",
                width=2.5
            )
        ))

        fig_price.add_trace(go.Scatter(
            x=bt.index,
            y=bt["SMA_Fast"],
            name=f"SMA {fast_ma}",
            line=dict(
                color="#00C2A8",
                width=2
            )
        ))

        fig_price.add_trace(go.Scatter(
            x=bt.index,
            y=bt["SMA_Slow"],
            name=f"SMA {slow_ma}",
            line=dict(
                color="#FF9F1C",
                width=2
            )
        ))

        fig_price.add_trace(go.Scatter(
            x=bt.index,
            y=bt["EMA_Fast"],
            name=f"EMA {ema_fast}",
            line=dict(
                color="#A78BFA",
                dash="dot"
            )
        ))

        fig_price.add_trace(go.Scatter(
            x=bt.index,
            y=bt["EMA_Slow"],
            name=f"EMA {ema_slow}",
            line=dict(
                color="#F472B6",
                dash="dot"
            )
        ))

        position_change = (
            bt["Position"].diff().fillna(
                bt["Position"]
            )
        )

        buys = bt[position_change > 0]
        sells = bt[position_change < 0]

        fig_price.add_trace(go.Scatter(
            x=buys.index,
            y=buys["Close"],
            mode="markers",
            name="BUY",
            marker=dict(
                symbol="triangle-up",
                size=10,
                color="#22C55E"
            )
        ))

        fig_price.add_trace(go.Scatter(
            x=sells.index,
            y=sells["Close"],
            mode="markers",
            name="SELL",
            marker=dict(
                symbol="triangle-down",
                size=10,
                color="#EF4444"
            )
        ))

        fig_price.update_layout(
            title="Closing Price, Moving Averages and Trading Signals",
            yaxis_title="Price (₹)",
            height=520,
            hovermode="x unified"
        )

        st.plotly_chart(
            fig_price,
            use_container_width=True
        )

        # MACD

        st.subheader("MACD")

        fig_macd = go.Figure()

        fig_macd.add_trace(go.Scatter(
            x=bt.index,
            y=bt["MACD"],
            name="MACD",
            line=dict(
                color="#38BDF8",
                width=2
            )
        ))

        fig_macd.add_trace(go.Scatter(
            x=bt.index,
            y=bt["MACD_Signal"],
            name="Signal Line",
            line=dict(
                color="#F59E0B",
                width=2
            )
        ))

        fig_macd.add_trace(go.Bar(
            x=bt.index,
            y=bt["MACD_Hist"],
            name="Histogram"
        ))

        fig_macd.add_hline(
            y=0,
            line_dash="dash",
            line_color="gray"
        )

        fig_macd.update_layout(
            title="MACD (12, 26, 9)",
            height=330,
            hovermode="x unified"
        )

        st.plotly_chart(
            fig_macd,
            use_container_width=True
        )

        # RSI

        st.subheader(
            "Relative Strength Index"
        )

        fig_rsi = go.Figure()

        fig_rsi.add_trace(go.Scatter(
            x=bt.index,
            y=bt["RSI"],
            name="RSI",
            line=dict(
                color="#22D3EE",
                width=2
            )
        ))

        fig_rsi.add_hline(
            y=rsi_high,
            line_dash="dash",
            line_color="red",
            annotation_text="Overbought"
        )

        fig_rsi.add_hline(
            y=rsi_low,
            line_dash="dash",
            line_color="green",
            annotation_text="Oversold"
        )

        fig_rsi.add_hline(
            y=50,
            line_dash="dot",
            line_color="gray"
        )

        fig_rsi.update_yaxes(
            range=[0, 100]
        )

        fig_rsi.update_layout(
            title="RSI",
            height=300,
            hovermode="x unified"
        )

        st.plotly_chart(
            fig_rsi,
            use_container_width=True
        )

        st.subheader(
            "Latest Indicator Readings"
        )

        indicator_columns = [
            "Close",
            "SMA_Fast",
            "SMA_Slow",
            "EMA_Fast",
            "EMA_Slow",
            "MACD",
            "MACD_Signal",
            "RSI"
        ]

        st.dataframe(
            bt[indicator_columns].tail(10).round(3),
            use_container_width=True
        )

    # ========================================================
    # TAB 2: BACKTESTING
    # ========================================================

    with tab2:

        st.subheader(
            "Strategy Performance"
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Final Portfolio Value",
            f"₹{metrics['Final Value']:,.2f}"
        )

        m2.metric(
            "CAGR",
            fmt_pct(metrics["CAGR"])
        )

        m3.metric(
            "Annualized Volatility",
            fmt_pct(metrics["Annualized Volatility"])
        )

        m4.metric(
            "Maximum Drawdown",
            fmt_pct(metrics["Maximum Drawdown"])
        )

        m5, m6, m7, m8 = st.columns(4)

        m5.metric(
            "Sortino Ratio",
            fmt_num(metrics["Sortino Ratio"])
        )

        m6.metric(
            "Completed Trades",
            str(metrics["Completed Trades"])
        )

        m7.metric(
            "Win Rate",
            "—" if pd.isna(metrics["Win Rate"])
            else f"{metrics['Win Rate']:.2f}%"
        )

        m8.metric(
            "Profit Factor",
            fmt_num(metrics["Profit Factor"])
        )

        # Equity curve

        fig_equity = go.Figure()

        fig_equity.add_trace(go.Scatter(
            x=bt.index,
            y=bt["Strategy_Equity"],
            name="Algorithmic Strategy",
            line=dict(
                color="#2563EB",
                width=2.6
            )
        ))

        fig_equity.add_trace(go.Scatter(
            x=bt.index,
            y=bt["BuyHold_Equity"],
            name="Buy & Hold",
            line=dict(
                color="#F97316",
                width=2.4,
                dash="dash"
            )
        ))

        fig_equity.update_layout(
            title="Portfolio Value: Algorithm vs Buy & Hold",
            yaxis_title="Portfolio Value (₹)",
            height=430,
            hovermode="x unified"
        )

        st.plotly_chart(
            fig_equity,
            use_container_width=True
        )

        # Drawdown

        fig_drawdown = go.Figure()

        fig_drawdown.add_trace(go.Scatter(
            x=bt.index,
            y=bt["Drawdown"] * 100,
            name="Drawdown",
            fill="tozeroy",
            line=dict(
                color="#EF4444"
            ),
            fillcolor="rgba(239,68,68,0.18)"
        ))

        fig_drawdown.update_layout(
            title="Strategy Drawdown",
            yaxis_title="Drawdown (%)",
            height=300
        )

        st.plotly_chart(
            fig_drawdown,
            use_container_width=True
        )

        # NIFTY comparison

        if benchmark_col is not None:

            nifty = prices.loc[
                (prices.index.date >= start_date)
                & (prices.index.date <= end_date),
                benchmark_col
            ].dropna()

            if len(nifty) > 1:

                nifty_returns = (
                    nifty.pct_change().fillna(0)
                )

                nifty_equity = (
                    initial_capital
                    * (1 + nifty_returns).cumprod()
                )

                nifty_aligned = nifty_equity.reindex(
                    bt.index
                ).ffill()

                fig_compare = go.Figure()

                fig_compare.add_trace(go.Scatter(
                    x=bt.index,
                    y=bt["Strategy_Equity"],
                    name="Algorithmic Strategy"
                ))

                fig_compare.add_trace(go.Scatter(
                    x=bt.index,
                    y=bt["BuyHold_Equity"],
                    name=f"{selected_bank} Buy & Hold",
                    line=dict(
                        dash="dash"
                    )
                ))

                fig_compare.add_trace(go.Scatter(
                    x=bt.index,
                    y=nifty_aligned,
                    name="NIFTY 50 Buy & Hold",
                    line=dict(
                        dash="dot",
                        color="#A78BFA"
                    )
                ))

                fig_compare.update_layout(
                    title="Strategy vs Stock vs NIFTY 50",
                    yaxis_title="Portfolio Value (₹)",
                    height=430,
                    hovermode="x unified"
                )

                st.plotly_chart(
                    fig_compare,
                    use_container_width=True
                )

                nifty_return = (
                    nifty_equity.iloc[-1]
                    / initial_capital - 1
                )

                st.metric(
                    "NIFTY 50 Buy & Hold Return",
                    fmt_pct(nifty_return)
                )

            else:

                st.warning(
                    "Insufficient NIFTY 50 data for comparison."
                )

        else:

            st.info(
                "NIFTY 50 benchmark was not detected in the dataset."
            )

        st.caption(
            "Sharpe and Sortino assume a zero risk-free rate. "
            "Volatility is annualized using 252 trading days."
        )

    # ========================================================
    # TAB 3: TRADE HISTORY
    # ========================================================

    with tab3:

        st.subheader(
            "Historical Trading Signals"
        )

        signal_rows = bt[
            bt["Signal"] != 0
        ][[
            "Close",
            "SMA_Fast",
            "SMA_Slow",
            "MACD",
            "MACD_Signal",
            "RSI",
            "Signal"
        ]].copy()

        signal_rows["Action"] = (
            signal_rows["Signal"].map({
                1: "BUY",
                -1: "SELL"
            })
        )

        st.dataframe(
            signal_rows.sort_index(
                ascending=False
            ).round(3),
            use_container_width=True
        )

        trade_log, open_trade = build_trade_log(bt)

        st.subheader(
            "Completed Trades"
        )

        if trade_log.empty:

            st.info(
                "No completed trades were generated."
            )

        else:

            st.dataframe(
                trade_log,
                use_container_width=True
            )

            st.download_button(
                "Download Trade History CSV",
                data=trade_log.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name=f"{selected_bank}_trade_history.csv",
                mime="text/csv"
            )

        if open_trade is not None:

            st.info(
                f"An open position remains from "
                f"{open_trade.date()}. "
                "It is not counted as a completed trade."
            )

    # ========================================================
    # TAB 4: BANK COMPARISON
    # ========================================================

    with tab4:

        st.subheader(
            "Compare Available Stocks"
        )

        comparison_rows = []

        for bank in stock_columns:

            series = prices[bank].dropna()

            series = series.loc[
                (series.index.date >= start_date)
                & (series.index.date <= end_date)
            ]

            required = max(
                int(slow_ma),
                int(ema_slow),
                int(rsi_period)
            ) + 5

            if len(series) < required:
                continue

            ind = calculate_indicators(
                series,
                int(fast_ma),
                int(slow_ma),
                int(ema_fast),
                int(ema_slow),
                9,
                int(rsi_period)
            )

            sig = generate_signals(
                ind,
                strategy,
                int(fast_ma),
                int(slow_ma),
                int(rsi_low),
                int(rsi_high)
            )

            bank_bt = run_backtest(
                sig,
                float(initial_capital),
                float(transaction_cost)
            )

            bank_metrics = calculate_metrics(
                bank_bt,
                float(initial_capital)
            )

            action, _ = latest_recommendation(
                bank_bt
            )

            comparison_rows.append({
                "Stock": bank,
                "Latest Close": bank_bt["Close"].iloc[-1],
                "Latest RSI": bank_bt["RSI"].iloc[-1],
                "Signal": action,
                "Strategy Return %": (
                    bank_metrics["Total Return"] * 100
                ),
                "Buy & Hold Return %": (
                    bank_metrics["Buy & Hold Return"] * 100
                ),
                "Sharpe Ratio": bank_metrics["Sharpe Ratio"],
                "Max Drawdown %": (
                    bank_metrics["Maximum Drawdown"] * 100
                ),
                "Trades": bank_metrics["Completed Trades"]
            })

        comparison = pd.DataFrame(
            comparison_rows
        )

        if comparison.empty:

            st.warning(
                "Not enough data to compare the available stocks."
            )

        else:

            st.dataframe(
                comparison.round(2),
                use_container_width=True
            )

            fig_banks = go.Figure()

            for i, bank in enumerate(stock_columns):

                series = prices[bank].dropna()

                series = series.loc[
                    (series.index.date >= start_date)
                    & (series.index.date <= end_date)
                ]

                if len(series) > 1:

                    normalized = (
                        series / series.iloc[0] - 1
                    ) * 100

                    fig_banks.add_trace(go.Scatter(
                        x=normalized.index,
                        y=normalized.values,
                        name=bank,
                        line=dict(
                            color=BANK_PALETTE[
                                i % len(BANK_PALETTE)
                            ],
                            width=2.2
                        )
                    ))

            fig_banks.update_layout(
                title="Stock Price Performance (Rebased to 0%)",
                yaxis_title="Return (%)",
                height=430,
                hovermode="x unified"
            )

            st.plotly_chart(
                fig_banks,
                use_container_width=True
            )

    # ========================================================
    # TAB 5: RECOMMENDATIONS
    # ========================================================

    with tab5:

        st.subheader(
            "Automated Interpretation and Suggestions"
        )

        comments = []

        if (
            pd.notna(last["SMA_Fast"])
            and pd.notna(last["SMA_Slow"])
        ):

            if last["SMA_Fast"] > last["SMA_Slow"]:

                comments.append(
                    "Positive moving-average trend: "
                    "Fast SMA is above Slow SMA."
                )

            else:

                comments.append(
                    "Weak or negative moving-average trend: "
                    "Fast SMA is below Slow SMA."
                )

        if pd.notna(last["RSI"]):

            if last["RSI"] >= rsi_high:

                comments.append(
                    "RSI is in the selected overbought zone."
                )

            elif last["RSI"] <= rsi_low:

                comments.append(
                    "RSI is in the selected oversold zone."
                )

            elif last["RSI"] > 50:

                comments.append(
                    "RSI momentum is above the 50 midpoint."
                )

            else:

                comments.append(
                    "RSI momentum is below the 50 midpoint."
                )

        if (
            pd.notna(last["MACD"])
            and pd.notna(last["MACD_Signal"])
        ):

            if last["MACD"] > last["MACD_Signal"]:

                comments.append(
                    "MACD is above its signal line."
                )

            else:

                comments.append(
                    "MACD is below its signal line."
                )

        for comment in comments:
            st.markdown(f"- {comment}")

        st.markdown(
            "#### Suggested Improvements"
        )

        suggestions = [
            "Compare all strategies using the same historical period.",
            "Keep a chronological out-of-sample testing period.",
            "Test reasonable SMA, EMA and RSI settings.",
            "Include brokerage, taxes, spread and slippage.",
            "Review trade count, win rate, profit factor and drawdown together.",
            "Compare performance with stock Buy & Hold and NIFTY 50.",
            "Use identical dates for fair benchmark comparison.",
            "Treat BUY/SELL/HOLD as research signals, not guaranteed predictions."
        ]

        for suggestion in suggestions:
            st.markdown(f"- {suggestion}")

        st.markdown(
            "#### Current Strategy Assessment"
        )

        if (
            metrics["Total Return"]
            > metrics["Buy & Hold Return"]
        ):

            st.success(
                "The strategy outperformed stock Buy & Hold "
                "over the selected historical period."
            )

        else:

            st.warning(
                "The strategy did not outperform stock Buy & Hold "
                "over the selected historical period."
            )

        if (
            pd.notna(metrics["Sharpe Ratio"])
            and metrics["Sharpe Ratio"] < 1
        ):

            st.info(
                "The historical Sharpe ratio is below 1."
            )

        if abs(metrics["Maximum Drawdown"]) > 0.20:

            st.warning(
                "Historical maximum drawdown exceeds 20%."
            )

        st.caption(
            "All recommendations are based on historical observations "
            "and do not guarantee future performance."
        )

    # ========================================================
    # DATA CHECKS AND METHODOLOGY
    # ========================================================

    with st.expander(
        "Data Checks and Methodology"
    ):

        st.write(
            "**Selected Data Source:**",
            source_mode
        )

        st.write(
            "**Available Columns:**",
            list(prices.columns)
        )

        st.write(
            "**Detected Benchmark:**",
            benchmark_col if benchmark_col else "Not detected"
        )

        st.write(
            "**Data Coverage:**",
            f"{prices.index.min().date()} to "
            f"{prices.index.max().date()}"
        )

        st.write(
            "**Number of Observations:**",
            len(prices)
        )

        st.write("**Missing Values:**")

        st.dataframe(
            prices.isna().sum().rename(
                "Missing Rows"
            ).to_frame()
        )

        st.markdown("""
        **Methodology**

        - Yahoo Finance data is downloaded using a daily interval.
        - Yahoo Finance uses adjusted closing prices.
        - Last five years is the default Yahoo Finance period.
        - Daily returns are calculated using percentage changes.
        - Technical indicators use closing prices.
        - Trading positions are applied from the next trading day.
        - BUY enters a long position.
        - SELL exits a long position.
        - HOLD maintains the existing position.
        - Transaction costs are applied when exposure changes.
        - Short selling is not included.
        - NIFTY 50 is used as the benchmark.
        - Benchmark index returns do not include dividends.
        """)


# ============================================================
# 10. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    st.set_page_config(
        page_title="Bank Algo Trading Analytics",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    run_app()