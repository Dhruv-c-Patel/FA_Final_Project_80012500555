
# ================================================================
# FINventure - DISTRIBUTED LAG MODEL
# Standalone + FINventure integrated version
#
# Dependencies:
# pip install streamlit pandas numpy openpyxl statsmodels scipy
# ================================================================

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import statsmodels.api as sm
from scipy.stats import f as f_dist


# ================================================================
# 1. PATHS AND CONFIGURATION
# ================================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Data" / "Data_Lag.csv"

BANK_RETURN_COLUMNS = {
    "Karnataka Bank": "Karnataka_Bank",
    "Ujjivan SFB": "Ujjivan_SFB",
    "HDFC Bank": "HDFC_Bank",
    "AU Small Finance Bank": "AU_Small_Finance_Bank",
    "SBI": "SBI",
}

FACTOR_RETURN_COLUMNS = {
    "Nifty 50": "Nifty_50",
    "USD/INR": "USD_INR",
    "Brent Crude": "Brent_Crude",
}


# ================================================================
# 2. HELPER FUNCTIONS
# ================================================================

def read_uploaded_file(file):

    filename = file.name.lower()

    if filename.endswith(".csv"):
        return pd.read_csv(file)

    excel_file = pd.ExcelFile(file)

    preferred_sheets = [
        "Prices_and_Returns",
        "Combined_Data"
    ]

    for sheet in preferred_sheets:

        if sheet in excel_file.sheet_names:
            return pd.read_excel(
                excel_file,
                sheet_name=sheet
            )

    return pd.read_excel(
        excel_file,
        sheet_name=excel_file.sheet_names[0]
    )


def read_default_file():

    if DATA_FILE.exists():

        return (
            pd.read_csv(DATA_FILE),
            DATA_FILE
        )

    raise FileNotFoundError(
        "Data_Lag.csv was not found.\n"
        "Place the file inside the Data folder next to this module.\n"
        f"Expected location: {DATA_FILE}"
    )


def find_date_column(columns):

    for candidate in [
        "Date",
        "date",
        "DATE",
        "Datetime",
        "datetime"
    ]:

        if candidate in columns:
            return candidate

    return "(No date column)"


def clean_return_column(series):

    # Data already contains daily returns.
    # Do not calculate pct_change() again.

    return pd.to_numeric(
        series,
        errors="coerce"
    )


def reset_application():

    # Clear all session-state values, including upload,
    # selections, execution status and previous results.

    for key in list(st.session_state.keys()):
        del st.session_state[key]

    st.rerun()


# ================================================================
# 3. MAIN APPLICATION
# ================================================================

def run_app():

    st.title(
        "Distributed Lag Model – Bank / Stock Returns"
    )

    st.caption(
        "Restricted vs unrestricted finite distributed lag models"
    )

    st.markdown("---")

    # ============================================================
    # 4. LEFT SIDEBAR - INPUTS
    # ============================================================

    st.sidebar.title("Model Configuration")

    st.sidebar.caption(
        "Configure the dataset and model parameters."
    )

    st.sidebar.divider()

    # ------------------------------------------------------------
    # 4.1 DATA SOURCE
    # ------------------------------------------------------------

    st.sidebar.subheader("1. Choose Data Source")

    data_mode = st.sidebar.radio(
        "Select your data source",
        options=[
            "Use default data",
            "Upload your data"
        ],
        index=None,
        key="dlm_data_mode"
    )

    raw = None
    source_description = ""
    date_col = "(No date column)"

    bank_cols = {}
    factor_cols = {}

    data_ready = False

    # ------------------------------------------------------------
    # 4.2 DEFAULT DATA
    # ------------------------------------------------------------

    if data_mode == "Use default data":

        try:

            raw, default_path = read_default_file()

            raw.columns = [
                str(col).strip()
                for col in raw.columns
            ]

            all_columns = list(raw.columns)

            source_description = (
                f"Default dataset: {default_path.name}"
            )

            date_col = find_date_column(
                all_columns
            )

            missing_bank_columns = [
                col
                for col in BANK_RETURN_COLUMNS.values()
                if col not in all_columns
            ]

            missing_factor_columns = [
                col
                for col in FACTOR_RETURN_COLUMNS.values()
                if col not in all_columns
            ]

            if (
                missing_bank_columns
                or missing_factor_columns
            ):

                st.sidebar.error(
                    "The default dataset is missing expected columns."
                )

                if missing_bank_columns:

                    st.sidebar.write(
                        "Missing bank columns:",
                        missing_bank_columns
                    )

                if missing_factor_columns:

                    st.sidebar.write(
                        "Missing explanatory columns:",
                        missing_factor_columns
                    )

            else:

                bank_cols = BANK_RETURN_COLUMNS.copy()

                factor_cols = FACTOR_RETURN_COLUMNS.copy()

                data_ready = True

                st.sidebar.success(
                    f"Dataset detected: {default_path.name}"
                )

                st.sidebar.caption(
                    "Existing daily returns will be used directly."
                )

        except Exception as exc:

            st.sidebar.error(
                f"Default dataset error: {exc}"
            )

    # ------------------------------------------------------------
    # 4.3 UPLOAD DATA
    # ------------------------------------------------------------

    elif data_mode == "Upload your data":

        uploaded_file = st.sidebar.file_uploader(
            "Upload cleaned CSV or Excel file",
            type=[
                "csv",
                "xlsx",
                "xls"
            ],
            key="dlm_user_upload"
        )

        if uploaded_file is not None:

            try:

                raw = read_uploaded_file(
                    uploaded_file
                )

                raw.columns = [
                    str(col).strip()
                    for col in raw.columns
                ]

                all_columns = list(raw.columns)

                source_description = (
                    f"Uploaded dataset: {uploaded_file.name}"
                )

                data_ready = True

                st.sidebar.success(
                    f"Uploaded: {uploaded_file.name}"
                )

                # ------------------------------------------------
                # DATE MAPPING
                # ------------------------------------------------

                st.sidebar.subheader(
                    "2. Confirm Column Mapping"
                )

                detected_date = find_date_column(
                    all_columns
                )

                date_options = (
                    ["(No date column)"] + all_columns
                )

                date_index = (
                    date_options.index(detected_date)
                    if detected_date in date_options
                    else 0
                )

                date_col = st.sidebar.selectbox(
                    "Date column",
                    options=date_options,
                    index=date_index,
                    key="dlm_upload_date_column"
                )

                # ------------------------------------------------
                # BANK MAPPING
                # ------------------------------------------------

                st.sidebar.markdown(
                    "**Dependent Variables – Banks / Stocks**"
                )

                def select_return_column(
                    label,
                    preferred_column
                ):

                    default_index = (
                        all_columns.index(preferred_column)
                        if preferred_column in all_columns
                        else 0
                    )

                    return st.sidebar.selectbox(
                        label,
                        options=all_columns,
                        index=default_index,
                        key=f"dlm_map_{label}"
                    )

                bank_cols = {}

                for bank, return_column in BANK_RETURN_COLUMNS.items():

                    bank_cols[bank] = select_return_column(
                        f"{bank} – return column",
                        return_column
                    )

                # ------------------------------------------------
                # EXPLANATORY VARIABLE MAPPING
                # ------------------------------------------------

                st.sidebar.markdown(
                    "**Explanatory Variables**"
                )

                factor_cols = {}

                for factor, return_column in FACTOR_RETURN_COLUMNS.items():

                    factor_cols[factor] = select_return_column(
                        f"{factor} – return column",
                        return_column
                    )

                st.sidebar.caption(
                    "Choose columns containing daily returns, "
                    "not closing prices. The application will not "
                    "calculate returns again."
                )

            except Exception as exc:

                data_ready = False

                st.sidebar.error(
                    f"Could not read uploaded file: {exc}"
                )

    # ------------------------------------------------------------
    # 4.4 MODEL SETTINGS
    # ------------------------------------------------------------

    st.sidebar.divider()

    st.sidebar.subheader("3. Model Settings")

    max_lag = st.sidebar.selectbox(
        "Maximum lag (trading days)",
        options=[
            1, 2, 3, 4, 5
        ],
        index=1,
        key="dlm_maximum_lag"
    )

    alpha = st.sidebar.selectbox(
        "Significance level",
        options=[
            0.01, 0.05, 0.10
        ],
        index=1,
        format_func=lambda value: f"{value:.0%}",
        key="dlm_significance_level"
    )

    # ------------------------------------------------------------
    # 4.5 BANK / STOCK SELECTION
    # ------------------------------------------------------------

    st.sidebar.divider()

    st.sidebar.subheader(
        "4. Select Banks / Stocks"
    )

    available_assets = list(
        bank_cols.keys()
    )

    selected_banks = st.sidebar.multiselect(
        "Choose banks / stocks",
        options=available_assets,
        default=[],
        key="dlm_selected_assets"
    )

    st.sidebar.caption(
        "Select one or more banks. At least two are required "
        "for the combined pooled model."
    )

    # ------------------------------------------------------------
    # 4.6 RUN AND RESET BUTTONS
    # ------------------------------------------------------------

    st.sidebar.divider()

    run_models = st.sidebar.button(
        "▶ Run Model",
        type="primary",
        use_container_width=True,
        key="dlm_run_model"
    )

    reset_clicked = st.sidebar.button(
        "↻ Reset Application",
        use_container_width=True,
        key="dlm_reset"
    )

    if reset_clicked:

        reset_application()

    # Record execution request.

    if run_models:

        st.session_state["dlm_has_run"] = True

    has_run = st.session_state.get(
        "dlm_has_run",
        False
    )

    # ============================================================
    # 5. INITIAL LANDING SCREEN
    # ============================================================

    if not has_run:

        st.info(
            "Welcome to the Distributed Lag Model module. "
            "Configure the inputs using the left sidebar and "
            "click Run Model to generate the results."
        )

        st.markdown(
            """
            ### Analysis available

            1. Individual restricted and unrestricted models.
            2. Combined pooled fixed-effect model.
            3. Nested-model F-test statistics.
            4. Gamma 1, Gamma 2 and Lambda.
            5. Cumulative effects and lag measures.
            6. OLS regression summaries.
            7. Downloadable CSV results.

            **Important:** The application uses existing daily-return
            columns directly. It does not calculate percentage changes
            again.
            """
        )

        return

    # ============================================================
    # 6. INPUT VALIDATION
    # ============================================================

    if data_mode is None:

        st.error(
            "Please select a data source from the left sidebar."
        )

        return

    if not data_ready or raw is None:

        st.error(
            "Please provide a valid dataset before running the model."
        )

        return

    if not selected_banks:

        st.error(
            "Please select at least one bank / stock "
            "from the left sidebar."
        )

        return

    if (
        not factor_cols
        or set(factor_cols.keys()) != set(FACTOR_RETURN_COLUMNS.keys())
    ):

        st.error(
            "Explanatory-variable mapping is incomplete."
        )

        return

    # ============================================================
    # 7. PREPARE DATA
    # ============================================================

    work = raw.copy()

    if date_col != "(No date column)":

        work["_date"] = pd.to_datetime(
            work[date_col],
            errors="coerce"
        )

        work = work.dropna(
            subset=["_date"]
        ).sort_values("_date")

    else:

        work["_date"] = np.arange(
            len(work)
        )

    for bank in selected_banks:

        work[f"Y_{bank}"] = clean_return_column(
            work[bank_cols[bank]]
        )

    for factor, col in factor_cols.items():

        work[f"X_{factor}"] = clean_return_column(
            work[col]
        )

    work = work.replace(
        [np.inf, -np.inf],
        np.nan
    )

    work = work.sort_values(
        "_date"
    ).reset_index(drop=True)

    factor_labels = list(
        FACTOR_RETURN_COLUMNS.keys()
    )

    required_columns = (
        [f"Y_{bank}" for bank in selected_banks]
        +
        [f"X_{factor}" for factor in factor_labels]
    )

    empty_columns = [
        col
        for col in required_columns
        if (
            col not in work.columns
            or work[col].notna().sum() == 0
        )
    ]

    if empty_columns:

        st.error(
            "The following selected columns contain no usable "
            "numeric return values: "
            + ", ".join(empty_columns)
        )

        return

    # ============================================================
    # 8. DATASET OVERVIEW
    # ============================================================

    st.header("1. Dataset Overview")

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Rows in source data",
        f"{len(raw):,}"
    )

    m2.metric(
        "Banks / Stocks Selected",
        len(selected_banks)
    )

    m3.metric(
        "Maximum Lag",
        max_lag
    )

    st.caption(
        source_description
    )

    with st.expander(
        "Preview of data used in the model"
    ):

        preview_columns = (
            ["_date"] + required_columns
        )

        st.dataframe(
            work[preview_columns].head(15),
            use_container_width=True
        )

    # ============================================================
    # 9. MODEL FUNCTIONS
    # ============================================================

    def make_design(
        frame,
        bank,
        factors,
        lag_order
    ):

        """Create current and lagged explanatory variables."""

        data = pd.DataFrame({
            "Y": frame[f"Y_{bank}"]
        })

        for factor in factors:

            data[factor] = frame[f"X_{factor}"]

            for lag in range(
                1,
                lag_order + 1
            ):

                data[f"{factor}_L{lag}"] = (
                    frame[f"X_{factor}"].shift(lag)
                )

        return (
            data.replace(
                [np.inf, -np.inf],
                np.nan
            )
            .dropna()
            .reset_index(drop=True)
        )

    def nested_fit(
        data,
        lag_order,
        significance,
        factors,
        pooled=False
    ):

        """
        Restricted:
            Y = constant + current X variables

        Unrestricted:
            Y = constant + current X variables
                + lagged X variables

        Pooled:
            Includes bank / stock fixed-effect intercepts.
        """

        lag_columns = [
            f"{factor}_L{lag}"
            for factor in factors
            for lag in range(
                1,
                lag_order + 1
            )
        ]

        model_data = data.copy()

        fixed_effects = []

        if pooled:

            dummies = pd.get_dummies(
                model_data["Bank"],
                prefix="Asset",
                drop_first=True,
                dtype=float
            )

            model_data = pd.concat(
                [
                    model_data.reset_index(drop=True),
                    dummies.reset_index(drop=True)
                ],
                axis=1
            )

            fixed_effects = list(
                dummies.columns
            )

        y = pd.to_numeric(
            model_data["Y"],
            errors="coerce"
        )

        restricted_columns = (
            factors + fixed_effects
        )

        unrestricted_columns = (
            factors + lag_columns + fixed_effects
        )

        xr = sm.add_constant(
            model_data[restricted_columns].astype(float),
            has_constant="add"
        )

        xu = sm.add_constant(
            model_data[unrestricted_columns].astype(float),
            has_constant="add"
        )

        valid = (
            y.notna()
            & np.isfinite(y)
            & np.isfinite(xr).all(axis=1)
            & np.isfinite(xu).all(axis=1)
        )

        y = y.loc[valid]

        xr = xr.loc[valid]

        xu = xu.loc[valid]

        if len(y) == 0:

            raise ValueError(
                "No valid observations remain after data cleaning."
            )

        restricted_model = sm.OLS(
            y,
            xr
        ).fit()

        unrestricted_model = sm.OLS(
            y,
            xu
        ).fit()

        # --------------------------------------------------------
        # F-test calculations
        # --------------------------------------------------------

        sser = float(
            np.sum(
                restricted_model.resid ** 2
            )
        )

        sseur = float(
            np.sum(
                unrestricted_model.resid ** 2
            )
        )

        n = int(
            unrestricted_model.nobs
        )

        k = int(
            len(unrestricted_model.params)
        )

        q = len(lag_columns)

        df_num = q

        df_den = n - k

        if df_den <= 0:

            raise ValueError(
                "Not enough observations for this lag order "
                "and number of parameters. Reduce the maximum lag "
                "or use a longer dataset."
            )

        if q <= 0:

            raise ValueError(
                "At least one lag restriction is required."
            )

        f_stat = max(
            0.0,
            ((sser - sseur) / df_num)
            / (sseur / df_den)
        )

        f_critical = float(
            f_dist.ppf(
                1 - significance,
                df_num,
                df_den
            )
        )

        p_value = float(
            f_dist.sf(
                f_stat,
                df_num,
                df_den
            )
        )

        decision = (
            "Reject H0: lagged effects are jointly significant"
            if p_value < significance
            else
            "Fail to reject H0: insufficient evidence "
            "of joint lagged effects"
        )

        # --------------------------------------------------------
        # Lag measures
        # --------------------------------------------------------

        lag_rows = []

        for factor in factors:

            betas = [
                float(
                    unrestricted_model.params.get(
                        factor,
                        np.nan
                    )
                )
            ]

            betas += [
                float(
                    unrestricted_model.params.get(
                        f"{factor}_L{lag}",
                        np.nan
                    )
                )
                for lag in range(
                    1,
                    lag_order + 1
                )
            ]

            beta_array = np.asarray(
                betas,
                dtype=float
            )

            positions = np.arange(
                lag_order + 1,
                dtype=float
            )

            cumulative_effect = float(
                np.sum(beta_array)
            )

            gamma1 = (
                betas[1]
                if lag_order >= 1
                else np.nan
            )

            gamma2 = (
                betas[2]
                if lag_order >= 2
                else np.nan
            )

            lambda_value = (
                gamma2 / gamma1
                if (
                    lag_order >= 2
                    and abs(gamma1) > 1e-12
                )
                else np.nan
            )

            mean_lag = (
                float(
                    np.sum(
                        positions * beta_array
                    ) / cumulative_effect
                )
                if abs(cumulative_effect) > 1e-12
                else np.nan
            )

            absolute_sum = float(
                np.sum(
                    np.abs(beta_array)
                )
            )

            absolute_weighted_lag = (
                float(
                    np.sum(
                        positions * np.abs(beta_array)
                    ) / absolute_sum
                )
                if absolute_sum > 1e-12
                else np.nan
            )

            lag_rows.append({

                "Explanatory variable": factor,

                "Beta 0 (current)": betas[0],

                "Gamma 1 (lag 1)": gamma1,

                "Gamma 2 (lag 2)": gamma2,

                "Lambda (gamma2/gamma1)": lambda_value,

                "Cumulative effect (sum of betas)": (
                    cumulative_effect
                ),

                "Mean lag (signed)": mean_lag,

                "Absolute-weighted lag": (
                    absolute_weighted_lag
                )

            })

        # --------------------------------------------------------
        # Model statistics
        # --------------------------------------------------------

        stats = {

            "SSEr": sser,

            "SSEUr": sseur,

            "n": n,

            "k (UR parameters)": k,

            "q (restrictions)": q,

            "F statistic": f_stat,

            "Numerator df": df_num,

            "Denominator df": df_den,

            "F critical": f_critical,

            "p-value": p_value,

            "Significance level": significance,

            "Decision": decision

        }

        coefficients = pd.DataFrame({

            "Term": unrestricted_model.params.index,

            "Coefficient": unrestricted_model.params.values,

            "Std. Error": unrestricted_model.bse.values,

            "t statistic": unrestricted_model.tvalues.values,

            "p-value": unrestricted_model.pvalues.values

        })

        return (
            stats,
            pd.DataFrame(lag_rows),
            coefficients,
            restricted_model,
            unrestricted_model
        )

    # ============================================================
    # 10. INDIVIDUAL BANK / STOCK MODELS
    # ============================================================

    st.header(
        "2. Individual Bank / Stock Models"
    )

    st.caption(
        "Restricted model: current-day explanatory variables only. "
        "Unrestricted model: current-day and lagged explanatory variables. "
        "H0: all lagged explanatory-variable coefficients are jointly "
        "equal to zero."
    )

    individual_stats = []

    individual_lags = []

    individual_coefs = []

    for bank in selected_banks:

        try:

            design = make_design(
                work,
                bank,
                factor_labels,
                max_lag
            )

            (
                stats,
                lag_table,
                coef_table,
                restricted,
                unrestricted
            ) = nested_fit(
                design,
                max_lag,
                alpha,
                factor_labels,
                pooled=False
            )

            individual_stats.append({
                "Model": bank,
                **stats
            })

            lag_output = lag_table.copy()

            lag_output.insert(
                0,
                "Model",
                bank
            )

            individual_lags.append(
                lag_output
            )

            coef_output = coef_table.copy()

            coef_output.insert(
                0,
                "Model",
                bank
            )

            individual_coefs.append(
                coef_output
            )

            with st.expander(
                f"{bank} – Model Results",
                expanded=(len(selected_banks) == 1)
            ):

                a, b, c = st.columns(3)

                a.metric(
                    "Observations",
                    f'{stats["n"]:,}'
                )

                b.metric(
                    "F statistic",
                    f'{stats["F statistic"]:.4f}'
                )

                c.metric(
                    "p-value",
                    f'{stats["p-value"]:.6g}'
                )

                st.write(
                    "Restricted vs Unrestricted F-test"
                )

                st.dataframe(
                    pd.DataFrame([stats]),
                    use_container_width=True
                )

                st.write(
                    "Gamma, Lambda and Lag Measures"
                )

                st.dataframe(
                    lag_table,
                    use_container_width=True
                )

                st.write(
                    "Unrestricted Model Coefficients"
                )

                st.dataframe(
                    coef_table,
                    use_container_width=True
                )

                with st.expander(
                    "Restricted OLS Summary"
                ):

                    st.text(
                        restricted.summary().as_text()
                    )

                with st.expander(
                    "Unrestricted OLS Summary"
                ):

                    st.text(
                        unrestricted.summary().as_text()
                    )

        except Exception as exc:

            st.error(
                f"{bank}: {exc}"
            )

    # ============================================================
    # 11. COMBINED POOLED MODEL
    # ============================================================

    st.header(
        "3. Combined Pooled Model"
    )

    pooled_stats = None

    pooled_lags = None

    pooled_coefs = None

    if len(selected_banks) >= 2:

        try:

            pooled_blocks = []

            for bank in selected_banks:

                bank_data = make_design(
                    work,
                    bank,
                    factor_labels,
                    max_lag
                )

                bank_data["Bank"] = bank

                pooled_blocks.append(
                    bank_data
                )

            pooled_data = pd.concat(
                pooled_blocks,
                ignore_index=True
            )

            (
                pooled_stats,
                pooled_lags,
                pooled_coefs,
                pooled_restricted,
                pooled_unrestricted
            ) = nested_fit(
                pooled_data,
                max_lag,
                alpha,
                factor_labels,
                pooled=True
            )

            a, b, c = st.columns(3)

            a.metric(
                "Pooled Observations",
                f'{pooled_stats["n"]:,}'
            )

            b.metric(
                "F statistic",
                f'{pooled_stats["F statistic"]:.4f}'
            )

            c.metric(
                "p-value",
                f'{pooled_stats["p-value"]:.6g}'
            )

            st.caption(
                "The selected banks / stocks are stacked into one dataset. "
                "The pooled model uses bank / stock fixed-effect intercepts "
                "and common explanatory-variable coefficients."
            )

            st.write(
                "Pooled Restricted vs Unrestricted F-test"
            )

            st.dataframe(
                pd.DataFrame([pooled_stats]),
                use_container_width=True
            )

            st.write(
                "Pooled Gamma, Lambda and Lag Measures"
            )

            st.dataframe(
                pooled_lags,
                use_container_width=True
            )

            st.write(
                "Pooled Unrestricted Coefficients"
            )

            st.dataframe(
                pooled_coefs,
                use_container_width=True
            )

            with st.expander(
                "Pooled Restricted OLS Summary"
            ):

                st.text(
                    pooled_restricted.summary().as_text()
                )

            with st.expander(
                "Pooled Unrestricted OLS Summary"
            ):

                st.text(
                    pooled_unrestricted.summary().as_text()
                )

        except Exception as exc:

            st.error(
                f"Combined pooled model: {exc}"
            )

    else:

        st.info(
            "Select at least two banks / stocks to estimate "
            "the combined pooled model."
        )

    # ============================================================
    # 12. EXPORT RESULTS
    # ============================================================

    st.header(
        "4. Export Results"
    )

    if individual_stats:

        stats_output = pd.DataFrame(
            individual_stats
        )

        if pooled_stats is not None:

            stats_output = pd.concat(
                [
                    stats_output,
                    pd.DataFrame([
                        {
                            "Model": "Pooled combined",
                            **pooled_stats
                        }
                    ])
                ],
                ignore_index=True
            )

        st.download_button(
            "Download F-test Statistics CSV",

            data=stats_output.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="DLM_F_test_statistics.csv",

            mime="text/csv"
        )

    if individual_lags:

        lag_output = pd.concat(
            individual_lags,
            ignore_index=True
        )

        if (
            pooled_stats is not None
            and pooled_lags is not None
        ):

            pooled_lag_output = pooled_lags.copy()

            pooled_lag_output.insert(
                0,
                "Model",
                "Pooled combined"
            )

            lag_output = pd.concat(
                [
                    lag_output,
                    pooled_lag_output
                ],
                ignore_index=True
            )

        st.download_button(
            "Download Gamma, Lambda and Lag Measures CSV",

            data=lag_output.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="DLM_lag_measures.csv",

            mime="text/csv"
        )

    if individual_coefs:

        coefficient_output = pd.concat(
            individual_coefs,
            ignore_index=True
        )

        st.download_button(
            "Download Individual Coefficient Tables CSV",

            data=coefficient_output.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="DLM_coefficients.csv",

            mime="text/csv"
        )

    if (
        pooled_stats is not None
        and pooled_coefs is not None
    ):

        st.download_button(
            "Download Pooled Coefficient Table CSV",

            data=pooled_coefs.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="DLM_pooled_coefficients.csv",

            mime="text/csv"
        )

    # ============================================================
    # 13. DEFINITIONS AND ECONOMETRIC CAUTION
    # ============================================================

    st.markdown("---")

    st.warning(
        "Definitions: Gamma 1 = lag-1 coefficient; "
        "Gamma 2 = lag-2 coefficient; "
        "Lambda = Gamma 2 / Gamma 1 (a descriptive ratio, "
        "not a Koyck decay parameter). "
        "Cumulative effect = sum of current and lag coefficients. "
        "Mean lag = sum(j × beta_j) / sum(beta_j), including lag 0. "
        "Absolute-weighted lag = sum(j × |beta_j|) / sum(|beta_j|). "
        "These lag measures may be unstable when the coefficient sum "
        "or Gamma 1 is close to zero."
    )

    st.caption(
        "The reported SSE-based F-test is the conventional nested-model "
        "test and assumes classical OLS error conditions. Daily financial "
        "returns may exhibit heteroskedasticity and autocorrelation. "
        "Consider HAC / Newey-West robust inference and residual "
        "diagnostics as additional robustness checks."
    )


# ================================================================
# 14. STANDALONE EXECUTION
# ================================================================

# Page configuration is only called when this module is run
# directly. When imported into FINventure, the main app handles it.

if __name__ == "__main__":

    st.set_page_config(
        page_title="FINventure | Distributed Lag Model",
        page_icon="📊",
        layout="wide"
    )

    run_app()
