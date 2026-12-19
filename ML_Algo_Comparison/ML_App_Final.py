
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    balanced_accuracy_score,
    matthews_corrcoef
)

from pathlib import Path


# ==================================================
# 1. DATA FILE LOCATION
# ==================================================

DATA_FILE = Path(__file__).resolve().parent / "Bank_Data_ML.csv"


# ==================================================
# 2. RESET FUNCTION
# ==================================================

def reset_application():
    """
    Clear all Streamlit session-state values,
    including input selections and previous results.
    """

    for key in list(st.session_state.keys()):
        del st.session_state[key]

    st.rerun()


# ==================================================
# 3. MAIN APPLICATION FUNCTION
# ==================================================

def run_app():

    # ==================================================
    # 3.1 APPLICATION TITLE
    # ==================================================

    st.title("🏦 Bank Financial Performance Classification")

    st.markdown(
        "Comparison of Logistic Regression, Decision Tree "
        "and Random Forest using individual-bank data."
    )

    st.markdown("---")


    # ==================================================
    # 4. DATA LOADING
    # ==================================================

    st.sidebar.header("1. Data Configuration")

    data_option = st.sidebar.radio(
        "Select Data Source",
        [
            "Default Dataset",
            "Upload Dataset"
        ],
        index=None,
        key="ml_data_option"
    )

    # No results or further inputs until data source is selected.

    if data_option is None:

        st.info(
            "Please select a data source from the left sidebar "
            "to begin."
        )

        return


    # --------------------------------------------------
    # 4.1 DEFAULT DATASET
    # --------------------------------------------------

    if data_option == "Default Dataset":

        try:

            df = pd.read_csv(DATA_FILE)

        except FileNotFoundError:

            st.error(
                "Bank_Data_ML.csv not found. "
                "Place the CSV file in the same folder as ml_app.py."
            )

            return

        except Exception as e:

            st.error(
                f"Unable to read the default dataset: {e}"
            )

            return


    # --------------------------------------------------
    # 4.2 UPLOAD DATASET
    # --------------------------------------------------

    else:

        uploaded_file = st.sidebar.file_uploader(
            "Upload CSV",
            type=["csv"],
            key="ml_uploaded_csv"
        )

        if uploaded_file is None:

            st.info(
                "Please upload your CSV dataset to continue."
            )

            return

        try:

            df = pd.read_csv(uploaded_file)

        except Exception as e:

            st.error(
                f"Unable to read uploaded dataset: {e}"
            )

            return


    # Clean column names.

    df.columns = df.columns.astype(str).str.strip()

    if df.empty:

        st.error(
            "The selected dataset is empty."
        )

        return


    # ==================================================
    # 5. IDENTIFY BANK COLUMN
    # ==================================================

    bank_candidates = [

        col for col in df.columns

        if col.lower().replace("_", " ").strip()

        in [
            "bank",
            "bank name",
            "bankname"
        ]

    ]

    if not bank_candidates:

        st.error(
            "Bank column not found. "
            "Your dataset must contain Bank or Bank Name."
        )

        return


    bank_col = bank_candidates[0]

    df[bank_col] = (
        df[bank_col]
        .astype("string")
        .str.strip()
    )

    df = df.dropna(
        subset=[bank_col]
    ).copy()


    # ==================================================
    # 6. SIDEBAR MODEL CONFIGURATION
    # ==================================================

    st.sidebar.divider()

    st.sidebar.header("2. Model Configuration")


    # --------------------------------------------------
    # 6.1 BANK SELECTION
    # --------------------------------------------------

    bank_list = sorted(
        df[bank_col].dropna().unique().tolist()
    )

    if not bank_list:

        st.error(
            "No valid bank names were found in the dataset."
        )

        return


    selected_bank = st.sidebar.selectbox(
        "Select Individual Bank",
        options=bank_list,
        index=None,
        placeholder="Choose a bank",
        key="ml_selected_bank"
    )


    # --------------------------------------------------
    # 6.2 TARGET VARIABLE SELECTION
    # --------------------------------------------------

    target_options = [
        "Y_ROA",
        "Y_ROE",
        "Y_NIM"
    ]

    available_targets = [

        col for col in target_options

        if col in df.columns

    ]

    if not available_targets:

        st.error(
            "No target variables found. "
            "Expected Y_ROA, Y_ROE or Y_NIM."
        )

        return


    target = st.sidebar.selectbox(
        "Select Target Variable",
        options=available_targets,
        index=None,
        placeholder="Choose a target variable",
        key="ml_target_variable"
    )


    # ==================================================
    # 7. INDEPENDENT VARIABLE SELECTION
    # ==================================================

    st.sidebar.divider()

    st.sidebar.header("3. Independent Variables")


    excluded_columns = [

        bank_col,
        "Y_ROA",
        "Y_ROE",
        "Y_NIM",
        "ROA",
        "ROE",
        "NIM"

    ]


    # Exclude year and date columns from predictors.

    for col in df.columns:

        lower_col = col.lower()

        if (

            "year" in lower_col

            or "financial year" in lower_col

            or "date" in lower_col

        ):

            excluded_columns.append(col)


    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()


    feature_options = [

        col for col in numeric_columns

        if col not in excluded_columns

    ]


    if not feature_options:

        st.error(
            "No valid numerical independent variables found."
        )

        return


    selected_features = st.sidebar.multiselect(
        "Select Independent Variables",
        options=feature_options,
        default=[],
        key="ml_selected_features"
    )


    # ==================================================
    # 8. RUN AND RESET BUTTONS
    # ==================================================

    st.sidebar.divider()

    st.sidebar.header("4. Execute Model")


    # RUN MODEL BUTTON

    run_clicked = st.sidebar.button(
        "▶ Run Model",
        type="primary",
        use_container_width=True,
        key="ml_run_model"
    )


    # RESET BUTTON DIRECTLY BELOW RUN BUTTON

    reset_clicked = st.sidebar.button(
        "↻ Reset Application",
        use_container_width=True,
        key="ml_reset_application"
    )


    if reset_clicked:

        reset_application()


    # Save execution status.

    if run_clicked:

        st.session_state["ml_has_run"] = True


    has_run = st.session_state.get(
        "ml_has_run",
        False
    )


    # ==================================================
    # 9. INITIAL SCREEN
    # ==================================================

    if not has_run:

        st.info(
            "Welcome to ML Algorithm Comparison. "
            "Configure your inputs using the left sidebar "
            "and click Run Model to generate results."
        )

        st.markdown(
            """
            ### Available analysis

            - Logistic Regression
            - Decision Tree
            - Random Forest
            - Stratified Cross-Validation
            - Model Performance Comparison
            - ROC Curve and AUC
            - Confusion Matrix
            - Feature Importance
            - Prediction for New Financial Data
            - Downloadable Results

            **Note:** No model will execute until you click
            the Run Model button.
            """
        )

        return


    # ==================================================
    # 10. INPUT VALIDATION
    # ==================================================

    if selected_bank is None:

        st.error(
            "Please select an individual bank from the sidebar."
        )

        return


    if target is None:

        st.error(
            "Please select a target variable from the sidebar."
        )

        return


    if not selected_features:

        st.error(
            "Please select at least one independent variable."
        )

        return


    # ==================================================
    # 11. FILTER SELECTED BANK ONLY
    # ==================================================

    bank_df = df[
        df[bank_col].astype(str) == str(selected_bank)
    ].copy()


    bank_df[target] = pd.to_numeric(
        bank_df[target],
        errors="coerce"
    )


    for col in selected_features:

        bank_df[col] = pd.to_numeric(
            bank_df[col],
            errors="coerce"
        )


    # Remove rows without target.

    bank_df = bank_df.dropna(
        subset=[target]
    ).copy()


    # Retain only binary target values.

    bank_df = bank_df[
        bank_df[target].isin([0, 1])
    ].copy()


    bank_df[target] = bank_df[target].astype(int)

    bank_df = bank_df.reset_index(drop=True)


    X = bank_df[selected_features]

    y = bank_df[target]


    # ==================================================
    # 12. DATA VALIDATION
    # ==================================================

    if len(bank_df) == 0:

        st.error(
            "No valid observations for the selected bank."
        )

        return


    if y.nunique() != 2:

        st.error(
            "The selected bank must contain both class 0 "
            "and class 1 for classification comparison."
        )

        return


    class_counts = y.value_counts()

    min_class_count = int(
        class_counts.min()
    )


    if min_class_count < 2:

        st.error(
            "At least two observations in each class are required "
            "for stratified cross-validation."
        )

        return


    # ==================================================
    # 13. SELECTED BANK DATASET OVERVIEW
    # ==================================================

    st.header("1. Selected Bank Dataset Overview")


    c1, c2, c3, c4 = st.columns(4)


    c1.metric(
        "Selected Bank",
        selected_bank
    )


    c2.metric(
        "Total Observations",
        len(bank_df)
    )


    c3.metric(
        "Class 0",
        int((y == 0).sum())
    )


    c4.metric(
        "Class 1",
        int((y == 1).sum())
    )


    st.write(
        "Dependent Variable:",
        target
    )


    st.write(
        "Selected Independent Variables:",
        selected_features
    )


    st.subheader("Class Distribution")


    class_distribution = (

        y.value_counts()

        .reindex([0, 1], fill_value=0)

        .rename_axis("Class")

        .reset_index(name="Observations")

    )


    st.dataframe(
        class_distribution,
        use_container_width=True
    )


    # ==================================================
    # 14. AUTOMATIC CROSS-VALIDATION FOLDS
    # ==================================================

    MAX_FOLDS = 5


    n_splits = min(
        MAX_FOLDS,
        min_class_count
    )


    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )


    st.info(
        f"Using {n_splits}-Fold Stratified Cross-Validation "
        f"for {selected_bank}."
    )


    # ==================================================
    # 15. DEFINE THREE ALGORITHMS
    # ==================================================

    models = {

        "Logistic Regression": Pipeline([

            ("imputer", SimpleImputer(
                strategy="median"
            )),

            ("scaler", StandardScaler()),

            ("model", LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                solver="liblinear",
                random_state=42
            ))

        ]),


        "Decision Tree": Pipeline([

            ("imputer", SimpleImputer(
                strategy="median"
            )),

            ("model", DecisionTreeClassifier(
                class_weight="balanced",
                max_depth=3,
                min_samples_leaf=2,
                random_state=42
            ))

        ]),


        "Random Forest": Pipeline([

            ("imputer", SimpleImputer(
                strategy="median"
            )),

            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=3,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42
            ))

        ])

    }


    # ==================================================
    # 16. METRICS FUNCTION
    # ==================================================

    def calculate_metrics(
        actual,
        predicted,
        probability
    ):

        cm = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        )


        tn, fp, fn, tp = cm.ravel()


        sensitivity = (

            tp / (tp + fn)

            if (tp + fn) > 0

            else np.nan

        )


        specificity = (

            tn / (tn + fp)

            if (tn + fp) > 0

            else np.nan

        )


        auc = (

            roc_auc_score(
                actual,
                probability
            )

            if len(np.unique(actual)) == 2

            else np.nan

        )


        return {

            "Accuracy": accuracy_score(
                actual,
                predicted
            ),


            "Precision": precision_score(
                actual,
                predicted,
                zero_division=0
            ),


            "Sensitivity": sensitivity,


            "Specificity": specificity,


            "F1 Score": f1_score(
                actual,
                predicted,
                zero_division=0
            ),


            "ROC-AUC": auc,


            "Balanced Accuracy": balanced_accuracy_score(
                actual,
                predicted
            ),


            "MCC": matthews_corrcoef(
                actual,
                predicted
            ),


            "TN": tn,

            "FP": fp,

            "FN": fn,

            "TP": tp

        }


    # ==================================================
    # 17. TRAIN AND EVALUATE ALL THREE MODELS
    # ==================================================

    st.header("2. Three-Model Performance Comparison")


    st.caption(
        "All three models are evaluated on the same selected-bank "
        "observations using identical cross-validation folds."
    )


    results = {}

    prediction_results = {}


    for model_name, model in models.items():

        try:

            # Out-of-fold predictions.
            # Every observation is predicted by a model
            # that did not train on that observation.

            predictions = cross_val_predict(

                model,

                X,

                y,

                cv=cv,

                method="predict"

            )


            probabilities = cross_val_predict(

                model,

                X,

                y,

                cv=cv,

                method="predict_proba"

            )[:, 1]


            metrics = calculate_metrics(

                y,

                predictions,

                probabilities

            )


            results[model_name] = metrics


            prediction_results[model_name] = {

                "Actual": y.to_numpy(),

                "Predicted": predictions,

                "Probability": probabilities

            }


        except Exception as e:

            st.error(
                f"Error while evaluating {model_name}: {e}"
            )

            return


    # ==================================================
    # 18. COMBINED PERFORMANCE TABLE
    # ==================================================

    comparison_df = pd.DataFrame(
        results
    ).T


    display_metrics = [

        "Accuracy",

        "Precision",

        "Sensitivity",

        "Specificity",

        "F1 Score",

        "ROC-AUC",

        "Balanced Accuracy",

        "MCC"

    ]


    st.subheader(
        "All Three Models – Performance Metrics"
    )


    st.dataframe(

        comparison_df[display_metrics].style.format(
            "{:.3f}",
            na_rep="N/A"
        ),

        use_container_width=True

    )


    # ==================================================
    # 19. BEST MODEL
    # ==================================================

    st.subheader("Best Performing Model")


    valid_models = comparison_df.dropna(
        subset=["ROC-AUC"]
    )


    if not valid_models.empty:

        best_model = valid_models[
            "ROC-AUC"
        ].idxmax()


        st.success(

            f"Highest out-of-fold ROC-AUC: {best_model} "

            f"({valid_models.loc[best_model, 'ROC-AUC']:.3f})"

        )


    else:

        best_model = comparison_df[
            "F1 Score"
        ].idxmax()


        st.info(
            f"Highest F1 Score: {best_model}"
        )


    st.caption(
        "The best-model indicator is descriptive, based on this "
        "small sample. It should not be interpreted as proof of "
        "superior future predictive performance."
    )


    # ==================================================
    # 20. COMBINED ROC CURVE
    # ==================================================

    st.header(
        "3. ROC Curve Comparison – All Three Models"
    )


    fig_roc = go.Figure()


    for model_name, pred_data in prediction_results.items():

        actual = pred_data["Actual"]

        probability = pred_data["Probability"]


        if len(np.unique(actual)) == 2:

            fpr, tpr, _ = roc_curve(

                actual,

                probability

            )


            auc_value = results[
                model_name
            ]["ROC-AUC"]


            fig_roc.add_trace(

                go.Scatter(

                    x=fpr,

                    y=tpr,

                    mode="lines+markers",

                    name=(
                        f"{model_name} "
                        f"(AUC = {auc_value:.3f})"
                    )

                )

            )


    fig_roc.add_trace(

        go.Scatter(

            x=[0, 1],

            y=[0, 1],

            mode="lines",

            line=dict(dash="dash"),

            name="Random Classifier"

        )

    )


    fig_roc.update_layout(

        title=(
            f"ROC Curve Comparison – {selected_bank}"
        ),

        xaxis_title="False Positive Rate",

        yaxis_title="True Positive Rate",

        width=900,

        height=600

    )


    st.plotly_chart(

        fig_roc,

        use_container_width=True

    )


    # ==================================================
    # 21. THREE CONFUSION MATRICES TOGETHER
    # ==================================================

    st.header("4. Confusion Matrix Comparison")


    fig_cm = make_subplots(

        rows=1,

        cols=3,

        subplot_titles=list(models.keys())

    )


    for i, (model_name, pred_data) in enumerate(

        prediction_results.items(),

        start=1

    ):

        cm = confusion_matrix(

            pred_data["Actual"],

            pred_data["Predicted"],

            labels=[0, 1]

        )


        fig_cm.add_trace(

            go.Heatmap(

                z=cm,

                x=[
                    "Predicted 0",
                    "Predicted 1"
                ],

                y=[
                    "Actual 0",
                    "Actual 1"
                ],

                text=cm,

                texttemplate="%{text}",

                showscale=False,

                colorscale="Blues"

            ),

            row=1,

            col=i

        )


    fig_cm.update_layout(

        title="Confusion Matrices – Three Algorithms",

        height=450

    )


    st.plotly_chart(

        fig_cm,

        use_container_width=True

    )


    # ==================================================
    # 22. PREDICTION COMPARISON
    # ==================================================

    st.header(
        "5. Out-of-Fold Prediction Comparison"
    )


    prediction_df = pd.DataFrame({

        "Observation": np.arange(
            1,
            len(y) + 1
        ),

        "Actual": y.to_numpy()

    })


    for model_name, pred_data in prediction_results.items():

        short_name = model_name.replace(
            " ",
            "_"
        )


        prediction_df[
            f"{short_name}_Prediction"
        ] = pred_data["Predicted"]


        prediction_df[
            f"{short_name}_Probability"
        ] = pred_data["Probability"]


    st.dataframe(

        prediction_df,

        use_container_width=True

    )


    # ==================================================
    # 23. FEATURE IMPORTANCE
    # ==================================================

    st.header("6. Feature Importance Comparison")


    # Fit each model on all observations for descriptive
    # feature importance and later new-data prediction.

    final_models = {}

    importance_data = []


    for model_name, model in models.items():

        fitted_model = model.fit(
            X,
            y
        )


        final_models[model_name] = fitted_model


        estimator = fitted_model.named_steps[
            "model"
        ]


        if model_name == "Logistic Regression":

            importance = np.abs(
                estimator.coef_[0]
            )


        else:

            importance = estimator.feature_importances_


        for feature, value in zip(

            selected_features,

            importance

        ):

            importance_data.append({

                "Model": model_name,

                "Feature": feature,

                "Importance": value

            })


    importance_df = pd.DataFrame(
        importance_data
    )


    importance_pivot = importance_df.pivot(

        index="Feature",

        columns="Model",

        values="Importance"

    ).fillna(0)


    st.dataframe(

        importance_pivot,

        use_container_width=True

    )


    fig_importance = go.Figure()


    for model_name in models.keys():

        model_importance = importance_df[

            importance_df["Model"] == model_name

        ]


        fig_importance.add_trace(

            go.Bar(

                x=model_importance["Feature"],

                y=model_importance["Importance"],

                name=model_name

            )

        )


    fig_importance.update_layout(

        title="Feature Importance – Three Models",

        barmode="group",

        xaxis_title="Financial Variables",

        yaxis_title="Importance"

    )


    st.plotly_chart(

        fig_importance,

        use_container_width=True

    )


    # ==================================================
    # 24. NEW DATA PREDICTION
    # ==================================================

    st.header(
        "7. Predict Classification for New Data"
    )


    st.write(

        "Enter the financial indicators of a new observation. "

        "All three fitted models will independently predict "

        "whether the selected target variable belongs to class 0 or 1."

    )


    st.info(

        "These final prediction models are fitted on all available "

        "observations for the selected bank. Their predictions on "

        "new data are separate from the cross-validation evaluation."

    )


    with st.form("new_prediction_form"):

        st.subheader(
            "Enter New Financial Data"
        )


        input_values = {}

        input_cols = st.columns(3)


        for i, feature in enumerate(selected_features):

            with input_cols[i % 3]:

                input_values[feature] = st.number_input(

                    feature,

                    value=None,

                    placeholder="Enter a value",

                    format="%.6f",

                    key=f"ml_new_{feature}"

                )


        predict_button = st.form_submit_button(

            "Predict Using All Three Models",

            use_container_width=True

        )


    if predict_button:

        missing_inputs = [

            feature

            for feature, value in input_values.items()

            if value is None

        ]


        if missing_inputs:

            st.warning(

                "Please enter values for all financial indicators: "

                + ", ".join(missing_inputs)

            )


        else:

            new_data = pd.DataFrame(

                [input_values],

                columns=selected_features

            )


            st.subheader(
                "New Observation"
            )


            st.dataframe(

                new_data,

                use_container_width=True

            )


            new_predictions = []


            for model_name, fitted_model in final_models.items():

                predicted_class = int(

                    fitted_model.predict(
                        new_data
                    )[0]

                )


                predicted_probability = (

                    fitted_model.predict_proba(
                        new_data
                    )[0]

                )


                class_0_probability = (
                    predicted_probability[0]
                )


                class_1_probability = (
                    predicted_probability[1]
                )


                new_predictions.append({

                    "Algorithm": model_name,

                    "Predicted Class": predicted_class,

                    "Predicted Classification": (

                        "1 – Above Bank Average"

                        if predicted_class == 1

                        else "0 – At or Below Bank Average"

                    ),

                    "Probability Class 0": (
                        class_0_probability
                    ),

                    "Probability Class 1": (
                        class_1_probability
                    )

                })


            new_prediction_df = pd.DataFrame(
                new_predictions
            )


            st.subheader(
                "Prediction Results – All Three Models"
            )


            st.dataframe(

                new_prediction_df.style.format({

                    "Probability Class 0": "{:.3f}",

                    "Probability Class 1": "{:.3f}"

                }),

                use_container_width=True

            )


            st.subheader(
                "Individual Model Predictions"
            )


            prediction_cols = st.columns(3)


            for col, row in zip(

                prediction_cols,

                new_predictions

            ):

                with col:

                    st.metric(

                        row["Algorithm"],

                        f"Class {row['Predicted Class']}"

                    )


                    st.write(

                        row["Predicted Classification"]

                    )


                    st.caption(

                        f"Probability of class 1: "

                        f"{row['Probability Class 1']:.3f}"

                    )


    # ==================================================
    # 25. DOWNLOAD COMPARISON RESULTS
    # ==================================================

    st.header("8. Download Results")


    col1, col2 = st.columns(2)


    with col1:

        st.download_button(

            "Download Model Comparison",

            data=comparison_df.to_csv().encode("utf-8"),

            file_name=(
                f"{selected_bank}_model_comparison.csv"
            ),

            mime="text/csv"

        )


    with col2:

        st.download_button(

            "Download Prediction Results",

            data=prediction_df.to_csv(
                index=False
            ).encode("utf-8"),

            file_name=(
                f"{selected_bank}_predictions.csv"
            ),

            mime="text/csv"

        )


    st.download_button(

        "Download Feature Importance",

        data=importance_df.to_csv(
            index=False
        ).encode("utf-8"),

        file_name=(
            f"{selected_bank}_feature_importance.csv"
        ),

        mime="text/csv"

    )


    # ==================================================
    # 26. FOOTER
    # ==================================================

    st.divider()


    st.caption(

        "Methodology: Individual-bank classification using "

        "Logistic Regression, Decision Tree and Random Forest. "

        "Performance is evaluated through stratified cross-validation "

        "and out-of-fold predictions."

    )


    st.warning(

        "Small-sample limitation: With approximately 10 observations "

        "per bank, cross-validation metrics, ROC-AUC and confusion "

        "matrices can vary substantially. Results should be interpreted "

        "as exploratory rather than conclusive."

    )


# ==================================================
# 27. STANDALONE EXECUTION
# ==================================================

if __name__ == "__main__":

    st.set_page_config(

        page_title="FINventure | ML Algorithm Comparison",

        page_icon="📊",

        layout="wide"

    )

    run_app()
