
import streamlit as st

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="FINventure | Financial Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ---------------------------------------------------------
# CUSTOM STYLING
# ---------------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #071426 0%, #102542 55%, #0A192F 100%);
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

.main-title {
    font-size: 58px;
    font-weight: 800;
    text-align: center;
    color: #FFFFFF;
    letter-spacing: 2px;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 19px;
    text-align: center;
    color: #B8C7DC;
    margin-bottom: 35px;
}

.section-heading {
    text-align: center;
    font-size: 28px;
    font-weight: 700;
    color: #FFFFFF;
    margin-top: 20px;
    margin-bottom: 25px;
}

.module-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.14);
    border-radius: 16px;
    padding: 25px 20px;
    min-height: 205px;
    margin-bottom: 12px;
}

.module-card h3 {
    color: #FFFFFF;
    font-size: 21px;
    margin-bottom: 12px;
}

.module-card p {
    color: #C1CEE0;
    font-size: 14px;
    line-height: 1.6;
}

.module-icon {
    font-size: 35px;
    margin-bottom: 12px;
}

.stButton > button {
    width: 100%;
    border-radius: 9px;
    height: 45px;
    font-weight: 650;
    background: #2474E8;
    color: white;
    border: none;
}

.stButton > button:hover {
    background: #155BC2;
    color: white;
    border: none;
}

.footer {
    text-align: center;
    color: #8194AD;
    font-size: 13px;
    margin-top: 55px;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------

def show_home_page():

    st.markdown(
        '<div class="main-title">FINventure</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Financial Intelligence | Quantitative Analysis | '
        'Predictive Modelling | Algorithmic Trading'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">'
        'Explore Financial Intelligence Modules'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown("""
        <div class="module-card">
            <div class="module-icon">📊</div>
            <h3>Portfolio Intelligence</h3>
            <p>
            Analyse financial portfolios, evaluate asset returns,
            risk and diversification, and explore portfolio
            optimisation techniques.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Open Portfolio Intelligence",
            key="portfolio_button"
        ):
            st.session_state["selected_module"] = "portfolio"
            st.rerun()

        st.markdown("""
        <div class="module-card">
            <div class="module-icon">📈</div>
            <h3>Distributed Lag Models</h3>
            <p>
            Explore distributed lag relationships, estimate
            econometric models and understand the impact of
            explanatory variables over time.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Open Distributed Lag Models",
            key="dlm_button"
        ):
            st.session_state["selected_module"] = "dlm"
            st.rerun()

    with col2:

        st.markdown("""
        <div class="module-card">
            <div class="module-icon">🤖</div>
            <h3>ML Algo Comparison</h3>
            <p>
            Compare machine learning algorithms, evaluate
            classification performance and analyse predictive
            results using different performance metrics.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Open ML Algo Comparison",
            key="ml_button"
        ):
            st.session_state["selected_module"] = "ml"
            st.rerun()

        st.markdown("""
        <div class="module-card">
            <div class="module-icon">💹</div>
            <h3>Algo Trading</h3>
            <p>
            Explore technical indicators, trading strategies,
            historical backtesting, performance analysis and
            trading recommendations.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Open Algo Trading",
            key="trading_button"
        ):
            st.session_state["selected_module"] = "trading"
            st.rerun()

    # -----------------------------------------------------
    # GOAL PROGRAMMING MODULE
    # -----------------------------------------------------

    st.markdown("---")

    goal_col1, goal_col2, goal_col3 = st.columns(
        [1, 2, 1],
        gap="large"
    )

    with goal_col2:

        st.markdown("""
        <div class="module-card">
            <div class="module-icon">🎯</div>
            <h3>Goal Programming</h3>
            <p>
            Apply multi-objective optimisation techniques to
            financial portfolio decisions. Balance competing
            investment goals and evaluate optimal solutions
            using goal programming models.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Open Goal Programming",
            key="goal_programming_button"
        ):
            st.session_state["selected_module"] = "goal"
            st.rerun()

    st.markdown("""
    <div class="footer">
        FINventure | Integrated Financial Analytics Platform
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# MODULE NAVIGATION
# ---------------------------------------------------------

def run_selected_module():

    selected = st.session_state.get("selected_module")

    # Back to Home navigation
    with st.sidebar:

        st.markdown("## FINventure")

        if st.button("← Back to Home", use_container_width=True):
            st.session_state["selected_module"] = None
            st.rerun()

    # Portfolio Intelligence
    if selected == "portfolio":

        from Portfolio_Intelligence.Portfolio_App_Final import run_app

        run_app()

    # ML Algo Comparison
    elif selected == "ml":

        from ML_Algo_Comparison.ML_App_Final import run_app

        run_app()

    # Distributed Lag Models
    elif selected == "dlm":

        from Distributed_Lag_Models.DLM_App_Final import run_app

        run_app()

    # Algo Trading
    elif selected == "trading":

        from Algo_Trading.Algo_Trading_App_Final import run_app

        run_app()

    # Goal Programming
    elif selected == "goal":

        from Goal_Programming.goal_Prog_Final_App import run_app

        run_app()

    else:

        st.session_state["selected_module"] = None
        show_home_page()


# ---------------------------------------------------------
# APPLICATION ENTRY POINT
# ---------------------------------------------------------

if "selected_module" not in st.session_state:
    st.session_state["selected_module"] = None

if st.session_state["selected_module"] is None:

    show_home_page()

else:

    run_selected_module()
