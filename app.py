import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CarVision AI | Car Intelligence",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "car_price_model.pkl"
DATA_PATH = BASE_DIR / "used_car_dataset_5000.csv"


# =========================================================
# LOAD MODEL AND DATASET
# =========================================================

@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


@st.cache_data
def load_data(data_path: str) -> pd.DataFrame:
    return pd.read_csv(data_path)


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH.name}")
    st.stop()

if not DATA_PATH.exists():
    st.error(f"Dataset file not found: {DATA_PATH.name}")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
    df = load_data(str(DATA_PATH))
except Exception as error:
    st.error(f"Could not load the model or dataset: {error}")
    st.stop()


required_columns = [
    "Brand",
    "Model",
    "Year",
    "Fuel_Type",
    "Transmission",
    "KM_Driven",
    "Owner",
    "Engine_CC",
    "Mileage_KMPL",
    "Max_Power_BHP",
    "Seats",
    "Location",
    "Seller_Type",
]

missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    st.error(
        "The dataset is missing these required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()

if df.empty:
    st.error("The dataset is empty. Please check the CSV file.")
    st.stop()


# =========================================================
# GET CATEGORIES FROM THE DATASET
# =========================================================

brands = sorted(df["Brand"].dropna().astype(str).unique().tolist())
fuel_types = sorted(df["Fuel_Type"].dropna().astype(str).unique().tolist())
transmissions = sorted(df["Transmission"].dropna().astype(str).unique().tolist())
owners = sorted(df["Owner"].dropna().astype(str).unique().tolist())
locations = sorted(df["Location"].dropna().astype(str).unique().tolist())
seller_types = sorted(df["Seller_Type"].dropna().astype(str).unique().tolist())

if not all([brands, fuel_types, transmissions, owners, locations, seller_types]):
    st.error("One or more categorical columns contain no usable values.")
    st.stop()

price_col = next(
    (col for col in ["Price", "Selling_Price", "Car_Price", "Target"] if col in df.columns),
    None,
)


# =========================================================
# CUSTOM CSS - BLACK AND RED THEME
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #050505;
        color: #ffffff;
    }

    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .hero {
        background: linear-gradient(120deg, #160707, #0b0b0b 65%, #260909);
        border: 1px solid #6d1717;
        border-radius: 24px;
        padding: 36px;
        margin-bottom: 24px;
        box-shadow: 0 8px 35px rgba(255, 0, 0, 0.08);
    }

    .hero-tag {
        color: #ff3333;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 3px;
        margin: 0;
    }

    .hero h1 {
        font-size: 42px;
        font-weight: 800;
        color: #ffffff;
        margin: 10px 0 6px;
    }

    .hero h3 {
        color: #f1f1f1;
        font-size: 18px;
        font-weight: 600;
        margin: 0 0 10px;
    }

    .hero p.hero-description {
        color: #aaaaaa;
        font-size: 15px;
        margin: 0 0 16px;
    }

    .hero-line {
        width: 72px;
        height: 3px;
        background: linear-gradient(90deg, #ff2525, transparent);
        border-radius: 999px;
    }

    .hero-icon {
        font-size: 80px;
        text-align: center;
        padding-top: 42px;
    }

    .section-title {
        color: #ffffff;
        font-size: 21px;
        font-weight: 800;
        margin: 18px 0 4px;
    }

    .section-sub {
        color: #888888;
        font-size: 13px;
        margin-bottom: 16px;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #101010;
        border: 1px solid #292929;
        border-radius: 18px;
        padding: 18px;
    }

    label {
        color: #eeeeee !important;
        font-weight: 600 !important;
    }

    input,
    div[data-baseweb="select"] > div {
        background-color: #171717 !important;
        border-color: #444444 !important;
        color: #ffffff !important;
    }

    div[data-baseweb="select"] span {
        color: #ffffff !important;
    }

    .stNumberInput button {
        color: #ff3333 !important;
        background: #202020 !important;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background: linear-gradient(90deg, #a80000, #ff2525);
        color: #ffffff !important;
        border: none;
        border-radius: 12px;
        height: 54px;
        font-size: 16px;
        font-weight: 800;
        width: 100%;
        transition: 0.25s;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: linear-gradient(90deg, #d00000, #ff4545);
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(255, 0, 0, 0.25);
    }

    .result-card {
        background: linear-gradient(120deg, #250707, #120707);
        border: 1px solid #a51b1b;
        border-radius: 20px;
        padding: 28px;
        text-align: center;
        margin-top: 22px;
        box-shadow: 0 8px 30px rgba(255, 0, 0, 0.10);
    }

    .result-label {
        color: #ff5555;
        font-size: 13px;
        letter-spacing: 2px;
        font-weight: 700;
    }

    .result-price {
        color: #ffffff;
        font-size: 40px;
        font-weight: 800;
        margin: 12px 0;
    }

    .result-note {
        color: #b2b2b2;
        font-size: 13px;
    }

    div[data-testid="stMetric"] {
        background: #151515;
        border: 1px solid #5c1717;
        border-radius: 12px;
        padding: 15px;
    }

    div[data-testid="stMetricValue"] {
        color: #ff3333;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #333333;
        border-radius: 12px;
    }

    div[data-testid="stExpander"] {
        background: #111111;
        border: 1px solid #333333;
        border-radius: 12px;
    }

    .footer {
        text-align: center;
        color: #666666;
        font-size: 12px;
        margin-top: 45px;
    }

    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #080808;
    }

    ::-webkit-scrollbar-thumb {
        background: #8b1111;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HERO SECTION
# =========================================================

hero_left, hero_right = st.columns([3, 1])

with hero_left:
    st.markdown(
        """
        <div class="hero">
            <p class="hero-tag">AI-POWERED VEHICLE VALUATION</p>
            <h1>
                <span style="color: #ffffff;">SA3R</span><span style="color: #e63946;">HA</span>
            </h1>
            <h3>Discover Your Car's True Market Value.</h3>
            <p class="hero-description">
                Get an intelligent estimate of your used car's market value
                powered by machine learning and vehicle specifications.
            </p>
            <div class="hero-line"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with hero_right:
    st.markdown(
        """
        <div class="hero-icon">
            🚘
            <p style="font-size:12px;color:#ff3333;letter-spacing:2px;margin-top:6px;">
                CARVISION AI
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 01 / VEHICLE INFORMATION
# =========================================================

st.markdown(
    """
    <div class="section-title">01 / Vehicle Information</div>
    <div class="section-sub">
        Select your vehicle from the available dataset categories.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    vehicle_col1, vehicle_col2, vehicle_col3 = st.columns(3)

    with vehicle_col1:
        brand = st.selectbox(
            "Brand",
            brands,
            key="prediction_brand",
        )

        available_models = sorted(
            df.loc[df["Brand"] == brand, "Model"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if not available_models:
            st.error("No models are available for the selected brand.")
            st.stop()

        model_name = st.selectbox(
            "Model",
            available_models,
            key="prediction_model",
        )

        year = st.number_input(
            "Manufacturing Year",
            min_value=1900,
            max_value=2026,
            value=2022,
            step=1,
        )

    with vehicle_col2:
        fuel_type = st.selectbox("Fuel Type", fuel_types)
        transmission = st.selectbox("Transmission", transmissions)
        owner = st.selectbox("Ownership", owners)

    with vehicle_col3:
        location = st.selectbox("Location", locations)
        seller_type = st.selectbox("Seller Type", seller_types)
        seats = st.number_input(
            "Number of Seats",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
        )


# =========================================================
# 02 / TECHNICAL SPECIFICATIONS
# =========================================================

st.markdown(
    """
    <div class="section-title">02 / Technical Specifications</div>
    <div class="section-sub">
        Vehicle performance and usage details.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    spec_col1, spec_col2, spec_col3 = st.columns(3)

    with spec_col1:
        km_driven = st.number_input(
            "Kilometers Driven",
            min_value=0,
            max_value=2_000_000,
            value=25000,
            step=1000,
        )

    with spec_col2:
        engine_cc = st.number_input(
            "Engine Capacity (CC)",
            min_value=0,
            max_value=10_000,
            value=1500,
            step=100,
        )

    with spec_col3:
        mileage = st.number_input(
            "Mileage (KM/L)",
            min_value=0.0,
            max_value=150.0,
            value=18.0,
            step=0.5,
        )

    power_col1, power_col2 = st.columns(2)

    with power_col1:
        max_power = st.number_input(
            "Maximum Power (BHP)",
            min_value=0.0,
            max_value=2000.0,
            value=120.0,
            step=1.0,
        )

    with power_col2:
        st.markdown(
            """
            <div style="padding:12px;color:#999999;font-size:13px;">
                <b style="color:#ff3333;">AI ANALYSIS</b><br>
                Your vehicle details will be processed through the
                trained prediction pipeline.
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# 03 / PREDICTION
# =========================================================

st.write("")

submitted = st.button(
    "✦  ESTIMATE CAR VALUE",
    use_container_width=True,
)

if submitted:
    new_car = pd.DataFrame(
        [
            {
                "Brand": brand,
                "Model": model_name,
                "Year": int(year),
                "Fuel_Type": fuel_type,
                "Transmission": transmission,
                "KM_Driven": int(km_driven),
                "Owner": owner,
                "Engine_CC": int(engine_cc),
                "Mileage_KMPL": float(mileage),
                "Max_Power_BHP": float(max_power),
                "Seats": int(seats),
                "Location": location,
                "Seller_Type": seller_type,
            }
        ],
        columns=required_columns,
    )

    try:
        prediction = float(model.predict(new_car)[0])
        st.session_state["last_prediction"] = prediction
        st.session_state["last_car_df"] = new_car
    except Exception as error:
        st.error(f"Prediction Error: {error}")
        st.warning(
            "Please check that the model was trained using the same "
            "13 feature columns and compatible preprocessing pipeline."
        )

if "last_prediction" in st.session_state and "last_car_df" in st.session_state:
    prediction = st.session_state["last_prediction"]
    saved_car = st.session_state["last_car_df"]

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">
                YOUR ESTIMATED CAR VALUE
            </div>
            <div class="result-price">
                ₹ {prediction:,.2f}
            </div>
            <div class="result-note">
                AI-generated estimate based on vehicle specifications
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if price_col is not None:
        model_matches = df[
            (df["Brand"] == saved_car["Brand"].iloc[0])
            & (df["Model"] == saved_car["Model"].iloc[0])
        ][price_col].dropna()

        if not model_matches.empty:
            avg_price = float(model_matches.mean())
            diff = prediction - avg_price
            st.write("")
            m1, m2 = st.columns(2)
            m1.metric(
                label=f"Dataset Avg ({saved_car['Brand'].iloc[0]} {saved_car['Model'].iloc[0]})",
                value=f"₹ {avg_price:,.2f}",
            )
            m2.metric(
                label="Difference vs. Model Avg",
                value=f"₹ {diff:+,.2f}",
            )

    with st.expander("View Submitted Vehicle Details"):
        st.dataframe(
            saved_car,
            use_container_width=True,
            hide_index=True,
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        CARVISION AI · MACHINE LEARNING PROJECT<br>
        Built with Python · Scikit-learn · Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)