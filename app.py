
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import pickle
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="E-Commerce Churn Analytics",
    layout="wide"
)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "ecommerce_customer_churn_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.pkl"

# ==========================================
# 3. CUSTOM THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #101010;
    color: #FFFFFF;
}

[data-testid="stSidebar"] {
    background-color: #191919;
}

h1, h2, h3 {
    color: #D4FF00 !important;
}

[data-testid="stMetric"] {
    background-color: #1D1D1D;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #333333;
}

[data-testid="stMetricValue"] {
    color: #D4FF00;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #D4FF00;
    color: #101010;
    border-radius: 8px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #B9E600;
    color: #101010;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


try:
    df = load_data()
    model = load_model()

except FileNotFoundError as error:
    st.error(f"File not found: {error}")
    st.info("Please check your data and models folder.")
    st.stop()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🛍️ CHURN ANALYTICS")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Churn Overview",
        "Customer Insights",
        "Churn Prediction"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("E-Commerce Customer Churn Prediction")
st.sidebar.caption("Machine Learning & Data Analytics")


# ==========================================
# 6. CHURN OVERVIEW
# ==========================================

if page == "Churn Overview":

    st.title("E-Commerce Customer Churn")
    st.write("Customer retention and business performance overview.")

    total_customers = len(df)
    churned = int(df["Churned"].sum())
    retained = total_customers - churned
    churn_rate = (churned / total_customers * 100) if total_customers else 0

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned:,}")
    col3.metric("Retained Customers", f"{retained:,}")
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.subheader("Customer Churn Distribution")

        churn_data = pd.DataFrame({
            "Status": ["Retained", "Churned"],
            "Customers": [retained, churned]
        })

        fig = px.pie(
            churn_data,
            names="Status",
            values="Customers",
            hole=0.6,
            color="Status",
            color_discrete_map={
                "Retained": "#D4FF00",
                "Churned": "#FF4B6E"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Customer Signup Distribution")

        signup_data = (
            df["Signup_Quarter"]
            .value_counts()
            .reindex(["Q1", "Q2", "Q3", "Q4"])
            .fillna(0)
            .reset_index()
        )

        signup_data.columns = ["Quarter", "Customers"]

        fig = px.bar(
            signup_data,
            x="Quarter",
            y="Customers",
            color="Customers",
            color_continuous_scale=["#758C00", "#D4FF00"]
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Churn Rate by Country")

    country_data = (
        df.groupby("Country")["Churned"]
        .mean()
        .mul(100)
        .reset_index()
        .sort_values("Churned", ascending=False)
    )

    fig = px.bar(
        country_data,
        x="Country",
        y="Churned",
        color="Churned",
        color_continuous_scale=["#758C00", "#D4FF00"],
        labels={"Churned": "Churn Rate (%)"}
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# 7. CUSTOMER INSIGHTS
# ==========================================

elif page == "Customer Insights":

    st.title("Customer Behaviour Insights")
    st.write("Explore customer engagement and purchasing patterns.")

    st.markdown("---")

    st.subheader("Engagement Analysis")

    engagement_features = [
        "Login_Frequency",
        "Session_Duration_Avg",
        "Pages_Per_Session",
        "Email_Open_Rate",
        "Social_Media_Engagement_Score"
    ]

    selected_feature = st.selectbox(
        "Select Engagement Feature",
        engagement_features
    )

    fig = px.box(
        df,
        x="Churned",
        y=selected_feature,
        color="Churned",
        color_discrete_map={
            0: "#D4FF00",
            1: "#FF4B6E"
        },
        labels={
            "Churned": "0 = Retained | 1 = Churned"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Purchase Behaviour")

    purchase_features = [
        "Total_Purchases",
        "Average_Order_Value",
        "Days_Since_Last_Purchase",
        "Cart_Abandonment_Rate",
        "Returns_Rate"
    ]

    selected_purchase = st.selectbox(
        "Select Purchase Feature",
        purchase_features
    )

    fig = px.box(
        df,
        x="Churned",
        y=selected_purchase,
        color="Churned",
        color_discrete_map={
            0: "#D4FF00",
            1: "#FF4B6E"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Average Customer Behaviour")

    behaviour_cols = [
        "Login_Frequency",
        "Total_Purchases",
        "Cart_Abandonment_Rate",
        "Days_Since_Last_Purchase",
        "Customer_Service_Calls"
    ]

    behaviour_data = (
        df.groupby("Churned")[behaviour_cols]
        .mean()
        .T
        .reset_index()
    )

    behaviour_data.columns = [
        "Feature",
        "Retained",
        "Churned"
    ]

    st.dataframe(
        behaviour_data.round(2),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 8. CUSTOMER CHURN PREDICTION
# ==========================================

elif page == "Churn Prediction":

    st.title("Customer Churn Prediction")

    st.write(
        "Enter customer details to estimate their churn probability."
    )

    st.info(
        "The prediction is generated using your trained "
        "machine learning model."
    )

    feature_columns = [
        col for col in df.columns if col != "Churned"
    ]

    numerical_cols = df[feature_columns].select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = df[feature_columns].select_dtypes(
        exclude=np.number
    ).columns.tolist()

    customer_data = {}

    with st.form("prediction_form"):

        st.subheader("Customer Details")

        col1, col2 = st.columns(2)

        for index, feature in enumerate(numerical_cols):

            default_value = float(df[feature].median())

            with (col1 if index % 2 == 0 else col2):

                customer_data[feature] = st.number_input(
                    feature.replace("_", " "),
                    value=default_value,
                    format="%.2f"
                )

        st.markdown("---")

        st.subheader("Additional Information")

        col1, col2 = st.columns(2)

        for index, feature in enumerate(categorical_cols):

            options = sorted(
                df[feature]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            with (col1 if index % 2 == 0 else col2):

                customer_data[feature] = st.selectbox(
                    feature.replace("_", " "),
                    options
                )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [customer_data],
            columns=feature_columns
        )

        try:

            prediction = int(model.predict(input_df)[0])

            probability = float(
                model.predict_proba(input_df)[0][1]
            )

            st.markdown("---")
            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

            col2.metric(
                "Predicted Class",
                "Churn" if prediction == 1 else "Retained"
            )

            st.progress(probability)

            if prediction == 1:

                st.error(
                    "This customer is predicted to churn."
                )

                st.warning(
                    "Consider reviewing customer engagement, "
                    "purchase frequency and service interactions."
                )

            else:

                st.success(
                    "This customer is predicted to be retained."
                )

        except Exception as error:

            st.error(f"Prediction Error: {error}")


# ==========================================
# 9. FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "E-Commerce Customer Churn Prediction | "
    "Built using Python, Scikit-learn, Plotly & Streamlit"
)
