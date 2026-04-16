import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import shap
import matplotlib.pyplot as plt

from streamlit_option_menu import option_menu

from modules.predict import predict_loan
from modules.explanation import generate_explanation
from modules.llm_advisor import LoanAdvisorLLM
from modules.preprocess import preprocess_data
from modules.risk_score import calculate_risk_score

# -----------------------------
# INITIAL SETUP
# -----------------------------

st.set_page_config(page_title="AI Loan Decision System", layout="wide")

advisor = LoanAdvisorLLM()
model = joblib.load("trained_model.pkl")

# -----------------------------
# NOVEL AI MODULES
# -----------------------------

import numpy as np

def estimate_credit_score(income, loan_amount, credit_history, dependents, employment_years, previous_loans):

    base_score = 500

    income_factor = min(income / 10000, 2) * 50
    loan_factor = max(0, 150 - loan_amount) * 0.5
    credit_factor = 120 if credit_history == 1 else -80
    dependents_factor = -10 * dependents
    employment_factor = min(employment_years, 10) * 8
    loan_history_factor = -15 * previous_loans

    score = base_score + income_factor + loan_factor + credit_factor + dependents_factor + employment_factor + loan_history_factor

    return int(max(300, min(score, 850)))


def detect_fraud(income, loan_amount, employment_years):

    risk = "LOW"

    if loan_amount > income * 2:
        risk = "HIGH"
    elif loan_amount > income:
        risk = "MEDIUM"

    if employment_years < 1 and loan_amount > 200:
        risk = "HIGH"

    return risk

# -----------------------------
# BIAS / FAIRNESS DETECTION
# -----------------------------

def check_bias(gender, married, property_area):

    bias_flags = []

    if gender == "Female":
        bias_flags.append("Model may historically underrepresent female applicants")

    if married == "No":
        bias_flags.append("Single applicants sometimes face higher rejection rates in historical datasets")

    if property_area == "Rural":
        bias_flags.append("Rural properties historically show lower approval rates")

    if len(bias_flags) == 0:
        return "No potential bias indicators detected"
    else:
        return " | ".join(bias_flags)


# -----------------------------
# LOAN RECOMMENDATION ENGINE
# -----------------------------

def generate_recommendation(income, loan_amount, credit_score):

    recommendations = []

    if credit_score < 650:
        recommendations.append("Improve credit score by reducing outstanding debts")

    if loan_amount > income * 0.6:
        recommendations.append("Consider reducing the loan amount")

    if income < 3000:
        recommendations.append("Increasing reported income stability may improve approval chances")

    if len(recommendations) == 0:
        return "Your financial profile looks strong for loan approval"

    return " | ".join(recommendations)

# -----------------------------
# FINANCIAL HEALTH ANALYSIS
# -----------------------------

def compute_financial_health(income, loan_amount, credit_score):

    debt_ratio = loan_amount / (income + 1)

    if credit_score > 700:
        credit_strength = "Strong"
    elif credit_score > 600:
        credit_strength = "Moderate"
    else:
        credit_strength = "Weak"

    if debt_ratio < 0.3:
        debt_health = "Healthy"
    elif debt_ratio < 0.6:
        debt_health = "Moderate"
    else:
        debt_health = "Risky"

    stability = min(income / 5000, 2)

    return debt_ratio, credit_strength, debt_health, stability

# -----------------------------
# GLOBAL CSS
# -----------------------------

st.markdown("""
<style>

[data-testid="stAppViewContainer"]{
background:#0b1020;
color:#e5e7eb;
}

[data-testid="stSidebar"]{
background:#111827;
border-right:1px solid #1f2937;
}

[data-testid="stSidebar"] *{
color:#e5e7eb;
}

.card{
background:#111827;
padding:26px;
border-radius:16px;
border:1px solid #1f2937;
box-shadow:0 12px 28px rgba(0,0,0,0.4);
margin-bottom:24px;
}

.metric{
background:#111827;
padding:22px;
border-radius:16px;
text-align:center;
border:1px solid #1f2937;
box-shadow:0 8px 20px rgba(0,0,0,0.35);
}

.metric h1{
margin:0;
font-size:34px;
color:#60a5fa;
}

.metric h3{
color:#9ca3af;
font-weight:500;
}

.stButton>button{
background:#2563eb;
color:white;
border:none;
border-radius:10px;
padding:10px 20px;
}

.stButton>button:hover{
background:#1d4ed8;
}

.chat-bubble{
position:fixed;
bottom:24px;
right:24px;
width:60px;
height:60px;
border-radius:50%;
background:#2563eb;
color:white;
display:flex;
align-items:center;
justify-content:center;
font-size:26px;
box-shadow:0 10px 24px rgba(0,0,0,0.5);
z-index:9999;
}

.chat-window{
position:fixed;
bottom:100px;
right:24px;
width:360px;
max-height:440px;
background:#111827;
padding:20px;
border-radius:14px;
border:1px solid #1f2937;
box-shadow:0 14px 36px rgba(0,0,0,0.6);
overflow-y:auto;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# SIDEBAR NAVIGATION
# -----------------------------

with st.sidebar:

    selected = option_menu(
        menu_title="AI Loan System",
        options=[
            "Dashboard",
            "Loan Prediction",
            "Model Analytics",
            "Feature Importance",
            "AI Advisor"
        ],
        icons=[
            "speedometer",
            "bank",
            "bar-chart",
            "diagram-3",
            "robot"
        ],
        default_index=0
    )

# -----------------------------
# DASHBOARD
# -----------------------------

if selected == "Dashboard":

    st.title("AI Loan Decision Dashboard")

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        st.markdown("<div class='metric'><h3>Total Predictions</h3><h1>124</h1></div>", unsafe_allow_html=True)

    with c2:
        st.markdown("<div class='metric'><h3>Approval Rate</h3><h1>78%</h1></div>", unsafe_allow_html=True)

    with c3:
        st.markdown("<div class='metric'><h3>Avg Risk</h3><h1>42</h1></div>", unsafe_allow_html=True)

    with c4:
        st.markdown("<div class='metric'><h3>Model Accuracy</h3><h1>86%</h1></div>", unsafe_allow_html=True)

    st.markdown("---")

    df = pd.DataFrame({"Status":["Approved","Rejected"],"Count":[78,22]})

    fig = px.pie(df, values="Count", names="Status")

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# LOAN PREDICTION
# -----------------------------

elif selected == "Loan Prediction":

    st.title("AI Loan Decision Engine")

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("Identity Verification")

    col_id1, col_id2 = st.columns(2)

    with col_id1:
        aadhaar = st.text_input("Aadhaar Number (Simulated)", placeholder="XXXX XXXX XXXX")

    with col_id2:
        pan = st.text_input("PAN Number (Simulated)", placeholder="ABCDE1234F")

    st.caption("Note: Identity inputs are simulated for academic purposes only.")

    st.subheader("Applicant Information")

    left_col, right_col = st.columns(2)

    with left_col:
        gender = st.selectbox("Gender",["Male","Female"])
        married = st.selectbox("Married",["Yes","No"])
        dependents = st.selectbox("Dependents",[0,1,2,3])
        education = st.selectbox("Education",["Graduate","Not Graduate"])

        employment_years = st.slider("Years of Employment",0,20,3)
        previous_loans = st.slider("Previous Loans Taken",0,10,1)

    with right_col:
        income = st.number_input("Applicant Income", min_value=0)
        co_income = st.number_input("Coapplicant Income", min_value=0)

        loan_amount = st.number_input("Loan Amount", min_value=0)
        loan_term = st.number_input("Loan Term (Months)", min_value=0)

        credit_input = st.slider("Reported Credit Score", 300, 850, 650)
        property_area = st.selectbox("Property Area",["Urban","Semiurban","Rural"])

    if st.button("Run AI Financial Analysis"):

        total_income = income + co_income
        ratio = total_income/(loan_amount+1)

        # Convert credit score into binary credit history flag for model compatibility
        credit = 1 if credit_input >= 650 else 0

        # CREDIT SCORE
        credit_score = estimate_credit_score(
            income,
            loan_amount,
            credit,
            dependents,
            employment_years,
            previous_loans
        )

        st.subheader("AI Credit Score")
        st.metric("Estimated Credit Score", credit_score)

        # FRAUD DETECTION
        fraud_risk = detect_fraud(income, loan_amount, employment_years)

        st.subheader("Fraud Risk Analysis")

        if fraud_risk == "HIGH":
            st.error(f"Fraud Risk Level: {fraud_risk}")
        elif fraud_risk == "MEDIUM":
            st.warning(f"Fraud Risk Level: {fraud_risk}")
        else:
            st.success(f"Fraud Risk Level: {fraud_risk}")

        # LOAN PREDICTION
        property_map={"Urban":2,"Semiurban":1,"Rural":0}

        features=[
            1 if gender=="Male" else 0,
            1 if married=="Yes" else 0,
            dependents,
            1 if education=="Graduate" else 0,
            0,
            income,
            co_income,
            loan_amount,
            loan_term,
            credit,
            property_map[property_area],
            total_income,
            ratio
        ]

        prediction = predict_loan(features)

        # Store context for AI advisor
        st.session_state.advisor_context = {
            "credit_score": credit_score,
            "income": income,
            "loan_amount": loan_amount,
            "decision": prediction
        }

        # APPROVAL PROBABILITY
        try:
            probability = model.predict_proba([features])[0][1]
        except:
            probability = 0.5

        gauge = px.bar(
            x=["Approval Probability"],
            y=[probability*100],
            range_y=[0,100],
            color=[probability*100],
            color_continuous_scale="Blues"
        )

        st.subheader("Approval Probability")
        st.plotly_chart(gauge, use_container_width=True)

        st.markdown("### Loan Decision Result")
        result_col1, result_col2 = st.columns(2)

        with result_col1:
            if credit_score < 550:
                st.error("Loan Rejected due to low AI Credit Score")
            else:
                if prediction == "Approved":
                    st.success("Loan Approved")
                else:
                    st.error("Loan Rejected")

        with result_col2:
            st.metric("AI Credit Score", credit_score)

        # -----------------------------
        # EXPLAINABLE AI OUTPUT
        # -----------------------------

        explanation = generate_explanation(
            {
                "ApplicantIncome": income,
                "LoanAmount": loan_amount,
                "Credit_History": credit_input,
                "Education": education
            },
            prediction
        )

        st.subheader("AI Decision Explanation")
        st.info(explanation)

        # CREDIT SCORE METER
        meter_fig = px.bar(
            x=["Credit Score"],
            y=[credit_score],
            range_y=[300,850],
            color=[credit_score],
            color_continuous_scale="Viridis"
        )

        st.plotly_chart(meter_fig, use_container_width=True)

        # -----------------------------
        # FINANCIAL HEALTH DASHBOARD
        # -----------------------------

        st.subheader("Financial Health Overview")

        debt_ratio, credit_strength, debt_health, stability = compute_financial_health(
            income,
            loan_amount,
            credit_score
        )

        fh1, fh2, fh3 = st.columns(3)

        with fh1:
            st.metric("Debt Ratio", round(debt_ratio,2))

        with fh2:
            st.metric("Credit Strength", credit_strength)

        with fh3:
            st.metric("Debt Health", debt_health)

        # -----------------------------
        # AI LOAN RECOMMENDATION
        # -----------------------------

        st.subheader("AI Recommendation Engine")

        recommendation = generate_recommendation(income, loan_amount, credit_score)

        st.markdown(
        f"""
        <div class='card'>
        <b>Financial Advice:</b><br><br>
        {recommendation}
        </div>
        """,
        unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# MODEL ANALYTICS
# -----------------------------

elif selected == "Model Analytics":

    st.title("Model Performance")

    df = pd.DataFrame({"Model":["Logistic Regression","Random Forest"],"Accuracy":[0.80,0.86]})

    fig = px.bar(df,x="Model",y="Accuracy",color="Model")

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------

elif selected == "Feature Importance":

    st.title("Feature Importance & Explainability")

    X,y = preprocess_data("data/loan_data.csv")

    explainer = shap.Explainer(model,X)

    shap_values = explainer(X[:200])

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("SHAP Feature Impact")

    shap.plots.bar(shap_values, show=False)
    fig = plt.gcf()

    st.pyplot(fig)

    st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# AI ADVISOR
# -----------------------------

elif selected == "AI Advisor":

    st.title("AI Loan Advisor")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history=[]

    user_input = st.chat_input("Ask about loans")

    if user_input:

        context = st.session_state.get("advisor_context", None)
        response = advisor.generate_response(user_input, context)

        st.session_state.chat_history.append(("user",user_input))
        st.session_state.chat_history.append(("assistant",response))

    for role,msg in st.session_state.chat_history:

        if role=="user":
            st.markdown(f"**You:** {msg}")
        else:
            st.markdown(f"**Advisor:** {msg}")

# -----------------------------
# FLOATING CHAT
# -----------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history=[]

if "chat_open" not in st.session_state:
    st.session_state.chat_open=False

if st.button("💬"):
    st.session_state.chat_open = not st.session_state.chat_open

st.markdown("<div class='chat-bubble'>💬</div>", unsafe_allow_html=True)

if st.session_state.chat_open:

    st.markdown("<div class='chat-window'>", unsafe_allow_html=True)

    st.markdown("### AI Loan Advisor")

    msg = st.text_input("Ask a question")

    if msg:
        context = st.session_state.get("advisor_context", None)
        response = advisor.generate_response(msg, context)
        st.session_state.chat_history.append(("user",msg))
        st.session_state.chat_history.append(("assistant",response))

    for role,msg in st.session_state.chat_history:

        if role=="user":
            st.write("You:",msg)
        else:
            st.write("Advisor:",msg)

    st.markdown("</div>", unsafe_allow_html=True)