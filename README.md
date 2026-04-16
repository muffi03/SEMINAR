

# AI Loan Decision System

An AI-powered financial decision support system that predicts loan approval using machine learning, explainable AI, financial risk analysis, and an intelligent advisory chatbot.

This project demonstrates how modern AI techniques can assist financial institutions in evaluating loan applications while maintaining transparency and user interaction.

---

# Project Overview

The system analyzes financial and personal information of an applicant and performs multiple layers of AI analysis before providing a loan decision.

The platform includes:

• Machine Learning based loan approval prediction  
• AI-generated credit score estimation  
• Fraud / risk detection  
• Explainable AI decision explanation  
• Financial health analysis  
• Bias / fairness detection  
• AI loan recommendation engine  
• Intelligent financial advisor chatbot  
• Interactive Streamlit dashboard  

This project simulates a **modern FinTech loan decision engine** similar to systems used by banks and lending platforms.

---

# Features

## Loan Prediction Model
A machine learning model predicts whether a loan should be approved based on financial and demographic features.

## AI Credit Score Estimation
Instead of relying on a binary credit history, the system estimates a credit score using financial indicators such as:

- income
- loan amount
- employment duration
- number of dependents
- previous loans

## Fraud Detection
Detects suspicious applications such as:

- unusually high loan amounts relative to income
- unstable employment history

## Explainable AI
The system explains why a loan decision was made using feature-based reasoning.

## Approval Probability
Displays probability of approval using model confidence.

## Financial Health Dashboard
Shows key financial indicators:

- debt ratio
- credit strength
- debt health

## Bias / Fairness Analysis
Checks for potential bias indicators in decision making.

## Recommendation Engine
Provides suggestions to improve approval chances.

Example recommendations:

- reduce loan amount
- improve credit score
- maintain stable employment

## AI Loan Advisor Chatbot
A conversational AI assistant that answers questions about:

- loan rejection reasons
- credit score impact
- financial risk
- approval improvement strategies

The chatbot uses prediction context to give personalized answers.

---

# System Architecture

User Input  
↓  
Identity Verification (Simulated Aadhaar / PAN)  
↓  
Financial Feature Processing  
↓  
AI Credit Score Estimator  
↓  
Fraud Detection  
↓  
Machine Learning Loan Prediction  
↓  
Explainable AI  
↓  
Approval Probability Analysis  
↓  
Financial Health Dashboard  
↓  
AI Recommendation Engine  
↓  
AI Loan Advisor

---

# Tech Stack

Python  
Streamlit – Interactive dashboard  
Scikit-learn – Machine learning model  
Pandas – Data processing  
Plotly – Data visualization  
SHAP – Explainable AI  

---

# Project Structure

```
TY_SEMINAR
│
├── app.py
├── trained_model.pkl
│
├── data
│   └── loan_data.csv
│
├── model
│   └── train_model.py
│
└── modules
    ├── predict.py
    ├── preprocess.py
    ├── explanation.py
    ├── risk_score.py
    └── llm_advisor.py
```

---

# Installation

Clone the repository

```
git clone <repository-url>
cd TY_SEMINAR
```

Create virtual environment

```
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies

```
pip install -r requirements.txt
```

---

# Run the Application

Start the Streamlit dashboard

```
streamlit run app.py
```

Then open the browser at

```
http://localhost:8501
```

---

# Example Workflow

1. Enter applicant details
2. Provide simulated Aadhaar and PAN
3. Enter financial information
4. Run AI financial analysis
5. Review:
   - AI credit score
   - fraud risk
   - loan approval prediction
   - approval probability
   - financial health metrics
6. Ask questions to the AI advisor

---

# Academic Context

This project was developed as part of a **B.Tech CSE (AI & Data Science) seminar project**.

The goal is to demonstrate how AI systems can assist financial institutions in making data-driven and explainable loan decisions.

---

# Ethical Note

The system uses **simulated Aadhaar and PAN inputs** for demonstration purposes only.

No real personal data or government databases are accessed.

---

# Future Improvements

Possible extensions include:

- integration with real credit bureau datasets
- deep learning based credit scoring
- advanced fraud detection models
- bias mitigation algorithms
- deployment as a cloud-based fintech platform

---

# Author

Muffadal Bootwala  
B.Tech CSE (AI & Data Science)