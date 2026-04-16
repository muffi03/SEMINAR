import pandas as pd
from sklearn.preprocessing import LabelEncoder


def preprocess_data(path):

    df = pd.read_csv(path)

    # Drop ID column
    if "Loan_ID" in df.columns:
        df = df.drop(columns=["Loan_ID"])

    # Fix Dependents column ("3+" -> 3)
    df["Dependents"] = df["Dependents"].replace("3+", 3)
    df["Dependents"] = pd.to_numeric(df["Dependents"], errors="coerce")

    # Handle missing values
    df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])
    df["Married"] = df["Married"].fillna(df["Married"].mode()[0])
    df["Dependents"] = df["Dependents"].fillna(df["Dependents"].mode()[0])
    df["Self_Employed"] = df["Self_Employed"].fillna(df["Self_Employed"].mode()[0])

    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
    df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].median())
    df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])

    # Convert Loan_Status
    df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

    # Feature Engineering
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["IncomeLoanRatio"] = df["TotalIncome"] / (df["LoanAmount"] + 1)

    # Encode categorical columns
    label_encoder = LabelEncoder()

    categorical_columns = [
        "Gender",
        "Married",
        "Education",
        "Self_Employed",
        "Property_Area"
    ]

    for col in categorical_columns:
        df[col] = label_encoder.fit_transform(df[col])

    # Final safety check: remove remaining NaNs
    df = df.dropna()

    X = df.drop(columns=["Loan_Status"])
    y = df["Loan_Status"]

    return X, y