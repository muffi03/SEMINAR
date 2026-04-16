import joblib
import numpy as np

# Load trained model
model = joblib.load("trained_model.pkl")


def predict_loan(features):
    """
    Predict loan approval based on input features
    """

    features = np.array(features).reshape(1, -1)

    prediction = model.predict(features)

    if prediction[0] == 1:
        return "Approved"
    else:
        return "Rejected"