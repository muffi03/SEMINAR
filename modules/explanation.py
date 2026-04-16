def generate_explanation(input_data, prediction):

    income = input_data.get("ApplicantIncome", 0)
    loan_amount = input_data.get("LoanAmount", 0)
    credit_history = input_data.get("Credit_History", 0)
    education = input_data.get("Education", 0)

    explanation = ""

    if prediction == "Approved":

        explanation += "The loan application was approved because "

        reasons = []

        if credit_history == 1:
            reasons.append("the applicant has a strong credit history")

        if income > 4000:
            reasons.append("the applicant has sufficient monthly income")

        if loan_amount < 200:
            reasons.append("the requested loan amount is within a manageable range")

        if education == 1:
            reasons.append("the applicant has a graduate education level")

        explanation += ", ".join(reasons) + "."

    else:

        explanation += "The loan application was rejected because "

        reasons = []

        if credit_history == 0:
            reasons.append("the applicant has poor or missing credit history")

        if income < 2500:
            reasons.append("the applicant income is relatively low")

        if loan_amount > 250:
            reasons.append("the requested loan amount is high compared to income")

        if not reasons:
            reasons.append("the financial indicators suggest a higher repayment risk")

        explanation += ", ".join(reasons) + "."

    return explanation