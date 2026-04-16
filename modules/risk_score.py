def calculate_risk_score(credit_history, income, loan_amount):

    score = 50

    if credit_history == 1:
        score += 30
    else:
        score -= 20

    if income > 5000:
        score += 10
    else:
        score -= 10

    if loan_amount > income:
        score -= 15
    else:
        score += 5

    score = max(0, min(100, score))

    return score