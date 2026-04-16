import os

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except:
    OPENAI_AVAILABLE = False


class LoanAdvisorLLM:

    def __init__(self):
        self.memory = []
        self.client = None

        if OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            self.client = OpenAI()

    def generate_response(self, question, prediction_context=None):

        self.memory.append({"role": "user", "content": question})

        # If OpenAI available use real LLM
        if self.client:

            system_prompt = """
You are a financial AI advisor helping users understand loan approval decisions.
Provide simple but informative financial advice.
"""

            messages = [{"role": "system", "content": system_prompt}] + self.memory

            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages
            )

            answer = response.choices[0].message.content

        else:
            # -----------------------------
            # Enhanced local AI advisor logic
            # -----------------------------

            q = question.lower()

            credit_score = None
            income = None
            loan_amount = None
            decision = None

            if prediction_context:
                credit_score = prediction_context.get("credit_score")
                income = prediction_context.get("income")
                loan_amount = prediction_context.get("loan_amount")
                decision = prediction_context.get("decision")

            if "why" in q or "rejected" in q:
                if decision == "Rejected":
                    answer = (
                        "Your loan may be rejected due to a combination of factors such as "
                        "low credit score, high loan amount compared to income, or unstable employment history. "
                        "Improving your credit score and reducing the requested loan amount can increase approval chances."
                    )
                else:
                    answer = (
                        "Your loan appears acceptable based on the current financial indicators. "
                        "Maintaining good repayment behavior and stable income will help maintain eligibility."
                    )

            elif "improve" in q or "increase" in q or "approval" in q:
                tips = []

                if credit_score and credit_score < 650:
                    tips.append("improving your credit score by reducing outstanding debts")

                if income and loan_amount and loan_amount > income * 0.6:
                    tips.append("requesting a smaller loan relative to your income")

                tips.append("maintaining stable employment history")

                answer = "You can improve approval chances by " + ", ".join(tips) + "."

            elif "credit score" in q or "credit" in q:
                answer = (
                    "Credit score reflects your financial reliability. Scores above 700 are considered strong, "
                    "while scores below 600 may reduce loan approval probability. Paying bills on time and "
                    "keeping debt levels low can improve your score."
                )

            elif "income" in q or "salary" in q:
                answer = (
                    "Stable and higher income improves loan eligibility because it indicates stronger repayment ability. "
                    "Lenders often compare your loan amount with your total income to assess risk."
                )

            elif "fraud" in q or "risk" in q:
                answer = (
                    "Fraud or financial risk indicators appear when loan amounts are unusually high compared "
                    "to income or when employment history is very short. Financial institutions use these "
                    "signals to detect potentially risky applications."
                )

            else:
                answer = (
                    "Loan approval is influenced by multiple factors including credit score, income stability, "
                    "loan amount, employment duration, and past repayment behavior. Improving any of these "
                    "factors can increase your approval probability."
                )

        self.memory.append({"role": "assistant", "content": answer})

        return answer