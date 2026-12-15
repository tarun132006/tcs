
def analyze_transaction(transaction_data):

    # TEMPORARY MOCK AI LOGIC

    amount = transaction_data.get("amount", 0)

    if amount > 50000:
        risk = "HIGH"
    else:
        risk = "LOW"

    return {
        "risk_level": risk,
        "suspicious": risk == "HIGH",
        "reason": "Mock AI analysis",
        "recommendation": "Manual verification required"
    }


if __name__ == "__main__":
    sample = {
        "id": 107,
        "amount": 75000,
        "category": "Business"
    }

    print(analyze_transaction(sample))
