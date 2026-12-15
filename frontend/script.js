
async function submitTransaction() {
    const transaction = {
        id: 107,
        amount: 75000,
        category: "Business",
        description: "Business payment"
    };

    // TEMPORARY MOCK RESPONSE
    const response = {
        success: true,
        transaction_id: 107,
        status: "RECEIVED",
        risk_level: "HIGH",
        reason: "Unusual transaction amount"
    };

    displayResult(response);
}

function displayResult(data) {
    console.log("Investigation Result:", data);
}

// Replace mock response with fetch() to backend later.
