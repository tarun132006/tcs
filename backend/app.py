
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route("/api/transactions", methods=["POST"])
def create_transaction():

    data = request.get_json()

    if not data:
        return jsonify({"error": "Invalid request"}), 400

    # TEMPORARY MOCK DATABASE
    return jsonify({
        "success": True,
        "transaction_id": data.get("id"),
        "status": "RECEIVED"
    }), 201


@app.route("/api/investigate", methods=["POST"])
def investigate():

    data = request.get_json()

    # TEMPORARY MOCK AI RESPONSE
    return jsonify({
        "transaction_id": data.get("transaction_id"),
        "risk_level": "HIGH",
        "suspicious": True,
        "reason": "Unusual transaction amount",
        "recommendation": "Manual verification required"
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
