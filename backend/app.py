
import os
import json
import pandas as pd
from datetime import datetime, timedelta
from functools import wraps
from flask import Flask, request, jsonify
from flask_cors import CORS
import jwt
from werkzeug.security import generate_password_hash, check_password_hash
from google import genai
from google.genai import types

app = Flask(__name__)
CORS(app)

app.config["SECRET_KEY"] = os.environ.get(
    "JWT_SECRET_KEY",
    "retailpulse_super_secret_2026"
)

CSV_PATH = "retail_promotion_inventory_cleaned (1).csv"

# Initialize Gemini Client
ai_client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY")
)

# Load CSV Dataset
df_inventory = pd.read_csv(CSV_PATH)
df_inventory["expire_date"] = df_inventory["expire_date"].fillna("N/A")


# ---------------------------------------------------------
# IN-MEMORY DATABASE
# ---------------------------------------------------------

USERS_DB = {
    "customer@retailpulse.in": {
        "id": "CUST_101",
        "email": "customer@retailpulse.in",
        "password_hash": generate_password_hash("cust123"),
        "role": "customer",
        "name": "Aarav Sharma",
        "customer_segment": "Premium",
        "region": "Hyderabad",
    },

    "merchant@retailpulse.in": {
        "id": "MERCH_201",
        "email": "merchant@retailpulse.in",
        "password_hash": generate_password_hash("merch123"),
        "role": "merchant",
        "name": "Priya Nair",
        "region": "All",
    },
}

ORDERS_DB = []

SEGMENT_LOYALTY_BONUS = {
    "Premium": 10,
    "Regular": 5,
    "Budget": 3,
    "New": 8,
}


# ---------------------------------------------------------
# JWT AUTHENTICATION
# ---------------------------------------------------------

def token_required(allowed_roles=None):

    def decorator(f):

        @wraps(f)
        def wrapper(*args, **kwargs):

            auth_header = request.headers.get("Authorization", "")

            if not auth_header.startswith("Bearer "):
                return jsonify({
                    "error": "Missing or invalid Authorization header"
                }), 401

            token = auth_header.split(" ")[1]

            try:
                payload = jwt.decode(
                    token,
                    app.config["SECRET_KEY"],
                    algorithms=["HS256"]
                )

            except jwt.ExpiredSignatureError:
                return jsonify({"error": "Token expired"}), 401

            except jwt.InvalidTokenError:
                return jsonify({"error": "Invalid token"}), 401

            if allowed_roles and payload.get("role") not in allowed_roles:
                return jsonify({"error": "Unauthorized role access"}), 403

            request.user = payload

            return f(*args, **kwargs)

        return wrapper

    return decorator


# ---------------------------------------------------------
# 1. AUTHENTICATION ENDPOINTS
# ---------------------------------------------------------

@app.route("/api/auth/register", methods=["POST"])
def register():

    data = request.get_json() or {}

    email = data.get("email", "").strip().lower()
    password = data.get("password", "")
    role = data.get("role", "customer")
    name = data.get("name", "User")
    region = data.get("region", "Hyderabad")
    customer_segment = data.get("customer_segment", "New")

    if not email or not password or role not in ["customer", "merchant"]:
        return jsonify({"error": "Invalid registration details"}), 400

    if email in USERS_DB:
        return jsonify({"error": "Email already registered"}), 409

    user_id = f"{'CUST' if role == 'customer' else 'MERCH'}_{len(USERS_DB) + 101}"

    USERS_DB[email] = {
        "id": user_id,
        "email": email,
        "password_hash": generate_password_hash(password),
        "role": role,
        "name": name,
        "region": region,
        "customer_segment": customer_segment if role == "customer" else None,
    }

    return jsonify({
        "message": f"{role.capitalize()} registered successfully",
        "user_id": user_id
    }), 201


@app.route("/api/auth/login", methods=["POST"])
def login():

    data = request.get_json() or {}

    email = data.get("email", "").strip().lower()
    password = data.get("password", "")
    expected_role = data.get("role")

    user = USERS_DB.get(email)

    if not user or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid credentials"}), 401

    if expected_role and user["role"] != expected_role:
        return jsonify({
            "error": f"Account is not registered as a {expected_role}"
        }), 403

    token_payload = {
        "user_id": user["id"],
        "email": user["email"],
        "name": user["name"],
        "role": user["role"],
        "region": user["region"],
        "customer_segment": user.get("customer_segment"),
        "exp": datetime.utcnow() + timedelta(hours=12),
    }

    token = jwt.encode(
        token_payload,
        app.config["SECRET_KEY"],
        algorithm="HS256"
    )

    return jsonify({
        "token": token,
        "user": {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"],
            "role": user["role"],
            "region": user["region"],
            "customer_segment": user.get("customer_segment"),
        },
    }), 200


# ---------------------------------------------------------
# 2. CUSTOMER ENDPOINTS
# ---------------------------------------------------------

@app.route("/api/customer/catalog", methods=["GET"])
@token_required(allowed_roles=["customer"])
def get_customer_catalog():

    region = request.args.get(
        "region",
        request.user.get("region", "Hyderabad")
    )

    category = request.args.get("category")
    search = request.args.get("search", "").lower()

    segment = request.user.get("customer_segment", "Regular")
    loyalty_bonus = SEGMENT_LOYALTY_BONUS.get(segment, 5)

    filtered = df_inventory[
        df_inventory["region"].str.lower() == region.lower()
    ].copy()

    if category and category != "All":
        filtered = filtered[
            filtered["product_category"].str.lower() == category.lower()
        ]

    if search:
        filtered = filtered[
            filtered["prod_name"].str.lower().str.contains(search)
            | filtered["pro_id"].str.lower().str.contains(search)
        ]

    filtered["loyalty_bonus"] = loyalty_bonus

    filtered["effective_discount"] = (
        filtered["discount"] + loyalty_bonus
    ).clip(upper=50)

    filtered["final_price"] = (
        filtered["selling_price"]
        * (1 - filtered["effective_discount"] / 100.0)
    ).round(2)

    cols = [
        "pro_id",
        "prod_name",
        "product_category",
        "region",
        "stock_available",
        "selling_price",
        "discount",
        "loyalty_bonus",
        "effective_discount",
        "final_price",
        "promotion_history",
        "demand_level",
        "expire_date"
    ]

    return jsonify({
        "region": region,
        "customer_segment": segment,
        "total_items": len(filtered),
        "products": filtered[cols].head(100).to_dict(orient="records"),
    }), 200


@app.route("/api/customer/orders", methods=["POST"])
@token_required(allowed_roles=["customer"])
def place_order():

    global df_inventory

    data = request.get_json() or {}
    items = data.get("items", [])

    if not items:
        return jsonify({"error": "Cart is empty"}), 400

    segment = request.user.get("customer_segment", "Regular")
    loyalty_bonus = SEGMENT_LOYALTY_BONUS.get(segment, 5)

    order_lines = []
    grand_total = 0.0

    for item in items:

        pro_id = item.get("pro_id")

        try:
            qty = int(item.get("qty", 1))
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid quantity"}), 400

        if qty <= 0:
            return jsonify({"error": "Quantity must be positive"}), 400

        idx = df_inventory.index[
            df_inventory["pro_id"] == pro_id
        ].tolist()

        if not idx:
            return jsonify({
                "error": f"Product {pro_id} not found"
            }), 404

        row_idx = idx[0]

        available = int(df_inventory.at[row_idx, "stock_available"])

        if available < qty:
            return jsonify({
                "error": f"Insufficient stock for {pro_id} (Available: {available})"
            }), 400

        base_price = float(df_inventory.at[row_idx, "selling_price"])
        base_disc = float(df_inventory.at[row_idx, "discount"])

        eff_disc = min(base_disc + loyalty_bonus, 50.0)

        unit_final = round(
            base_price * (1 - eff_disc / 100.0),
            2
        )

        line_total = round(unit_final * qty, 2)

        df_inventory.at[row_idx, "stock_available"] = available - qty

        df_inventory.at[row_idx, "units_sold"] = (
            int(df_inventory.at[row_idx, "units_sold"]) + qty
        )

        order_lines.append({
            "pro_id": pro_id,
            "prod_name": df_inventory.at[row_idx, "prod_name"],
            "qty": qty,
            "unit_final_price": unit_final,
            "line_total": line_total,
        })

        grand_total += line_total

    order_record = {
        "order_id": f"ORD_{len(ORDERS_DB) + 1001}",
        "customer_id": request.user["user_id"],
        "region": request.user["region"],
        "items": order_lines,
        "grand_total": round(grand_total, 2),
        "status": "Confirmed",
        "timestamp": datetime.utcnow().isoformat(),
    }

    ORDERS_DB.append(order_record)

    return jsonify({
        "message": "Order placed successfully",
        "order": order_record
    }), 201


# ---------------------------------------------------------
# 3. MERCHANT ENDPOINTS
# ---------------------------------------------------------

@app.route("/api/merchant/dashboard", methods=["GET"])
@token_required(allowed_roles=["merchant"])
def merchant_dashboard():

    region = request.args.get(
        "region",
        request.user.get("region", "All")
    )

    scoped = (
        df_inventory
        if region == "All"
        else df_inventory[df_inventory["region"] == region]
    )

    low_stock_count = int(
        (scoped["stock_available"] < 25).sum()
    )

    avg_margin = round(
        float(scoped["profit_margin"].mean()),
        2
    )

    total_revenue_est = round(
        float((scoped["selling_price"] * scoped["units_sold"]).sum()),
        2
    )

    category_breakdown = (
        scoped.groupby("product_category")
        .agg(
            sku_count=("pro_id", "count"),
            total_stock=("stock_available", "sum"),
            total_sold=("units_sold", "sum"),
            avg_margin=("profit_margin", "mean"),
        )
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    return jsonify({
        "region": region,
        "kpis": {
            "total_skus": len(scoped),
            "low_stock_alerts": low_stock_count,
            "avg_profit_margin_pct": avg_margin,
            "gross_sales_value_inr": total_revenue_est,
        },
        "category_breakdown": category_breakdown,
    }), 200


@app.route("/api/merchant/inventory", methods=["GET"])
@token_required(allowed_roles=["merchant"])
def get_merchant_inventory():

    region = request.args.get("region", "All")
    demand = request.args.get("demand_level")
    low_stock_only = request.args.get("low_stock") == "true"

    page = max(1, request.args.get("page", 1, type=int))
    limit = min(100, max(1, request.args.get("limit", 50, type=int)))

    scoped = df_inventory.copy()

    if region != "All":
        scoped = scoped[scoped["region"] == region]

    if demand:
        scoped = scoped[
            scoped["demand_level"].str.lower() == demand.lower()
        ]

    if low_stock_only:
        scoped = scoped[scoped["stock_available"] < 25]

    total = len(scoped)
    start = (page - 1) * limit

    records = scoped.iloc[
        start:start + limit
    ].to_dict(orient="records")

    return jsonify({
        "total": total,
        "page": page,
        "limit": limit,
        "items": records,
    }), 200


@app.route("/api/merchant/inventory/<pro_id>", methods=["PATCH"])
@token_required(allowed_roles=["merchant"])
def update_inventory_item(pro_id):

    global df_inventory

    data = request.get_json() or {}

    idx = df_inventory.index[
        df_inventory["pro_id"] == pro_id
    ].tolist()

    if not idx:
        return jsonify({"error": "Product not found"}), 404

    row_idx = idx[0]

    if "stock_delta" in data:
        df_inventory.at[row_idx, "stock_available"] = max(
            0,
            int(df_inventory.at[row_idx, "stock_available"])
            + int(data["stock_delta"])
        )

    if "discount" in data:
        df_inventory.at[row_idx, "discount"] = max(
            0,
            min(80, float(data["discount"]))
        )

    if "promotion_history" in data:
        df_inventory.at[row_idx, "promotion_history"] = str(
            data["promotion_history"]
        )

    cost = float(df_inventory.at[row_idx, "unit_cost"])
    price = float(df_inventory.at[row_idx, "selling_price"])
    disc = float(df_inventory.at[row_idx, "discount"])

    net_price = price * (1 - disc / 100.0)

    new_margin = (
        round(((net_price - cost) / net_price) * 100, 2)
        if net_price > 0 else 0.0
    )

    df_inventory.at[row_idx, "profit_margin"] = new_margin

    return jsonify({
        "message": f"Updated {pro_id}",
        "product": df_inventory.iloc[row_idx].to_dict(),
    }), 200


# ---------------------------------------------------------
# 4. GEMINI AI AGENT
# ---------------------------------------------------------

def build_inventory_context(role, region, segment=None):

    scoped = (
        df_inventory
        if region == "All"
        else df_inventory[df_inventory["region"] == region]
    )

    if scoped.empty:
        scoped = df_inventory

    if role == "customer":

        top_deals = scoped.sort_values(
            by=["discount", "units_sold"],
            ascending=False
        ).head(15)

        cols = [
            "pro_id",
            "prod_name",
            "product_category",
            "selling_price",
            "discount",
            "promotion_history",
            "stock_available",
            "expire_date"
        ]

        return (
            f"Customer Region: {region} | Segment: {segment} "
            f"(Eligible for extra "
            f"{SEGMENT_LOYALTY_BONUS.get(segment, 5)}% loyalty discount).\n"
            f"Sample Regional Deals (INR):\n"
            f"{top_deals[cols].to_json(orient='records')}"
        )

    else:

        low_stock = scoped[
            scoped["stock_available"] < 20
        ].head(10)

        high_margin = scoped.sort_values(
            by="profit_margin",
            ascending=False
        ).head(10)

        cols = [
            "pro_id",
            "prod_name",
            "region",
            "stock_available",
            "units_sold",
            "unit_cost",
            "selling_price",
            "discount",
            "profit_margin",
            "demand_level",
            "expire_date"
        ]

        return (
            f"Merchant Scope Region: {region} | Total SKUs: {len(scoped)}\n"
            f"Critical Low-Stock SKUs (<20 units):\n"
            f"{low_stock[cols].to_json(orient='records')}\n"
            f"Top Profit Margin SKUs:\n"
            f"{high_margin[cols].to_json(orient='records')}"
        )


@app.route("/api/ai/agent", methods=["POST"])
@token_required(allowed_roles=["customer", "merchant"])
def ai_agent_chat():

    data = request.get_json() or {}

    user_message = data.get("message", "").strip()

    target_region = data.get(
        "region",
        request.user.get("region", "Hyderabad")
    )

    if not user_message:
        return jsonify({"error": "Message is required"}), 400

    role = request.user["role"]
    segment = request.user.get("customer_segment")

    grounding_data = build_inventory_context(
        role,
        target_region,
        segment
    )

    if role == "customer":

        system_instruction = (
            "You are RetailPulse Customer Shopping AI in India. Use ₹ (INR). "
            "Help the customer find best deals, calculate final prices including "
            "their segment loyalty bonus, check regional stock availability, "
            "and warn about near-expiry items. "
            "Ground your answers strictly in the provided inventory snapshot."
        )

    else:

        system_instruction = (
            "You are RetailPulse Merchant Operations & Pricing AI Strategist in India. "
            "Use ₹ (INR). Analyze stockout risks, recommend restock quantities, "
            "suggest promotion adjustments (Festival Offer, Clearance Sale, "
            "Buy One Get One) without eroding profit_margin below unit_cost, "
            "and highlight expiring stock. "
            "Ground your answers strictly in the provided inventory snapshot."
        )

    prompt = (
        f"LIVE INVENTORY CONTEXT:\n{grounding_data}\n\n"
        f"USER QUERY:\n{user_message}"
    )

    try:

        response = ai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
            ),
        )

        return jsonify({
            "role": role,
            "region": target_region,
            "reply": response.text,
        }), 200

    except Exception as e:

        return jsonify({
            "error": f"AI Agent error: {str(e)}"
        }), 500


# ---------------------------------------------------------
# 5. TRANSACTION ENDPOINTS (FROM MAIN BRANCH)
# ---------------------------------------------------------

@app.route("/api/transactions", methods=["POST"])
def create_transaction():

    data = request.get_json()

    if not data:
        return jsonify({"error": "Invalid request"}), 400

    return jsonify({
        "success": True,
        "transaction_id": data.get("id"),
        "status": "RECEIVED"
    }), 201


@app.route("/api/investigate", methods=["POST"])
def investigate():

    data = request.get_json() or {}

    return jsonify({
        "transaction_id": data.get("transaction_id"),
        "risk_level": "HIGH",
        "suspicious": True,
        "reason": "Unusual transaction amount",
        "recommendation": "Manual verification required"
    }), 200


# ---------------------------------------------------------
# RUN APPLICATION
# ---------------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
