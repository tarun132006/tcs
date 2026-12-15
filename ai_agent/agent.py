
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

try:
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.preprocessing import StandardScaler
except ImportError:
    KMeans = None
    TfidfVectorizer = None
    StandardScaler = None
    cosine_similarity = None


PRODUCT_CATEGORIES = ("Electronics", "Fashion", "Groceries")
REGIONS = ("North", "South", "East", "West", "Central")


def analyze_transaction(transaction_data):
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


def generate_synthetic_retail_data(num_customers=500, seed=42):
    """Return reproducible transaction, product, and customer data frames."""
    if not 1 <= num_customers <= 10000:
        raise ValueError("num_customers must be between 1 and 10000")

    rng = np.random.default_rng(seed)
    product_rows = []
    product_number = 0
    catalog = {
        "Electronics": ["Wireless Headphones", "Smartwatch", "Bluetooth Speaker", "Tablet"],
        "Fashion": ["Denim Jacket", "Running Shoes", "Cotton T-Shirt", "Leather Bag"],
        "Groceries": ["Coffee Beans", "Olive Oil", "Pasta", "Organic Cereal"],
    }
    price_ranges = {"Electronics": (35, 350), "Fashion": (15, 180), "Groceries": (3, 35)}
    for category, names in catalog.items():
        for name in names:
            product_number += 1
            product_rows.append({
                "product_id": f"P{product_number:03d}",
                "product_name": name,
                "category": category,
                "description": f"Everyday {category.lower()} {name.lower()}",
                "tags": f"{category.lower()} quality popular",
                "is_consumable": category == "Groceries",
                "price": round(float(rng.uniform(*price_ranges[category])), 2),
            })
    products = pd.DataFrame(product_rows)

    customer_rows = []
    transaction_rows = []
    today = datetime.now().date()
    for customer_number in range(1, num_customers + 1):
        customer_id = f"customer-{customer_number:05d}"
        preferences = rng.dirichlet([1.3, 1.3, 1.3])
        region = REGIONS[(customer_number - 1) % len(REGIONS)]
        customer_rows.append({"customer_id": customer_id, "region": region})
        base_count = int(rng.integers(2, 14))
        if rng.random() < 0.18:
            base_count = int(rng.integers(1, 4))
        for _ in range(base_count):
            category_index = int(rng.choice(len(PRODUCT_CATEGORIES), p=preferences))
            category = PRODUCT_CATEGORIES[category_index]
            category_products = products.loc[products["category"] == category]
            product = category_products.iloc[int(rng.integers(0, len(category_products)))]
            quantity = int(rng.integers(1, 4)) if category == "Groceries" else 1
            days_ago = int(rng.integers(0, 366))
            transaction_rows.append({
                "customer_id": customer_id,
                "product_id": product["product_id"],
                "date": today - timedelta(days=days_ago),
                "quantity": quantity,
                "amount": round(float(product["price"] * quantity), 2),
            })

    return pd.DataFrame(transaction_rows), products, pd.DataFrame(customer_rows)


def _cosine_matrix(matrix):
    if cosine_similarity is not None:
        return cosine_similarity(matrix)
    values = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    normalized = np.divide(values, norms, out=np.zeros_like(values), where=norms != 0)
    return normalized @ normalized.T


def _fallback_kmeans(values, n_clusters, seed=42):
    rng = np.random.default_rng(seed)
    centers = values[rng.choice(len(values), size=n_clusters, replace=False)].copy()
    labels = np.zeros(len(values), dtype=int)
    for _ in range(100):
        distances = ((values[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        next_labels = distances.argmin(axis=1)
        if np.array_equal(next_labels, labels):
            break
        labels = next_labels
        for cluster in range(n_clusters):
            members = values[labels == cluster]
            if len(members):
                centers[cluster] = members.mean(axis=0)
            else:
                centers[cluster] = values[int(rng.integers(0, len(values)))]
    return labels


def _fallback_tfidf(texts):
    tokens = [re.findall(r"[a-z0-9]+", text.lower()) for text in texts]
    vocabulary = sorted({token for row in tokens for token in row})
    if not vocabulary:
        return np.zeros((len(texts), 0))
    indices = {token: index for index, token in enumerate(vocabulary)}
    matrix = np.zeros((len(texts), len(vocabulary)), dtype=float)
    for row_index, row in enumerate(tokens):
        for token in row:
            matrix[row_index, indices[token]] += 1
    document_frequency = (matrix > 0).sum(axis=0)
    inverse_frequency = np.log((1 + len(texts)) / (1 + document_frequency)) + 1
    matrix *= inverse_frequency
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms != 0)


class CustomerIntelligence:
    """Customer segmentation, hybrid recommendations, and promotion targeting."""

    def __init__(self, transactions=None, products=None, customers=None, num_customers=500, seed=42, n_clusters=4):
        self.seed = seed
        self.n_clusters = n_clusters
        if isinstance(transactions, dict):
            payload = transactions
            transactions = payload.get("transactions")
            products = products if products is not None else payload.get("products")
            customers = customers if customers is not None else payload.get("customers")
        if transactions is None or products is None:
            generated_transactions, generated_products, generated_customers = generate_synthetic_retail_data(
                num_customers=num_customers, seed=seed
            )
            transactions = transactions if transactions is not None else generated_transactions
            products = products if products is not None else generated_products
            customers = customers if customers is not None else generated_customers
        if customers is None:
            transaction_frame = self._frame(transactions)
            customer_column = next((name for name in ("customer_id", "customer", "user_id") if name in transaction_frame), None)
            customer_ids = transaction_frame[customer_column].dropna().astype(str).drop_duplicates() if customer_column else []
            customers = pd.DataFrame({"customer_id": customer_ids, "region": "Unknown"})

        self.products = self._prepare_products(products)
        self.transactions = self._prepare_transactions(transactions)
        self.customers = self._prepare_customers(customers)
        self._build_customer_model()
        self._build_recommender()

    @staticmethod
    def _frame(data):
        if isinstance(data, pd.DataFrame):
            return data.copy()
        return pd.DataFrame([] if data is None else data)

    @staticmethod
    def _rename_aliases(frame, aliases):
        rename = {alias: target for alias, target in aliases.items() if target not in frame.columns and alias in frame.columns}
        return frame.rename(columns=rename)

    def _prepare_products(self, products):
        frame = self._frame(products)
        frame = self._rename_aliases(frame, {
            "id": "product_id", "name": "product_name", "title": "product_name",
            "product": "product_name", "type": "category", "tags": "tags",
        })
        if "product_id" not in frame:
            frame["product_id"] = [f"P{index:05d}" for index in range(1, len(frame) + 1)]
        if "product_name" not in frame:
            frame["product_name"] = frame["product_id"].astype(str)
        if "category" not in frame:
            frame["category"] = "Other"
        frame["category"] = frame["category"].fillna("Other").astype(str).str.strip().str.title()
        category_aliases = {
            "Electronic": "Electronics", "Apparel": "Fashion", "Clothing": "Fashion",
            "Grocery": "Groceries", "Food": "Groceries", "Consumables": "Groceries",
        }
        frame["category"] = frame["category"].replace(category_aliases)
        if "description" not in frame:
            frame["description"] = ""
        if "tags" not in frame:
            frame["tags"] = ""
        if "is_consumable" not in frame:
            frame["is_consumable"] = frame["category"].str.lower().isin({"groceries", "grocery", "consumables"})
        frame["is_consumable"] = frame["is_consumable"].map(
            lambda value: value if isinstance(value, (bool, np.bool_)) else str(value).strip().lower() in {"true", "1", "yes", "y"}
        ).fillna(False)
        return frame.drop_duplicates("product_id").reset_index(drop=True)

    def _prepare_transactions(self, transactions):
        frame = self._frame(transactions)
        frame = self._rename_aliases(frame, {
            "customer": "customer_id", "user_id": "customer_id", "product": "product_id",
            "item_id": "product_id", "purchase_date": "date", "transaction_date": "date",
            "price": "unit_price", "total": "amount", "sales": "amount", "qty": "quantity",
        })
        for column, default in (("customer_id", None), ("product_id", None)):
            if column not in frame:
                frame[column] = default
        frame = frame.dropna(subset=["customer_id", "product_id"]).copy()
        frame["customer_id"] = frame["customer_id"].astype(str)
        frame["product_id"] = frame["product_id"].astype(str)
        frame = frame.merge(self.products[["product_id", "category"]], on="product_id", how="left")
        frame["category"] = frame["category"].fillna("Other")
        if "quantity" not in frame:
            frame["quantity"] = 1
        frame["quantity"] = pd.to_numeric(frame["quantity"], errors="coerce").fillna(1).clip(lower=0)
        if "unit_price" not in frame:
            frame = frame.merge(self.products[["product_id", "price"]].rename(columns={"price": "unit_price"}), on="product_id", how="left") if "price" in self.products else frame.assign(unit_price=np.nan)
        frame["unit_price"] = pd.to_numeric(frame["unit_price"], errors="coerce")
        if "amount" not in frame:
            frame["amount"] = np.nan
        frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
        frame["amount"] = frame["amount"].fillna(frame["quantity"] * frame["unit_price"]).fillna(0).clip(lower=0)
        if "date" not in frame:
            frame["date"] = pd.NaT
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True).dt.tz_localize(None)
        fallback_date = frame["date"].max()
        fallback_date = fallback_date if pd.notna(fallback_date) else pd.Timestamp.now().normalize()
        frame["date"] = frame["date"].fillna(fallback_date)
        raw_ids = frame["customer_id"].drop_duplicates().tolist()
        anonymized = {raw_id: f"C-{index:06d}" for index, raw_id in enumerate(raw_ids, start=1)}
        frame["customer_id"] = frame["customer_id"].map(anonymized)
        self._customer_ids = anonymized
        return frame

    def _prepare_customers(self, customers):
        frame = self._frame(customers)
        frame = self._rename_aliases(frame, {"customer": "customer_id", "user_id": "customer_id", "location": "region"})
        if "customer_id" not in frame:
            frame["customer_id"] = []
        frame = frame.dropna(subset=["customer_id"]).copy()
        frame["customer_id"] = frame["customer_id"].astype(str)
        def anonymize(value):
            if value not in self._customer_ids:
                self._customer_ids[value] = f"C-{len(self._customer_ids) + 1:06d}"
            return self._customer_ids[value]

        frame["customer_id"] = frame["customer_id"].map(anonymize)
        if "region" not in frame:
            frame["region"] = "Unknown"
        frame["region"] = frame["region"].fillna("Unknown").astype(str)
        return frame.drop_duplicates("customer_id").reset_index(drop=True)

    def _build_customer_model(self):
        latest_date = self.transactions["date"].max() if len(self.transactions) else pd.Timestamp.now().normalize()
        reference_date = latest_date + pd.Timedelta(days=1)
        customer_features = self.transactions.groupby("customer_id").agg(
            Recency=("date", lambda dates: max(0, (reference_date - dates.max()).days)),
            Frequency=("product_id", "count"),
            Monetary=("amount", "sum"),
        )
        category_spend = self.transactions.pivot_table(
            index="customer_id", columns="category", values="amount", aggfunc="sum", fill_value=0
        )
        for category in PRODUCT_CATEGORIES:
            if category not in category_spend:
                category_spend[category] = 0.0
        category_spend = category_spend[list(PRODUCT_CATEGORIES)]
        shares = category_spend.div(category_spend.sum(axis=1).replace(0, 1), axis=0)
        shares.columns = [f"{category}_share" for category in shares.columns]
        customer_features = customer_features.join(shares, how="left").fillna(0)
        customer_features = customer_features.reindex(self.customers["customer_id"].unique(), fill_value=0)
        self.features = customer_features
        if not len(customer_features):
            self.segments = pd.DataFrame(columns=["customer_id", "segment"])
            self.customer_features = customer_features
            return

        feature_values = customer_features.to_numpy(dtype=float)
        if StandardScaler is not None:
            scaled = StandardScaler().fit_transform(feature_values)
        else:
            means = feature_values.mean(axis=0)
            deviations = feature_values.std(axis=0)
            scaled = np.divide(feature_values - means, deviations, out=np.zeros_like(feature_values), where=deviations != 0)
        cluster_count = min(max(1, self.n_clusters), len(customer_features))
        if KMeans is not None:
            labels = KMeans(n_clusters=cluster_count, random_state=self.seed, n_init=10).fit_predict(scaled)
        else:
            labels = _fallback_kmeans(scaled, cluster_count, seed=self.seed)
        customer_features["cluster"] = labels
        customer_features["segment"] = self._name_segments(customer_features)
        customer_features.loc[customer_features["Frequency"] <= 3, "segment"] = "Occasional Shoppers"
        self.features = customer_features.drop(columns="cluster")
        self.customer_features = self.features
        self.segments = self.features[["segment"]].reset_index()

    @staticmethod
    def _name_segments(features):
        names = {}
        share_columns = [f"{category}_share" for category in PRODUCT_CATEGORIES]
        overall_frequency_median = features["Frequency"].median()
        for cluster, members in features.groupby("cluster"):
            shares = members[share_columns].mean()
            dominant_category = shares.idxmax().replace("_share", "")
            if members["Frequency"].mean() <= max(2, overall_frequency_median * 0.5):
                name = "Occasional Shoppers"
            elif dominant_category == "Electronics":
                name = "Electronics Enthusiasts"
            elif dominant_category == "Fashion":
                name = "Fashion Frequent Buyers"
            elif dominant_category == "Groceries":
                name = "Grocery Regulars"
            else:
                name = "Multi-Category Regulars"
            names[cluster] = name
        return features["cluster"].map(names)

    def _build_recommender(self):
        self.customer_ids = list(self.features.index)
        self.product_ids = self.products["product_id"].astype(str).tolist()
        self.customer_index = {value: index for index, value in enumerate(self.customer_ids)}
        self.product_index = {value: index for index, value in enumerate(self.product_ids)}
        self.purchase_matrix = np.zeros((len(self.customer_ids), len(self.product_ids)), dtype=float)
        for row in self.transactions.itertuples():
            customer_index = self.customer_index.get(row.customer_id)
            product_index = self.product_index.get(row.product_id)
            if customer_index is not None and product_index is not None:
                self.purchase_matrix[customer_index, product_index] += max(float(row.quantity), 0.0)
        self.item_similarity = _cosine_matrix(self.purchase_matrix.T) if len(self.product_ids) else np.zeros((0, 0))
        texts = []
        for row in self.products.itertuples():
            texts.append(" ".join(str(value) for value in (row.category, row.product_name, row.description, row.tags) if pd.notna(value)))
        if TfidfVectorizer is not None and texts:
            self.vectorizer = TfidfVectorizer(stop_words="english")
            self.content_matrix = self.vectorizer.fit_transform(texts)
        else:
            self.vectorizer = None
            self.content_matrix = _fallback_tfidf(texts)
        self.content_similarity = _cosine_matrix(self.content_matrix) if len(self.product_ids) else np.zeros((0, 0))

    def _resolve_customer(self, customer_id):
        value = str(customer_id)
        if value in self.customer_index:
            return value
        return self._customer_ids.get(value, value)

    def _customer_affinities(self, customer_id):
        affinities = np.zeros(len(self.product_ids), dtype=float)
        customer_index = self.customer_index.get(self._resolve_customer(customer_id))
        if customer_index is None or not len(self.product_ids):
            return affinities
        history = self.purchase_matrix[customer_index]
        collaborative = history @ self.item_similarity
        if history.sum() > 0:
            collaborative = collaborative / history.sum()
        content = history @ self.content_similarity
        if history.sum() > 0:
            content = content / history.sum()
        affinities = 0.6 * collaborative + 0.4 * content
        maximum = affinities.max(initial=0)
        return affinities / maximum if maximum > 0 else affinities

    def recommend_products(self, customer_id, top_n=5):
        if top_n < 0:
            raise ValueError("top_n must be non-negative")
        if top_n == 0:
            return []
        normalized_id = self._resolve_customer(customer_id)
        customer_index = self.customer_index.get(normalized_id)
        if customer_index is None:
            return []
        affinities = self._customer_affinities(normalized_id)
        purchased = self.purchase_matrix[customer_index] > 0
        recommendations = []
        for index in np.argsort(affinities)[::-1]:
            product = self.products.iloc[index]
            if purchased[index] and not product["is_consumable"]:
                continue
            recommendations.append({
                "product_id": str(product["product_id"]),
                "product_name": str(product["product_name"]),
                "category": str(product["category"]),
                "affinity_score": round(float(np.clip(affinities[index], 0, 1)), 4),
            })
            if len(recommendations) >= top_n:
                break
        return recommendations

    def match_promotion(self, product, target_audience_size=None, region=None, score_threshold=0.0, preview_size=10):
        if not 0 <= score_threshold <= 1:
            raise ValueError("score_threshold must be between 0 and 1")
        if target_audience_size is not None and target_audience_size < 0:
            raise ValueError("target_audience_size must be non-negative")
        product_value = str(product)
        matches = self.products.loc[self.products["product_id"].astype(str) == product_value]
        if matches.empty:
            matches = self.products.loc[self.products["product_name"].astype(str).str.casefold() == product_value.casefold()]
        if matches.empty:
            raise ValueError(f"Unknown product: {product}")
        product_row = matches.iloc[0]
        product_index = self.product_index[str(product_row["product_id"])]
        customer_affinity = []
        for customer_id in self.customer_ids:
            customer_affinity.append(float(self._customer_affinities(customer_id)[product_index]))
        category_share = self.features.get(f"{product_row['category']}_share", pd.Series(0, index=self.features.index))
        recency = self.features["Recency"] if "Recency" in self.features else pd.Series(0, index=self.features.index)
        recency_score = 1 - recency / max(float(recency.max()), 1.0)
        ranked = []
        for index, customer_id in enumerate(self.customer_ids):
            customer = self.customers.loc[self.customers["customer_id"] == customer_id]
            customer_region = str(customer.iloc[0]["region"]) if not customer.empty else "Unknown"
            if region is not None and customer_region.casefold() != str(region).casefold():
                continue
            already_purchased = self.purchase_matrix[index, product_index] > 0
            if already_purchased and not bool(product_row["is_consumable"]):
                continue
            affinity = customer_affinity[index]
            spend_share = float(category_share.get(customer_id, 0))
            recent = float(recency_score.get(customer_id, 0))
            score = 0.55 * affinity + 0.30 * spend_share + 0.15 * recent
            if score < score_threshold:
                continue
            segment = str(self.features.loc[customer_id, "segment"])
            reason = f"{segment.lower()} with {spend_share:.0%} {str(product_row['category']).lower()} spend and {recent:.0%} recency signal"
            ranked.append({
                "customer_id": customer_id,
                "segment": segment,
                "region": customer_region,
                "match_score": round(float(np.clip(score, 0, 1)), 4),
                "reason": reason,
            })
        ranked.sort(key=lambda item: (-item["match_score"], item["customer_id"]))
        if target_audience_size is not None:
            ranked = ranked[:target_audience_size]
        segment_distribution = {}
        for item in ranked:
            segment_distribution[item["segment"]] = segment_distribution.get(item["segment"], 0) + 1
        primary_segment = max(segment_distribution, key=segment_distribution.get) if segment_distribution else None
        basis = (
            "Ranked on 55% hybrid product affinity (item co-purchases and TF-IDF content similarity), "
            "30% category spend share, and 15% recency; existing purchasers of non-consumables are excluded."
        )
        return {
            "product_id": str(product_row["product_id"]),
            "product_name": str(product_row["product_name"]),
            "category": str(product_row["category"]),
            "potential_target_customers": len(ranked),
            "primary_customer_segment": primary_segment,
            "segment_distribution": segment_distribution,
            "recommendation_basis": basis,
            "target_customers": ranked,
            "target_customers_preview": ranked[:max(0, preview_size)],
        }


if __name__ == "__main__":
    intelligence = CustomerIntelligence(num_customers=250, seed=7)
    customer_id = intelligence.customer_ids[0]
    recommendations = intelligence.recommend_products(customer_id, top_n=5)
    promotion = intelligence.match_promotion("Wireless Headphones", target_audience_size=50)
    print("Customer segments:")
    print(intelligence.segments["segment"].value_counts().to_dict())
    print(f"\nSample recommendations for {customer_id}:")
    print(recommendations)
    print("\nPromotion match report:")
    print({key: value for key, value in promotion.items() if key != "target_customers"})
