"""Demand forecasting and promotion planning for the retail project.

Run this module directly for a reproducible synthetic-data demonstration.
The public class accepts ordinary lists of dictionaries or pandas data frames.
"""

import json
from datetime import datetime

import numpy as np
import pandas as pd

try:
	from sklearn.ensemble import RandomForestRegressor
except ImportError:
	RandomForestRegressor = None


DEFAULT_DISCOUNT_TIERS = (0, 5, 10, 15, 20, 25)
PROMOTION_EXPLANATION_PROMPT = (
	"Explain this retail promotion recommendation using only the supplied model report. "
	"Do not invent or alter demand, stock, revenue, profit, margin, or feasibility values.\n\n"
	"Model report:\n{report_json}"
)

_SYNTHETIC_CATALOG = (
	{"product_id": "P001", "product_name": "Wireless Headphones", "category": "Electronics", "base_price": 199.0, "unit_cost": 109.0, "available_stock": 500, "base_demand_units": 125},
	{"product_id": "P002", "product_name": "Smartphones", "category": "Electronics", "base_price": 799.0, "unit_cost": 510.0, "available_stock": 100, "base_demand_units": 185},
	{"product_id": "P003", "product_name": "Smartwatches", "category": "Electronics", "base_price": 249.0, "unit_cost": 132.0, "available_stock": 260, "base_demand_units": 92},
	{"product_id": "P004", "product_name": "Bluetooth Speakers", "category": "Electronics", "base_price": 89.0, "unit_cost": 43.0, "available_stock": 320, "base_demand_units": 108},
	{"product_id": "P005", "product_name": "Tablets", "category": "Electronics", "base_price": 429.0, "unit_cost": 275.0, "available_stock": 180, "base_demand_units": 76},
)


def _records(data):
	if data is None:
		return []
	if isinstance(data, pd.DataFrame):
		return data.to_dict(orient="records")
	if isinstance(data, dict):
		return [data]
	return list(data)


def _normalise_discount(values):
	result = pd.to_numeric(values, errors="coerce").fillna(0.0).astype(float)
	if not result.empty and result.abs().max() > 1:
		result = result / 100.0
	return result.clip(0.0, 0.95)


def _make_synthetic_history(products, seed=42, periods=36):
	rng = np.random.default_rng(seed)
	end_period = pd.Timestamp.today().to_period("M").to_timestamp() - pd.offsets.MonthBegin(1)
	dates = pd.date_range(end=end_period, periods=periods, freq="MS")
	discounts = np.asarray([0, 0.05, 0.10, 0.15, 0.20, 0.25])
	rows = []
	for product in products:
		for period_index, date in enumerate(dates):
			discount = float(rng.choice(discounts))
			target_count = int(rng.integers(250, 851))
			seasonality = 1.0 + 0.18 * np.cos(2 * np.pi * (date.month - 12) / 12)
			audience_factor = 0.65 + target_count / 1000.0
			trend = 1.0 + 0.003 * period_index
			expected_units = (
				float(product.get("base_demand_units", 100))
				* seasonality
				* audience_factor
				* trend
				* (1.0 + 1.6 * discount)
			)
			units = max(0, int(round(expected_units * rng.normal(1.0, 0.08))))
			base_price = float(product.get("base_price", 0))
			rows.append({
				"product_id": str(product["product_id"]),
				"period": date,
				"units_sold": units,
				"base_price": base_price,
				"unit_price": round(base_price * (1.0 - discount), 2),
				"unit_cost": float(product.get("unit_cost", base_price * 0.5)),
				"discount_pct": discount,
				"target_customer_count": target_count,
			})
	return rows


def generate_synthetic_retail_dataset(seed=42, periods=36):
	"""Create reproducible monthly sales, catalog, and inventory records."""
	if periods < 6:
		raise ValueError("periods must be at least 6 to provide a useful sales history")
	products = [dict(product) for product in _SYNTHETIC_CATALOG]
	inventory = [
		{"product_id": product["product_id"], "available_stock": product["available_stock"]}
		for product in products
	]
	return {
		"products": products,
		"sales_history": _make_synthetic_history(products, seed=seed, periods=periods),
		"inventory": inventory,
	}


class _NumpyRidgeRegressor:
	"""Small fallback used when scikit-learn is unavailable."""

	def fit(self, features, targets):
		self.mean_ = features.mean(axis=0)
		self.scale_ = features.std(axis=0)
		self.scale_[self.scale_ == 0] = 1.0
		normalized = (features - self.mean_) / self.scale_
		design = np.column_stack((np.ones(len(normalized)), normalized))
		penalty = np.eye(design.shape[1]) * 0.5
		penalty[0, 0] = 0.0
		self.coefficients_ = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
		return self

	def predict(self, features):
		normalized = (features - self.mean_) / self.scale_
		design = np.column_stack((np.ones(len(normalized)), normalized))
		return design @ self.coefficients_


class DemandForecastingAndPromotionOptimizer:
	"""Train demand forecasts and evaluate inventory-aware promotion plans."""

	def __init__(self, sales_history=None, products=None, inventory=None, dataset=None, seed=42):
		if dataset is not None:
			products = products if products is not None else dataset.get("products")
			sales_history = sales_history if sales_history is not None else dataset.get("sales_history", dataset.get("sales"))
			inventory = inventory if inventory is not None else dataset.get("inventory")

		if products is None:
			generated = generate_synthetic_retail_dataset(seed=seed)
			products = generated["products"]
			sales_history = sales_history if sales_history is not None else generated["sales_history"]
			inventory = inventory if inventory is not None else generated["inventory"]

		self.seed = seed
		self.products = self._prepare_products(products, inventory)
		if sales_history is None:
			sales_history = _make_synthetic_history(self.products.to_dict(orient="records"), seed=seed)
		self.sales_history = self._prepare_sales(sales_history)
		if self.sales_history.empty:
			self.sales_history = self._prepare_sales(_make_synthetic_history(self.products.to_dict("records"), seed=seed))
		self._fit_model()

	@staticmethod
	def _prepare_products(products, inventory):
		frame = pd.DataFrame(_records(products))
		aliases = {"id": "product_id", "name": "product_name", "price": "base_price", "cost": "unit_cost", "stock": "available_stock"}
		for alias, column in aliases.items():
			if column not in frame and alias in frame:
				frame = frame.rename(columns={alias: column})
		if "product_id" not in frame:
			frame["product_id"] = [f"P{index:03d}" for index in range(1, len(frame) + 1)]
		frame["product_id"] = frame["product_id"].astype(str)
		if "product_name" not in frame:
			frame["product_name"] = frame["product_id"]
		if "category" not in frame:
			frame["category"] = "Other"
		frame["category"] = frame["category"].fillna("Other").astype(str)
		for column in ("base_price", "unit_cost", "available_stock", "base_demand_units"):
			if column not in frame:
				frame[column] = np.nan
			frame[column] = pd.to_numeric(frame[column], errors="coerce")
		frame["base_price"] = frame["base_price"].fillna(0).clip(lower=0)
		frame["unit_cost"] = frame["unit_cost"].fillna(frame["base_price"] * 0.5).clip(lower=0)
		frame["available_stock"] = frame["available_stock"].fillna(0).clip(lower=0)
		frame["base_demand_units"] = frame["base_demand_units"].fillna(100).clip(lower=0)

		stock = pd.DataFrame(_records(inventory))
		if not stock.empty:
			if "product_id" not in stock and "id" in stock:
				stock = stock.rename(columns={"id": "product_id"})
			stock_column = next((name for name in ("available_stock", "stock", "quantity", "on_hand") if name in stock), None)
			if "product_id" in stock and stock_column:
				stock["product_id"] = stock["product_id"].astype(str)
				stock[stock_column] = pd.to_numeric(stock[stock_column], errors="coerce").fillna(0).clip(lower=0)
				inventory_totals = stock.groupby("product_id")[stock_column].sum()
				frame["available_stock"] = frame["product_id"].map(inventory_totals).fillna(frame["available_stock"])
		return frame.drop_duplicates("product_id").reset_index(drop=True)

	def _prepare_sales(self, sales_history):
		frame = pd.DataFrame(_records(sales_history))
		if frame.empty:
			return frame
		aliases = {
			"id": "product_id", "sku": "product_id", "date": "period", "period_date": "period",
			"sales_date": "period", "quantity": "units_sold", "qty": "units_sold",
			"units": "units_sold", "sales": "units_sold", "discount": "discount_pct",
			"target_customers": "target_customer_count", "audience_size": "target_customer_count",
		}
		for alias, column in aliases.items():
			if column not in frame and alias in frame:
				frame = frame.rename(columns={alias: column})
		if "product_id" not in frame:
			return pd.DataFrame()
		frame["product_id"] = frame["product_id"].astype(str)
		frame = frame.loc[frame["product_id"].isin(self.products["product_id"])].copy()
		if frame.empty:
			return frame
		product_lookup = self.products.set_index("product_id")
		frame["base_price"] = pd.to_numeric(frame.get("base_price", np.nan), errors="coerce")
		if not isinstance(frame["base_price"], pd.Series):
			frame["base_price"] = np.nan
		frame["base_price"] = frame["base_price"].fillna(frame["product_id"].map(product_lookup["base_price"]))
		frame["base_price"] = frame["base_price"].fillna(0).clip(lower=0)
		if "discount_pct" not in frame:
			frame["discount_pct"] = 0.0
		frame["discount_pct"] = _normalise_discount(frame["discount_pct"])
		if "unit_price" not in frame:
			frame["unit_price"] = frame["base_price"] * (1.0 - frame["discount_pct"])
		frame["unit_price"] = pd.to_numeric(frame["unit_price"], errors="coerce").fillna(
			frame["base_price"] * (1.0 - frame["discount_pct"])
		).clip(lower=0)
		if "unit_cost" not in frame:
			frame["unit_cost"] = np.nan
		frame["unit_cost"] = pd.to_numeric(frame["unit_cost"], errors="coerce").fillna(
			frame["product_id"].map(product_lookup["unit_cost"])
		).fillna(frame["base_price"] * 0.5).clip(lower=0)
		if "units_sold" not in frame:
			frame["units_sold"] = np.nan
		frame["units_sold"] = pd.to_numeric(frame["units_sold"], errors="coerce")
		product_medians = frame.groupby("product_id")["units_sold"].transform("median")
		frame["units_sold"] = frame["units_sold"].fillna(product_medians)
		frame["units_sold"] = frame["units_sold"].fillna(frame["product_id"].map(product_lookup["base_demand_units"])).fillna(0).clip(lower=0)
		if "period" not in frame:
			frame["period"] = pd.NaT
		frame["period"] = pd.to_datetime(frame["period"], errors="coerce")
		if frame["period"].notna().any():
			fallback_period = frame["period"].max()
		else:
			fallback_period = pd.Timestamp("2024-01-01")
		frame["period"] = frame["period"].fillna(fallback_period).dt.to_period("M").dt.to_timestamp()
		if "target_customer_count" not in frame:
			frame["target_customer_count"] = np.nan
		frame["target_customer_count"] = pd.to_numeric(frame["target_customer_count"], errors="coerce")
		frame["target_customer_count"] = frame["target_customer_count"].fillna(frame["target_customer_count"].median()).fillna(500).clip(lower=0)
		return frame.sort_values(["product_id", "period"]).reset_index(drop=True)

	def _product(self, product):
		value = str(product)
		matches = self.products.loc[
			(self.products["product_id"] == value)
			| (self.products["product_name"].astype(str).str.casefold() == value.casefold())
		]
		if matches.empty:
			raise ValueError(f"Unknown product: {product}")
		return matches.iloc[0]

	def _month_index(self, period):
		start = self.sales_history["period"].min()
		return max(0, (period.year - start.year) * 12 + period.month - start.month)

	def _feature_vector(self, product, discount_pct, period, lagged_sales, target_customer_count):
		product_features = [1.0 if value == str(product["product_id"]) else 0.0 for value in self.products["product_id"]]
		month_angle = 2 * np.pi * (period.month - 1) / 12
		return np.asarray(product_features + [
			float(product["base_price"]), float(discount_pct), np.sin(month_angle), np.cos(month_angle),
			self._month_index(period) / 12.0, float(lagged_sales), float(target_customer_count),
		], dtype=float)

	def _fit_model(self):
		grouped = self.sales_history.groupby("product_id", sort=False)
		lag = grouped["units_sold"].shift(1)
		product_means = grouped["units_sold"].transform("mean")
		self.sales_history["lagged_sales"] = lag.fillna(product_means).fillna(0)
		features = []
		targets = self.sales_history["units_sold"].to_numpy(dtype=float)
		for row in self.sales_history.itertuples():
			product = self._product(row.product_id)
			features.append(self._feature_vector(
				product, row.discount_pct, row.period, row.lagged_sales, row.target_customer_count
			))
		matrix = np.asarray(features, dtype=float)
		if RandomForestRegressor is not None:
			self.model = RandomForestRegressor(
				n_estimators=180, min_samples_leaf=2, random_state=self.seed, n_jobs=-1
			)
			self.model_name = "RandomForestRegressor"
		else:
			self.model = _NumpyRidgeRegressor()
			self.model_name = "NumPy ridge fallback (scikit-learn unavailable)"
		self.model.fit(matrix, targets)
		self.default_target_customer_count = float(self.sales_history["target_customer_count"].median())

	def forecast_demand(self, product, discount_pct=0, forecast_period=None, target_customer_count=None):
		product_row = self._product(product)
		discount = float(discount_pct)
		if discount > 1:
			discount /= 100.0
		if not 0 <= discount <= 0.95:
			raise ValueError("discount_pct must be between 0 and 95 percent")
		if forecast_period is None:
			forecast_date = self.sales_history["period"].max() + pd.offsets.MonthBegin(1)
		else:
			forecast_date = pd.to_datetime(forecast_period, errors="raise")
		forecast_date = pd.Timestamp(forecast_date).to_period("M").to_timestamp()
		if target_customer_count is None:
			target_count = self.default_target_customer_count
		else:
			target_count = max(0.0, float(target_customer_count))
		product_history = self.sales_history.loc[self.sales_history["product_id"] == str(product_row["product_id"])]
		recent_sales = product_history.tail(3)["units_sold"].mean() if not product_history.empty else float(product_row["base_demand_units"])
		features = self._feature_vector(product_row, discount, forecast_date, recent_sales, target_count).reshape(1, -1)
		prediction = max(0.0, float(self.model.predict(features)[0]))
		return {
			"product_id": str(product_row["product_id"]),
			"product_name": str(product_row["product_name"]),
			"forecast_period": forecast_date.strftime("%Y-%m"),
			"discount_pct": round(discount * 100, 2),
			"target_customer_count": int(round(target_count)),
			"predicted_demand": round(prediction, 1),
		}

	def analyze_inventory(self, product, predicted_demand=None, safety_stock=0, discount_pct=0, target_customer_count=None):
		product_row = self._product(product)
		if predicted_demand is None:
			predicted_demand = self.forecast_demand(
				product_row["product_id"], discount_pct=discount_pct, target_customer_count=target_customer_count
			)["predicted_demand"]
		demand = max(0.0, float(predicted_demand))
		stock = float(product_row["available_stock"])
		safety = max(0.0, float(safety_stock))
		sellable_stock = max(0.0, stock - safety)
		net_stock = sellable_stock - demand
		coverage = sellable_stock / demand if demand > 0 else None
		return {
			"product_id": str(product_row["product_id"]),
			"product_name": str(product_row["product_name"]),
			"predicted_demand": round(demand, 1),
			"available_stock": round(stock, 1),
			"safety_stock": round(safety, 1),
			"sellable_stock": round(sellable_stock, 1),
			"inventory_status": "Sufficient stock" if net_stock >= 0 else "Potential stock shortage",
			"surplus_units": round(max(0.0, net_stock), 1),
			"shortfall_units": round(max(0.0, -net_stock), 1),
			"stock_coverage_ratio": round(coverage, 3) if coverage is not None else None,
		}

	def optimize_discount(
		self,
		product,
		candidate_discounts=DEFAULT_DISCOUNT_TIERS,
		min_profit_margin_pct=20,
		safety_stock=0,
		target_customer_count=None,
		forecast_period=None,
	):
		product_row = self._product(product)
		if not 0 <= float(min_profit_margin_pct) < 100:
			raise ValueError("min_profit_margin_pct must be between 0 and 100")
		tiers = sorted({float(value) for value in candidate_discounts})
		if any(value < 0 or value > 95 for value in tiers):
			raise ValueError("candidate discounts must be between 0 and 95 percent")
		if not tiers:
			raise ValueError("candidate_discounts must contain at least one tier")

		stock = float(product_row["available_stock"])
		sellable_stock = max(0.0, stock - max(0.0, float(safety_stock)))
		base_price = float(product_row["base_price"])
		unit_cost = float(product_row["unit_cost"])
		analyses = []
		for discount in tiers:
			forecast = self.forecast_demand(
				product_row["product_id"], discount_pct=discount,
				forecast_period=forecast_period, target_customer_count=target_customer_count,
			)
			demand = float(forecast["predicted_demand"])
			sale_price = base_price * (1.0 - discount / 100.0)
			realizable = min(demand, sellable_stock)
			revenue = realizable * sale_price
			profit = realizable * (sale_price - unit_cost)
			margin = 100.0 * profit / revenue if revenue > 0 else 0.0
			stock_ok = demand <= sellable_stock
			margin_ok = margin >= float(min_profit_margin_pct)
			notes = []
			if discount == 0:
				notes.append("Baseline price; lowest discount exposure.")
			else:
				notes.append(f"{discount:g}% discount trades unit margin for potential demand uplift.")
			if not stock_ok:
				notes.append(f"Stock-constrained: forecast exceeds sellable inventory by {demand - sellable_stock:.1f} units.")
			if not margin_ok:
				notes.append(f"Projected margin is below the {float(min_profit_margin_pct):g}% minimum.")
			if stock_ok and margin_ok:
				notes.append("Meets inventory and minimum-margin constraints.")
			analyses.append({
				"discount_pct": discount,
				"predicted_demand": round(demand, 1),
				"realizable_sales": round(realizable, 1),
				"available_stock": round(stock, 1),
				"sellable_stock": round(sellable_stock, 1),
				"projected_revenue": round(revenue, 2),
				"projected_gross_profit": round(profit, 2),
				"projected_margin_pct": round(margin, 2),
				"margin_constraint_met": margin_ok,
				"stock_constraint_met": stock_ok,
				"business_trade_off": " ".join(notes),
			})

		eligible = [option for option in analyses if option["margin_constraint_met"] and option["stock_constraint_met"]]
		selected = max(
			eligible,
			key=lambda option: (option["projected_gross_profit"], option["realizable_sales"], -option["discount_pct"]),
		) if eligible else None
		return {"selected_option": selected, "discount_options_analysis": analyses}

	def build_promotion_feasibility_report(
		self,
		product,
		candidate_discounts=DEFAULT_DISCOUNT_TIERS,
		min_profit_margin_pct=20,
		safety_stock=0,
		target_customer_count=None,
		forecast_period=None,
	):
		product_row = self._product(product)
		optimization = self.optimize_discount(
			product_row["product_id"], candidate_discounts=candidate_discounts,
			min_profit_margin_pct=min_profit_margin_pct, safety_stock=safety_stock,
			target_customer_count=target_customer_count, forecast_period=forecast_period,
		)
		selected = optimization["selected_option"]
		if selected is None:
			baseline = next(
				(option for option in optimization["discount_options_analysis"] if option["discount_pct"] == 0),
				optimization["discount_options_analysis"][0],
			)
			plan = baseline
			suggested_discount = None
		else:
			plan = selected
			suggested_discount = selected["discount_pct"]

		inventory = self.analyze_inventory(
			product_row["product_id"], predicted_demand=plan["predicted_demand"], safety_stock=safety_stock
		)
		risks = []
		if inventory["shortfall_units"] > 0:
			risks.append(
				f"Stockout risk: forecast demand exceeds sellable inventory by {inventory['shortfall_units']:.1f} units."
			)
		if selected is None:
			risks.append(
				f"No candidate discount meets both the {float(min_profit_margin_pct):g}% margin floor and inventory constraint."
			)
		elif any(not option["stock_constraint_met"] for option in optimization["discount_options_analysis"]):
			risks.append("Some evaluated discount tiers create stockout risk; use only the selected compliant tier.")
		if any(not option["margin_constraint_met"] for option in optimization["discount_options_analysis"]):
			risks.append("One or more steep discount tiers erode margin below the configured minimum.")

		if selected is None:
			status = "Risky / Not recommended"
			explanation = (
				"No evaluated discount satisfies both the inventory and minimum-margin constraints. "
				"Expected revenue and profit below show the undiscounted baseline for planning; replenish stock "
				"or revise the campaign before launch."
			)
		elif inventory["shortfall_units"] > 0:
			status = "Risky / Not recommended"
			explanation = "The selected demand forecast exceeds sellable stock, so a stock-constrained campaign is not recommended."
		elif inventory["stock_coverage_ratio"] is not None and inventory["stock_coverage_ratio"] < 1.15:
			status = "Feasible with caution"
			explanation = (
				f"The {suggested_discount:g}% option clears the margin floor and fits current stock, "
				"but inventory coverage is tight; monitor fulfillment and replenishment."
			)
		elif selected["projected_margin_pct"] < float(min_profit_margin_pct) + 3:
			status = "Feasible with caution"
			explanation = "The selected option meets the margin floor, but leaves little margin headroom."
		else:
			status = "Campaign feasible"
			explanation = (
				f"The {suggested_discount:g}% discount is the highest projected-gross-profit option that "
				"meets both the inventory and minimum-margin constraints."
			)

		return {
			"product_id": str(product_row["product_id"]),
			"product_name": str(product_row["product_name"]),
			"predicted_demand": plan["predicted_demand"],
			"available_stock": inventory["available_stock"],
			"inventory_status": inventory["inventory_status"],
			"suggested_discount_pct": suggested_discount,
			"discount_options_analysis": optimization["discount_options_analysis"],
			"expected_revenue": plan["projected_revenue"],
			"expected_profit": plan["projected_gross_profit"],
			"expected_margin_pct": plan["projected_margin_pct"],
			"campaign_feasible": status != "Risky / Not recommended",
			"feasibility_status": status,
			"operational_risks": risks,
			"explanation": explanation,
			"model_name": self.model_name,
			"forecast_period": (self.sales_history["period"].max() + pd.offsets.MonthBegin(1)).strftime("%Y-%m"),
		}


def format_promotion_report_context(report):
	"""Format exact model output for grounded use in an LLM prompt."""
	report_json = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
	return PROMOTION_EXPLANATION_PROMPT.format(report_json=report_json)


if __name__ == "__main__":
	planner = DemandForecastingAndPromotionOptimizer(seed=7)
	for product_name in ("Wireless Headphones", "Smartphones"):
		forecast = planner.forecast_demand(product_name, discount_pct=10, target_customer_count=500)
		inventory = planner.analyze_inventory(
			product_name, predicted_demand=forecast["predicted_demand"]
		)
		report = planner.build_promotion_feasibility_report(
			product_name, target_customer_count=500, safety_stock=10
		)
		print(f"\n=== {product_name}: demand forecast ===")
		print(json.dumps(forecast, indent=2))
		print(f"\n=== {product_name}: inventory analysis ===")
		print(json.dumps(inventory, indent=2))
		print(f"\n=== {product_name}: promotion feasibility ===")
		print(json.dumps(report, indent=2))
