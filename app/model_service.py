from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "clusteriq_model.pkl"
DATA_PATH = BASE_DIR / "customer_data_set.csv"


CLUSTER_PALETTE: dict[int, dict[str, Any]] = {
    0: {
        "name": "Value-Minded Families",
        "short_name": "Value Families",
        "badge": "Partnered · Budget",
        "color": "#3B6B8C",
        "soft_bg": "#EEF3F7",
        "border": "#CBDCE7",
        "retention_focus": "Low-response volume base — shift from broad blasts to bundle savings.",
        "description": (
            "Partnered households with moderate-to-low incomes, more children at home, "
            "and disciplined spending focused on deals and essential store visits."
        ),
        "traits": [
            "Living with partner with higher average dependents (1.28 kids)",
            "Price-sensitive; relies heavily on deals and value promotions",
            "High web browsing frequency but lower catalog conversion",
            "Lowest historical campaign response rate among segments (8.3%)",
        ],
        "marketing_tips": [
            "Bundle family essentials with tiered 'buy more, save more' discounts.",
            "Lead with value packs and loyalty cashback rather than luxury assortments.",
            "Time weekend in-store & email promotions around monthly pay cycles.",
            "Introduce referral rewards to activate satisfied partnered households.",
        ],
        "recommended_channels": ["In-Store", "Email Deals", "Loyalty App"],
    },
    1: {
        "name": "Affluent Households",
        "short_name": "Affluent Homes",
        "badge": "Partnered · High Value",
        "color": "#2D6A54",
        "soft_bg": "#ECF4F0",
        "border": "#C4DDD2",
        "retention_focus": "Protect high-value baskets with quality perks and VIP convenience.",
        "description": (
            "High-income partnered customers with strong spending across product categories, "
            "fewer dependents, and balanced omnichannel purchasing across store, web, and catalog."
        ),
        "traits": [
            "Highest average household income across all segments (~$71.8K)",
            "Large basket sizes across wine, meat, and specialty categories",
            "Strong adoption across store, catalog, and online checkout",
            "Low dependence on coupons and heavy discounting",
        ],
        "marketing_tips": [
            "Curate seasonal wine boxes, gourmet bundles, and household pairings.",
            "Offer VIP early access and complimentary delivery thresholds.",
            "Cross-sell catalog exclusives to frequent brick-and-mortar buyers.",
            "Emphasize provenance, quality, and membership perks over price cuts.",
        ],
        "recommended_channels": ["Catalog", "In-Store VIP", "Web Store"],
    },
    2: {
        "name": "Budget Solo Shoppers",
        "short_name": "Budget Solo",
        "badge": "Solo · Budget",
        "color": "#B86B2B",
        "soft_bg": "#FBF2E9",
        "border": "#EBD0B3",
        "retention_focus": "Highest web browsing with lowest spend — prime cart-conversion opportunity.",
        "description": (
            "Solo-living customers with lower income and the lowest total spending, "
            "yet higher responsiveness to relevant campaigns than partnered budget shoppers."
        ),
        "traits": [
            "Living alone with cautious discretionary spending (~$168 avg)",
            "Highest monthly web visit frequency among all segments (6.7/mo)",
            "Frequent deal seekers who compare prices before checking out",
            "Moderate campaign responsiveness when offers stay accessible (14.3%)",
        ],
        "marketing_tips": [
            "Deploy low-ticket flash offers and single-serve everyday staples.",
            "Turn heavy web browsing into orders with cart-abandonment nudges.",
            "Offer flexible micro-subscriptions with small recurring savings.",
            "Use SMS or app reminders for weekend clearance events.",
        ],
        "recommended_channels": ["Web Retargeting", "SMS / Push", "Deals Feed"],
    },
    3: {
        "name": "High-Value Solo Champions",
        "short_name": "Solo Champions",
        "badge": "Solo · Top Responder",
        "color": "#7B3F5E",
        "soft_bg": "#F6EEF2",
        "border": "#E2C8D5",
        "retention_focus": "Top revenue & response engine — prioritize retention and early launches.",
        "description": (
            "High-income solo customers who deliver the highest average spending and "
            "more than double the campaign response rate of the typical SmartCart shopper."
        ),
        "traits": [
            "Highest total spending (~$1,198) and campaign response rate (32.3%)",
            "Minimal dependents and high disposable income",
            "Consistently active across online, catalog, and store channels",
            "Lowest complaint rate across all customer groups (0.6%)",
        ],
        "marketing_tips": [
            "Prioritize this group first for new product launches and limited editions.",
            "Deliver tailored concierge recommendations grounded in purchase history.",
            "Reward loyalty with points multipliers, priority support, and fast checkout.",
            "Test premium upsells here — conversion efficiency leads the entire base.",
        ],
        "recommended_channels": ["Personalized Email", "Catalog", "VIP Web"],
    },
}


DISPLAY_METRICS = [
    ("Income", "Income", "$", 0),
    ("Total_spneding", "Total Spending", "$", 0),
    ("age", "Age", " yrs", 1),
    ("Recency", "Recency", " days", 1),
    ("customer_tenure_days", "Tenure", " days", 0),
    ("total_kids", "Total Kids", "", 2),
    ("NumWebPurchases", "Web Purchases", "", 1),
    ("NumStorePurchases", "Store Purchases", "", 1),
    ("NumCatalogPurchases", "Catalog Purchases", "", 1),
    ("NumDealsPurchases", "Deal Purchases", "", 1),
    ("NumWebVisitsMonth", "Web Visits / Mo", "", 1),
    ("Response", "Response Rate", "%", 1),
]


@dataclass
class PredictionPayload:
    income: float
    recency: float
    num_deals_purchases: float
    num_web_purchases: float
    num_catalog_purchases: float
    num_store_purchases: float
    num_web_visits_month: float
    complain: int
    response: int
    age: float
    customer_tenure_days: float
    total_spending: float
    total_kids: float
    education: str
    living_with: str


class ClusterIQService:
    def __init__(self, model_path: Path = MODEL_PATH, data_path: Path = DATA_PATH) -> None:
        self.model_path = model_path
        self.data_path = data_path

        bundle = joblib.load(self.model_path)
        self.model = bundle["model"]
        self.encoder = bundle["encoder"]
        self.scaler = bundle["scaler"]
        self.pca = bundle["pca"]
        self.centroids: np.ndarray = np.asarray(bundle["centroids"], dtype=float)
        self.numeric_columns: list[str] = list(bundle["numeric_columns"])
        self.categorical_columns: list[str] = list(bundle["categorical_columns"])

        # Note: encoded_columns in the saved pickle accidentally includes 'labels' at the end.
        # Always trust scaler.feature_names_in_ when available so inference stays 100% aligned.
        if hasattr(self.scaler, "feature_names_in_"):
            self.feature_columns: list[str] = list(self.scaler.feature_names_in_)
        else:
            self.feature_columns = [c for c in bundle["encoded_columns"] if c != "labels"]

        self.n_clusters = int(self.centroids.shape[0])
        self.pca_variance = [float(v) for v in self.pca.explained_variance_ratio_]

        categories = self.encoder.categories_
        self.education_options: list[str] = [str(v) for v in categories[0]]
        self.living_with_options: list[str] = [str(v) for v in categories[1]]

        self.cluster_profiles: dict[int, dict[str, Any]] = {}
        self.overall_stats: dict[str, float] = {}
        self.scatter_sample: list[dict[str, Any]] = []
        self.dataset_size = int(len(self.model.labels_))
        self.feature_ranges: dict[str, dict[str, float]] = {}
        self.pipeline_summary: dict[str, int] = {
            "raw_records": 2240,
            "raw_attributes": 22,
            "null_rows_removed": 24,
            "age_outliers_removed": 3,
            "income_outliers_removed": 1,
            "final_records": self.dataset_size,
            "encoded_features": len(self.feature_columns),
            "pca_components": int(self.centroids.shape[1]),
        }

        self._build_reference_stats()

    def _preprocess_raw_dataset(self) -> pd.DataFrame:
        raw_df = pd.read_csv(self.data_path)
        raw_records, raw_attributes = raw_df.shape
        df_no_id = raw_df.drop(columns=["ID"])
        null_rows_removed = int(df_no_id.isnull().any(axis=1).sum())
        df = df_no_id.dropna().copy()
        df["age"] = 2026 - df["Year_Birth"]
        age_outliers = int((df["age"] >= 90).sum())
        income_outliers = int(((df["age"] < 90) & (df["Income"] >= 600000)).sum())

        self.pipeline_summary.update(
            {
                "raw_records": int(raw_records),
                "raw_attributes": int(raw_attributes),
                "null_rows_removed": null_rows_removed,
                "age_outliers_removed": age_outliers,
                "income_outliers_removed": income_outliers,
            }
        )

        dt_customer = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
        reference_date = dt_customer.max()
        df["customer_tenure_days"] = (reference_date - dt_customer).dt.days

        df["Total_spneding"] = (
            df["MntWines"]
            + df["MntFruits"]
            + df["MntMeatProducts"]
            + df["MntFishProducts"]
            + df["MntSweetProducts"]
            + df["MntGoldProds"]
        )
        df["total_kids"] = df["Kidhome"] + df["Teenhome"]

        df["Education"] = df["Education"].replace(
            {
                "Basic": "Undergraduate",
                "2n Cycle": "Undergraduate",
                "Graduation": "Graduate",
                "PhD": "Postgraduate",
                "Master": "Postgraduate",
            }
        )
        df["Living_with"] = df["Marital_Status"].replace(
            {
                "YOLO": "Alone",
                "Absurd": "Alone",
                "Widow": "Alone",
                "Divorced": "Alone",
                "Single": "Alone",
                "Married": "Partner",
                "Together": "Partner",
            }
        )

        drop_cols = [
            "Year_Birth",
            "Kidhome",
            "Teenhome",
            "Dt_Customer",
            "Marital_Status",
            "MntWines",
            "MntFruits",
            "MntMeatProducts",
            "MntFishProducts",
            "MntSweetProducts",
            "MntGoldProds",
        ]
        df_cleaned = df.drop(columns=drop_cols)
        df_cleaned = df_cleaned[(df_cleaned["age"] < 90) & (df_cleaned["Income"] < 600000)]
        return df_cleaned.reset_index(drop=True)

    def _transform_df(self, df_cleaned: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        enc_array = self.encoder.transform(df_cleaned[self.categorical_columns])
        if hasattr(enc_array, "toarray"):
            enc_array = enc_array.toarray()
        enc_df = pd.DataFrame(
            enc_array,
            columns=self.encoder.get_feature_names_out(self.categorical_columns),
            index=df_cleaned.index,
        )
        df_encoded = pd.concat(
            [df_cleaned.drop(columns=self.categorical_columns), enc_df], axis=1
        )
        df_aligned = df_encoded[self.feature_columns]
        x_scaled = self.scaler.transform(df_aligned)
        x_pca = self.pca.transform(x_scaled)
        return x_scaled, x_pca

    def _build_reference_stats(self) -> None:
        if not self.data_path.exists():
            # Fallback profiles if CSV is moved away later
            for cid in range(self.n_clusters):
                meta = CLUSTER_PALETTE[cid]
                self.cluster_profiles[cid] = {
                    "id": cid,
                    **meta,
                    "count": 0,
                    "share_pct": 25.0,
                    "centroid": [round(float(v), 4) for v in self.centroids[cid]],
                    "stats": {},
                    "education_mix": {},
                    "living_with_mix": {},
                }
            return

        df_cleaned = self._preprocess_raw_dataset()
        _, x_pca = self._transform_df(df_cleaned)

        labels = np.asarray(self.model.labels_, dtype=int)
        if len(df_cleaned) == len(labels):
            df_cleaned["cluster"] = labels
        else:
            # Nearest-centroid fallback if dataset differs from training snapshot
            dists = np.linalg.norm(x_pca[:, None, :] - self.centroids[None, :, :], axis=2)
            df_cleaned["cluster"] = np.argmin(dists, axis=1)

        self.dataset_size = int(len(df_cleaned))
        self.pipeline_summary["final_records"] = self.dataset_size

        # Store overall means and min/max ranges for UI normalization
        for col in self.numeric_columns:
            self.overall_stats[col] = round(float(df_cleaned[col].mean()), 4)
            self.feature_ranges[col] = {
                "min": round(float(df_cleaned[col].min()), 2),
                "max": round(float(df_cleaned[col].max()), 2),
                "p5": round(float(df_cleaned[col].quantile(0.05)), 2),
                "p95": round(float(df_cleaned[col].quantile(0.95)), 2),
                "mean": round(float(df_cleaned[col].mean()), 2),
            }

        for cid in range(self.n_clusters):
            sub = df_cleaned[df_cleaned["cluster"] == cid]
            count = int(len(sub))
            stats = {col: round(float(sub[col].mean()), 4) for col in self.numeric_columns}
            edu_mix = {
                k: round(float(v * 100), 1)
                for k, v in sub["Education"].value_counts(normalize=True).to_dict().items()
            }
            living_mix = {
                k: round(float(v * 100), 1)
                for k, v in sub["Living_with"].value_counts(normalize=True).to_dict().items()
            }
            meta = CLUSTER_PALETTE.get(
                cid,
                {
                    "name": f"Cluster {cid}",
                    "short_name": f"Cluster {cid}",
                    "badge": f"Segment {cid}",
                    "color": "#475569",
                    "soft_bg": "#F1F5F9",
                    "border": "#CBD5E1",
                    "description": "Customer segment discovered via Ward Agglomerative Clustering.",
                    "traits": [],
                    "marketing_tips": [],
                    "recommended_channels": [],
                },
            )
            self.cluster_profiles[cid] = {
                "id": cid,
                **meta,
                "count": count,
                "share_pct": round(count / self.dataset_size * 100, 1),
                "centroid": [round(float(v), 4) for v in self.centroids[cid]],
                "stats": stats,
                "education_mix": edu_mix,
                "living_with_mix": living_mix,
            }

        # Deterministic downsampled PCA point cloud for fast interactive 3D plot
        rng = np.random.default_rng(42)
        sample_size = min(360, len(df_cleaned))
        idx = rng.choice(len(df_cleaned), size=sample_size, replace=False)
        for i in idx:
            self.scatter_sample.append(
                {
                    "x": round(float(x_pca[i, 0]), 3),
                    "y": round(float(x_pca[i, 1]), 3),
                    "z": round(float(x_pca[i, 2]), 3),
                    "c": int(df_cleaned["cluster"].iloc[i]),
                    "inc": int(round(float(df_cleaned["Income"].iloc[i]))),
                    "spd": int(round(float(df_cleaned["Total_spneding"].iloc[i]))),
                }
            )

    def get_metadata(self) -> dict[str, Any]:
        presets = [
            {
                "id": "solo_champion",
                "label": "High-Value Solo",
                "subtitle": "$78K · High Spend",
                "cluster_hint": 3,
                "values": {
                    "income": 78500,
                    "age": 52,
                    "education": "Postgraduate",
                    "living_with": "Alone",
                    "total_kids": 0,
                    "total_spending": 1480,
                    "recency": 18,
                    "customer_tenure_days": 490,
                    "num_deals_purchases": 1,
                    "num_web_purchases": 7,
                    "num_catalog_purchases": 6,
                    "num_store_purchases": 9,
                    "num_web_visits_month": 3,
                    "complain": 0,
                    "response": 1,
                },
            },
            {
                "id": "affluent_household",
                "label": "Affluent Household",
                "subtitle": "$74K · Partnered",
                "cluster_hint": 1,
                "values": {
                    "income": 74000,
                    "age": 58,
                    "education": "Graduate",
                    "living_with": "Partner",
                    "total_kids": 0,
                    "total_spending": 1240,
                    "recency": 42,
                    "customer_tenure_days": 380,
                    "num_deals_purchases": 2,
                    "num_web_purchases": 6,
                    "num_catalog_purchases": 5,
                    "num_store_purchases": 9,
                    "num_web_visits_month": 3,
                    "complain": 0,
                    "response": 0,
                },
            },
            {
                "id": "value_family",
                "label": "Value Family",
                "subtitle": "$39K · Partnered",
                "cluster_hint": 0,
                "values": {
                    "income": 39200,
                    "age": 48,
                    "education": "Graduate",
                    "living_with": "Partner",
                    "total_kids": 2,
                    "total_spending": 185,
                    "recency": 51,
                    "customer_tenure_days": 310,
                    "num_deals_purchases": 3,
                    "num_web_purchases": 3,
                    "num_catalog_purchases": 1,
                    "num_store_purchases": 4,
                    "num_web_visits_month": 7,
                    "complain": 0,
                    "response": 0,
                },
            },
            {
                "id": "budget_solo",
                "label": "Budget Solo",
                "subtitle": "$34K · Alone",
                "cluster_hint": 2,
                "values": {
                    "income": 34500,
                    "age": 44,
                    "education": "Undergraduate",
                    "living_with": "Alone",
                    "total_kids": 1,
                    "total_spending": 140,
                    "recency": 29,
                    "customer_tenure_days": 265,
                    "num_deals_purchases": 3,
                    "num_web_purchases": 2,
                    "num_catalog_purchases": 1,
                    "num_store_purchases": 3,
                    "num_web_visits_month": 7,
                    "complain": 0,
                    "response": 0,
                },
            },
        ]

        return {
            "project": "ClusterIQ",
            "algorithm": "Agglomerative Clustering (Ward Linkage)",
            "n_clusters": self.n_clusters,
            "n_features": len(self.feature_columns),
            "dataset_size": self.dataset_size,
            "pipeline_summary": self.pipeline_summary,
            "pca_variance_ratio": [round(v * 100, 2) for v in self.pca_variance],
            "pca_total_variance_pct": round(sum(self.pca_variance) * 100, 2),
            "options": {
                "education": self.education_options,
                "living_with": self.living_with_options,
            },
            "feature_ranges": self.feature_ranges,
            "overall_stats": self.overall_stats,
            "clusters": [self.cluster_profiles[i] for i in range(self.n_clusters)],
            "scatter_sample": self.scatter_sample,
            "presets": presets,
        }

    def predict(self, payload: PredictionPayload) -> dict[str, Any]:
        # Build single-row DataFrame using the exact column names expected by the trained pipeline
        row = {
            "Income": payload.income,
            "Recency": payload.recency,
            "NumDealsPurchases": payload.num_deals_purchases,
            "NumWebPurchases": payload.num_web_purchases,
            "NumCatalogPurchases": payload.num_catalog_purchases,
            "NumStorePurchases": payload.num_store_purchases,
            "NumWebVisitsMonth": payload.num_web_visits_month,
            "Complain": int(payload.complain),
            "Response": int(payload.response),
            "age": payload.age,
            "customer_tenure_days": payload.customer_tenure_days,
            "Total_spneding": payload.total_spending,
            "total_kids": payload.total_kids,
            "Education": payload.education,
            "Living_with": payload.living_with,
        }
        df_input = pd.DataFrame([row])
        _, x_pca = self._transform_df(df_input)
        point = x_pca[0]

        raw_distances = np.linalg.norm(self.centroids - point[None, :], axis=1)
        assigned_id = int(np.argmin(raw_distances))

        # Smooth inverse-distance softmax for intuitive "centroid proximity" indicator
        scaled_neg = -raw_distances
        exp_scores = np.exp(scaled_neg - np.max(scaled_neg))
        proximity_scores = exp_scores / np.sum(exp_scores)

        distances_list = []
        for cid in range(self.n_clusters):
            profile = self.cluster_profiles[cid]
            distances_list.append(
                {
                    "cluster_id": cid,
                    "name": profile["name"],
                    "short_name": profile["short_name"],
                    "color": profile["color"],
                    "distance": round(float(raw_distances[cid]), 4),
                    "proximity_pct": round(float(proximity_scores[cid] * 100), 1),
                    "is_assigned": cid == assigned_id,
                    "centroid": profile["centroid"],
                }
            )
        distances_sorted = sorted(distances_list, key=lambda d: d["distance"])

        # Margin against runner-up centroid
        nearest_dist = float(distances_sorted[0]["distance"])
        runner_up_dist = float(distances_sorted[1]["distance"])
        margin_gap = round(runner_up_dist - nearest_dist, 4)

        if nearest_dist < 1.25:
            fit_label = "Strong Fit"
        elif nearest_dist < 2.25:
            fit_label = "Good Fit"
        else:
            fit_label = "Borderline / Outlier Profile"

        assigned_profile = self.cluster_profiles[assigned_id]
        cluster_stats = assigned_profile.get("stats", {})

        comparison = []
        key_fields = [
            ("Income", "Income", payload.income, "currency"),
            ("Total_spneding", "Total Spending", payload.total_spending, "currency"),
            ("age", "Age", payload.age, "number"),
            ("Recency", "Recency (days)", payload.recency, "number"),
            ("NumWebPurchases", "Web Purchases", payload.num_web_purchases, "number"),
            ("NumStorePurchases", "Store Purchases", payload.num_store_purchases, "number"),
            ("NumCatalogPurchases", "Catalog Purchases", payload.num_catalog_purchases, "number"),
            ("NumDealsPurchases", "Deal Purchases", payload.num_deals_purchases, "number"),
            ("NumWebVisitsMonth", "Web Visits / Mo", payload.num_web_visits_month, "number"),
            ("total_kids", "Total Kids", payload.total_kids, "number"),
        ]
        for col, label, cust_val, fmt in key_fields:
            c_avg = float(cluster_stats.get(col, 0.0))
            o_avg = float(self.overall_stats.get(col, 0.0))
            delta_pct = ((cust_val - c_avg) / c_avg * 100.0) if c_avg > 0 else 0.0
            comparison.append(
                {
                    "key": col,
                    "label": label,
                    "customer": round(float(cust_val), 2),
                    "cluster_avg": round(c_avg, 2),
                    "overall_avg": round(o_avg, 2),
                    "delta_pct": round(delta_pct, 1),
                    "format": fmt,
                }
            )

        # Explainable behavioral retention/churn heuristic (supports SmartCart's churn-detection goal)
        churn_points = 0
        churn_drivers: list[str] = []
        if payload.recency >= 70:
            churn_points += 42
            churn_drivers.append(f"Inactive for {int(payload.recency)} days since last purchase")
        elif payload.recency >= 45:
            churn_points += 22
            churn_drivers.append(f"Moderate purchase gap ({int(payload.recency)} days recency)")
        else:
            churn_drivers.append(f"Recent buyer ({int(payload.recency)} days since last order)")

        if payload.complain == 1:
            churn_points += 35
            churn_drivers.append("Recent service complaint flagged")

        if payload.response == 0:
            churn_points += 12
            churn_drivers.append("Did not respond to last campaign")
        else:
            churn_drivers.append("Actively engaged with recent campaign")

        total_orders = (
            payload.num_web_purchases
            + payload.num_store_purchases
            + payload.num_catalog_purchases
        )
        if payload.num_web_visits_month >= 6 and total_orders <= 8:
            churn_points += 14
            churn_drivers.append("High browsing vs lower purchase conversion")

        churn_score = max(5, min(98, churn_points))
        if churn_score >= 60:
            churn_level = "High Risk"
            churn_tone = "high"
            churn_action = "Trigger immediate win-back offer or service recovery outreach within 48 hours."
        elif churn_score >= 32:
            churn_level = "Watch"
            churn_tone = "watch"
            churn_action = "Send a personalized nudge matched to this segment's preferred channel."
        else:
            churn_level = "Healthy"
            churn_tone = "low"
            churn_action = "Maintain engagement cadence and reward repeat loyalty."

        churn_risk = {
            "score": churn_score,
            "level": churn_level,
            "tone": churn_tone,
            "action": churn_action,
            "drivers": churn_drivers[:3],
        }

        return {
            "cluster_id": assigned_id,
            "profile": assigned_profile,
            "fit_label": fit_label,
            "nearest_distance": round(nearest_dist, 4),
            "runner_up_distance": round(runner_up_dist, 4),
            "margin_gap": margin_gap,
            "proximity_pct": round(float(proximity_scores[assigned_id] * 100), 1),
            "pca_coordinates": [round(float(v), 4) for v in point],
            "distances": distances_sorted,
            "distances_by_id": distances_list,
            "comparison": comparison,
            "churn_risk": churn_risk,
        }
