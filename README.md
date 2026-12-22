# ClusterIQ

Customer segmentation platform powered by **Agglomerative Clustering (Ward Linkage)**, **3D PCA**, and **FastAPI**.

ClusterIQ analyzes customer demographics, purchasing behavior, web activity, and campaign response from `customer_data_set.csv` to assign customers into actionable segments, highlight a tailored **Recommended Marketing Play**, and flag retention risk signals.

## Features

- **Segmenter (Live Predictor):** Single-customer classification with nearest-centroid distance, centroid proximity score, retention/churn heuristic check, interactive drag-to-rotate **3D PCA** scatter plot, and a highlighted **Recommended Marketing Play**.
- **Segments Overview:** Portfolio share distribution across all 4 clusters, segment profile cards, and mean feature comparison table.
- **Case Study:** Full problem statement, end-to-end data & modeling pipeline (`2,240` raw records → `2,212` cleaned customers → `18` engineered features → 3D PCA → `k = 4` Ward clusters), key findings, and personalized strategy matrix.

## Segments

| Cluster | Segment | Share | Avg Income | Avg Spend | Campaign Response |
| --- | --- | --- | --- | --- | --- |
| C0 | Value-Minded Families | 38.7% | \$38,815 | \$210 | 8.3% |
| C1 | Affluent Households | 25.7% | \$71,785 | \$1,184 | 15.3% |
| C2 | Budget Solo Shoppers | 19.9% | \$36,861 | \$168 | 14.3% |
| C3 | High-Value Solo Champions | 15.7% | \$71,016 | \$1,198 | 32.3% |

## Project Structure

```text
ClusterIQ/
├── app/
│   ├── main.py              # FastAPI server and API routes
│   ├── model_service.py     # Model loading, preprocessing, inference & retention check
│   └── static/
│       ├── index.html       # ClusterIQ UI
│       ├── styles.css       # Editorial styling
│       └── app.js           # Client interactions & 3D PCA canvas
├── clusteriq_model.pkl      # Saved model, encoder, scaler, PCA & centroids
├── customer_data_set.csv    # Customer dataset (2,240 records × 22 attributes)
├── code.ipynb               # EDA, feature engineering & model training notebook
└── requirements.txt         # Python dependencies
```

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** for the app and **http://127.0.0.1:8000/docs** for the interactive API docs.

## API Endpoints

- `GET /api/health` — service health and model summary
- `GET /api/clusters` — cluster profiles, pipeline summary, PCA variance ratios, sample presets & 3D scatter cloud
- `POST /api/predict` — classify a customer profile and return segment, distances, playbook, comparison & retention signal
