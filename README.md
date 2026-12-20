# 🛒 Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce

Analyses ~540k online-retail transactions to (1) **segment customers with RFM analysis + K-Means** and (2) **recommend similar products with item-based collaborative filtering**. Both models are served in a Streamlit app.

## Features
| Module | What it does |
|---|---|
| Product Recommendation | Type a product name, get the 5 most similar products (cosine similarity on a customer x product matrix) |
| Customer Segmentation | Enter Recency, Frequency and Monetary values, get the segment: **High-Value, Regular, Occasional, At-Risk** |

## Project structure
```
shopper-spectrum/
├── data/                       # put online_retail.csv here (not tracked, ~48 MB)
├── notebooks/shopper_spectrum.ipynb   # cleaning, EDA, clustering, recommender
├── models/                     # saved model artifacts used by the app
├── app.py                      # Streamlit app
├── requirements.txt
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
# 1. place online_retail.csv in data/
# 2. (optional) re-run notebooks/shopper_spectrum.ipynb top to bottom to regenerate models/
streamlit run app.py
```

## Method
1. **Cleaning**: dropped missing `CustomerID`, cancelled invoices (`C...`), `Quantity <= 0`, `UnitPrice <= 0` and exact duplicates (541,909 -> 392,692 rows).
2. **EDA**: country volumes, top products, monthly/weekday/hourly trends, skewed spend distributions.
3. **RFM**: Recency (days from the day after the last transaction), Frequency (unique invoices), Monetary (total spend) for 4,338 customers.
4. **Clustering**: `log1p` + `StandardScaler`, K-Means with k=4 chosen using the elbow curve and silhouette score. Compared with hierarchical and DBSCAN (K-Means had the best silhouette and is the only one that can `predict()` new customers). Clusters are labelled from their RFM averages by a data-driven rule.
5. **Recommender**: customer x product binary matrix for the 2,432 products bought by at least 20 customers, item-item cosine similarity.

| Metric | Value |
|---|---|
| Inertia (k=4) | 3939.0 |
| Silhouette (k=4) | 0.3375 |
| Davies-Bouldin | 1.0086 |

### Segment profiles
| Segment | Customers | Avg Recency (days) | Avg Frequency | Avg Monetary |
|---|---|---|---|---|
| High-Value | 713 | 12.2 | 13.8 | 8,088 |
| Regular | 1,166 | 71.6 | 4.1 | 1,802 |
| Occasional | 837 | 17.7 | 2.2 | 557 |
| At-Risk | 1,622 | 181.5 | 1.3 | 341 |

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, joblib, Streamlit.
