# Customer Segmentation & Analytics

Interactive customer analytics dashboard built with Python, Streamlit, Pandas, Scikit-learn (K-Means) and Plotly.

## Features
- CSV/Excel upload
- K-Means customer segmentation with configurable 2–8 clusters
- Demographic and purchasing-behaviour analysis
- Optional purchase frequency and annual spend features
- Segment size, income-vs-spending, age distribution and profile charts
- Segment profile table and customer explorer
- Export selected customer segment to CSV
- Silhouette score as a cluster-separation indicator

## Run locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Open http://localhost:8501

## Required columns
| Column | Meaning |
|---|---|
| CustomerID | Unique customer identifier |
| Age | Customer age |
| Annual Income (k$) | Annual income in thousands |
| Spending Score (1-100) | Spending behaviour score |

Optional: Gender, Annual Spend, Purchase Frequency.

## Method
The app validates data, scales numeric features with StandardScaler, applies K-Means, profiles clusters and visualizes segment patterns. Segment descriptions are heuristic labels based on cluster averages.

## Project structure
```text
customer_segmentation_project/
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── sample_customers.csv
```

## Important
The included dataset is synthetic sample data for demonstration. Use authorized real customer data for actual business analysis. Segment labels are descriptive heuristics, not verified personas.
