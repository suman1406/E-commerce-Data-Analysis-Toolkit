# E-commerce Data Analysis Toolkit

A Python demonstration of an end-to-end analytics workflow on generated transaction data. It illustrates association rules (items bought together), customer segmentation and interactive visualizations without requiring a customer database.

## Workflow

1. `generate_data` in `analyzer.py` uses Faker and randomized products, customers and transactions.
2. `simple_apriori` calculates frequent-item and association-rule statistics using support and confidence.
3. `perform_kmeans_with_progress` scales features and applies scikit-learn K-means clustering.
4. PCA and Plotly produce HTML visualizations of rules and customer clusters.

## Run locally

Use Python 3 with pip. A dependency lockfile is not included; for a disposable environment:

```bash
python -m venv .venv
# Activate the environment using the command for your operating system.
python -m pip install numpy pandas faker scikit-learn plotly tqdm
python analyzer.py
```

The script can write `apriori_rules_3d.html`, intermediate `customer_clusters_3d_step_*.html` files and `customer_clusters_3d_final.html` in the working directory. Open generated charts in a browser.

Synthetic input and random clustering make this a demonstration, not evidence of a real business outcome. The defaults, analysis functions and output filenames were reviewed; dependencies and analysis were not executed during the documentation update.
