# AURA | Interactive Customer Segmentation System

An advanced data analytics project that clusters customer cohorts using **Machine Learning** (K-Means, PCA) and visualizes demographics, purchasing habits, and targeted marketing campaigns.

The system features a **Python pipeline** (using `scikit-learn` for data processing) alongside a **gorgeous, interactive frontend dashboard** that runs K-Means and PCA directly in the browser.

---

## 📂 Project Structure

```
customer-segmentation/
├── data/
│   ├── customer_data.csv          # Raw synthetic customer profiles
│   ├── customer_segments.csv      # Output clustered profiles with cluster IDs
│   └── segmentation_summary.json  # Data summary metrics exported for analytics
├── python/
│   ├── requirements.txt           # Python library dependencies
│   ├── generate_data.py           # Dataset generator script
│   └── segmentation.py            # scikit-learn K-Means and PCA clustering pipeline
├── index.html                     # Dashboard HTML framework & Clustering Academy
├── styles.css                     # Premium dark-theme glassmorphism styling
├── app.js                         # Core dashboard logic (JS K-Means, SVD PCA, and Canvas drawing)
└── README.md                      # Setup instructions and mathematical handbook
```

---

## ⚡ Quick Start

### 1. Launching the Interactive Dashboard
The dashboard is fully self-contained. You can explore the dataset, run clustering, change hyper-parameters ($K$), and analyze targeted marketing insights instantly:
* **Option A**: Double-click `index.html` to open it directly in any modern browser.
* **Option B**: Spin up a simple local server to run it on a localhost port:
  ```bash
  python -m http.server 8000
  ```
  Then navigate to `http://localhost:8000` in your web browser.

### 2. Running the Python Machine Learning Pipeline
To run the full data pipeline in Python using scientific libraries:

1. **Install requirements**:
   Ensure you have Python 3.8+ installed, then run:
   ```bash
   pip install -r python/requirements.txt
   ```
2. **Generate raw synthetic data**:
   This generates a dataset of 1,000 customers containing demographic and RFM behavioral metrics:
   ```bash
   python python/generate_data.py
   ```
   *Output file:* `data/customer_data.csv`
3. **Execute clustering pipeline**:
   This standardizes features, applies K-Means ($K=5$), reduces dimensions using PCA, profiles segments, and exports reports:
   ```bash
   python python/segmentation.py
   ```
   *Output files:* `data/customer_segments.csv` and `data/segmentation_summary.json`

---

## 📊 Customer Segment Dictionary

The generator models five distinct consumer archetypes, representing logical cohorts commonly found in e-commerce and retail databases:

| Segment Name | Income Level | Spending habits | Purchase Frequency | Recency | Targeted Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **VIP / Elite Spenders** | High ($90k–$160k) | Extremely High (75-98) | High (20–45/yr) | Low (2–20 days) | **Exclusive VIP access**, white-glove support, no discount fatigue |
| **Conservative High-Earners** | High ($85k–$140k) | Low/Cautious (10-40) | Low (4–12/yr) | High (45–180 days) | **Value-focused catalogs**, warranties, quality guarantees |
| **Impulsive Budget Shoppers** | Low/Mid ($25k–$50k) | High (60-95) | High (15–35/yr) | Low (5–30 days) | **Flash sales**, social media influence, buy-now-pay-later (BNPL) |
| **Frugal Value Seekers** | Low ($18k–$40k) | Low (5-35) | Low (2–8/yr) | High (60–250 days) | **Discounts, clearance sales**, bulk buy rewards, free shipping offers |
| **Steady Core Customers** | Average ($50k–$80k) | Average (40-65) | Moderate (8–18/yr) | Mid (15–60 days) | **Loyalty points**, subscription renewals, feedback engagement |

---

## 🧮 Mathematical Handbook

The project incorporates several core machine learning operations. They are fully implemented in the Python scripts (via `scikit-learn`) and recreated in JavaScript in `app.js` for browser visualization:

### 1. Z-Score Standardization (Feature Scaling)
Distance-based algorithms (like K-Means) are sensitive to feature scales. Without scaling, features with large numbers (like Income) completely dominate those with smaller ranges (like Satisfaction Score).
$$z = \frac{x - \mu}{\sigma}$$
*Where $\mu$ is the mean and $\sigma$ is the standard deviation.* This scales all numerical features to have a mean of $0$ and a standard deviation of $1$.

### 2. K-Means Objective Function (Inertia)
K-Means partitions observations into $K$ clusters by assigning each data point to its closest centroid. The objective is to minimize the **Within-Cluster Sum of Squares (WCSS)**, also known as Inertia:
$$J = \sum_{j=1}^{K} \sum_{i \in S_j} \|x_i - \mu_j\|^2$$
*Where $S_j$ is the set of points in cluster $j$, and $\mu_j$ is the centroid of $S_j$.*

### 3. Dimensionality Reduction (PCA)
To project high-dimensional customer variables (6 features) onto a 2D canvas, we calculate the orthogonal directions of maximum variance in the data:
1. **Covariance Matrix**: $C = \frac{1}{M-1} X^T X$
2. **Eigenvalue Decomposition**: We run a power iteration solver on $C$ to find eigenvectors corresponding to the top two eigenvalues (PC1 & PC2).
3. **Projection**: We map the standardized coordinates onto these axes.

### 4. Silhouette Coefficient (Clustering Evaluation)
To measure how well-separated and cohesive the clusters are:
$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$
*Where $a(i)$ is the mean intra-cluster distance, and $b(i)$ is the mean nearest-cluster distance for point $i$.*
* **+1.0**: Perfect cluster separation
* **0.0**: Overlapping clusters
* **-1.0**: Misallocated points
