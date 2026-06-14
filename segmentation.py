import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

def run_segmentation(data_path="data/customer_data.csv", n_clusters=5, random_state=42):
    """
    Runs K-Means clustering and PCA reduction on customer data,
    exports segment profiles and statistics.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at: {data_path}. Please run generate_data.py first.")
        
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # 1. Feature selection for clustering
    # We select numerical fields representing demographics and buying patterns
    features = [
        "Age", 
        "Annual_Income", 
        "Spending_Score", 
        "Purchase_Frequency", 
        "Monetary_Value", 
        "Recency"
    ]
    X = df[features]
    
    # 2. Scaling features (Standardization is crucial for distance-based clustering)
    print("Standardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. K-Means Clustering
    print(f"Running K-Means clustering with K={n_clusters}...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)
    
    # 4. Dimensionality Reduction (PCA) for visualization
    print("Performing Principal Component Analysis (PCA)...")
    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    df["PCA_X"] = X_pca[:, 0]
    df["PCA_Y"] = X_pca[:, 1]
    
    # Calculate silhouette score to evaluate clustering quality
    sil_score = float(silhouette_score(X_scaled, df["Cluster"]))
    inertia = float(kmeans.inertia_)
    print(f"Clustering complete. Silhouette Score: {sil_score:.4f}, Inertia: {inertia:.4f}")
    
    # 5. Segment Analysis and Profile Generation
    print("Profiling segments...")
    cluster_profiles = {}
    
    # Overall averages for comparison
    overall_stats = {
        "Total_Customers": len(df),
        "Avg_Age": float(df["Age"].mean()),
        "Avg_Income": float(df["Annual_Income"].mean()),
        "Avg_Spend_Score": float(df["Spending_Score"].mean()),
        "Avg_Frequency": float(df["Purchase_Frequency"].mean()),
        "Avg_Monetary": float(df["Monetary_Value"].mean()),
        "Avg_Recency": float(df["Recency"].mean()),
        "Avg_Satisfaction": float(df["Satisfaction_Score"].mean())
    }
    
    # Map clusters to logical profiles based on characteristics
    # We will identify them dynamically or assign labels based on sorting
    # To assign smart labels, let's look at cluster centroids
    centroids = kmeans.cluster_centers_
    # centroids are scaled. We can un-scale them or just compute actual averages from df
    
    for cluster_id in range(n_clusters):
        cluster_df = df[df["Cluster"] == cluster_id]
        size = len(cluster_df)
        pct = float(size / len(df) * 100)
        
        # Categorical distribution for Favorite Category
        cat_counts = cluster_df["Favorite_Category"].value_counts(normalize=True).to_dict()
        cat_dist = {cat: float(val * 100) for cat, val in cat_counts.items()}
        
        # Gender distribution
        gender_counts = cluster_df["Gender"].value_counts(normalize=True).to_dict()
        gender_dist = {g: float(val * 100) for g, val in gender_counts.items()}
        
        # Determine Profile Label based on features
        avg_inc = cluster_df["Annual_Income"].mean()
        avg_spend = cluster_df["Spending_Score"].mean()
        avg_freq = cluster_df["Purchase_Frequency"].mean()
        
        label = f"Segment {cluster_id}"
        desc = "Standard customer cluster"
        
        if avg_inc > 85000 and avg_spend > 70:
            label = "VIP / Elite Spenders"
            desc = "High-income, high-spending power users. Very active and purchase premium items."
        elif avg_inc > 80000 and avg_spend < 45:
            label = "Conservative High-Earners"
            desc = "High income, but cautious spenders. Lower purchase frequency, larger transaction sizes."
        elif avg_inc < 45000 and avg_spend > 60:
            label = "Impulsive Budget Shoppers"
            desc = "Younger, lower-income customers with high spending habits. Highly reactive to trends."
        elif avg_inc < 45000 and avg_spend < 40:
            label = "Frugal Value Seekers"
            desc = "Price-sensitive buyers with low income and low spending. Focus on essentials."
        else:
            label = "Steady Core Customers"
            desc = "Average income and spending. Form the stable baseline of the customer base."
            
        cluster_profiles[str(cluster_id)] = {
            "Label": label,
            "Description": desc,
            "Size": size,
            "Percentage": pct,
            "Avg_Age": float(cluster_df["Age"].mean()),
            "Avg_Income": float(cluster_df["Annual_Income"].mean()),
            "Avg_Spend_Score": float(cluster_df["Spending_Score"].mean()),
            "Avg_Frequency": float(cluster_df["Purchase_Frequency"].mean()),
            "Avg_Monetary": float(cluster_df["Monetary_Value"].mean()),
            "Avg_Recency": float(cluster_df["Recency"].mean()),
            "Avg_Satisfaction": float(cluster_df["Satisfaction_Score"].mean()),
            "Favorite_Categories": cat_dist,
            "Gender_Distribution": gender_dist
        }
    
    # 6. Prepare summary for visualization dashboard
    summary = {
        "Metrics": {
            "Silhouette_Score": sil_score,
            "Inertia": inertia,
            "Explained_Variance_Ratio": [float(v) for v in pca.explained_variance_ratio_]
        },
        "Overall_Stats": overall_stats,
        "Cluster_Profiles": cluster_profiles,
        # Export a sample of PCA coordinates for plotting
        # To avoid massive file size, we export a representation of the first 300 points
        "PCA_Samples": df[["CustomerID", "Age", "Annual_Income", "Spending_Score", "Cluster", "PCA_X", "PCA_Y"]].head(400).to_dict(orient="records")
    }
    
    # Save files
    os.makedirs("data", exist_ok=True)
    
    df.to_csv("data/customer_segments.csv", index=False)
    print("Saved clustered data to data/customer_segments.csv")
    
    with open("data/segmentation_summary.json", "w") as f:
        json.dump(summary, f, indent=4)
    print("Saved visualization summary to data/segmentation_summary.json")

if __name__ == "__main__":
    run_segmentation()
