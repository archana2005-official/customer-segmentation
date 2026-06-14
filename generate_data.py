import os
import numpy as np
import pandas as pd

def generate_customer_data(n_samples=1000, random_state=42):
    """
    Generates a synthetic customer dataset with realistic behaviors and demographics.
    Returns a pandas DataFrame.
    """
    np.random.seed(random_state)
    
    # We will define 5 customer profiles (segments) to create realistic clusters:
    # 1. VIP/Elites (High Income, High Spend, High Frequency, Tech/Apparel)
    # 2. Conservative Spenders (High Income, Low Spend, Low Frequency, Home/Books)
    # 3. Impulsive Buyers (Low/Mid Income, High Spend, High Frequency, Beauty/Apparel)
    # 4. Frugal/Value Shoppers (Low Income, Low Spend, Low Frequency, Books/Apparel)
    # 5. Steady Middle Class (Average Income, Average Spend, Mid Frequency, Mixed Categories)
    
    profiles = [
        # (name, proportion, age_range, income_range, spend_score_range, freq_range, val_per_pur, recency_range, satisfaction, pref_cats)
        ("VIPs", 0.15, (30, 50), (90000, 160000), (75, 98), (20, 45), (150, 350), (2, 20), (4, 5), ["Electronics", "Apparel"]),
        ("Conservatives", 0.20, (40, 65), (85000, 140000), (10, 40), (4, 12), (80, 200), (45, 180), (3, 5), ["Home & Kitchen", "Books"]),
        ("Impulsives", 0.25, (18, 35), (25000, 50000), (60, 95), (15, 35), (20, 60), (5, 30), (3, 5), ["Beauty", "Apparel"]),
        ("Frugals", 0.22, (20, 60), (18000, 40000), (5, 35), (2, 8), (10, 35), (60, 250), (2, 4), ["Books", "Home & Kitchen"]),
        ("Steady Class", 0.18, (25, 55), (50000, 80000), (40, 65), (8, 18), (40, 100), (15, 60), (3, 4), ["Apparel", "Home & Kitchen", "Beauty", "Books"])
    ]
    
    data = []
    
    for name, prop, age, inc, spend, freq, val, rec, sat, cats in profiles:
        size = int(n_samples * prop)
        
        # Demographic details
        ages = np.random.randint(age[0], age[1] + 1, size)
        incomes = np.random.normal(loc=(inc[0] + inc[1]) / 2, scale=(inc[1] - inc[0]) / 6, size=size).astype(int)
        # Clip income to range
        incomes = np.clip(incomes, inc[0], inc[1])
        
        genders = np.random.choice(["Female", "Male", "Non-binary"], size=size, p=[0.51, 0.46, 0.03])
        
        # Behavioral details
        spend_scores = np.random.normal(loc=(spend[0] + spend[1]) / 2, scale=(spend[1] - spend[0]) / 6, size=size).astype(int)
        spend_scores = np.clip(spend_scores, spend[0], spend[1])
        
        frequencies = np.random.randint(freq[0], freq[1] + 1, size)
        
        # Monetary Value is based on purchase frequency and typical purchase value
        avg_pur_val = np.random.normal(loc=(val[0] + val[1]) / 2, scale=(val[1] - val[0]) / 6, size=size)
        avg_pur_val = np.clip(avg_pur_val, val[0], val[1])
        monetary_vals = (frequencies * avg_pur_val).astype(int)
        
        recencies = np.random.randint(rec[0], rec[1] + 1, size)
        
        satisfactions = np.random.choice(range(sat[0], sat[1] + 1), size=size)
        fav_categories = np.random.choice(cats, size=size)
        
        for i in range(size):
            data.append({
                "Age": ages[i],
                "Gender": genders[i],
                "Annual_Income": incomes[i],
                "Spending_Score": spend_scores[i],
                "Purchase_Frequency": frequencies[i],
                "Monetary_Value": monetary_vals[i],
                "Recency": recencies[i],
                "Satisfaction_Score": satisfactions[i],
                "Favorite_Category": fav_categories[i],
                "Ground_Truth_Segment": name  # Used to verify how well clustering matches reality
            })
            
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    # Assign Customer ID
    df.insert(0, "CustomerID", [f"CUST-{1000 + i}" for i in range(len(df))])
    
    return df

if __name__ == "__main__":
    print("Generating customer segmentation dataset...")
    df = generate_customer_data(n_samples=1000)
    
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)
    
    output_path = os.path.join("data", "customer_data.csv")
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully created at: {output_path}")
    print(f"Shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nDistribution of ground truth segments:")
    print(df["Ground_Truth_Segment"].value_counts())
