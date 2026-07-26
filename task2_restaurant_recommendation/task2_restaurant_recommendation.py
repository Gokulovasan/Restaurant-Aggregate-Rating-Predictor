"""
Cognifyz Technologies - Machine Learning Internship
Task 2: Restaurant Recommendation System

Content-based filtering: recommends restaurants similar to a user's
stated cuisine, price range, and (optionally) city preferences.
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler, MultiLabelBinarizer

NUM_COLS = ["Average Cost for two", "Price range", "Aggregate rating"]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Cuisines"] = df["Cuisines"].fillna("Unknown")
    return df


def build_feature_matrix(df: pd.DataFrame):
    """Multi-hot encode cuisines and scale numeric columns into one matrix."""
    cuisine_lists = df["Cuisines"].apply(lambda x: [c.strip() for c in x.split(",")])
    mlb = MultiLabelBinarizer()
    cuisine_matrix = mlb.fit_transform(cuisine_lists)
    cuisine_df = pd.DataFrame(cuisine_matrix, columns=mlb.classes_, index=df.index)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[NUM_COLS])
    scaled_df = pd.DataFrame(scaled, columns=NUM_COLS, index=df.index)

    features = pd.concat([cuisine_df, scaled_df], axis=1)
    return features, mlb, scaler


def recommend(df, features, mlb, scaler, cuisines, price_range, city=None,
              min_rating=0.0, top_n=5) -> pd.DataFrame:
    """Return the top_n restaurants most similar to the given preferences."""
    cuisine_vec = np.zeros(len(mlb.classes_))
    for c in cuisines:
        match = [cls for cls in mlb.classes_ if cls.lower() == c.lower().strip()]
        if match:
            cuisine_vec[list(mlb.classes_).index(match[0])] = 1

    # Assume a "good" restaurant (rating 5) at the target cost/price as the query
    query_row = pd.DataFrame([[df["Average Cost for two"].median(), price_range, 5.0]], columns=NUM_COLS)
    num_query = scaler.transform(query_row)[0]
    query_vec = np.concatenate([cuisine_vec, num_query]).reshape(1, -1)

    pool, pool_features = df, features
    if city:
        mask = pool["City"].str.lower() == city.lower()
        pool, pool_features = pool[mask], pool_features[mask]
    if min_rating:
        mask = pool["Aggregate rating"] >= min_rating
        pool, pool_features = pool[mask], pool_features[mask]
    if pool.empty:
        return pool

    sims = cosine_similarity(query_vec, pool_features)[0]
    pool = pool.assign(match_score=sims.round(3))
    cols = ["Restaurant Name", "City", "Cuisines", "Average Cost for two",
            "Price range", "Aggregate rating", "match_score"]
    return pool.sort_values("match_score", ascending=False)[cols].head(top_n)


def main():
    parser = argparse.ArgumentParser(description="Content-based restaurant recommender")
    parser.add_argument("--data", default="Dataset.csv", help="Path to the dataset CSV")
    parser.add_argument("--cuisines", nargs="+", default=["North Indian", "Chinese"],
                         help="One or more preferred cuisines, e.g. --cuisines Italian Pizza")
    parser.add_argument("--price-range", type=int, default=2, choices=[1, 2, 3, 4],
                         help="1 = cheapest, 4 = most expensive")
    parser.add_argument("--city", default=None, help="Restrict results to one city")
    parser.add_argument("--min-rating", type=float, default=0.0)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    df = load_data(args.data)
    features, mlb, scaler = build_feature_matrix(df)
    print(f"Loaded {len(df)} restaurants across {df['City'].nunique()} cities, "
          f"{len(mlb.classes_)} distinct cuisines")
    print(f"Query -> cuisines: {args.cuisines} | price range: {args.price_range} "
          f"| city: {args.city or 'any'} | min rating: {args.min_rating}\n")

    results = recommend(df, features, mlb, scaler, args.cuisines, args.price_range,
                         args.city, args.min_rating, args.top)
    if results.empty:
        print("No restaurants matched those filters. Try loosening the city or rating constraint.")
        return

    print(results.to_string(index=False))
    results.to_csv("task2_recommendations.csv", index=False)
    print("\nSaved -> task2_recommendations.csv")


if __name__ == "__main__":
    main()
