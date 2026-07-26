"""
Cognifyz Technologies - Machine Learning Internship
Task 4: Location-based Analysis

Explores restaurant geography: distribution on a map, concentration by
city/locality, and rating/cost/cuisine statistics per city.
"""

import argparse
import folium
import matplotlib.pyplot as plt
import pandas as pd
from folium.plugins import MarkerCluster


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Cuisines"] = df["Cuisines"].fillna("Unknown")
    return df


def plot_static_maps(df: pd.DataFrame, out_prefix="task4"):
    """Global scatter of every restaurant, plus a zoomed-in view of the
    single biggest concentration cluster."""
    fig, ax = plt.subplots(figsize=(10, 7))
    sc = ax.scatter(df["Longitude"], df["Latitude"], c=df["Aggregate rating"],
                     cmap="RdYlGn", s=6, alpha=0.6)
    plt.colorbar(sc, label="Aggregate rating")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"All {len(df)} Restaurants - Global Distribution")
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_global_map.png", dpi=150)
    plt.close(fig)

    top_city = df["City"].value_counts().idxmax()
    cluster = df[df["City"].isin(df["City"].value_counts().nlargest(4).index)]
    fig, ax = plt.subplots(figsize=(10, 7))
    for city, grp in cluster.groupby("City"):
        ax.scatter(grp["Longitude"], grp["Latitude"], s=8, alpha=0.6, label=city)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Largest Concentration Cluster (top 4 cities by restaurant count)")
    ax.legend(markerscale=2)
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_top_cluster_map.png", dpi=150)
    plt.close(fig)
    return top_city


def build_interactive_map(df: pd.DataFrame, out_path="task4_interactive_map.html", sample=3000):
    """Folium map with clustered markers. Sampling keeps the HTML file a
    reasonable size when the dataset is large."""
    plot_df = df.sample(min(sample, len(df)), random_state=42) if len(df) > sample else df
    center = [df["Latitude"].median(), df["Longitude"].median()]
    fmap = folium.Map(location=center, zoom_start=4, tiles="CartoDB positron")
    cluster = MarkerCluster().add_to(fmap)
    for _, row in plot_df.iterrows():
        popup = (f"<b>{row['Restaurant Name']}</b><br>{row['City']}<br>"
                 f"{row['Cuisines']}<br>Rating: {row['Aggregate rating']}")
        folium.CircleMarker(
            location=[row["Latitude"], row["Longitude"]], radius=4,
            popup=popup, fill=True, fill_opacity=0.7,
        ).add_to(cluster)
    fmap.save(out_path)


def city_summary(df: pd.DataFrame, min_count=5) -> pd.DataFrame:
    def top_cuisine(s):
        return s.value_counts().idxmax() if len(s) else None

    summary = df.groupby("City").agg(
        restaurant_count=("Restaurant ID", "count"),
        avg_rating=("Aggregate rating", "mean"),
        avg_cost_for_two=("Average Cost for two", "mean"),
        avg_price_range=("Price range", "mean"),
        most_common_cuisine=("Cuisines", top_cuisine),
    ).round(2).sort_values("restaurant_count", ascending=False)

    rated_enough = summary[summary["restaurant_count"] >= min_count]
    return summary, rated_enough


def main():
    parser = argparse.ArgumentParser(description="Location-based restaurant analysis")
    parser.add_argument("--data", default="Dataset.csv")
    parser.add_argument("--min-count", type=int, default=5,
                         help="Minimum restaurants a city needs to appear in 'top rated cities'")
    args = parser.parse_args()

    df = load_data(args.data)
    print(f"Loaded {len(df)} restaurants across {df['City'].nunique()} cities "
          f"and {df['Country Code'].nunique()} countries\n")

    top_city = plot_static_maps(df)
    build_interactive_map(df)
    print("Saved -> task4_global_map.png, task4_top_cluster_map.png, task4_interactive_map.html")

    summary, rated_enough = city_summary(df, args.min_count)
    summary.to_csv("task4_city_summary.csv")

    print(f"\nTop 10 cities by restaurant count (dataset is centered on '{top_city}'):")
    print(summary.head(10).to_string())

    print(f"\nTop 10 highest-rated cities (min {args.min_count} restaurants):")
    print(rated_enough.sort_values("avg_rating", ascending=False).head(10)
          [["restaurant_count", "avg_rating", "avg_cost_for_two"]].to_string())

    top4_share = df["City"].value_counts().nlargest(4).sum() / len(df) * 100
    print(f"\nInsight: the top 4 cities alone account for {top4_share:.1f}% of all restaurants "
          f"in the dataset - coverage is heavily regional, not globally uniform.")
    print(f"Caveat: 'Average Cost for two' is in each city's local currency "
          f"({df['Currency'].nunique()} currencies present), so cost comparisons across "
          f"countries in task4_city_summary.csv are not apples-to-apples without conversion.")
    print("Saved -> task4_city_summary.csv")


if __name__ == "__main__":
    main()
