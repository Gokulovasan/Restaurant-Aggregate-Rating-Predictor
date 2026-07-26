# Task 2: Restaurant Recommendation System

**Cognifyz Technologies — Machine Learning Internship**

## Objective

Build a restaurant recommendation system that suggests restaurants to a
user based on their stated preferences (cuisine, price range, city).

## Approach

1. **Preprocessing** — missing `Cuisines` values are filled; each
   restaurant's cuisine string is split into a list, since restaurants
   can have multiple cuisines.
2. **Feature encoding** — cuisines are multi-hot encoded
   (`MultiLabelBinarizer`); `Average Cost for two`, `Price range`, and
   `Aggregate rating` are scaled to 0–1 (`MinMaxScaler`) so no single
   feature dominates the similarity calculation.
3. **Recommendation logic** — content-based filtering: the user's
   preferred cuisines + price range are turned into a query vector
   (assuming a high "ideal" rating target), then every restaurant is
   ranked against it by cosine similarity. Optional filters narrow the
   candidate pool by city and/or minimum rating before ranking.
4. **Testing** — run with different sample preferences (see below) to
   confirm the results are on-topic and sensibly ranked.

## Setup

```bash
pip install pandas numpy scikit-learn
```

## Files needed

- `task2_restaurant_recommendation.py`
- `Dataset.csv` (same folder, or pass `--data /path/to/file.csv`)

## Usage

```bash
python3 task2_restaurant_recommendation.py --cuisines Italian Pizza --price-range 3 --city "New Delhi" --top 5
```

| Flag | Meaning | Default |
|---|---|---|
| `--data` | Path to the dataset CSV | `Dataset.csv` |
| `--cuisines` | One or more preferred cuisines | `North Indian Chinese` |
| `--price-range` | 1 (cheapest) – 4 (most expensive) | `2` |
| `--city` | Restrict results to one city (optional) | any |
| `--min-rating` | Minimum aggregate rating (optional) | `0` |
| `--top` | Number of results to return | `5` |

## Output

Prints a ranked table (name, city, cuisines, cost, price range, rating,
match score) to the console, and saves the same table to
`task2_recommendations.csv`.

## Sample run

```
$ python3 task2_restaurant_recommendation.py --cuisines Italian --price-range 2 --top 3
Loaded 9551 restaurants across 141 cities, 146 distinct cuisines
Query -> cuisines: ['Italian'] | price range: 2 | city: any | min rating: 0.0

   Restaurant Name       City Cuisines  Average Cost for two  Price range  Aggregate rating  match_score
         San Carlo Manchester  Italian                    25            2               4.3        0.997
Trattoria Tiramisu  Davenport  Italian                    25            2               4.1        0.995
  Trattoria Fresco Sioux City  Italian                    25            2               4.0        0.994

Saved -> task2_recommendations.csv
```
