# Task 4: Location-based Analysis

**Cognifyz Technologies — Machine Learning Internship**

## Objective

Perform a geographical analysis of the restaurants in the dataset:
visualize where they are, see how they concentrate by city, and surface
patterns in rating/cost/cuisine across locations.

## Approach

1. **Static maps** — every restaurant plotted by longitude/latitude,
   colored by aggregate rating (`task4_global_map.png`), plus a
   zoomed-in view of the four most-concentrated cities so the dominant
   cluster is actually readable (`task4_top_cluster_map.png`).
2. **Interactive map** — a `folium` map with clustered, clickable
   markers (name, cuisine, rating shown on click), saved as a
   standalone HTML file you can open in any browser. Sampled to 3,000
   points by default so the file stays a reasonable size.
3. **City-level stats** — grouped by `City`: restaurant count, average
   rating, average cost for two, average price range, and the most
   common cuisine, sorted by count and saved in full to
   `task4_city_summary.csv`.
4. **Pattern-finding** — the console output calls out the concentration
   pattern and two caveats worth knowing before trusting the raw
   numbers (see Findings below).

## Setup

```bash
pip install pandas matplotlib folium
```

## Files needed

- `task4_location_analysis.py`
- `Dataset.csv` (same folder, or pass `--data /path/to/file.csv`)

## Usage

```bash
python3 task4_location_analysis.py --min-count 5
```

| Flag | Meaning | Default |
|---|---|---|
| `--data` | Path to the dataset CSV | `Dataset.csv` |
| `--min-count` | Minimum restaurants a city needs to qualify for the "top-rated cities" list | `5` |

## Output

- `task4_global_map.png` — all restaurants, colored by rating
- `task4_top_cluster_map.png` — zoomed view of the top 4 cities by count
- `task4_interactive_map.html` — clustered, clickable map (open in a browser)
- `task4_city_summary.csv` — full per-city stats table

Console output also prints the top 10 cities by count and the top 10
highest-rated cities (subject to `--min-count`).

## Key findings

- **Coverage is heavily regional, not global.** The top 4 cities alone
  (New Delhi, Gurgaon, Noida, Faridabad — all Delhi NCR) make up ~83%
  of every restaurant in the dataset.
- **Currency caveat.** `Average Cost for two` is in each city's *local*
  currency (12 currencies present) — comparing raw cost across
  countries (e.g. Jakarta vs. London) is meaningless without converting
  to a common currency first.
- **Sample-size caveat on "top-rated cities."** The highest-average-rating
  cities (London, Orlando, Jakarta, Ankara, etc.) all have small samples
  (16–20 restaurants) versus thousands in the NCR cities — and the NCR
  cities' lower averages are pulled down by many "Not rated" (0.0)
  entries in a much larger pool. This ranking reflects sample size as
  much as genuine city-level quality, so it's presented as a pattern to
  investigate further, not a settled conclusion.

## Sample run

```
$ python3 task4_location_analysis.py --min-count 5
Loaded 9551 restaurants across 141 cities and 15 countries

Saved -> task4_global_map.png, task4_top_cluster_map.png, task4_interactive_map.html

Top 10 cities by restaurant count (dataset is centered on 'New Delhi'):
              restaurant_count  avg_rating  avg_cost_for_two  avg_price_range  most_common_cuisine
City
New Delhi                 5473        2.44            596.09             1.62         North Indian
Gurgaon                   1118        2.65            714.02             1.86         North Indian
Noida                     1080        2.04            539.49             1.60         North Indian
Faridabad                  251        1.87            447.61             1.45         North Indian
Ghaziabad                   25        2.85            602.00             1.80         North Indian
Bhubaneshwar                21        3.98            678.57             1.86              Chinese
Lucknow                     21        4.20            859.52             2.57      Cafe, Fast Food
Guwahati                    21        4.19            821.43             2.52                 Cafe
Ahmedabad                   21        4.16            857.14             2.57  Chinese, Italian, ...
Amritsar                    21        3.69            480.95             1.81         North Indian

Top 10 highest-rated cities (min 5 restaurants):
                restaurant_count  avg_rating  avg_cost_for_two
City
London                        20        4.54             64.50
Orlando                       20        4.47             40.25
Tampa Bay                     20        4.41             34.75
Rest of Hawaii                20        4.41             31.75
Bangalore                     20        4.38           1232.50
Dubai                         20        4.37            211.75
Jakarta                       16        4.36         308437.50
Hyderabad                     18        4.34           1361.11
Chennai                       20        4.31           1085.00
Ankara                        20        4.30             87.25

Insight: the top 4 cities alone account for 82.9% of all restaurants in the dataset - coverage is heavily regional, not globally uniform.
Caveat: 'Average Cost for two' is in each city's local currency (12 currencies present), so cost comparisons across countries in task4_city_summary.csv are not apples-to-apples without conversion.
Saved -> task4_city_summary.csv
```
