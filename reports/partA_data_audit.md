# Part A — Data cleaning and audit

## Cleaning sequence

| step                                    |   rows |   missing_cells |   duplicate_rows |
|:----------------------------------------|-------:|----------------:|-----------------:|
| raw_input                               |  12400 |            1491 |              400 |
| remove_exact_duplicates                 |  12000 |            1440 |                0 |
| standardize_strings_and_weather_missing |  12000 |            1440 |                0 |
| parse_both_timestamp_formats            |  12000 |            1440 |                0 |
| convert_order_value_to_numeric          |  12000 |            1440 |                0 |
| remove_impossible_orders                |  11960 |            1437 |                0 |

Missing-cell totals above are computed across all dataframe cells at each stage.

## Validation

- Raw rows: 12,400
- Exact duplicate rows in raw input: 400
- Clean rows: 11,960
- Clean duplicate rows: 0
- Clean city values: Bengaluru, Delhi, Hyderabad, Mumbai, Pune
- Clean order timestamp range: 2026-01-01 11:03:00 to 2026-04-30 23:04:00
- Missing cells after final cleaning: 1,437

## Train/test split and leakage-safe preprocessing

- Split: stratified 80/20 by `cancelled`, random_state=42.
- Train rows: 9,568; test rows: 2,392.
- IQR fences were calculated using training rows only and saved to `data/partA_train_iqr_fences.csv`.
- Numeric medians and weather mode were fitted on training rows only, then applied to both partitions.
- Restaurant and customer lookups use many-to-one merges with named merge indicators.
- Train/test imputed outputs: 9,568 / 2,392.

### Training-only imputation values

```text
{
  "numeric_medians": {
    "distance_km": 3.56,
    "prep_time_min": 18.2,
    "rider_load": 2.0
  },
  "categorical_modes": {
    "weather": "clear"
  }
}
```

## City-level exploratory summary

| city      |   orders |   mean_delivery_min |   cancellation_rate |   mean_order_value_inr |
|:----------|---------:|--------------------:|--------------------:|-----------------------:|
| Bengaluru |     2410 |              54.048 |               0.065 |                993.101 |
| Delhi     |     2312 |              53.633 |               0.057 |               1062.97  |
| Hyderabad |     2159 |              53.433 |               0.063 |                893.801 |
| Mumbai    |     2644 |              54.039 |               0.074 |               1110.53  |
| Pune      |     2435 |              54.224 |               0.066 |               1015.63  |

## Pandas / NumPy cross-check

- Maximum absolute difference in city mean delivery time: 0.000000000000
- Assertion passed at absolute tolerance 1e-10.

## Hypothesis tests

| Hypothesis | Test | Statistic | p-value |
|---|---|---:|---:|
| H1 heavy_rain_vs_clear_delivery_time | Mann-Whitney U; two-sided | 6014429.5000 | 8.69779e-171 |
| H2 delivery_time_across_distance_quartiles | Kruskal-Wallis | 6067.4016 | 0 |
| H3 weather_vs_cancellation | Chi-square independence | 105.4909 | 1.02459e-22 |
| H4 promo_vs_nonpromo_order_value | Mann-Whitney U; two-sided | 15178142.5000 | 0.259767 |

These are exploratory association tests, not causal claims. A p-value below 0.05 is treated as evidence against the corresponding null hypothesis.

## Outputs

- `data/partA_cleaning_audit.csv`
- `data/clean_orders.csv`
- `data/train.csv` and `data/test.csv`
- `data/partA_train_iqr_fences.csv`
- `data/train_imputed.csv` and `data/test_imputed.csv`
