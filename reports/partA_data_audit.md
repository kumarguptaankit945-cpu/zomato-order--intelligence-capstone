# Part A — Data foundation and statistical audit

## Cleaning log

| Step | Rows | Missing cells |
|---|---:|---:|
| 1 remove exact duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 correct types | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |
| Outlier flags | train=121; test=33 | — |
| Imputation | train=9568; test=2392 | 0 |

Cleaned rows: **11960**. Statistics and imputations were learned from training data only.

## City/weather descriptive table

| city      | weather    |    mean |   count |
|:----------|:-----------|--------:|--------:|
| Bengaluru | clear      | 47.7415 |    1351 |
| Bengaluru | heavy_rain | 61.0748 |     147 |
| Bengaluru | rain       | 54.0088 |     431 |
| Delhi     | clear      | 47.8598 |    1307 |
| Delhi     | heavy_rain | 60.7592 |     147 |
| Delhi     | rain       | 53.1414 |     401 |
| Hyderabad | clear      | 47.8076 |    1242 |
| Hyderabad | heavy_rain | 62.9724 |     127 |
| Hyderabad | rain       | 52.8263 |     358 |
| Mumbai    | clear      | 48.0485 |    1514 |
| Mumbai    | heavy_rain | 60.4934 |     183 |
| Mumbai    | rain       | 53.769  |     429 |
| Pune      | clear      | 47.8289 |    1354 |
| Pune      | heavy_rain | 63.7764 |     157 |
| Pune      | rain       | 53.7971 |     420 |

## Weather comparison
Shapiro clear p=2.02852e-06; rain p=9.75602e-10. Selected Mann-Whitney U; statistic=89367.50000, p=6.05802e-15, alpha=0.05.

## City comparison
Kruskal-Wallis statistic=2.11675, p=0.714296, alpha=0.05.

## Payment/cancellation association
Observed:

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1854 |  70 |
| cod            | 1621 | 201 |
| upi            | 4705 | 202 |
| wallet         |  882 |  33 |

Expected:

| payment_mode   |        0 |        1 |
|:---------------|---------:|---------:|
| card           | 1822.25  | 101.75   |
| cod            | 1725.64  |  96.3558 |
| upi            | 4647.5   | 259.505  |
| wallet         |  866.611 |  48.3894 |

Chi-square=149.07370, p=4.17429e-32. Association does not establish causation because confounding variables may affect both.

## Mean ETA 95% interval
Mean=50.176; interval=(49.923, 50.429). Across repeated samples, 95% of intervals constructed this way would contain the population mean. Type I error: falsely declaring a weather effect; Type II error: missing a real weather effect.
