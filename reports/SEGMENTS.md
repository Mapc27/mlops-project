# Качество модели по сегментам (test.csv)

Общий ROC-AUC на `test.csv`: **0.8073** (порог сегментного гейта: `min_roc_auc_segment = 0.70`, для сегментов с размером ≥ 200).

| Разбиение | Сегмент | Размер | ROC-AUC | Отклонение от общего | Гейт (≥ 200) |
|---|---|---:|---:|---:|---|
| `contract_type` | `month-to-month` | 2015 | 0.7783 | -0.0290 | OK |
| `contract_type` | `one_year` | 1095 | 0.8039 | -0.0035 | OK |
| `contract_type` | `two_year` | 890 | 0.7932 | -0.0141 | OK |
| `internet_service` | `dsl` | 1674 | 0.8048 | -0.0025 | OK |
| `internet_service` | `fiber` | 1664 | 0.7773 | -0.0300 | OK |
| `internet_service` | `none` | 662 | 0.7593 | -0.0480 | OK |
| `tenure_bin` | `0-12m` | 657 | 0.7480 | -0.0593 | OK |
| `tenure_bin` | `13-36m` | 1382 | 0.7540 | -0.0534 | OK |
| `tenure_bin` | `37m+` | 1961 | 0.7665 | -0.0408 | OK |
