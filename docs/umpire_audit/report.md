# Dataset audit — manifest_split.csv
**Status: WARN**


## 1. Leakage across splits
No group or near-duplicate crosses a split boundary. ✅

## 2. Near-duplicates
- 5750 near-duplicate pairs, 736 of them across different sources (datasets scraped from the same YouTube matches).
- **1 pairs look the same but carry different labels** -> label_conflicts.csv (fix these first).

## 3. Class balance
| label   |   test |   train |   val |
|:--------|-------:|--------:|------:|
| four    |    201 |     625 |   297 |
| legbye  |     63 |     118 |    76 |
| noball  |     64 |     296 |   129 |
| none    |    117 |     930 |   117 |
| out     |    157 |     404 |   145 |
| six     |    116 |     458 |   138 |
| wide    |    114 |     530 |   126 |

Imbalance ratio (max/min): **4.5** — use class weights / balanced sampling.

Per source:
| label   |   kaggle_umpire_signal |   rf_prabu_umpire_action |   rf_project3020_cricket_umpire |   rf_umpire_gestures_6brud |   rf_umpire_gestures_zgrrr |   rf_umpire_wide_2k5 |
|:--------|-----------------------:|-------------------------:|--------------------------------:|---------------------------:|---------------------------:|---------------------:|
| four    |                      0 |                        0 |                             330 |                          0 |                          0 |                  793 |
| legbye  |                      0 |                        0 |                             244 |                          0 |                         13 |                    0 |
| noball  |                     78 |                      123 |                             143 |                         97 |                         48 |                    0 |
| none    |                      0 |                       76 |                              83 |                         80 |                          0 |                  925 |
| out     |                     78 |                       94 |                             181 |                         92 |                          0 |                  261 |
| six     |                     78 |                      108 |                             162 |                         84 |                          0 |                  280 |
| wide    |                     78 |                      110 |                             170 |                        111 |                         52 |                  249 |

## 4. Is the test set big enough?
95% CI half-width on per-class recall if true recall ≈ 0.8:

| class | n_test | ± |
|---|---|---|
| four | 201 | 0.06 |
| legbye | 63 | 0.10 |
| noball | 64 | 0.10 |
| none | 117 | 0.07 |
| out | 157 | 0.06 |
| six | 116 | 0.07 |
| wide | 114 | 0.07 |

With fewer than 20 test items a class's recall is only known to ±0.17 or worse; report CIs, not bare numbers.

## 5. Crop / frame size
| label   |   w |   h |
|:--------|----:|----:|
| four    | 242 | 599 |
| legbye  | 172 | 609 |
| noball  | 391 | 377 |
| none    |  81 | 339 |
| out     | 282 | 497 |
| six     | 344 | 640 |
| wide    | 428 | 608 |

547 items smaller than 64px on a side (pose models fail on these) -> small_items.csv

## 7. Manual label check
Look at every contact sheet in sheets/. Then fill `verified_label` in label_review.csv for **every test row** (test rows are listed first). Report label noise = share of test rows you changed.
