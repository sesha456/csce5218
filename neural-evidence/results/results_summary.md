## E1 · Baselines vs fine-tuned

| exp   | run             |   seeds | fever_test macro-F1   |   fever_test R-recall | fever_test_clean macro-F1   |   fever_test_clean R-recall | scifact_test macro-F1   |   scifact_test R-recall |   train min |   peak VRAM GB |
|:------|:----------------|--------:|:----------------------|----------------------:|:----------------------------|----------------------------:|:------------------------|------------------------:|------------:|---------------:|
| E1    | bilstm          |       3 | 0.805 ± 0.006         |                 0.59  | 0.805 ± 0.006               |                       0.59  | 0.389 ± 0.025           |                   0.231 |     10      |           0.72 |
| E1    | majority        |       1 | 0.166                 |                 0     | 0.166                       |                       0     | 0.194                   |                   0     |    nan      |         nan    |
| E1    | tfidf_lr        |       1 | 0.626                 |                 0.462 | 0.626                       |                       0.462 | 0.375                   |                   0.143 |     14.8    |         nan    |
| E1    | zeroshot_mnli   |       1 | 0.706                 |                 0.894 | 0.706                       |                       0.894 | 0.622                   |                   0.734 |    nan      |         nan    |
| E2    | deberta_v3_base |       3 | 0.956 ± 0.002         |                 0.931 | 0.956 ± 0.002               |                       0.931 | 0.519 ± 0.050           |                   0.693 |      7.8    |           6.26 |
| MAIN  | deberta_full    |       3 | 0.962 ± 0.001         |                 0.94  | 0.962 ± 0.001               |                       0.94  | 0.516 ± 0.009           |                   0.695 |     19.2667 |           6.26 |

## E2 · Architectures (50K subset)

| exp   | run             |   seeds | fever_test macro-F1   |   fever_test R-recall | fever_test_clean macro-F1   |   fever_test_clean R-recall | scifact_test macro-F1   |   scifact_test R-recall |   train min |   peak VRAM GB |
|:------|:----------------|--------:|:----------------------|----------------------:|:----------------------------|----------------------------:|:------------------------|------------------------:|------------:|---------------:|
| E2    | bert_base       |       3 | 0.933 ± 0.001         |                 0.879 | 0.933 ± 0.001               |                       0.879 | 0.451 ± 0.011           |                   0.184 |         6   |           3.02 |
| E2    | deberta_v3_base |       3 | 0.956 ± 0.002         |                 0.931 | 0.956 ± 0.002               |                       0.931 | 0.519 ± 0.050           |                   0.693 |         7.8 |           6.26 |
| E2    | roberta_base    |       3 | 0.943 ± 0.001         |                 0.904 | 0.943 ± 0.001               |                       0.904 | 0.450 ± 0.017           |                   0.411 |         6.3 |           3.18 |

## E3 · Loss / imbalance (50K)

| exp   | run                 |   seeds | fever_test macro-F1   |   fever_test R-recall | fever_test_clean macro-F1   |   fever_test_clean R-recall | scifact_test macro-F1   |   scifact_test R-recall |   train min |   peak VRAM GB |
|:------|:--------------------|--------:|:----------------------|----------------------:|:----------------------------|----------------------------:|:------------------------|------------------------:|------------:|---------------:|
| E2    | deberta_v3_base     |       3 | 0.956 ± 0.002         |                 0.931 | 0.956 ± 0.002               |                       0.931 | 0.519 ± 0.050           |                   0.693 |      7.8    |           6.26 |
| E3    | deberta_focal       |       3 | 0.956 ± 0.001         |                 0.931 | 0.956 ± 0.001               |                       0.931 | 0.562 ± 0.059           |                   0.646 |      7.8    |           6.26 |
| E3    | deberta_weighted_ce |       3 | 0.956 ± 0.000         |                 0.934 | 0.956 ± 0.000               |                       0.934 | 0.546 ± 0.115           |                   0.744 |      7.7333 |           6.26 |

## E4 · Evidence ablation

| exp   | run                     |   seeds | fever_test macro-F1   |   fever_test R-recall | fever_test_clean macro-F1   |   fever_test_clean R-recall | scifact_test macro-F1   |   scifact_test R-recall |   train min |   peak VRAM GB |
|:------|:------------------------|--------:|:----------------------|----------------------:|:----------------------------|----------------------------:|:------------------------|------------------------:|------------:|---------------:|
| E1    | bilstm                  |       3 | 0.805 ± 0.006         |                 0.59  | 0.805 ± 0.006               |                       0.59  | 0.389 ± 0.025           |                   0.231 |     10      |           0.72 |
| E1    | tfidf_lr                |       1 | 0.626                 |                 0.462 | 0.626                       |                       0.462 | 0.375                   |                   0.143 |     14.8    |         nan    |
| E1    | zeroshot_mnli_retrieved |       1 | 0.579                 |                 0.743 | 0.579                       |                       0.743 | 0.615                   |                   0.679 |    nan      |         nan    |
| E2    | deberta_v3_base         |       3 | 0.956 ± 0.002         |                 0.931 | 0.956 ± 0.002               |                       0.931 | 0.519 ± 0.050           |                   0.693 |      7.8    |           6.26 |
| E4    | bilstm_claim_only       |       3 | 0.542 ± 0.009         |                 0.498 | 0.542 ± 0.009               |                       0.498 | 0.376 ± 0.016           |                   0.18  |      1.6    |           0.72 |
| E4    | deberta_claim_only      |       3 | 0.640 ± 0.004         |                 0.602 | 0.640 ± 0.004               |                       0.602 | 0.383 ± 0.024           |                   0.253 |      7.5333 |           6    |
| E4    | deberta_retrieved       |       3 | 0.715 ± 0.001         |                 0.713 | 0.715 ± 0.001               |                       0.713 | 0.518 ± 0.015           |                   0.463 |      7.8    |           6.26 |
| E4    | tfidf_lr_claim_only     |       1 | 0.529                 |                 0.51  | 0.529                       |                       0.51  | 0.401                   |                   0.287 |      3.3    |         nan    |
| E4    | tfidf_lr_retrieved      |       1 | 0.524                 |                 0.483 | 0.524                       |                       0.483 | 0.385                   |                   0.194 |     15      |         nan    |

## E5 · SciFact transfer (SciFact dev)

| exp   | run                       |   seeds | scifact_dev macro-F1   |   scifact_dev R-recall |   train min |   peak VRAM GB |
|:------|:--------------------------|--------:|:-----------------------|-----------------------:|------------:|---------------:|
| E5    | fever_then_scifact_100pct |       3 | 0.867 ± 0.013          |                  0.859 |         0.5 |          10.61 |
| E5    | fever_then_scifact_10pct  |       3 | 0.768 ± 0.011          |                  0.677 |         0.1 |           8.65 |
| E5    | fever_then_scifact_25pct  |       3 | 0.811 ± 0.001          |                  0.766 |         0.2 |          10.61 |
| E5    | fever_then_scifact_50pct  |       3 | 0.832 ± 0.011          |                  0.792 |         0.3 |          10.6  |
| E5    | scifact_only_100pct       |       3 | 0.595 ± 0.035          |                  0.302 |         0.5 |          10.61 |
| E5    | zeroshot_from_fever       |       3 | 0.512 ± 0.008          |                  0.714 |       nan   |         nan    |

## E6/E7 · Robustness

| exp   | run                   |   seeds | fever_test macro-F1   |   fever_test R-recall | fever_test_distract macro-F1   |   fever_test_distract R-recall | fever_test_distract_sent macro-F1   |   fever_test_distract_sent R-recall | fever_test_para macro-F1   |   fever_test_para R-recall |   train min |   peak VRAM GB |
|:------|:----------------------|--------:|:----------------------|----------------------:|:-------------------------------|-------------------------------:|:------------------------------------|------------------------------------:|:---------------------------|---------------------------:|------------:|---------------:|
| E7    | deberta_full_para_aug |       3 | 0.962 ± 0.000         |                 0.937 | 0.673 ± 0.161                  |                          0.545 | 0.366 ± 0.046                       |                               0.174 | 0.949 ± 0.001              |                      0.921 |     20.7333 |           6.26 |
| MAIN  | deberta_full          |       3 | 0.962 ± 0.001         |                 0.94  | 0.700 ± 0.022                  |                          0.581 | 0.322 ± 0.027                       |                               0.13  | 0.942 ± 0.001              |                      0.923 |     19.2667 |           6.26 |

## Error analysis (MAIN seed 42, FEVER test)

| category                     |     n |   error rate |   macro-F1 |
|:-----------------------------|------:|-------------:|-----------:|
| negation in claim            |  1811 |        0.035 |      0.879 |
| number in claim              |  4119 |        0.047 |      0.954 |
| NEI (retrieved evidence)     |  6666 |        0.022 |      0.33  |
| multi-sentence gold evidence |  1324 |        0.117 |      0.608 |
| all                          | 19868 |        0.038 |      0.962 |

## Confusion matrix (rows = true S/R/NEI)

| index   |    S |    R |   NEI |
|:--------|-----:|-----:|------:|
| S       | 6387 |  179 |    31 |
| R       |  335 | 6201 |    69 |
| NEI     |   84 |   62 |  6520 |