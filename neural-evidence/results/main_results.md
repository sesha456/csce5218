# Main results (E1 to E7)

These are the final numbers from my report. Notebook 06 produced them from the saved runs. Unless I say otherwise, everything is macro-F1 on the FEVER labelled dev set (19,868 claims, which I use as my test set) with FEVER evidence (gold for SUPPORTS/REFUTES, BM25 for NEI). Where there are 3 seeds (42, 43, 44) I give the mean ± std. The robustness follow-up from notebook 07 is in [robustness_controls.md](robustness_controls.md).

The raw output of notebook 06 is next to this file: [results_summary.md](results_summary.md) has the tables exactly as the notebook generated them, and [results_all.csv](results_all.csv) has one row per run, seed and evaluation set. In those files `fever_test` is the FEVER labelled dev set and `fever_test_clean` is the same set without the 3 claims that also appear in training. The saved predictions and models are too big to commit and stay in my Drive.

## Data after processing

| Split | Examples | SUPPORTS | REFUTES | NEI | Used for |
|---|---|---|---|---|---|
| FEVER train | 130,128 | 71,435 (54.9%) | 26,603 (20.4%) | 32,090 (24.7%) | training |
| FEVER validation | 14,399 | 7,926 (55.0%) | 2,924 (20.3%) | 3,549 (24.6%) | model selection |
| FEVER labelled dev | 19,868 | 6,597 (33.2%) | 6,605 (33.2%) | 6,666 (33.6%) | in-domain test |
| SciFact train + dev | 1,109 | 456 (41.1%) | 237 (21.4%) | 416 (37.5%) | out-of-domain test |

Clean test vs ordinary test: only 3 of the 19,868 FEVER dev claims also appear in training (`text_in_train`). Taking them out doesn't change any score at the third decimal, so I report the full set.

## E1: baselines vs fine-tuned (FEVER evidence: gold for SUPPORTS/REFUTES, BM25 for NEI)

FEVER columns use FEVER evidence (gold for SUPPORTS/REFUTES, BM25 for NEI). SciFact here is zero-shot on all 1,109 train + dev claims, with no SciFact training. This is a different set from the 300-claim dev set in E5.

| Method | FEVER macro-F1 | FEVER R recall | SciFact (1,109) macro-F1 |
|---|---|---|---|
| Majority class | 0.166 | 0.000 | 0.194 |
| TF-IDF + logistic regression | 0.626 | 0.462 | 0.375 |
| Zero-shot MNLI (roberta-large-mnli) | 0.706 | 0.894 | 0.622 |
| BiLSTM + GloVe | 0.805 ± 0.006 | 0.590 | 0.389 ± 0.025 |
| DeBERTa-v3-base, 50K subset | 0.956 ± 0.002 | 0.931 | 0.519 ± 0.050 |
| DeBERTa-v3-base, full data (main model) | 0.962 ± 0.001 | 0.940 | 0.516 ± 0.009 |

## E2: encoders (same 50K subset and settings)

| Encoder | Params | FEVER macro-F1 | FEVER R recall | SciFact (1,109) macro-F1 | Train time / seed |
|---|---|---|---|---|---|
| BERT-base-uncased | 110M | 0.933 ± 0.001 | 0.879 | 0.451 ± 0.011 | 6.0 min (L4) |
| RoBERTa-base | 125M | 0.943 ± 0.001 | 0.904 | 0.450 ± 0.017 | 6.3 min (L4) |
| DeBERTa-v3-base | 184M | 0.956 ± 0.002 | 0.931 | 0.519 ± 0.050 | 7.8 min (A100) |

## E3: loss functions (DeBERTa, 50K)

| Loss | FEVER macro-F1 | FEVER R recall | SciFact (1,109) macro-F1 |
|---|---|---|---|
| Cross-entropy | 0.956 ± 0.002 | 0.931 | 0.519 ± 0.050 |
| Class-weighted CE | 0.956 ± 0.000 | 0.934 | 0.546 ± 0.115 |
| Focal loss (gamma = 2) | 0.956 ± 0.001 | 0.931 | 0.562 ± 0.059 |

## E4: evidence ablation

| Model | FEVER evidence (gold S/R, BM25 NEI) | BM25-retrieved evidence for every claim | Claim only |
|---|---|---|---|
| DeBERTa-v3-base (50K) | 0.956 | 0.715 ± 0.001 | 0.640 ± 0.004 |
| Zero-shot MNLI | 0.706 | 0.579 | n/a |
| BiLSTM | 0.805 | not run | 0.542 |

## E5: transfer to SciFact (300-claim SciFact dev set only)

| Setting | SciFact dev (300) macro-F1 |
|---|---|
| FEVER main model, zero-shot | 0.512 ± 0.008 |
| FEVER model + 10% of SciFact train (81 claims) | 0.768 |
| FEVER model + 100% of SciFact train (809 claims) | 0.867 ± 0.013 |
| SciFact only (from pretrained DeBERTa, 809 claims) | 0.595 ± 0.035 |

## E6/E7: robustness and paraphrase augmentation (full-data DeBERTa)

| Evaluation set | Main model | Main + paraphrase aug. (E7) |
|---|---|---|
| FEVER labelled dev (19,868), FEVER evidence | 0.962 ± 0.001 | 0.962 ± 0.000 |
| Paraphrased FEVER dev claims (11,011) | 0.942 ± 0.001 | 0.949 ± 0.001 |
| Distractor: 2 retrieved blocks appended | 0.700 ± 0.022 | 0.673 ± 0.161 |
| Distractor: 1 gold sentence from another claim | 0.322 ± 0.027 | 0.366 ± 0.046 |

The 0.942 paraphrase score comes from a different set of claims than the 0.962. On the same 11,011 claims, original vs paraphrased, the main model goes from 0.958 to 0.942 (-1.6 points) and E7 goes from 0.959 to 0.949 (-1.0). Details are in [robustness_controls.md](robustness_controls.md).

## Error analysis (main model, seed 42, FEVER dev)

| Group | Claims | Error rate |
|---|---|---|
| All claims | 19,868 | 3.8% |
| NEI claims (retrieved evidence) | 6,666 | 2.2% |
| Claims with a negation word | 1,811 | 3.5% |
| Claims containing a number | 4,119 | 4.7% |
| Gold evidence with more than one sentence | 1,324 | 11.7% |

## Figures

- `figures/fig1_pipeline.png`: the model
- `figures/fig2_ablation.png`: E4 evidence ablation
- `figures/fig3_scifact.png`: E5 SciFact learning curve
- `figures/fig4_confusion.png`: confusion matrix of the main model (seed 42)
