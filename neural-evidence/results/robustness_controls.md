# Robustness controls (notebook 07): results

Evaluation only, on the 3 saved DeBERTa-v3-base main models (seeds 42, 43, 44). Run on a Colab T4 on 2026-11-24. The T4's clean predictions agree with the A100 predictions from notebook 05 on 99.97 to 99.99% of rows. Code: `ne/controls.py` and `notebooks/07_E6_E7_deberta_controls.ipynb`. The notebook also writes the per-run tables (`controls_summary.md`, `controls_all.csv`, `distractor_checks.csv`, `matched_paraphrase_by_seed.csv`) to my Drive.

## 1. Distractor controls

Setup. One sentence is appended to the evidence of every claim, using the same procedure for SUPPORTS, REFUTES and NEI:
- random: another claim's single annotated gold sentence, taken from a page that is not among the claim's own evidence or retrieved pages
- entity (same entity, irrelevant): a random sentence from the same Wikipedia page as the claim's own evidence
- topical (related, non-entailing): the sentences on the claim's evidence and retrieved pages that BM25 ranks closest to the claim

Sentences from any annotated FEVER evidence set for the claim, from the claim's own evidence and from its 2 retrieved sentences are excluded. Candidates are kept only if roberta-large-mnli labels them neutral towards the claim (argmax). There are 3 samples per condition (sample j uses the j-th surviving candidate), so each condition has 9 scores (3 models x 3 samples).

Main comparison: the 4,563 claims (S 2,041, R 1,258, NEI 1,264) that have 3 neutral distractors in every condition. Mean over 9 runs:

| Condition | Macro-F1 | std (9 runs) | std across samples | S recall | R recall | NEI recall | Predicted NEI | Correct S/R flipped to NEI |
|---|---|---|---|---|---|---|---|---|
| Clean (no distractor) | 0.939 | 0.001 | n/a | 0.964 | 0.878 | 0.964 | 27.6% | 0% |
| Random unrelated | 0.300 | 0.023 | 0.003 | 0.153 | 0.141 | 0.848 | 84.4% | 84.9% |
| Same entity | 0.458 | 0.060 | 0.005 | 0.464 | 0.250 | 0.715 | 63.2% | 59.9% |
| Topical, non-entailing | 0.430 | 0.045 | 0.005 | 0.405 | 0.237 | 0.708 | 66.1% | 64.1% |

Same rows, only inputs that fit in 128 tokens (no truncation of any kind): random 0.245 (n=3,982), entity 0.436 (n=4,092), topical 0.408 (n=4,127), against clean 0.944 to 0.945 on the same rows.

Every row with a distractor in that condition (bigger, less matched sets): random 0.343 (n about 12.7K), entity 0.454 (about 14.5K), topical 0.447 (about 15.8K), against clean 0.951 to 0.956 on the same rows.

Distractor checks (common rows):

| Condition | Extra tokens (mean) | Distractor partly truncated | Claim words found in distractor | From the claim's evidence page |
|---|---|---|---|---|
| Random | 35.7 | 12.7% (S 9.3, R 8.6, NEI 22.1) | 0.9% | 0% |
| Entity | 31.8 | 10.6% (S 8.0, R 7.2, NEI 18.2) | 34.5% | 100% |
| Topical | 29.3 | 9.5% (S 7.2, R 5.9, NEI 16.7) | 39.3% | 80.8% |

Extra length is almost the same for all three labels (within about 1.5 tokens). Clean inputs over 128 tokens: 1.4 to 1.9%. NEI inputs are truncated more often because their 2 retrieved sentences are longer.

What this shows:
- The collapse is not caused by how distractors were picked. All three conditions break the model, with every distractor sample (std across samples 0.003 to 0.005) and every seed.
- It is not caused by truncation. Removing every truncated input makes the random condition worse (0.245), not better.
- The least related sentence does the most damage. Random off-topic text pushes 84% of predictions to NEI, while same-entity and topical sentences give 0.43 to 0.46. That fits the shortcut explanation: in training, off-topic extra text appears only in NEI evidence, so the model reads it as an NEI cue, and on-topic distractors trigger it less.
- REFUTES suffers most in every condition (recall 0.14 to 0.25).
- Caveat: roberta-large-mnli labels many unrelated pairs as contradiction, so only 34% of random candidates passed the neutral filter (63% entity, 58% topical). The common subset is 23% of the 19,868 claims and has fewer R and NEI claims than the full set (S 31%, R 19%, NEI 19% covered).
- For comparison, the earlier one-sentence distractor set from notebook 05 (no MNLI filter) gave 0.322 on the full set.

## 2. Matched paraphrase test

Both models are scored on exactly the same 11,011 claims, original against back-translated paraphrase, using the saved predictions. The CI is a 95% bootstrap interval, computed per seed.

| Model | Original claims | Paraphrased claims | Change | 95% CI of change (per seed) | Predictions that changed |
|---|---|---|---|---|---|
| Base (MAIN) | 0.9584 +/- 0.0002 | 0.9423 +/- 0.0005 | -0.0161 | about -0.019 to -0.013 | 2.8% |
| E7 (paraphrase-augmented) | 0.9588 +/- 0.0006 | 0.9490 +/- 0.0008 | -0.0097 | about -0.013 to -0.007 | 2.0% |

E7 minus base on the same claims: +0.0004 +/- 0.0005 on originals, +0.0067 +/- 0.0013 on paraphrases.

What this shows: paraphrasing does cost the base model about 1.6 points on the same claims, and the CI excludes zero. Paraphrase augmentation cuts that loss by about 40% (to 1.0 point) without changing accuracy on the original claims. The earlier 0.942 vs 0.962 gap mixed two different claim sets. On matched claims the true paraphrase cost is 1.6 points.
