# Neural Evidence Verification

This is my project for CSCE 5218. I built a claim verifier that reads a claim plus some evidence sentences and decides whether the evidence SUPPORTS it, REFUTES it, or doesn't give enough information (NOT ENOUGH INFO). I trained on FEVER, tested in-domain on FEVER, and then checked how well it carries over to scientific claims in SciFact.

All of the code here was written for this project. I didn't reuse code from allenai/scifact or minko186/fact-verification-pipeline.

## What I found

These are the main numbers from `results_summary.md`, which notebook 06 writes. All of them are macro-F1 for my main model, DeBERTa-v3-base trained on the full FEVER training split:

| Evaluation set | Macro-F1 |
|---|---|
| FEVER test (labelled dev), gold evidence | 0.962 |
| FEVER test, paraphrased claims (back-translation) | 0.942 |
| FEVER test, one-sentence distractor evidence | 0.322 |
| SciFact, zero-shot (no SciFact training) | 0.512 |

On FEVER itself the model does really well, and it still gets 0.942 when the claims are reworded. The part that surprised me was the distractor test: adding a single unrelated sentence to the evidence dropped macro-F1 to 0.322. Notebook 07 re-checks this with more carefully built distractor sets, and the demo app lets you see it happen on a single claim. Without any SciFact training, transfer to scientific claims was only partial.

The full tables for every experiment (E1 to E7, mean and std over seeds) are in `results_summary.md` and `results_all.csv` in `MyDrive/neural-evidence/`.

## How the retrieval (RAG) part works

I loaded the Wikipedia dump that comes with FEVER (about 5.4M pages) into a SQLite database, and built a BM25 index over each page's title and first sentence on top of it. That gives me a RAG-style retrieval step: for a claim, BM25 queries the store for the top 5 pages, I re-rank the sentences in those pages and keep the best 2, and those go to DeBERTa together with the claim as `[CLS] claim [SEP] evidence` (128 tokens). DeBERTa then predicts SUPPORTS, REFUTES or NOT ENOUGH INFO. The search is sparse keyword search rather than a vector database, and the model classifies instead of generating text. The demo and the E4 retrieved-evidence runs use this retrieved evidence. The main test numbers use the gold FEVER evidence for S/R claims and the retrieved evidence for NEI.

## How the code is organized

```
ne/            library code
  text.py        FEVER text cleanup, claim normalisation and grouping
  wiki.py        Wikipedia dump -> SQLite page store
  retrieval.py   two-stage BM25 (pages by title+intro, then sentences)
  bm25.py        small BM25 for sentence re-ranking
  fever.py       gold-evidence recovery, grouped train/val split, example building
  scifact.py     SciFact -> one example per claim
  metrics.py     evaluation (macro-F1, per-class, confusion, seed aggregation)
  runtime.py     GPU detection, batch size / precision per GPU
  losses.py      cross-entropy, class-weighted CE, focal loss (E3)
  train.py       transformer fine-tuning, resumable (E2-E7)
  baselines.py   majority class, TF-IDF + logistic regression
  bilstm.py      siamese BiLSTM with GloVe
  zeroshot.py    MNLI-only zero-shot verifier
  perturb.py     distractor evidence, back-translation, mutual-entailment filter
  controls.py    distractor controls (random / same entity / topical) and matched paraphrase test
  results.py     results folder layout + mean/std summaries
demo/          Streamlit demo app (see RUN_DEMO.md)
scripts/       download.sh, build_wiki.py, prepare_fever.py, prepare_scifact.py
notebooks/     Colab notebooks 01-07
tests/         small synthetic data and tiny random models, runs on CPU
```

## Setup

```
pip install -r requirements.txt
python -m pytest tests -q
```

The tests use tiny fake data, so they finish in under a minute on a laptop.

I ran the actual experiments in Google Colab. The easiest way is to upload the `neural-evidence` folder to Drive and set `CODE` in the first cell of each notebook to that path. If you'd rather clone from GitHub, set `REPO_URL = 'https://github.com/sesha456/csce5218.git'` and change `CODE = '/content/code'` to `CODE = '/content/code/neural-evidence'`, because the project is in a subfolder of this repo.

## Notebooks

I ran them in this order:

| # | Notebook | GPU I used | What it produces |
|---|---|---|---|
| 01 | `01_data_pipeline` | none (High-RAM) | processed FEVER/SciFact JSONL, BM25 evidence |
| 02 | `02_E1_E4_majority_tfidf` | none | E1 majority, TF-IDF+LR; E4 TF-IDF variants |
| 03 | `03_E1_E4_E6_bilstm_mnli` | T4 | E1 BiLSTM + zero-shot MNLI; E4 BiLSTM claim-only; E6 test sets; E7 paraphrases; hand-check CSV |
| 04 | `04_E2_bert_roberta` | L4 | E2 BERT-base, RoBERTa-base (50K, 3 seeds) |
| 05 | `05_E2_E7_deberta` | A100 | E2–E7 DeBERTa-v3-base, main full-data model (saved) |
| 06 | `06_results_summary` | none | `results_summary.md`, `results_all.csv`, E5 plot, error analysis |
| 07 | `07_E6_E7_deberta_controls` | A100 | distractor controls (3 conditions x 3 samples, MNLI-neutral) and matched paraphrase test, `controls/controls_summary.md` |

Each notebook mounts Drive and writes its results to `MyDrive/neural-evidence/results/<exp>/<run>_seed<seed>/`. Runs that already finished are skipped, so if Colab disconnects I can just run everything again. I kept the effective batch size at 32 on every GPU (only the per-device batch and gradient accumulation change), so runs on different GPUs are comparable. Precision is picked automatically: bf16 on A100/L4 and fp16 on T4.

## Demo app

`demo/app.py` is a small Streamlit app around my saved main model. It doesn't train anything. It has three tabs:

- **Robustness Lab:** type a claim, get BM25 evidence from the Wikipedia store (or type the evidence yourself), and see the verdict and class probabilities. Then add one unrelated sentence and check again. This is the distractor problem from E6 and notebook 07, on a single claim.
- **Evidence Explorer:** the top 10 BM25 sentences for the claim, which 2 of them the model actually sees, and its verdict on each sentence alone.
- **Results:** the final numbers from my report (E1 to E7 and the distractor controls).

To run it locally, download one saved model folder from Drive (for example `results/MAIN/deberta_full_seed42/model`) into `neural-evidence/models/deberta_full_seed42/`, then:

```
cd neural-evidence
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r demo/requirements.txt
python -m streamlit run demo/app.py
```

It opens at http://localhost:8501. On Windows, `run_demo.bat` starts it after the first setup. More detailed steps and the demo flow I use are in `RUN_DEMO.md`.

Without the Wikipedia store, the app falls back to sample claims and evidence that you can edit. To use the store, put `wiki.db` and `bm25_index/` under `data/wiki/`, or set `NE_WIKI_DB` and `NE_BM25_INDEX`. `NE_MODELS` points the app at a different folder of saved models.

## Data format

Each line of `data/processed/{fever,scifact}/{split}.jsonl` has:

| field | meaning |
|---|---|
| `claim`, `label` (0=S, 1=R, 2=NEI), `label_name` | |
| `evidence_gold` | annotated sentences for S/R; for NEI, BM25-retrieved sentences (there is no gold) |
| `evidence_gold_source` | `gold` or `retrieved` |
| `evidence_retrieved` | top-k BM25 sentences for every claim (E4 "retrieved" condition) |
| `group` | hash of the normalised claim text; train and val never share a group |
| `text_in_train` | FEVER test only: the same claim text also appears in train |

## Choices I made

- **Split:** I split FEVER train 90/10 by `group`, so claims with identical text (about 11% of claim IDs) always land on the same side. I used the FEVER labelled dev set as my test set.
- **Gold evidence:** I take the first annotated evidence set whose sentences all exist in the Wikipedia dump. Claims whose evidence I couldn't resolve are dropped and counted in `stats.json`.
- **Evidence format:** every sentence starts with its page title ("Barack Obama: He served as ...") so pronouns still make sense.
- **NEI evidence:** NEI claims have no gold evidence, so I use the top 2 BM25 sentences from the top 5 pages, like the FEVER shared task did. The catch is that in the "gold" condition NEI evidence comes from a different source than S/R evidence, so I added the E4 retrieved-evidence condition to control for it.
- **SciFact:** one example per claim, from the train and dev claims (1,109 in total: 456 S, 237 R, 416 NEI). For S/R I use the rationale sentences from the first evidence abstract. For NEI I use the top 2 BM25 sentences of the cited abstract.
