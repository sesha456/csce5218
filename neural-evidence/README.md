# Neural Evidence Verification

This is my project for CSCE 5218. I built a claim verifier that reads a claim plus some evidence sentences and decides whether the evidence SUPPORTS it, REFUTES it, or doesn't give enough information (NOT ENOUGH INFO). I trained on FEVER, tested in-domain on FEVER, and then checked how well it carries over to scientific claims in SciFact.

All of the code here was written for this project. I didn't reuse code from allenai/scifact or minko186/fact-verification-pipeline.

## What I found

Demo video: https://youtu.be/99VUtO3YMPQ

These are the headline numbers. All of them are macro-F1 for my main model, DeBERTa-v3-base trained on the full FEVER training split, as the mean of 3 seeds. I use the FEVER labelled dev set (19,868 claims) as my test set, because the official FEVER test labels are hidden.

| Evaluation set | Macro-F1 |
|---|---|
| FEVER labelled dev, FEVER evidence (gold for SUPPORTS/REFUTES, BM25 for NEI) | 0.962 ± 0.001 |
| FEVER labelled dev, BM25-retrieved evidence for every claim (50K-subset model, E4) | 0.715 ± 0.001 |
| Paraphrased FEVER dev claims (11,011 claims that passed the filter) | 0.942 ± 0.001 |
| Same 11,011 claims, original wording | 0.958 |
| FEVER labelled dev + 1 gold sentence from another claim (distractor) | 0.322 ± 0.027 |
| SciFact dev (300 claims, E5), zero-shot, no SciFact training | 0.512 ± 0.008 |
| SciFact dev (300 claims, E5), after fine-tuning on all 809 SciFact train claims | 0.867 ± 0.013 |

With FEVER's own evidence the model does really well. Note that this condition is mixed: SUPPORTS and REFUTES claims get the annotated gold evidence, but NEI claims have none, so they get BM25-retrieved sentences. On the same claims, rewording costs it 1.6 points. The part that surprised me was the distractor test: adding a single unrelated sentence to the evidence dropped macro-F1 to 0.322. Notebook 07 re-checks this with three controlled kinds of distractor and gets the same picture. My explanation is that in FEVER, NEI claims come with off-topic retrieved evidence, so the model learned "off-topic text means NEI". That's why I read 0.962 as a result for the FEVER gold-evidence setting, not as what a full RAG fact checker would get. With my own BM25 retriever instead of gold evidence, the score is 0.715.

About clean vs ordinary test: only 3 of the 19,868 FEVER dev claims also appear in training. Removing them doesn't change any score at the third decimal, so every number here is on the full set.

I score SciFact in two different settings and keep them apart. In E1 to E4, SciFact is a zero-shot test on all 1,109 train + dev claims (my main model gets 0.516 there). In E5 I fine-tune on the 809 train claims, so every E5 number, including the 0.512 zero-shot starting point, is on the 300-claim dev set only.

All the tables (E1 to E7, error analysis) are in [results/main_results.md](results/main_results.md), and the robustness follow-up is in [results/robustness_controls.md](results/robustness_controls.md). The raw output of notebook 06 is in [results/results_summary.md](results/results_summary.md) (tables as generated) and [results/results_all.csv](results/results_all.csv) (one row per run, seed and evaluation set). The report figures are in `results/figures/`.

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
results/       final result tables and report figures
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
| 07 | `07_E6_E7_deberta_controls` | T4 | distractor controls (3 conditions x 3 samples, MNLI-neutral) and matched paraphrase test, `controls/controls_summary.md` |

Each notebook mounts Drive and writes its results to `MyDrive/neural-evidence/results/<exp>/<run>_seed<seed>/`. Runs that already finished are skipped, so if Colab disconnects I can just run everything again. I kept the effective batch size at 32 on every GPU (only the per-device batch and gradient accumulation change), so runs on different GPUs are comparable. Precision is picked automatically: bf16 on A100/L4 and fp16 on T4. I ran every DeBERTa training run on the A100 in bf16, because my first try on a T4 in fp16 diverged. Notebook 07 only evaluates the saved models, so I ran it on a T4. Its clean predictions agree with the A100 ones on at least 99.97% of rows.

## Software versions

My runs didn't print package versions, so I can only list what I can actually confirm. I'm not filling in numbers I didn't record.

| Component | Version | Where it comes from |
|---|---|---|
| Python | Colab image (Nov 2026), exact version not logged. Demo tested on 3.10 to 3.12 | Colab runtime, RUN_DEMO.md |
| PyTorch | Colab preinstalled, not logged | Colab runtime |
| Transformers | 4.38 or later, exact version not logged | requirements.txt |
| accelerate | 0.26 or later | requirements.txt |
| bm25s / PyStemmer | 0.2 or later / 2.2 or later | requirements.txt |
| numpy, scipy, pandas, scikit-learn, datasets | Colab preinstalled, not logged | requirements.txt |
| sentencepiece, protobuf | latest at install time, not logged | requirements.txt |
| Streamlit (demo only) | 1.50 or later | demo/requirements.txt |
| GPUs | A100-SXM4 40 GB (bf16), L4 24 GB, T4 16 GB | notebook output |

Pretrained checkpoints, all from the Hugging Face Hub: `microsoft/deberta-v3-base`, `bert-base-uncased`, `roberta-base`, `roberta-large-mnli`, `Helsinki-NLP/opus-mt-en-de`, `Helsinki-NLP/opus-mt-de-en`. Plus GloVe 6B 300d for the BiLSTM.

## Getting the trained model

The trained model isn't in this repo. DeBERTa-v3-base has 184M parameters (about 700 MB), which is too big for git, so `models/` only has a placeholder. I shared my main model (seed 42) here, no sign-in needed:

**https://drive.google.com/drive/folders/1GduiQFzLLd5Jj-RxMXEhR3rWzDP8Kuvm?usp=sharing**

To use it with the demo:

1. Download the `deberta_full_seed42` folder from that link. In Drive, right-click the folder and choose Download, then unzip it. Or use gdown:
   ```
   pip install gdown
   cd neural-evidence/models
   gdown --folder "https://drive.google.com/drive/folders/1GduiQFzLLd5Jj-RxMXEhR3rWzDP8Kuvm?usp=sharing"
   ```
2. Check the layout. The shared folder has the model in a `model/` subfolder, so you should end up with `models/deberta_full_seed42/model/config.json`, next to `model.safetensors`, `tokenizer.json` and `tokenizer_config.json`. The `metrics_*.json` and `preds_*.npy` files in the top folder are my saved evaluation outputs, and the demo doesn't need them. The demo searches `models/` for any folder that has a `config.json` plus weights, so `models/deberta_full_seed42/config.json` (without `model/`) works too.
3. Run the demo (see below). `deberta_full_seed42` shows up in the Model list in the sidebar.

To train it yourself instead, run notebook 01 to build the data and then section D of notebook 05 (`save_model=True` is already set). On an A100 that takes about 19 minutes per seed, and the model is saved to `MyDrive/neural-evidence/results/MAIN/deberta_full_seed42/model`.

Datasets aren't in the repo either. `scripts/download.sh` (called by notebook 01) downloads FEVER, the Wikipedia dump and SciFact.

## Demo app

`demo/app.py` is a small Streamlit app around my saved main model. It doesn't train anything. It has three tabs:

- **Robustness Lab:** type a claim, get BM25 evidence from the Wikipedia store (or type the evidence yourself), and see the verdict and class probabilities. Then add one unrelated sentence and check again. This is the distractor problem from E6 and notebook 07, on a single claim.
- **Evidence Explorer:** the top 10 BM25 sentences for the claim, which 2 of them the model actually sees, and its verdict on each sentence alone.
- **Results:** the final numbers from my report (E1 to E7 and the distractor controls).

To run it locally, first put the model in `models/deberta_full_seed42/` (see [Getting the trained model](#getting-the-trained-model)), then:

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
- **NEI evidence:** NEI claims have no gold evidence, so I use the top 2 BM25 sentences from the top 5 pages, like the FEVER shared task did. The catch is that in the FEVER-evidence condition (which I sometimes call "gold") NEI evidence comes from a different source than S/R evidence, so I added the E4 retrieved-evidence condition to control for it.
- **SciFact:** one example per claim, from the train and dev claims (1,109 in total: 456 S, 237 R, 416 NEI). For S/R I use the rationale sentences from the first evidence abstract. For NEI I use the top 2 BM25 sentences of the cited abstract.
