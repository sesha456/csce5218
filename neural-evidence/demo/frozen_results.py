"""Final results from the report (notebooks 02-07). Fixed numbers, nothing is recomputed here."""
import pandas as pd

HEADLINE = [
    ("FEVER evidence (gold S/R, BM25 NEI)", "0.962", "FEVER dev, 19,868 claims"),
    ("BM25-retrieved evidence", "0.715", "50K-subset model"),
    ("Claim only, no evidence", "0.640", "50K-subset model"),
    ("Plus one unrelated sentence", "0.322", "full-data model"),
]

E1 = pd.DataFrame([
    ("Majority class", "0.166", "0.000", "0.194"),
    ("TF-IDF + logistic regression", "0.626", "0.462", "0.375"),
    ("Zero-shot MNLI (roberta-large-mnli)", "0.706", "0.894", "0.622"),
    ("BiLSTM + GloVe", "0.805 ± 0.006", "0.590", "0.389 ± 0.025"),
    ("DeBERTa-v3-base, 50K subset", "0.956 ± 0.002", "0.931", "0.519 ± 0.050"),
    ("DeBERTa-v3-base, full data (main model)", "0.962 ± 0.001", "0.940", "0.516 ± 0.009"),
], columns=["Method", "FEVER macro-F1", "FEVER REFUTES recall", "SciFact macro-F1 (zero-shot, 1,109 claims)"])

E2 = pd.DataFrame([
    ("BERT-base-uncased", "110M", "0.933 ± 0.001", "0.879", "0.451 ± 0.011"),
    ("RoBERTa-base", "125M", "0.943 ± 0.001", "0.904", "0.450 ± 0.017"),
    ("DeBERTa-v3-base", "184M", "0.956 ± 0.002", "0.931", "0.519 ± 0.050"),
], columns=["Encoder (50K subset)", "Parameters", "FEVER macro-F1", "FEVER REFUTES recall", "SciFact macro-F1 (1,109 claims)"])

# E4 evidence ablation (FEVER macro-F1); None = not run
E4 = pd.DataFrame([
    ("TF-IDF + LR", "FEVER evidence (gold S/R, BM25 NEI)", 0.626), ("TF-IDF + LR", "Retrieved evidence", 0.524),
    ("TF-IDF + LR", "Claim only", 0.529),
    ("BiLSTM", "FEVER evidence (gold S/R, BM25 NEI)", 0.805), ("BiLSTM", "Claim only", 0.542),
    ("DeBERTa-v3", "FEVER evidence (gold S/R, BM25 NEI)", 0.956), ("DeBERTa-v3", "Retrieved evidence", 0.715),
    ("DeBERTa-v3", "Claim only", 0.640),
], columns=["Model", "Evidence", "Macro-F1"])

E6_E7 = pd.DataFrame([
    ("FEVER labelled dev (19,868)", "0.962 ± 0.001", "0.962 ± 0.000"),
    ("Paraphrased claims (11,011)", "0.942 ± 0.001", "0.949 ± 0.001"),
    ("Distractor: 2 retrieved blocks appended", "0.700 ± 0.022", "0.673 ± 0.161"),
    ("Distractor: 1 gold sentence from another claim", "0.322 ± 0.027", "0.366 ± 0.046"),
], columns=["Evaluation set", "Main model", "Main model + paraphrase aug. (E7)"])

PARAPHRASE = pd.DataFrame([
    ("Main model", "0.958", "0.942", "-0.016", "2.8%"),
    ("Main model + paraphrase aug. (E7)", "0.959", "0.949", "-0.010", "2.0%"),
], columns=["Model (same 11,011 claims)", "Original", "Paraphrased", "Change", "Predictions changed"])

# Distractor controls (notebook 07), 4,563 claims, mean of 3 models x 3 samples
CONTROLS = pd.DataFrame([
    ("Clean (no distractor)", 0.939, 0.964, 0.878, 0.964, "27.6%"),
    ("Random unrelated sentence", 0.300, 0.153, 0.141, 0.848, "84.4%"),
    ("Same entity, irrelevant", 0.458, 0.464, 0.250, 0.715, "63.2%"),
    ("Topical, non-entailing", 0.430, 0.405, 0.237, 0.708, "66.1%"),
], columns=["Condition", "Macro-F1", "SUPPORTS recall", "REFUTES recall", "NEI recall", "Predicted NEI"])

E5 = pd.DataFrame([
    ("FEVER model, zero-shot", "0.512"),
    ("FEVER model + 10% SciFact train (81 claims)", "0.768 ± 0.011"),
    ("FEVER model + 25%", "0.811 ± 0.001"),
    ("FEVER model + 50%", "0.832 ± 0.011"),
    ("FEVER model + 100% (809 claims)", "0.867 ± 0.013"),
    ("SciFact only, 100%", "0.595"),
], columns=["Setting (SciFact dev, 300 claims)", "Macro-F1"])

# Main model, seed 42, FEVER dev. Rows = true label, columns = predicted label.
CONFUSION = pd.DataFrame([[6387, 179, 31], [335, 6201, 69], [84, 62, 6520]],
                         index=["True SUPPORTS", "True REFUTES", "True NEI"],
                         columns=["Pred. SUPPORTS", "Pred. REFUTES", "Pred. NEI"])
