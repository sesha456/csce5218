# Viva questions (class, Dec 3)

These are the questions I was asked about my project (group 3) during the viva, with my answers. I've added a bit more detail from the code under each one.

## 1. How does the model work?

1. Take the claim and get evidence for it. In the demo and in the E4 "retrieved" runs, BM25 pulls the evidence from Wikipedia. For training and the main test numbers, S/R claims use the gold FEVER evidence and NEI claims use BM25 evidence.
2. Put the claim and the evidence together as one input: `[CLS] claim [SEP] evidence [SEP]`, cut to 128 tokens. Every evidence sentence starts with its page title so pronouns still make sense.
3. Run it through DeBERTa-v3-base (12 layers). Self-attention runs across the claim and the evidence together, so every claim token can look at every evidence token.
4. Take the 768-d vector at `[CLS]`, pass it through the pooler, and then through a linear layer to 3 outputs. A softmax over those gives SUPPORTS / REFUTES / NOT ENOUGH INFO.
5. I fine-tuned the whole thing with cross-entropy loss (3 epochs, lr 2e-5, effective batch 32). In E3 I also tried class-weighted CE and focal loss.

Code: `ne/train.py`, `ne/fever.py`, `ne/retrieval.py`.

## 2. How is the RAG populated?

My answer in class: the RAG is populated with the FEVER dataset and queried.

In more detail:
- The knowledge source is the Wikipedia dump that comes with FEVER (about 5.4M pages). `scripts/build_wiki.py` loads it into a SQLite database (`ne/wiki.py`).
- On top of that I build a BM25 index over each page's title plus its first sentence (`ne/retrieval.py`). This is sparse keyword search, not a vector database.
- For a claim, BM25 returns the top 5 pages. Then I re-rank every sentence in those pages with BM25 and keep the best 2. Those 2 sentences are the evidence that goes to DeBERTa.
- Strictly speaking it's retrieval plus a classifier rather than retrieval plus generation. The model picks a label and doesn't write any text.
