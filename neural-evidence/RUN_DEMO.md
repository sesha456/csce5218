# Running the demo app locally (VS Code)

1. Install Python 3.10, 3.11 or 3.12.
2. Put the saved model in `models/` (see `models/PUT_MODEL_HERE.txt`).
3. Open this `neural-evidence` folder in VS Code, open a terminal (Ctrl + `) and run:

```
python -m venv venv
venv\Scripts\activate
pip install -r demo/requirements.txt
python -m streamlit run demo/app.py
```

On macOS or Linux, activate with `source venv/bin/activate` instead.

The app opens at http://localhost:8501. Next time, just activate the venv and run the last line,
or double-click `run_demo.bat`.

## What you need to know
- The first prediction takes a few seconds while the model loads. After that each check is under a second on CPU.
- Without the Wikipedia store the app uses sample claims. Pick one from "Sample claim", or type your own
  claim and evidence in the format "Page title: sentence".
- Optional live BM25 retrieval: copy `wiki.db` and the `bm25_index` folder from
  `MyDrive/neural-evidence/data/wiki/` into `data/wiki/`. A "Retrieve evidence" button then appears. The store is about 7 GB.

## Demo flow (Robustness Lab)
1. Pick "The Eiffel Tower is located in Berlin." and press **Verify claim**.
2. Under step 2, press **Pick a sentence** to get an unrelated sentence (or write your own).
3. Press **Check again with the extra sentence** and compare the two verdicts on the right.
4. Show the **Evidence Explorer** and **Results** tabs.
