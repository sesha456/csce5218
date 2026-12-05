"""Neural Evidence Verification: demo app.

Run from the neural-evidence folder:  streamlit run demo/app.py
"""
import os
import random
import sys

import altair as alt
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import engine  # noqa: E402
import frozen_results as R  # noqa: E402
import samples  # noqa: E402
from ne import LABELS  # noqa: E402

st.set_page_config(page_title="Neural Evidence Verification", layout="wide")
st.markdown("<style>[data-testid='stCaptionContainer'], [data-testid='stCaptionContainer'] p, "
            "[data-testid='stMetricLabel'] p {color: #000000 !important; opacity: 1 !important;}</style>", unsafe_allow_html=True)

KINDS = {"Random unrelated sentence": "random", "Sentence from the same page": "entity",
         "Next-best BM25 sentence (topical)": "topical", "Write my own": "own"}
EVIDENCE_ORDER = ["FEVER evidence (gold S/R, BM25 NEI)", "Retrieved evidence", "Claim only"]


# ---------- cached resources ----------
@st.cache_resource(show_spinner="Loading the model...")
def get_verifier(model_dir):
    return engine.Verifier(model_dir)


@st.cache_resource(show_spinner="Loading the Wikipedia store and BM25 index...")
def get_retriever():
    return engine.load_retriever()


# ---------- state helpers ----------
ss = st.session_state
for k, v in {"claim": samples.CLAIMS[0]["claim"], "evidence": samples.CLAIMS[0]["evidence"],
             "ranked": [], "result": None, "distractor": "", "result2": None, "seed": 0}.items():
    ss.setdefault(k, v)


def reset_results():
    ss.result, ss.result2 = None, None


def load_sample():
    s = next(x for x in samples.CLAIMS if x["claim"] == ss.sample)
    ss.claim, ss.evidence, ss.ranked, ss.distractor = s["claim"], s["evidence"], [], ""
    reset_results()


def retrieve(retriever):
    with st.spinner("Retrieving evidence with BM25..."):
        _, ranked = retriever.search(ss.claim)
    ss.ranked = ranked
    ss.evidence = engine.ranked_evidence(ranked, 2) if ranked else ""
    ss.distractor = ""
    reset_results()


def pick_distractor(kind, retriever):
    ss.seed += 1
    rng = random.Random(ss.seed)
    if kind == "own":
        ss.distractor = ""
    elif retriever is None or not ss.ranked:
        ss.distractor = rng.choice(samples.OFF_TOPIC)
    else:
        pick = retriever.distractor(kind, ss.ranked, 2, rng)
        ss.distractor = engine.as_evidence(*pick) if pick else rng.choice(samples.OFF_TOPIC)
    ss.result2 = None


# ---------- display helpers ----------
def verdict_card(title, res):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if res is None:
            st.caption("No result yet.")
            return
        st.markdown(f"### {res['label']}")
        for lab in LABELS:
            p = res["probs"][lab]
            st.progress(p, text=f"{lab}: {p:.1%}")
        note = f"Input length: {res['tokens']} tokens"
        if res["truncated"]:
            note += " (over 128, so the end of the evidence was cut, as in training)"
        st.caption(note)


def black_chart(chart):
    return (chart.configure_axis(labelColor="black", titleColor="black", domainColor="black", tickColor="black")
            .configure_legend(labelColor="black", titleColor="black")
            .configure_view(strokeWidth=0))


# ---------- sidebar ----------
models = engine.find_models()
retriever, retr_msg = get_retriever()
with st.sidebar:
    st.header("Setup")
    if models:
        model_name = st.selectbox("Model", list(models), help="Saved DeBERTa-v3-base checkpoints from notebook 05")
        model_dir = models[model_name]
    else:
        model_dir = st.text_input("Model folder", os.environ.get("NE_MODEL_DIR", ""),
                                  help="Folder with config.json and the model weights")
    st.caption(retr_msg)
    st.divider()
    st.caption("DeBERTa-v3-base cross-encoder fine-tuned on FEVER. Input is (claim, evidence), "
               "at most 128 tokens, and only the evidence is truncated.")

verifier = None
if model_dir and os.path.exists(os.path.join(model_dir, "config.json")):
    verifier = get_verifier(model_dir)

# ---------- header ----------
st.title("Neural Evidence Verification")
st.markdown("Checks whether evidence **supports** a claim, **refutes** it, or gives **not enough info**. "
            "CSCE 5218 Deep Learning, final project.")

tab_lab, tab_explore, tab_results = st.tabs(["Robustness Lab", "Evidence Explorer", "Results"])

# ---------- Robustness Lab ----------
with tab_lab:
    inputs, outputs = st.columns([3, 2], gap="large")
    with inputs:
        st.subheader("1. Claim and evidence")
        if retriever is None:
            st.selectbox("Sample claim", [s["claim"] for s in samples.CLAIMS], key="sample", on_change=load_sample)
        st.text_input("Claim", key="claim", on_change=reset_results)
        if retriever is not None:
            st.button("Retrieve evidence from Wikipedia (BM25)", on_click=retrieve, args=(retriever,))
        st.text_area("Evidence", key="evidence", height=110, on_change=reset_results,
                     help='Format: "Page title: sentence". You can edit it.')
        if verifier is None:
            st.warning("No model loaded. Pick a model folder in the sidebar.")
        elif st.button("Verify claim", type="primary", disabled=not (ss.claim.strip() and ss.evidence.strip())):
            ss.result = verifier.predict(ss.claim, ss.evidence)
            ss.result2 = None

        st.subheader("2. Add one unrelated sentence")
        st.caption("The extra sentence says nothing about the claim, so the correct answer should not change.")
        kinds = KINDS if retriever is not None else {"Off-topic sample sentence": "random", "Write my own": "own"}
        kind = KINDS.get(st.radio("Extra sentence", list(kinds), horizontal=True), "random")
        st.button("Pick a sentence", on_click=pick_distractor, args=(kind, retriever))
        st.text_area("Extra sentence (added after the evidence)", key="distractor", height=70,
                     on_change=lambda: ss.update(result2=None))
        if verifier is not None and st.button("Check again with the extra sentence", type="primary",
                                              disabled=not (ss.distractor.strip() and ss.result)):
            ss.result2 = verifier.predict(ss.claim, f"{ss.evidence.strip()} {ss.distractor.strip()}")

    with outputs:
        st.subheader("3. Verdicts")
        verdict_card("Original evidence", ss.result)
        verdict_card("Evidence + extra sentence", ss.result2)
        if ss.result and ss.result2:
            a, b = ss.result["label"], ss.result2["label"]
            if a != b:
                st.error(f"The verdict changed from {a} to {b} after adding one sentence that is not about "
                         "the claim.")
            else:
                st.success(f"The verdict stayed {a}.")
        st.caption("In my controlled test on 4,563 FEVER claims, adding one MNLI-neutral unrelated sentence "
                   "dropped macro-F1 from 0.939 to 0.300, and 84% of predictions became NOT ENOUGH INFO. In "
                   "training, off-topic text only appears in NEI evidence, so the model learned it as an NEI cue.")

# ---------- Evidence Explorer ----------
with tab_explore:
    st.subheader("Evidence for the current claim")
    st.markdown(f"**Claim:** {ss.claim}")
    if ss.ranked:
        rows = [(i + 1, engine.page_title_to_text(p), engine.clean_wiki_text(t), "yes" if i < 2 else "")
                for i, (p, _, t) in enumerate(ss.ranked)]
        df = pd.DataFrame(rows, columns=["Rank", "Wikipedia page", "Sentence", "Used"])
        sents = [engine.as_evidence(p, t) for p, _, t in ss.ranked]
        st.caption("Top 10 sentences from the top 5 BM25 pages. The model sees the top 2 (Used). "
                   "S, R and NEI are the class probabilities when the claim is paired with that sentence alone.")
    else:
        sents = engine.split_sentences(ss.evidence)
        df = pd.DataFrame({"Sentence": sents})
        st.caption("Sentences of the evidence in the Robustness Lab." +
                   ("" if retriever is None else " Press Retrieve there to see BM25 results."))
    if sents and verifier is not None:
        P = verifier.probs(ss.claim, sents)
        df["Verdict on this sentence alone"] = [LABELS[i] for i in P.argmax(1)]
        for j, lab in enumerate(("S", "R", "NEI")):
            df[lab] = [f"{x:.0%}" for x in P[:, j]]
    if sents:
        st.dataframe(df, hide_index=True, width="stretch")
    else:
        st.info("No evidence yet.")

# ---------- Results ----------
with tab_results:
    st.subheader("Final results (from the report)")
    st.caption("Macro-F1 on the FEVER labelled dev set (19,868 claims), mean of 3 seeds unless noted.")
    cols = st.columns(len(R.HEADLINE))
    for c, (name, val, sub) in zip(cols, R.HEADLINE):
        with c, st.container(border=True):
            st.metric(name, val)
            st.caption(sub)

    st.markdown("#### Baselines vs fine-tuned model (E1)")
    st.dataframe(R.E1, hide_index=True, width="stretch")

    a, b = st.columns(2)
    with a:
        st.markdown("#### Does the model use the evidence? (E4)")
        chart = alt.Chart(R.E4).mark_bar(stroke="black").encode(
            x=alt.X("Model:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Evidence:N", sort=EVIDENCE_ORDER),
            y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Evidence:N", sort=EVIDENCE_ORDER,
                            scale=alt.Scale(domain=EVIDENCE_ORDER, range=["#333333", "#8c8c8c", "#d9d9d9"]),
                            legend=alt.Legend(orient="bottom")),
            tooltip=["Model", "Evidence", "Macro-F1"]).properties(height=300)
        st.altair_chart(black_chart(chart), width="stretch")
    with b:
        st.markdown("#### Distractor controls (notebook 07)")
        chart = alt.Chart(R.CONTROLS).mark_bar(color="#555555").encode(
            x=alt.X("Macro-F1:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Condition:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            tooltip=["Condition", "Macro-F1", "REFUTES recall", "Predicted NEI"]).properties(height=300)
        st.altair_chart(black_chart(chart), width="stretch")
    st.dataframe(R.CONTROLS.style.format(precision=3), hide_index=True, width="stretch")
    st.caption("4,563 FEVER dev claims with 3 neutral distractors in every condition; mean of 3 models x 3 samples.")

    st.markdown("#### Robustness and paraphrase augmentation (E6, E7)")
    st.dataframe(R.E6_E7, hide_index=True, width="stretch")
    st.dataframe(R.PARAPHRASE, hide_index=True, width="stretch")

    a, b = st.columns(2)
    with a:
        st.markdown("#### Confusion matrix (main model, seed 42)")
        st.dataframe(R.CONFUSION, width="stretch")
        st.caption("Per-class recall: SUPPORTS 0.968, REFUTES 0.939, NEI 0.978.")
    with b:
        st.markdown("#### Encoder comparison (E2)")
        st.dataframe(R.E2, hide_index=True, width="stretch")

    st.markdown("#### Transfer to scientific claims (E5)")
    st.dataframe(R.E5, hide_index=True, width="stretch")
