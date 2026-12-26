"""Paste a review and compare how an LSTM, a BiLSTM and a GRU read it.

streamlit run app.py
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sentiment.data import LABELS
from sentiment.explain import decide, top_words
from sentiment.model import CELLS, build_model
from sentiment.render import highlight, key, weight_bars
from sentiment.text import MAX_WORDS, find_words

MODELS = Path(__file__).parent / "models"
KINDS = {"Hotel review": "hotel", "Movie review": "movie"}
ICONS = {"positive": "😊", "neutral": "😐", "negative": "🙁"}
EXAMPLES = {
    "hotel": {
        "Happy guest": "Wonderful stay! The staff were friendly, the room was spotless and the "
        "breakfast was excellent. We would definitely come back.",
        "Unhappy guest": "The room was dirty and the air conditioning was broken. The front desk "
        "was rude and nobody helped us. Avoid this hotel.",
        "Mixed": "Great location near the beach, but the room was small and the bathroom was "
        "old. It was okay for one night.",
    },
    "movie": {
        "Loved it": "A beautiful film with superb acting. The story kept me hooked and the ending "
        "was perfect.",
        "Hated it": "What a waste of time. The plot was boring, the dialogue was awful and I "
        "nearly fell asleep.",
        "Fools all three": "The trailer looked amazing and the cast is brilliant, but the movie is not "
        "good at all.",
    },
}

FINDINGS = """
**LSTM, BiLSTM and GRU are nearly tied on both kinds of review.**

- **Movies:** two stacked layers with attention beat a single layer in every run, 90 to 91% against
  89%. The BiLSTM came first by less than half a point, which is too close to call.
- **Hotels:** no model is a clear winner. The averages are about a point apart, and the same model
  moves more than that from one run to the next.
"""
STUDY_NOTE = (
    "Each dot is one training run and each bar is the average: three runs per model on hotels, two on "
    "movies. Macro F1 counts negative, neutral and positive equally. Accuracy alone is misleading for "
    "hotels, because always answering “positive” already gets 74%."
)

st.set_page_config(page_title="LSTM vs BiLSTM vs GRU", page_icon="💬", layout="wide")


@st.cache_resource(show_spinner="Loading the models. The first start can take a minute.")
def load_models(dataset):
    vocabulary = json.loads((MODELS / dataset / "vocabulary.json").read_text())
    empty = np.zeros((len(vocabulary) + 2, 100), dtype="float32")
    models = {}
    for cell in CELLS:
        models[cell] = build_model(cell, "stacked", empty, len(LABELS[dataset]))
        models[cell].load_weights(MODELS / dataset / f"{cell}.weights.h5")
    return vocabulary, models


@st.cache_data(show_spinner="Reading the review...", max_entries=200)
def decide_all(dataset, review):
    vocabulary, models = load_models(dataset)
    return {cell: decide(model, vocabulary, review) for cell, model in models.items()}


def use_example(text):
    st.session_state.review = text


def percent(score):
    if score > 0.995:
        return "over 99%"
    return "under 1%" if score < 0.005 else f"{score:.0%}"


def show_answers(dataset, decisions):
    labels = LABELS[dataset]
    answers = {cell: labels[decision.choice] for cell, decision in decisions.items()}
    if len(set(answers.values())) == 1:
        st.info(f"All three models say **{answers['LSTM']}**.")
    else:
        st.warning(
            "The models disagree: "
            + ", ".join(f"{cell} says **{answer}**" for cell, answer in answers.items())
            + "."
        )
    for column, (cell, decision) in zip(st.columns(3), decisions.items()):
        with column.container(border=True):
            answer = answers[cell]
            st.markdown(f"**{cell}**")
            st.markdown(f"#### {ICONS[answer]} {answer.capitalize()}")
            for label, score in reversed(list(zip(labels, decision.scores))):
                st.progress(float(score), text=f"{label.capitalize()} {percent(score)}")


def show_weights(review, dataset, decisions):
    st.subheader("Which words decided it")
    cell = st.segmented_control(
        "Model", list(decisions), default="LSTM", required=True, label_visibility="collapsed"
    )
    decision = decisions[cell]
    answer = LABELS[dataset][decision.choice]
    st.html(key(answer))
    text, bars = st.columns([3, 2], gap="large")
    with text.container(border=True):
        st.html(highlight(review, decision))
    bars.html(weight_bars(top_words(decision)))
    st.caption(
        f"Each word is taken out in turn to see how far the {cell}'s confidence in {answer} "
        "moves. The percentage is that word's share of all the movement. Common words such as "
        "“the” are skipped because the models never see them."
    )


def try_a_review():
    kind = st.segmented_control(
        "Kind of review", list(KINDS), default="Hotel review", required=True
    )
    dataset = KINDS[kind]
    with st.container(horizontal=True):
        for name, example in EXAMPLES[dataset].items():
            st.button(name, on_click=use_example, args=(example,))
    review = st.text_area(
        "Review", key="review", placeholder="Paste a review here", height=140, max_chars=10_000
    )
    st.button("Check the sentiment", type="primary")
    if not review.strip():
        return
    decisions = decide_all(dataset, review)
    if None in decisions.values():
        st.info("The models don't know any of these words. Try a longer review in English.")
        return
    show_answers(dataset, decisions)
    show_weights(review, dataset, decisions)
    if len(find_words(review)) == MAX_WORDS:
        st.warning(f"The models read only the first {MAX_WORDS} words that count.")


def show_study():
    st.markdown(FINDINGS)
    runs = pd.DataFrame(json.loads((MODELS / "study.json").read_text()))
    for column, (kind, dataset) in zip(st.columns(2, gap="large"), KINDS.items()):
        chosen = runs[runs["dataset"] == dataset]
        with column:
            st.subheader(f"{kind}s")
            st.altair_chart(score_chart(chosen))
            table = chosen.groupby(["Design", "Model"], sort=False)[["Accuracy", "Macro F1"]]
            st.dataframe(table.mean().reset_index().style.format("{:.1%}", ["Accuracy", "Macro F1"]), hide_index=True)
    st.caption(STUDY_NOTE)


def score_chart(runs):
    base = alt.Chart(runs).encode(
        y=alt.Y("Model:N", sort=list(CELLS), title=None),
        x=alt.X("Macro F1:Q", title="Macro F1 on the test reviews", scale=alt.Scale(zero=False, padding=12), axis=alt.Axis(format="%", tickCount=5)),
        color=alt.Color(
            "Design:N",
            sort=["Stacked + attention", "Single layer"],
            scale=alt.Scale(range=["#257de0", "#f47230"]),
            legend=alt.Legend(orient="top", title=None),
        ),
        yOffset=alt.YOffset("Design:N", sort=["Stacked + attention", "Single layer"]),
    )
    dots = base.mark_circle(size=70, opacity=0.55).encode(
        tooltip=["Model", "Design", "Seed", alt.Tooltip("Macro F1", format=".1%"), alt.Tooltip("Accuracy", format=".1%")]
    )
    average = base.mark_tick(thickness=3, size=16).encode(
        x=alt.X("mean(Macro F1):Q", title="Macro F1 on the test reviews")
    )
    return (dots + average).properties(height=240)


st.title("LSTM vs BiLSTM vs GRU")
st.write("Paste a review to see what each model thinks of it, and which words made up its mind.")
review_tab, study_tab = st.tabs(["Try a review", "Study results"])
with review_tab:
    try_a_review()
with study_tab:
    show_study()
