"""Labelling page. Run: python -m streamlit run label_outfits.py
Shows each candidate outfit (data/labels/candidates.csv) and saves your answers to
data/labels/labels_<yourname>.csv after every click. Close it any time and resume later."""
import re

import pandas as pd
import streamlit as st

from wardrobe.theme import apply_theme

from wardrobe.config import LABEL_DIR

st.set_page_config(page_title="Label outfits", layout="centered")
apply_theme()
st.title("Label outfits")

cand = LABEL_DIR / "candidates.csv"
if not cand.exists():
    st.error("data/labels/candidates.csv not found. Run: python scripts/make_label_sheets.py")
    st.stop()

name = st.sidebar.text_input("Your name (used in the file name)")
st.sidebar.markdown("**Rule:** choose *Compatible* if you would happily wear these three items "
                    "together on a normal day. Otherwise choose *Not compatible*.")
if not name.strip():
    st.info("Type your name in the sidebar to start.")
    st.stop()

safe = re.sub(r"[^A-Za-z0-9_-]", "_", name.strip())
out = LABEL_DIR / f"labels_{safe}.csv"
df = pd.read_csv(cand, dtype=str).fillna("")
keys = (df.wardrobe + "|" + df.top + "|" + df.bottom + "|" + df.shoes).tolist()

if st.session_state.get("who") != safe:                      # load saved progress for this person
    saved = {}
    if out.exists():
        prev = pd.read_csv(out, dtype=str).fillna("")
        saved = dict(zip(prev.wardrobe + "|" + prev.top + "|" + prev.bottom + "|" + prev.shoes, prev.label))
    st.session_state.who = safe
    st.session_state.labels = {k: v for k, v in saved.items() if v in ("0", "1")}
    todo = [i for i, k in enumerate(keys) if k not in st.session_state.labels]
    st.session_state.i = todo[0] if todo else len(keys)


def save():
    df["label"] = [st.session_state.labels.get(k, "") for k in keys]
    df.to_csv(out, index=False)


def answer(value):
    st.session_state.labels[keys[st.session_state.i]] = value
    save()
    st.session_state.i += 1


i = st.session_state.i
done = len(st.session_state.labels)
st.progress(done / len(keys), text=f"{done} of {len(keys)} labelled")

if i >= len(keys):
    st.success(f"All done. Your labels are saved in {out.name}. Next, run: python scripts/merge_labels.py")
    st.stop()

row = df.iloc[i]
st.image(str(LABEL_DIR / "previews" / row.preview), width="stretch")
st.caption("Left to right: top, bottom, shoes")
c1, c2, c3 = st.columns(3)
c1.button("Not compatible (0)", on_click=answer, args=("0",), width="stretch")
c2.button("Compatible (1)", on_click=answer, args=("1",), type="primary", width="stretch")
if c3.button("Back", width="stretch", disabled=i == 0):
    st.session_state.i = i - 1
    st.rerun()