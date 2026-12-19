"""Digital wardrobe (Streamlit). Run: streamlit run app.py"""
import joblib
import streamlit as st

from wardrobe.config import CATEGORIES, MODEL_DIR
from wardrobe.features import FeatureExtractor
from wardrobe.recommend import recommend
from wardrobe.scoring import BaselineScorer
from wardrobe.storage import Wardrobe
from wardrobe.theme import apply_theme

st.set_page_config(page_title="Digital Wardrobe", layout="wide")
apply_theme()
st.title("Digital Wardrobe")

LABELS = {"top": "Top", "bottom": "Bottom", "shoes": "Shoes"}
BACKBONE = "mobilenetv2"


@st.cache_resource(show_spinner="Loading MobileNetV2 backbone...")
def get_extractor(name: str) -> FeatureExtractor:
    return FeatureExtractor(name)


with st.sidebar:
    st.header("Settings")
    wd = Wardrobe(st.text_input("Wardrobe name", "my_wardrobe"))
    st.caption("Feature extractor: **MobileNetV2** (frozen pretrained CNN)")
    mode = st.radio(
        "Scoring method",
        ["Hybrid (visual + colour + category)", "Baseline (category + colour only)"],
    )

if "up_key" not in st.session_state:
    st.session_state.up_key = 0

tab_wardrobe, tab_outfits = st.tabs(["My wardrobe", "Outfit recommendations"])

with tab_wardrobe:
    files = st.file_uploader(
        "Upload clothing images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key=f"up_{st.session_state.up_key}",
    )
    picks = {}
    if files:
        cols = st.columns(5)
        for i, f in enumerate(files):
            with cols[i % 5]:
                st.image(f, width="stretch")
                picks[i] = st.selectbox(
                    "Category",
                    CATEGORIES,
                    index=None,
                    placeholder="Choose a category",
                    format_func=LABELS.get,
                    key=f"cat_{st.session_state.up_key}_{i}",
                )
        if st.button("Add to wardrobe", type="primary"):
            if any(v is None for v in picks.values()):
                st.warning("Choose a category (top, bottom or shoes) for every image.")
            else:
                added, failed = 0, []
                for i, f in enumerate(files):
                    try:
                        wd.add_item(f.getvalue(), picks[i])
                        added += 1
                    except ValueError as e:
                        failed.append(f"{f.name}: {e}")
                for msg in failed:
                    st.error(msg)
                if added:
                    st.session_state.up_key += 1
                    st.rerun()

    items = wd.list_items()
    if not items:
        st.info("Your wardrobe is empty. Upload a few tops, bottoms and shoes to begin.")
    for cat in CATEGORIES:
        group = [i for i in items if i["category"] == cat]
        st.subheader(f"{LABELS[cat]} ({len(group)})")
        cols = st.columns(6)
        for n, it in enumerate(group):
            with cols[n % 6]:
                st.image(it["path"], width="stretch")
                if st.button("Remove", key=f"rm_{it['id']}"):
                    wd.remove_item(it["id"])
                    st.rerun()

with tab_outfits:
    items = wd.list_items()
    counts = {c: sum(i["category"] == c for i in items) for c in CATEGORIES}
    if min(counts.values()) == 0:
        missing = ", ".join(LABELS[c].lower() for c, n in counts.items() if n == 0)
        st.info(f"Add at least one item in each category first. Missing: {missing}.")
    else:
        total = counts["top"] * counts["bottom"] * counts["shoes"]
        st.caption(f"{total} possible outfits from your wardrobe.")
        top_n = st.slider("Outfits to show", 1, 10, 3)
        if st.button("Recommend outfits", type="primary"):
            scorer = BaselineScorer()
            if mode.startswith("Hybrid"):
                path = MODEL_DIR / f"{BACKBONE}_hybrid.joblib"
                if path.exists():
                    scorer = joblib.load(path)
                else:
                    st.warning("No trained model for MobileNetV2 yet (run scripts/run_experiments.py). Using the baseline.")
            with st.spinner("Scoring outfits..."):
                loaded = wd.load_items(get_extractor(BACKBONE))
                results = recommend(loaded, scorer, top_n)
            for rank, r in enumerate(results, 1):
                st.markdown(f"### Outfit {rank}: score {r['score']:.2f}")
                cols = st.columns(3)
                for col, it, cat in zip(cols, r["items"], CATEGORIES):
                    col.image(it["path"], caption=LABELS[cat], width="stretch")
                with st.expander("Why this outfit?"):
                    for line in r["why"]:
                        st.write("- " + line)
                    st.dataframe(
                        [
                            {
                                "Pair": p["pair"],
                                "Pair score": round(p["score"], 3),
                                "Colour harmony": round(p["colour_harmony"], 2),
                                "Visual similarity": round(p["visual_similarity"], 2),
                            }
                            for p in r["pairs"]
                        ],
                        hide_index=True,
                    )
