"""Soft fashion-boutique look: warm neutrals, serif headings.
Colours come from .streamlit/config.toml; this adds the heading font and a few colour details.
The serif font loads from Google Fonts when online and falls back to Georgia offline."""
import streamlit as st

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&display=swap');
h1, h2, h3, h4 {
    font-family: 'Cormorant Garamond', 'Playfair Display', Georgia, 'Times New Roman', serif !important;
    font-weight: 600 !important;
    color: #3B2F2A;
    letter-spacing: 0.01em;
}
h1 { font-size: 3rem !important; }
h2 { font-size: 2.1rem !important; }
h3 { font-size: 1.7rem !important; }
[data-testid="stCaptionContainer"] { color: #7A6A60; }
[data-testid="stSidebar"] { border-right: 1px solid #E5D8C8; }
hr { border-color: #E5D8C8; }
[data-testid="stBaseButton-secondary"] { border-color: #CDB8A5; color: #3B2F2A; }
[data-testid="stBaseButton-secondary"]:hover { border-color: #8F5E47; color: #8F5E47; }
[data-testid="stExpander"] { border-color: #E5D8C8; background: #FFFDF9; }
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
