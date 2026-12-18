import re
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL = "himanshu-57/fake-news-bert"

@st.cache_resource
def load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    return tok, model

def clean(t):
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"\(Reuters\)\s*-?\s*", "", t, flags=re.I)
    t = re.sub(r"(Thomson\s+)?Reuters", "", t, flags=re.I)
    t = re.sub(r"featured image|getty images?|pic\.twitter\.com/?\S*|(image|photo|video)s? (via|by|credit)[^.]{0,60}", "", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip()

st.title("Fake News Detector (BERT)")
st.caption("Trained on the ISOT dataset. It judges writing patterns and does not check facts.")

body = st.text_area("Article text", height=250)

if st.button("Analyse"):
    text = clean(body)
    if len(text) <= 50:
        st.warning("Please enter more text.")
        st.stop()
    tok, model = load()
    inputs = tok(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        probs = model(**inputs).logits.softmax(dim=1)[0]
    label = "Likely real" if probs[1] > probs[0] else "Likely fake"
    st.subheader(label)
    st.write(f"Model confidence: {probs.max().item():.1%}")