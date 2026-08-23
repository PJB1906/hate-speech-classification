import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "results/distilbert_model"

st.set_page_config(page_title="Text Classifier", layout="centered")

st.markdown(
    """
    <style>
    body, .stApp { background-color: #111417; color: #e6e6e6; }
    .block-container { max-width: 640px; padding-top: 4rem; }
    h1 { font-family: 'Courier New', monospace; font-size: 1.4rem; font-weight: 600;
         letter-spacing: 0.05em; text-transform: uppercase; color: #e6e6e6;
         border-bottom: 1px solid #333; padding-bottom: 0.8rem; margin-bottom: 1.5rem; }
    .stTextArea textarea { background-color: #1a1d21; color: #e6e6e6; border: 1px solid #333;
        border-radius: 2px; font-family: 'Courier New', monospace; font-size: 0.95rem; }
    .stButton button { background-color: #1a1d21; color: #e6e6e6; border: 1px solid #444;
        border-radius: 2px; font-family: 'Courier New', monospace; text-transform: uppercase;
        letter-spacing: 0.05em; font-size: 0.8rem; }
    .stButton button:hover { border-color: #888; color: #fff; }
    .stButton button[kind="primary"] { background-color: #3a3f45; border-color: #666; }
    .result-label { font-family: 'Courier New', monospace; font-size: 1.1rem;
        letter-spacing: 0.03em; margin: 1.5rem 0 1rem 0; padding: 0.6rem 0.9rem;
        background-color: #1a1d21; border-left: 3px solid #888; }
    .score-row { font-family: 'Courier New', monospace; font-size: 0.8rem; color: #aaa;
        display: flex; justify-content: space-between; margin-top: 0.6rem; }
    .stProgress > div > div { background-color: #6b7178; }
    div[data-testid="stExpander"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "text_input" not in st.session_state:
    st.session_state.text_input = ""


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model


def predict(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1)[0]
    id2label = model.config.id2label
    scores = {id2label[i].replace("_", " "): float(probs[i]) for i in range(len(probs))}
    pred_label = max(scores, key=scores.get)
    return pred_label, scores


st.markdown("<h1>Text Classifier</h1>", unsafe_allow_html=True)

st.text_area("input", key="text_input", height=110, label_visibility="collapsed",
             placeholder="enter text")

c1, c2 = st.columns([1, 1])
run = c1.button("classify", type="primary", use_container_width=True)
clear = c2.button("clear", use_container_width=True)

if clear:
    st.session_state.text_input = ""
    st.rerun()

if run and st.session_state.text_input.strip():
    tokenizer, model = load_model()
    pred_label, scores = predict(st.session_state.text_input, tokenizer, model)

    st.markdown(f'<div class="result-label">{pred_label}</div>', unsafe_allow_html=True)

    for label, score in sorted(scores.items(), key=lambda x: -x[1]):
        st.markdown(f'<div class="score-row"><span>{label}</span><span>{score:.0%}</span></div>',
                    unsafe_allow_html=True)
        st.progress(score)
elif run:
    st.caption("enter text first")
