import csv
import os
import re
from datetime import datetime
import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Legal Clause Analyzer", page_icon="", layout="centered")

MODEL_DIR = "nimra39/legal-clause-classifier-model"
FEEDBACK_FILE = "feedback_log.csv"

# Plain-English explanations & risk levels for each clause category
CLAUSE_INFO = {
    "Arbitration": {
        "risk": "🔴 High Risk (Waiver of Court Rights)",
        "meaning": "You waive your right to sue the company in court or join a class-action lawsuit; disputes must be settled privately through an arbitrator."
    },
    "Termination": {
        "risk": "🟠 Medium-High Risk (Account / Contract Cancellation)",
        "meaning": "Defines how and when either party can end the agreement or shut down your access, sometimes immediately or with short notice."
    },
    "Indemnifications": {
        "risk": "🔴 High Risk (Financial Liability Shift)",
        "meaning": "Shifts legal and financial responsibility onto one party—meaning you may have to pay their legal fees or damages if a claim arises."
    },
    "Warranties": {
        "risk": "🟠 Medium-High Risk (Disclaimer of Guarantees)",
        "meaning": "States what is guaranteed (or explicitly 'AS IS'), limiting your ability to claim refunds or damages if the product/service fails."
    },
    "Confidentiality": {
        "risk": "🟡 Standard Protection (Non-Disclosure)",
        "meaning": "Requires parties to keep shared non-public information, trade secrets, or private data strictly secret."
    },
    "Governing Laws": {
        "risk": "🟢 Standard Clause (Jurisdiction)",
        "meaning": "Specifies which state or country's laws will be used to interpret the contract if a legal dispute happens."
    }
}

SAMPLE_CLAUSES = {
    "Arbitration": "This Agreement is governed by New York law, and any dispute that cannot be resolved amicably shall be referred to binding private mediation in Manhattan.",
    "Termination": "The Company reserves the right to suspend or terminate your account and access to the Service at any time, with or without cause or prior notice.",
    "Warranties": "Neither party makes any promise regarding uninterrupted uptime, and either party may close the account immediately if service levels are violated.",
    "Indemnifications": "You agree to indemnify, defend, and hold harmless the Company and its affiliates from and against any and all claims, liabilities, damages, losses, and legal expenses.",
    "Confidentiality": "Neither party shall disclose, publish, or disseminate any proprietary technical data, pricing models, or non-public customer records received from the other party during the term of this engagement and for three (3) years thereafter.",
    "Governing Laws": "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware, without regard to its conflict of law principles."
}


def clean_legal_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


@st.cache_resource
def load_classifier():
    return pipeline(
        "text-classification",
        model=MODEL_DIR,
        tokenizer=MODEL_DIR,
        top_k=None
    )


st.title("AI Legal Clause Classifier & Risk Analyzer")
st.caption("Powered by Fine-Tuned Legal Transformer  • Classifies contract clauses and translates legal jargon into plain English.")

with st.spinner("Loading fine-tuned legal model from Hugging Face Hub..."):
    classifier = load_classifier()

# Quick-fill buttons for smooth live class demo
st.markdown("**Quick Demo Presets (Click to load a sample clause):**")
cols = st.columns(3)
if "clause_text" not in st.session_state:
    st.session_state["clause_text"] = SAMPLE_CLAUSES["Arbitration"]

for idx, (label_name, sample_text) in enumerate(SAMPLE_CLAUSES.items()):
    if cols[idx % 3].button(label_name, use_container_width=True):
        st.session_state["clause_text"] = sample_text

clause_input = st.text_area(
    "Contract Clause Text:",
    value=st.session_state["clause_text"],
    height=140
)

if st.button("Analyze Clause", type="primary", use_container_width=True):
    cleaned = clean_legal_text(clause_input)
    if len(cleaned) < 10:
        st.warning("Please enter a valid legal clause (at least 10 characters).")
    else:
        scores = classifier(cleaned)[0]
        top_pred = scores[0]

        st.session_state["last_clause"] = cleaned
        st.session_state["last_pred"] = top_pred["label"]
        st.session_state["last_conf"] = top_pred["score"]
        st.session_state["all_scores"] = scores

if "last_pred" in st.session_state:
    pred_label = st.session_state["last_pred"]
    pred_conf = st.session_state["last_conf"]
    info = CLAUSE_INFO.get(pred_label, {
        "risk": "ℹ️ Legal Provision",
        "meaning": "Standard contractual provision identified by the transformer model."
    })

    st.divider()
    st.subheader(f"Result: {pred_label} ({pred_conf:.1%} confidence)")
    st.markdown(f"**Risk Assessment:** {info['risk']}")
    st.info(f"**Plain-English Meaning:** {info['meaning']}")

    with st.expander("View Probability Breakdown Across All Categories"):
        for item in st.session_state["all_scores"]:
            st.write(f"**{item['label']}**: {item['score']:.2%}")
            st.progress(float(item["score"]))

    with st.expander("Flag Incorrect Prediction (Feedback Loop)"):
        labels = [item["label"] for item in st.session_state["all_scores"]]
        correct_label = st.selectbox(
            "Select actual category:",
            options=labels,
            index=labels.index(pred_label)
        )
        if st.button("Submit Feedback"):
            file_exists = os.path.isfile(FEEDBACK_FILE)
            with open(FEEDBACK_FILE, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["timestamp", "clause", "predicted_label", "actual_label"])
                writer.writerow([
                    datetime.now().isoformat(),
                    st.session_state["last_clause"],
                    pred_label,
                    correct_label
                ])
            st.success("Correction logged to `feedback_log.csv`.")