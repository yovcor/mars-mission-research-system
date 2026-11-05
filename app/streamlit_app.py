import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="Mars Mission Research Assistant", page_icon="🚀", layout="wide")
st.title("Mars Mission Research Assistant")
st.caption("Answers are grounded in NASA technical reports. Check the cited source passages.")

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input(
        "API URL",
        value=os.getenv("RAG_API_URL", "http://127.0.0.1:8000"),
        help="Base URL of the FastAPI service.",
    ).rstrip("/")
    k = st.slider("Passages to retrieve", min_value=1, max_value=10, value=4)

with st.form("question_form"):
    question = st.text_area(
        "Ask a question about human Mars missions",
        placeholder="For example: What propulsion options are considered for crewed Mars missions?",
        max_chars=2000,
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted:
    st.session_state.pop("answer_result", None)
    if not question.strip():
        st.error("Enter a question before submitting.")
    else:
        try:
            response = requests.post(
                f"{api_url}/ask",
                json={"question": question.strip(), "k": k},
                timeout=(5, 900),
            )
            response.raise_for_status()
            st.session_state["answer_result"] = response.json()
        except requests.RequestException as exc:
            st.error(f"Could not get an answer from the API: {exc}")

result = st.session_state.get("answer_result")
if result:
    st.subheader("Answer")
    if result["declined_by_gate"]:
        st.info(result["answer"])
    else:
        st.markdown(result["answer"])

    latency = result["latency_seconds"]
    st.caption(
        f"Dense similarity: {result['gate_similarity']:.3f} · "
        f"Retrieval: {latency['retrieve']:.2f}s · "
        f"Generation: {latency['generate']:.2f}s"
    )

    if result["citations"]:
        st.subheader("Citations")
        for citation in result["citations"]:
            pages = (
                f"p. {citation['page_start']}"
                if citation["page_start"] == citation["page_end"]
                else f"pp. {citation['page_start']}-{citation['page_end']}"
            )
            st.markdown(
                f"[{citation['number']}] **{citation['title']}** "
                f"({citation['year']}), {pages} · `{citation['doc_id']}`"
            )
            if citation["url"]:
                st.link_button(f"Open source [{citation['number']}]", citation["url"])

    st.subheader("Retrieved source passages")
    for passage in result["source_passages"]:
        pages = (
            f"p. {passage['page_start']}"
            if passage["page_start"] == passage["page_end"]
            else f"pp. {passage['page_start']}-{passage['page_end']}"
        )
        cited_label = " · cited" if passage["cited"] else ""
        with st.expander(
            f"[{passage['number']}] {passage['title']} "
            f"({passage['year']}), {pages}{cited_label}"
        ):
            st.caption(f"Report ID: {passage['doc_id']}")
            st.text(passage["text"])
            if passage["url"]:
                st.link_button(f"Open source [{passage['number']}]", passage["url"])
