"""Streamlit demonstration interface; model loading is deferred until a question."""
import os
from urllib.parse import urlparse

import streamlit as st

from src.confidence import format_confidence
from student_data.student_store import authenticate_student, get_student_profile
from src.app_runtime import check_runtime

os.environ.setdefault("HF_HUB_OFFLINE", "1")
st.set_page_config(page_title="Temple RAG Assistant", page_icon="🎓", layout="centered")
st.title("Temple RAG Assistant")
st.caption("Campus information from retrieved Temple University documents")
st.session_state.setdefault("student_id", None)
st.session_state.setdefault("result", None)


def change_session(student_id):
    # Clear the previous question and answer when login changes.
    st.session_state.student_id = student_id
    st.session_state.result = None
    st.session_state.pop("question", None)


with st.sidebar:
    st.header("Student access")
    st.caption("Simulated demonstration accounts only. S001–S010 · Password: 0000")
    if st.session_state.student_id is None:
        st.info("General Q&A · Guest mode")
        with st.form("login", clear_on_submit=True):
            student_id = st.text_input("Student ID")
            password = st.text_input("Password", type="password")
            login = st.form_submit_button("Log in")
        if login:
            try:
                student_id = student_id.strip().upper()
                if authenticate_student(student_id, password):
                    change_session(student_id)
                    st.rerun()
                else:
                    st.error("Invalid student ID or password.")
            except (OSError, ValueError):
                st.error("Student data could not be loaded. Check student_data/students.json.")
    else:
        st.success(f"Logged in as {st.session_state.student_id}")
        if st.button("Log out"):
            change_session(None)
            st.rerun()
        try:
            profile = get_student_profile(st.session_state.student_id)
            st.subheader("Your demonstration profile")
            for field, value in profile.items():
                st.text(f"{field.replace('_', ' ').title()}: {value}")
            st.caption("Missing details are unknown. Include them in your question when relevant.")
        except (OSError, ValueError):
            st.error("Your profile is unavailable. Log out and check the local student data.")
            st.stop()

st.write("Ask a general campus question or log in for personalized answers.")
with st.form("question_form"):
    question = st.text_input("Ask a Question", placeholder="Ask anything about Temple University...", key="question")
    submitted = st.form_submit_button("Ask Assistant")
if submitted:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving sources, generating an answer, and evaluating confidence..."):
            try:
                # Check local data and models before answering.
                check_runtime()
                from src.rag import ask_assistant
                result = ask_assistant(question.strip(), student_id=st.session_state.student_id)
                if result["answer"].strip().lower().startswith("error"):
                    st.error(result["answer"])
                else:
                    st.session_state.result = (question.strip(), result)
            except Exception as error:
                st.error(f"Could not complete the question: {error}")
                st.info("Check Ollama, the cached all-MiniLM-L6-v2 model, and the prepared vector database. See README.md for setup.")

# Show the latest successful answer across page reruns.
if st.session_state.result is not None:
    answered_question, result = st.session_state.result
    st.caption(f"Showing result for: {answered_question}")
    st.subheader("Answer")
    st.write(result["answer"])
    st.subheader("Confidence Evaluation")
    st.text(format_confidence(result["confidence"]))
    st.caption("Confidence measures support in retrieved evidence, not guaranteed correctness.")
    st.subheader("Retrieved Sources")
    st.caption("Retrieved URLs are not verified claim-level citations.")
    links = [url for url in result["sources"] if isinstance(url, str) and urlparse(url).scheme in {"http", "https"} and urlparse(url).netloc]
    for url in dict.fromkeys(links):
        st.link_button(url, url)
    if not links:
        st.info("No source URLs available.")
