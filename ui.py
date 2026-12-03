import streamlit as st
import requests

st.set_page_config(
    page_title="Compliance Assistant",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Clean, minimal ChatGPT-style layout with zero clutter
st.markdown("""
<style>
    #MainMenu, footer, header, [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }
    .block-container {
        max-width: 720px;
        padding-top: 3rem;
        padding-bottom: 5rem;
    }
    .welcome-title {
        text-align: center;
        font-size: 1.8rem;
        font-weight: 600;
        margin-top: 4rem;
        margin-bottom: 0.4rem;
    }
    .welcome-sub {
        text-align: center;
        font-size: 0.95rem;
        opacity: 0.65;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Minimal welcome header when chat is empty
if not st.session_state.messages:
    st.markdown('<div class="welcome-title">How can I help you today?</div>', unsafe_allow_html=True)
    st.markdown('<div class="welcome-sub">Ask anything about KYC or digital payment guidelines.</div>', unsafe_allow_html=True)

# Render clean chat messages only (no source boxes or references)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input at the bottom
prompt = st.chat_input("Message Compliance Assistant...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner(""):
            try:
                res = requests.post(
                    "http://127.0.0.1:8000/ask",
                    json={"question": prompt},
                    timeout=30
                )
                res.raise_for_status()
                answer = res.json()["answer"]
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception:
                st.error("Backend is not running. Start it with: uvicorn api:app --reload")