"""Web UI. Run: streamlit run app.py"""
import os
import uuid

import streamlit as st
from langgraph.types import Command

from agent_v2 import build_agent, make_llm

st.set_page_config(page_title="Hawk")
st.title("Hawk")

MAX_MESSAGES = 15  # protects the free API limit

try:  # on Streamlit Cloud the key is stored in the app's secrets
    os.environ.setdefault("GOOGLE_API_KEY", st.secrets["GOOGLE_API_KEY"])
except Exception:
    pass  # no key: use the local model
if os.environ.get("GOOGLE_API_KEY"):
    model_note = ("Messages are sent to Google's Gemini API (free tier). Google may use them to "
                  "improve its products, and human reviewers may read them.")
else:
    model_note = "Messages are processed by a model on this computer."
st.caption("Drafts a data request to any company. Drafts only, nothing is sent. Not legal advice.")
st.warning(model_note + " Do not enter real personal data: use a made-up name "
           "and change it after copying the draft.")

if "agent" not in st.session_state:
    st.session_state.agent = build_agent(make_llm())
    st.session_state.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    st.session_state.result = None

agent, config = st.session_state.agent, st.session_state.config


def run(payload):
    with st.spinner("Thinking..."):
        try:
            st.session_state.result = agent.invoke(payload, config)
        except Exception as error:
            st.error("The free AI service is busy or has hit its limit. Wait a minute, then send "
                     f"your message again. ({type(error).__name__})")
            st.stop()
    st.rerun()


result = st.session_state.result
messages = result["messages"] if result else []
for message in messages:
    if message.type == "human":
        st.chat_message("user").write(message.content)
    elif message.type == "tool" and message.name == "draft_request":
        st.code(message.content, language=None, wrap_lines=True)
    elif message.type == "ai" and message.content and not message.tool_calls:
        st.chat_message("assistant").write(message.content)

waiting = bool(result and "__interrupt__" in result)
if waiting:
    st.warning("Approve drafting this request?")
    for args in result["__interrupt__"][0].value["args"]:
        st.json(args)
    yes, no = st.columns(2)
    if yes.button("Approve", type="primary"):
        run(Command(resume="yes"))
    if no.button("Reject"):
        run(Command(resume="no"))

limit_reached = sum(m.type == "human" for m in messages) >= MAX_MESSAGES
if limit_reached:
    st.info("Message limit reached for this demo session.")
text = st.chat_input("Describe your data request", disabled=waiting or limit_reached)
if text:
    run({"messages": [("user", text)]})
