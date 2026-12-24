# Hawk (work in progress)

An agent that drafts personal data requests (access, correction, erasure) for Indian users.
Built with LangGraph and a local model (qwen2.5:3b on Ollama).

Demo uses made-up companies. It only drafts; nothing is sent. Not legal advice.
DPDP data rights commence on 13 May 2027.

## How it works
- One model call extracts the request type, company and name
- Code checks them, keeps the user's own words as details, and builds the draft
- A human approves every draft; nothing is sent

## Run
    pip install -r requirements.txt
    ollama pull qwen2.5:3b
    streamlit run app.py

## Evaluation
| Design | First set (12) | Second set (10) |
|---|---|---|
| Tool-calling agent with code checks (`agent.py`) | 10/12 | 7/10 |
| One-call extraction (`agent_v2.py`) | 11/12 | 10/10 |

Both sets have now been used for design decisions, so neither is unseen for the
new design. Its details and numbers are copied by code, so those checks pass by construction.

## Next
Knowledge base over the Act and Rules (`kb.py`), not yet connected to the agent.
