# Hawk (work in progress)

An agent that drafts personal data requests (access, correction, erasure) for Indian users.
**Live demo:** https://hawk312.streamlit.app/

Built with LangGraph. The live app uses the Gemini API (free tier); without an API key it runs on
a local model (qwen2.5:3b on Ollama).

Drafts for any company. ShopKart, QuickPay and FoodDash are made-up demo companies with
example emails; for others you add the grievance email yourself. It only drafts; nothing is sent. Not legal advice.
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

## Act citations and rights questions
- Drafts cite Section 11 (access) or Section 12 (correction, erasure) of the DPDP Act
- Rights questions are answered from a keyword search over the Act
- Penalty questions are answered by code from the Act's Schedule
- `eval_kb.py`: right section in the top 3 for 19/20 questions
- `eval_qa.py`: 8/8 on section and key fact

These question sets were used while building, so they are not unseen tests.
Put the Act PDF at `data/act.pdf`.

## Next
Testing with real users.
