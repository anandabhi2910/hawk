# Hawk (work in progress)

An agent that drafts personal data requests (access, correction, erasure) for Indian users.
Built with LangGraph and a local model (qwen2.5:3b on Ollama).

Demo uses made-up companies. It only drafts; nothing is sent. Not legal advice.
DPDP data rights commence on 13 May 2027.

## How it works
- The LLM picks tools: find a company, draft a request
- Code checks the company, name, details and numbers before drafting
- A human approves every draft

## Run
    pip install -r requirements.txt
    ollama pull qwen2.5:3b
    streamlit run app.py

## Evaluation
`python eval.py`: 12 cases, improved from 6/12 to 10/12 after adding code checks.
These cases were used for tuning; `eval_unseen.py` holds 10 separate ones.

## Next
Knowledge base over the Act and Rules (`kb.py`), not yet connected to the agent.
