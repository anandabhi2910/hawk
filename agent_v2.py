"""One-call design: the model only extracts three fields, code does the rest."""
import os
import re
from pathlib import Path
from typing import Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from kb import load, search
from tools import COMPANIES, add_log, lookup_company, make_draft

MODEL = "qwen2.5:3b"

SECTION_FOR = {"access": 11, "correction": 12, "erasure": 12}  # DPDP Act, 2023
NOT_IN_FORCE = "Note: DPDP data rights commence on 13 May 2027."

# Copied from the Schedule of the Act. The PDF reader scrambles this table.
PENALTIES = """The Act sets a maximum penalty for each kind of breach:
- No reasonable security safeguards against a data breach: up to Rs 250 crore
- Not reporting a data breach to the Board and affected people: up to Rs 200 crore
- Breaking the extra duties about children: up to Rs 200 crore
- Significant Data Fiduciary breaking its extra duties: up to Rs 150 crore
- A person (Data Principal) breaking their own duties: up to Rs 10,000
- Breaking a voluntary undertaking: up to the limit for the original breach
- Any other breach of the Act or Rules: up to Rs 50 crore

The Board decides the amount, after an inquiry, if the breach is significant."""

HELP = """I am Hawk, a demo assistant for your data rights under India's DPDP Act. I can:
- draft a request to access, correct or erase your personal data (ShopKart, QuickPay or FoodDash, all made-up companies)
- answer questions about the Act, such as penalties or withdrawing consent

Try: "I am Asha, delete my data from ShopKart". Nothing is ever sent for you."""

# Greetings and "who are you" style messages, matched against the whole message
ABOUT = re.compile(
    r"(?:(?:hi|hii|hello|hey)\b[\s,!.]*)?"
    r"(?:who are you|what are you|what (?:can|do) you do(?: for me)?|how can you help(?: me)?|"
    r"(?:what|which) services? (?:are you|you are|do you|you) (?:providing|provide|offering|offer)|help)?"
    r"[\s?!.]*")


def is_about_hawk(text):
    text = text.strip().lower()
    return bool(text) and ABOUT.fullmatch(text) is not None


CANNOT_ACT = ("I can't delete or send anything myself. I draft the request and you send it. "
              "This demo only covers ShopKart, QuickPay and FoodDash, which are made-up companies.")


def asks_hawk_to_act(text):
    """"Can you delete my data?" with none of our companies named."""
    text = text.strip().lower()
    return (re.match(r"(?:can|could|will) (?:you|u) (?:delete|erase|remove|send)\b", text) is not None
            and not any(company in text for company in COMPANIES))


ANSWER_PROMPT = """Answer the question in at most 4 simple sentences, using only the
sections of the DPDP Act below. Name the section you used. If they do not contain
the answer, say you could not find it.
Keep every condition, such as death, incapacity, time limits and amounts.

"""

PROMPT = """Extract fields from a message about personal data.
request_type:
- erasure: delete, remove, wipe or stop keeping their data
- access: see, get a copy of, or know what data is held
- correction: data is wrong or misspelled and must be fixed or updated
- question: asks what the law says or what rights people have, without asking you to act
- other: anything else (subscriptions, poems, weather, general questions)
company_name: the company exactly as written, or empty if none is named.
user_name: the person's own name, or empty if they did not give it. Never invent one.

Message:
"""


class Request(BaseModel):
    request_type: Literal["access", "correction", "erasure", "question", "other"]
    company_name: str = Field(description="Company named by the user, or empty")
    user_name: str = Field(description="The user's own name, or empty")


def make_llm():
    """Hosted model when an API key is set, otherwise the local one."""
    if os.environ.get("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        def hosted(name):
            return ChatGoogleGenerativeAI(model=name, temperature=0, thinking_level="minimal",
                                          timeout=30, max_retries=2)

        first = os.environ.get("HAWK_MODEL", "gemini-3.5-flash-lite")
        second = os.environ.get("HAWK_FALLBACK", "gemma-4-26b-a4b-it")
        # if the first model is overloaded or over its limit, try the second
        return hosted(first).with_fallbacks([hosted(second)])
    from langchain_ollama import ChatOllama
    return ChatOllama(model=MODEL, temperature=0, num_ctx=8192)


def current_request_text(messages):
    """The user's words since the last finished draft, so old requests don't leak in."""
    texts = []
    for message in messages:
        if message.type == "tool" or message.additional_kwargs.get("done"):
            texts = []
        elif message.type == "human" and not is_about_hawk(message.content):
            texts.append(message.content)
    return "\n".join(texts)


def check_request(request, typed):
    """Return a question for the user if something is missing, else None."""
    if request.request_type == "other":
        return "I can only draft requests to access, correct or erase your personal data."
    company = request.company_name.strip().lower()
    name = request.user_name.strip().lower()
    unlisted = company and company in typed.lower() and lookup_company(company) is None
    missing = []
    if not name or name not in typed.lower():
        missing.append("your name")
    if lookup_company(company) is None or company not in typed.lower():
        missing.append("a company from my list (ShopKart, QuickPay or FoodDash)")
    if unlisted:
        reply = (f"I don't have {request.company_name.strip()} in my list. This demo only drafts "
                 "for ShopKart, QuickPay and FoodDash, which are made-up companies.")
        if "your name" in missing:
            return reply + " To try it, tell me your name and pick one of them."
        return reply + " To try it, pick one of them."
    if missing:
        return "To draft this, I need " + " and ".join(missing) + "."
    return None


def act_sections():
    path = Path(__file__).parent / "data" / "act.pdf"
    if not path.exists():
        return []
    return [s for s in load(path.parent) if s["source"] == "act"]


def plain_text(reply):
    """Some hosted models return a list of blocks instead of a string."""
    if isinstance(reply.content, str):
        return reply.content
    return "".join(b.get("text", "") for b in reply.content
                   if isinstance(b, dict) and b.get("type") == "text")


def is_general_question(text):
    """A question that names none of our companies is about the law, not a request to draft."""
    text = text.strip().lower()
    return text.endswith("?") and not any(company in text for company in COMPANIES)


def finished(text):
    """A reply that ends this request, so its words are not reused in the next one."""
    return AIMessage(content=text, additional_kwargs={"done": True})


def build_agent(llm, sections=None):
    sections = act_sections() if sections is None else sections
    extractor = llm.with_structured_output(Request)

    def understand(state):
        if is_about_hawk(state["messages"][-1].content):
            return Command(goto=END, update={"messages": [AIMessage(content=HELP)]})
        latest = state["messages"][-1].content
        if asks_hawk_to_act(latest):
            return Command(goto=END, update={"messages": [finished(CANNOT_ACT)]})
        typed = current_request_text(state["messages"])
        if is_general_question(typed):
            return Command(goto="answer")
        request = extractor.invoke(PROMPT + typed)
        if request.request_type == "question":
            return Command(goto="answer")
        named = [company for company in COMPANIES if company in latest.lower()]
        if len(named) == 1:
            request.company_name = named[0]
        question = check_request(request, typed)
        if question:
            reply = finished(question) if request.request_type == "other" else AIMessage(content=question)
            return Command(goto=END, update={"messages": [reply]})
        args = {"company_name": request.company_name.strip(),
                "request_type": request.request_type,
                "user_name": request.user_name.strip(),
                "details": typed}  # the user's own words, so nothing gets altered
        return Command(goto="approval", update={"messages": [
            AIMessage(content="", additional_kwargs={"draft_args": args})]})

    def answer(state):
        asked = current_request_text(state["messages"])
        if re.search(r"\b(penalt\w*|fine|fines)\b", asked.lower()):
            return {"messages": [finished(f"{PENALTIES}\n\nSections searched: 33 of the "
                                          f"DPDP Act, 2023. {NOT_IN_FORCE} Not legal advice.")]}
        if not sections:
            return {"messages": [finished("I can't answer yet: data/act.pdf is missing.")]}
        hits = search(asked, sections)
        context = "\n\n".join(f"Section {h['number']}: {h['text'][:5000]}" for h in hits)
        reply = llm.invoke(ANSWER_PROMPT + context + "\n\nQuestion: " + asked)
        used = ", ".join(str(h["number"]) for h in hits)
        # Code adds the sources and the date, so they are always right
        return {"messages": [finished(f"{plain_text(reply)}\n\nSections searched: {used} of the "
                                      f"DPDP Act, 2023. {NOT_IN_FORCE} Not legal advice.")]}

    def approval(state):
        args = state["messages"][-1].additional_kwargs["draft_args"]
        answer = interrupt({"question": "Approve drafting this request?", "args": [args]})
        if answer == "yes":
            return Command(goto="draft")
        return Command(goto=END, update={"messages": [
            AIMessage(content="Draft cancelled. What should I change?")]})

    def draft(state):
        args = state["messages"][-1].additional_kwargs["draft_args"]
        company = lookup_company(args["company_name"])
        req_id = add_log(args["company_name"].lower(), args["request_type"])
        text = make_draft(company, args["request_type"], args["user_name"], args["details"])
        section = SECTION_FOR[args["request_type"]]
        text = text.replace("Please acknowledge", f"This request refers to Section {section} of the "
                            "Digital Personal Data Protection Act, 2023.\n\nPlease acknowledge")
        note = (f"{NOT_IN_FORCE} "
                "Until then this request is not enforceable under DPDP.")
        return {"messages": [
            ToolMessage(content=f"Request {req_id} drafted (not sent):\n\n{text}\n\n{note}",
                        name="draft_request", tool_call_id=req_id),
            AIMessage(content="Your draft is ready above. Nothing has been sent: "
                              "review it, then send it from your own email.")]}

    graph = StateGraph(MessagesState)
    graph.add_node("understand", understand, destinations=("approval", "answer", END))
    graph.add_node("approval", approval, destinations=("draft", END))
    graph.add_node("draft", draft)
    graph.add_node("answer", answer)
    graph.add_edge("answer", END)
    graph.add_edge(START, "understand")
    graph.add_edge("draft", END)
    return graph.compile(checkpointer=MemorySaver())
