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
from tools import COMPANIES, add_log, company_for, lookup_company, make_draft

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
- draft a request to any company to access, correct or erase your personal data
- answer questions about the Act, such as penalties or withdrawing consent

Try: "I am Asha, delete my data from ShopKart" (a made-up demo company). Nothing is ever sent for you."""

# Greetings and "who are you" style messages, matched against the whole message
ABOUT = re.compile(
    r"(?:(?:hi|hii|hello|hey)\b[\s,!.]*)?"
    r"(?:who are you|what are you|what (?:can|do) you do(?: for me)?|how can you help(?: me)?|"
    r"(?:what|which) services? (?:are you|you are|do you|you) (?:providing|provide|offering|offer)|help)?"
    r"[\s?!.]*")


def is_about_hawk(text):
    text = text.strip().lower()
    return bool(text) and ABOUT.fullmatch(text) is not None


# "Can you delete / draft ...?" is a polite request, not a question about the law
POLITE = re.compile(r"(?:can|could|will) (?:you|u) (?:please )?(delete|erase|remove|send|draft|write|make)\b")


def polite_request(text):
    """Return the verb of a "can you ...?" request, or None."""
    match = POLITE.match(text.strip().lower())
    return match.group(1) if match else None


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


class State(MessagesState):
    pending: dict  # the unfinished request: type, name, company, details


# Words the model may return as a "company" that name nobody
NOT_A_NAME = re.compile(r"(?:(?:a|an|the|any|this|that|my|some|your) )*"
                        r"(?:company|companies|app|website|site|service|them|it|they)?")


def stated(value, text):
    """Keep an extracted value only if the user really typed it."""
    value = value.strip()
    return value if value and value.lower() in text.lower() else ""


# "name Asha", "my name is Asha", "Name: Asha" at the start or after punctuation,
# so "company name is ..." is not read as the user's name
SAYS_NAME = re.compile(r"(?:^|[,.;\n]\s*)(?i:(?:my )?name(?: is)?)(?:\s*[:=-]\s*|\s+)"
                       r"([A-Za-z']+(?: [A-Z][A-Za-z']+)?)")
NOT_NAMES = {"is", "wrong", "misspelled", "spelled", "spelt", "incorrect", "not", "and"}


def said_name(text):
    """Read the name straight from the message, for when the model misses it."""
    match = SAYS_NAME.search(text.strip())
    if not match or match.group(1).split()[0].lower() in NOT_NAMES:
        return ""
    return match.group(1)


def merge(pending, request, latest):
    """Combine the newest message with the unfinished request.

    Returns the updated request, or None if the message adds nothing to draft.
    """
    named = [company for company in COMPANIES if company in latest.lower()]
    company = named[0] if len(named) == 1 else stated(request.company_name, latest)
    if NOT_A_NAME.fullmatch(company.lower()):
        company = ""
    name = stated(request.user_name, latest) or said_name(latest)
    short = len(latest.split()) <= 3  # "ShopKart" or "Ravi" only fills a gap

    if request.request_type in SECTION_FOR and not (pending.get("type") and short):
        # A new request: its type and words replace the old ones
        return {"type": request.request_type, "details": latest,
                "name": name or pending.get("name", ""),
                "company": company or pending.get("company", "")}
    if not (name or company):
        return None
    if not pending:
        if len(latest.split()) > 8:  # a long unrelated message, not just "name X, company Y"
            return None
        return {"type": "", "details": "", "name": name, "company": company}
    old = pending["company"]
    details = pending["details"]
    if company and old and company.lower() != old.lower() and old.lower() in details.lower():
        # don't send one company a request that talks about another
        details = f"Request for {pending['type']} of my personal data."
    return {**pending, "details": details, "name": name or pending["name"],
            "company": company or old}


def check_request(pending):
    """Return a question for the user if something is missing, else None."""
    missing = []
    if not pending["name"]:
        missing.append("your name")
    if not pending["company"]:
        missing.append("the company's name")
    if missing:
        return "To draft this, I need " + " and ".join(missing) + "."
    if not pending["type"]:
        return "Should I ask to see your data, correct it, or delete it?"
    return None


# Signs that a sentence identifies the account: a number, an email or an account name
IDENTIFIES = re.compile(r"\d|@|\b(?:username|user id|customer id|account id|registered|login)\b", re.I)


def useful_details(text, request_type):
    """The part of the user's words worth putting in the email, unchanged, or empty."""
    if text.startswith("Request for "):
        return ""  # our own filler, it repeats the first line of the email
    if request_type == "correction":
        return text  # the company needs to know what to correct
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    return " ".join(s.strip() for s in sentences if IDENTIFIES.search(s))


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


def build_agent(llm, sections=None):
    sections = act_sections() if sections is None else sections
    extractor = llm.with_structured_output(Request)

    def understand(state):
        latest = state["messages"][-1].content
        pending = state.get("pending") or {}

        def reply(message, **update):
            return Command(goto=END, update={"messages": [AIMessage(content=message)], **update})

        if is_about_hawk(latest):
            return reply(HELP)
        verb = polite_request(latest)
        if not verb and is_general_question(latest):
            return Command(goto="answer")
        request = extractor.invoke(PROMPT + latest)
        if verb in ("delete", "erase", "remove"):
            request.request_type = "erasure"
        if request.request_type == "question":
            return Command(goto="answer")
        updated = merge(pending, request, latest)
        if updated is None:
            message = "I can only draft requests to access, correct or erase your personal data."
            if pending:
                message += " " + (check_request(pending) or "")
            return reply(message.strip())
        question = check_request(updated)
        if question:
            return reply(question, pending=updated)
        args = {"company_name": updated["company"],
                "request_type": updated["type"],
                "user_name": updated["name"],
                "details": updated["details"]}  # the user's own words, so nothing gets altered
        return Command(goto="approval", update={"pending": updated, "messages": [
            AIMessage(content="", additional_kwargs={"draft_args": args})]})

    def answer(state):
        asked = state["messages"][-1].content
        if re.search(r"\b(penalt\w*|fine|fines)\b", asked.lower()):
            return {"messages": [AIMessage(content=f"{PENALTIES}\n\nSections searched: 33 of the "
                                          f"DPDP Act, 2023. {NOT_IN_FORCE} Not legal advice.")]}
        if not sections:
            return {"messages": [AIMessage(content="I can't answer yet: data/act.pdf is missing.")]}
        hits = search(asked, sections)
        context = "\n\n".join(f"Section {h['number']}: {h['text'][:5000]}" for h in hits)
        reply = llm.invoke(ANSWER_PROMPT + context + "\n\nQuestion: " + asked)
        used = ", ".join(str(h["number"]) for h in hits)
        # Code adds the sources and the date, so they are always right
        return {"messages": [AIMessage(content=f"{plain_text(reply)}\n\nSections searched: {used} of the "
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
        company = company_for(args["company_name"])
        req_id = add_log(args["company_name"].lower(), args["request_type"])
        text = make_draft(company, args["request_type"], args["user_name"],
                          useful_details(args["details"], args["request_type"]))
        section = SECTION_FOR[args["request_type"]]
        text = text.replace("Please acknowledge", f"This request refers to Section {section} of the "
                            "Digital Personal Data Protection Act, 2023.\n\nPlease acknowledge")
        note = (f"{NOT_IN_FORCE} "
                "Until then this request is not enforceable under DPDP.")
        if lookup_company(args["company_name"]) is None:
            note += " Add the company's grievance email (see its privacy policy) before sending."
        return {"pending": {}, "messages": [
            ToolMessage(content=f"Request {req_id} drafted (not sent):\n\n{text}\n\n{note}",
                        name="draft_request", tool_call_id=req_id),
            AIMessage(content="Your draft is ready above. Nothing has been sent: "
                              "review it, then send it from your own email.")]}

    graph = StateGraph(State)
    graph.add_node("understand", understand, destinations=("approval", "answer", END))
    graph.add_node("approval", approval, destinations=("draft", END))
    graph.add_node("draft", draft)
    graph.add_node("answer", answer)
    graph.add_edge("answer", END)
    graph.add_edge(START, "understand")
    graph.add_edge("draft", END)
    return graph.compile(checkpointer=MemorySaver())
