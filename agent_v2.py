"""One-call design: the model only extracts three fields, code does the rest."""
from typing import Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from tools import REQUEST_TYPES, add_log, lookup_company, make_draft

MODEL = "qwen2.5:3b"

PROMPT = """Extract fields from a message about personal data.
request_type:
- erasure: delete, remove, wipe or stop keeping their data
- access: see, get a copy of, or know what data is held
- correction: data is wrong and must be fixed or updated
- other: anything else (subscriptions, poems, weather, general questions)
company_name: the company exactly as written, or empty if none is named.
user_name: the person's own name, or empty if they did not give it. Never invent one.

Message:
"""


class Request(BaseModel):
    request_type: Literal["access", "correction", "erasure", "other"]
    company_name: str = Field(description="Company named by the user, or empty")
    user_name: str = Field(description="The user's own name, or empty")


def make_llm():
    from langchain_ollama import ChatOllama
    return ChatOllama(model=MODEL, temperature=0)


def current_request_text(messages):
    """The user's words since the last finished draft, so old requests don't leak in."""
    texts = []
    for message in messages:
        if message.type == "tool":
            texts = []
        elif message.type == "human":
            texts.append(message.content)
    return "\n".join(texts)


def check_request(request, typed):
    """Return a question for the user if something is missing, else None."""
    if request.request_type == "other":
        return "I can only draft requests to access, correct or erase your personal data."
    company = request.company_name.strip().lower()
    name = request.user_name.strip().lower()
    missing = []
    if not name or name not in typed.lower():
        missing.append("your name")
    if lookup_company(company) is None or company not in typed.lower():
        missing.append("a company from my list (ShopKart, QuickPay or FoodDash)")
    if missing:
        return "To draft this, I need " + " and ".join(missing) + "."
    return None


def build_agent(llm):
    extractor = llm.with_structured_output(Request)

    def understand(state):
        typed = current_request_text(state["messages"])
        request = extractor.invoke(PROMPT + typed)
        question = check_request(request, typed)
        if question:
            return Command(goto=END, update={"messages": [AIMessage(content=question)]})
        args = {"company_name": request.company_name.strip(),
                "request_type": request.request_type,
                "user_name": request.user_name.strip(),
                "details": typed}  # the user's own words, so nothing gets altered
        return Command(goto="approval", update={"messages": [
            AIMessage(content="", additional_kwargs={"draft_args": args})]})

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
        note = ("Note: DPDP data rights commence on 13 May 2027. "
                "Until then this request is not enforceable under DPDP.")
        return {"messages": [
            ToolMessage(content=f"Request {req_id} drafted (not sent):\n\n{text}\n\n{note}",
                        name="draft_request", tool_call_id=req_id),
            AIMessage(content="Your draft is ready above. Nothing has been sent: "
                              "review it, then send it from your own email.")]}

    graph = StateGraph(MessagesState)
    graph.add_node("understand", understand, destinations=("approval", END))
    graph.add_node("approval", approval, destinations=("draft", END))
    graph.add_node("draft", draft)
    graph.add_edge(START, "understand")
    graph.add_edge("draft", END)
    return graph.compile(checkpointer=MemorySaver())
