from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
import re

from tools import draft_request, find_company, lookup_company

MODEL = "qwen2.5:3b"  # use "qwen2.5:7b" if you have 16 GB RAM or more

TOOLS = [find_company, draft_request]

SYSTEM = SystemMessage(content=(
    "You are Hawk, an assistant that helps Indian users with requests about their personal data. "
    "Use find_company to look up a company, and draft_request to draft a request email. "
    "Ask for the user's name or details if they are missing; never invent them. "
    "Never claim a request was sent: the user sends it themselves. "
    "If a tool returns an error, fix your input or ask the user."
))


def make_llm():
    from langchain_ollama import ChatOllama
    return ChatOllama(model=MODEL, temperature=0)


def find_numbers(text):
    return {n.replace(" ", "") for n in re.findall(r"\d(?:[\d ]*\d)?", text)}


def find_errors(args_list, messages):
    typed = "\n".join(m.content for m in messages if m.type == "human")
    errors = []
    for args in args_list:
        company = args.get("company_name", "").strip().lower()
        name = args.get("user_name", "").strip().lower()
        details = args.get("details", "").strip()
        if lookup_company(company) is None or company not in typed.lower():
            errors.append("Company is missing or not in our list. Tell the user; do not guess another.")
        if not name or name not in typed.lower():
            errors.append("The user never gave this name. Ask for their name.")
        if not details:
            errors.append(f"details is empty. Copy the user's account information from: {typed}")
        if find_numbers(details) - find_numbers(typed):
            errors.append(f"YOU changed a number. Use exactly these digits: {find_numbers(typed)}")
    return errors

def build_agent(llm):
    llm_with_tools = llm.bind_tools(TOOLS)

    def call_llm(state):
        reply = llm_with_tools.invoke([SYSTEM] + state["messages"])
        return {"messages": [reply]}

    def route_after_llm(state):
        last = state["messages"][-1]
        if not last.tool_calls:
            return END
        if any(c["name"] == "draft_request" for c in last.tool_calls):
            return "approval"
        return "tools"

    def approval(state):
        last = state["messages"][-1]
        calls = [c["args"] for c in last.tool_calls if c["name"] == "draft_request"]
        errors = find_errors(calls, state["messages"])
        if errors:
            replies = [ToolMessage(content="Error: " + " ".join(errors), tool_call_id=c["id"])
                       for c in last.tool_calls]
            if any("Company is missing" in e or "never gave" in e for e in errors):
                question = ("To draft this, I need your name and a company from my list "
                            "(ShopKart, QuickPay or FoodDash). Please give me both.")
                return Command(goto=END, update={"messages": replies + [AIMessage(content=question)]})
            return Command(goto="llm", update={"messages": replies})
        answer = interrupt({"question": "Approve drafting this request?", "args": calls})
        if answer == "yes":
            return Command(goto="tools")
        rejected = [ToolMessage(content="User rejected this draft. Ask what to change.",
                                tool_call_id=c["id"]) for c in last.tool_calls]
        return Command(goto="llm", update={"messages": rejected})

    def after_tools(state):
        last = state["messages"][-1]
        if last.name == "draft_request" and last.content.startswith("Request "):
            return "finish"
        return "llm"

    def finish(state):
        # Fixed text, so the model cannot claim the email was sent
        text = ("Your draft is ready above. Nothing has been sent: "
                "review it, then send it from your own email.")
        return {"messages": [AIMessage(content=text)]}

    graph = StateGraph(MessagesState)
    graph.add_node("llm", call_llm)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("approval", approval, destinations=("tools", "llm", END))
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route_after_llm, ["tools", "approval", END])
    graph.add_node("finish", finish)
    graph.add_conditional_edges("tools", after_tools, ["finish", "llm"])
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=MemorySaver())


def run_chat(agent, thread_id="user-1"):
    config = {"configurable": {"thread_id": thread_id}}
    shown = 0  # number of messages already handled
    while True:
        text = input("\nYou: ").strip()
        if text in ("quit", "exit"):
            break
        if not text:
            continue
        result = agent.invoke({"messages": [("user", text)]}, config)
        while "__interrupt__" in result:
            info = result["__interrupt__"][0].value
            print(f"\n[Approval needed] {info['question']}\n{info['args']}")
            answer = input("Approve? (yes/no): ").strip().lower()
            result = agent.invoke(Command(resume=answer), config)
        # Print the tool's draft directly, so a small model can't alter it
        for message in result["messages"][shown:]:
            if message.type == "tool" and message.name == "draft_request":
                print(f"\n{message.content}")
        shown = len(result["messages"])
        print("\nHawk:", result["messages"][-1].content)


if __name__ == "__main__":
    run_chat(build_agent(make_llm()))