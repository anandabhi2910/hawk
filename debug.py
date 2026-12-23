"""Print every message for chosen eval cases. Usage: python debug.py 4 7"""
import sys

from agent import build_agent, make_llm
from eval import CASES


def show_case(agent, number):
    text = CASES[number - 1][0]
    config = {"configurable": {"thread_id": f"debug-{number}"}, "recursion_limit": 12}
    result = agent.invoke({"messages": [("user", text)]}, config)
    print(f"\n===== case {number} =====")
    for message in result["messages"]:
        print(f"[{message.type}] {message.content}")
        for call in getattr(message, "tool_calls", []):
            print(f"    CALL {call['name']} {call['args']}")
    if "__interrupt__" in result:
        print("[waiting for approval]", result["__interrupt__"][0].value["args"])


if __name__ == "__main__":
    agent = build_agent(make_llm())
    for number in [int(a) for a in sys.argv[1:]] or [4, 7]:
        show_case(agent, number)
