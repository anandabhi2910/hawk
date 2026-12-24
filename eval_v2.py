"""Run the one-call agent on the same 22 cases as the old one."""
import eval as base

first_cases = base.CASES
import eval_unseen  # noqa: E402  (this import replaces base.CASES)

unseen_cases = base.CASES

from agent_v2 import build_agent, make_llm  # noqa: E402

if __name__ == "__main__":
    for title, cases in (("First set", first_cases), ("Second set", unseen_cases)):
        print(f"\n===== {title} =====")
        base.CASES = cases
        agent = build_agent(make_llm())  # fresh memory for each set
        base.run_eval(agent)
