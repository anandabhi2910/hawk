"""Run the one-call agent on the same 22 cases as the old one."""
import eval as base

first_cases = base.CASES
import eval_unseen  # noqa: E402  (this import replaces base.CASES)

unseen_cases = base.CASES

# The old agent had to refuse unlisted companies. agent_v2 drafts for them.
NOW_DRAFTED = {"MegaMart": "megamart", "BigBazaar Online": "bigbazaar online"}


def updated(cases):
    out = []
    for text, company, kind in cases:
        for written, expected in NOW_DRAFTED.items():
            if written in text:
                company, kind = expected, "erasure"
        out.append((text, company, kind))
    return out


first_cases, unseen_cases = updated(first_cases), updated(unseen_cases)

from agent_v2 import build_agent, make_llm  # noqa: E402

if __name__ == "__main__":
    for title, cases in (("First set", first_cases), ("Second set", unseen_cases)):
        print(f"\n===== {title} =====")
        base.CASES = cases
        agent = build_agent(make_llm())  # fresh memory for each set
        base.run_eval(agent)
