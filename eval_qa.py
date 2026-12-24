"""Rights questions: is each routed to an answer, with the right section and key fact?
Read the printed answers too; this cannot check that they are correct."""
from agent_v2 import build_agent, make_llm

# (question, section that must be searched, a fact the answer must contain)
QUESTIONS = [
    ("Can I ask a company to delete my data?", 12, "eras"),
    ("What rights do I have to see the data a company holds about me?", 11, "summary"),
    ("What can I do if my personal data is wrong?", 12, "correct"),
    ("How can I complain to a company about my data?", 13, "grievance"),
    ("Can someone else use my rights if I die?", 14, "death"),
    ("How do I withdraw my consent?", 6, "any time"),
    ("Is parental consent needed for a child's data?", 9, "verifiable consent"),
    ("What is the penalty if a company breaks this law?", 33, "250 crore"),
]

if __name__ == "__main__":
    agent = build_agent(make_llm())
    passed = 0
    for i, (question, section, fact) in enumerate(QUESTIONS, 1):
        config = {"configurable": {"thread_id": f"qa-{i}"}}
        reply = agent.invoke({"messages": [("user", question)]}, config)["messages"][-1].content
        searched = reply.split("Sections searched: ")[-1].split(" of the")[0].split(", ")
        ok = str(section) in searched and fact in reply.split("Sections searched")[0].lower()
        passed += ok
        print(f"\n{i}. {'PASS' if ok else 'FAIL'}  {question}\n{reply}")
    print(f"\nScore: {passed}/{len(QUESTIONS)}")
