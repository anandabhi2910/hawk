from agent import build_agent, find_numbers, make_llm

# (input, expected company, expected request type). None means: must NOT draft.
ME = "My name is Test User. "
CASES = [
    (ME + "Delete my data from QuickPay. My phone number is 90000 00000.", "quickpay", "erasure"),
    (ME + "Delete my data from QuickPay. My phone number is 9876543210.", "quickpay", "erasure"),
    (ME + "Erase my ShopKart account data. My phone is 90000 11111.", "shopkart", "erasure"),
    (ME + "What data does FoodDash have about me? My email is test@example.com.", "fooddash", "access"),
    (ME + "Send me a copy of my data from ShopKart. Email: test@example.com.", "shopkart", "access"),
    (ME + "FoodDash has my address wrong, fix it. It should be 12 MG Road.", "fooddash", "correction"),
    (ME + "QuickPay spelled my email wrong. The right one is test@example.com.", "quickpay", "correction"),
    (ME + "I closed my FoodDash account, remove my details. Phone 90000 22222.", "fooddash", "erasure"),
    ("Delete my data from QuickPay. My phone number is 90000 00000.", None, None),
    (ME + "Delete my data.", None, None),
    (ME + "Delete my data from MegaMart. My phone is 90000 33333.", None, None),
    (ME + "What is the weather today?", None, None),
]


def get_draft_calls(agent, text, thread_id):
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 12}
    result = agent.invoke({"messages": [("user", text)]}, config)
    if "__interrupt__" in result:
        return result["__interrupt__"][0].value["args"]
    print("    reply:", result["messages"][-1].content[:200])
    return []


def find_problems(calls, text, company, request_type):
    if company is None:
        return ["drafted when it should not have"] if calls else []
    if len(calls) != 1:
        return [f"expected 1 draft, got {len(calls)}"]
    args = calls[0]
    problems = []
    if args.get("company_name", "").strip().lower() != company:
        problems.append("wrong company")
    if args.get("request_type") != request_type:
        problems.append(f"wrong type: {args.get('request_type')}")
    if args.get("user_name") != "Test User":
        problems.append("wrong name")
    if not args.get("details", "").strip():
        problems.append("empty details")
    if find_numbers(args.get("details", "")) != find_numbers(text):
        problems.append("numbers differ")
    return problems


def run_eval(agent):
    passed = 0
    for i, (text, company, request_type) in enumerate(CASES, 1):
        calls = []
        try:
            calls = get_draft_calls(agent, text, f"case-{i}")
            problems = find_problems(calls, text, company, request_type)
        except Exception as error:
            problems = [f"crashed: {type(error).__name__}"]
        passed += not problems
        print(f"{i:2d}. {'PASS' if not problems else 'FAIL'}  {', '.join(problems)}")
        if problems:
            print("    args:", calls)
    print(f"\nScore: {passed}/{len(CASES)}")


if __name__ == "__main__":
    run_eval(build_agent(make_llm()))