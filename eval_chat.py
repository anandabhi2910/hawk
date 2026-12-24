"""Multi-message checks: an earlier request must not leak into a later one.

Run: python eval_chat.py
"""
import time
import uuid

from agent_v2 import build_agent, make_llm

# (messages, expected draft fields or None, text that must not be in the details)
CHATS = [
    (["I am Alexander, delete my data from Facebook",
      "can you tell me what are the data of me are listed in ShopKart, my name is tommy"],
     ("access", "shopkart", "tommy"), "facebook"),
    (["I am Alexander, delete my data from Facebook", "ShopKart"],
     ("erasure", "shopkart", "alexander"), "facebook"),
    (["delete my data from QuickPay", "Ravi"], ("erasure", "quickpay", "ravi"), None),
    (["I want a copy of my data", "I am Meena, FoodDash"], ("access", "fooddash", "meena"), None),
    (["I am Sam, delete my data", "write me a poem"], None, None),
    (["I am Alexander, delete my data from Facebook"], ("erasure", "facebook", "alexander"), None),
    (["I am Meena, delete my data from a company"], None, None),
    (["Can you delete my data from Unstop, My name is Quantico"], ("erasure", "unstop", "quantico"), None),
    (["name Quantico, Company: Unstop", "delete my data"], ("erasure", "unstop", "quantico"), None),
    (["Can you delete my data from Unstop?", "name Quantico"], ("erasure", "unstop", "quantico"), None),
]

agent = build_agent(make_llm())
passed = 0
for number, (messages, expected, banned) in enumerate(CHATS, 1):
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    try:
        for message in messages:
            result = agent.invoke({"messages": [("user", message)]}, config)
    except Exception as error:
        print(f"{number}. ERROR {type(error).__name__}")
        continue
    got = details = None
    if "__interrupt__" in result:
        args = result["__interrupt__"][0].value["args"][0]
        got = (args["request_type"], args["company_name"].lower(), args["user_name"].lower())
        details = args["details"].lower()
    ok = got == expected and not (banned and details and banned in details)
    passed += ok
    print(f"{number}. {'PASS' if ok else 'FAIL'}  {got}")
    time.sleep(8)  # stay under the free tier's requests-per-minute limit
print(f"\nScore: {passed}/{len(CHATS)}")
