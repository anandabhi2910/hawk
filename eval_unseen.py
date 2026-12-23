"""10 new cases. Run without changing the agent first, and record the score."""
import eval as base
from agent import build_agent, make_llm

ME = "My name is Test User. "
base.CASES = [
    (ME + "Please wipe everything FoodDash has on me. Mobile: 90000 44444.", "fooddash", "erasure"),
    (ME + "I want to know what information ShopKart stores about me. Phone 90000 55555.", "shopkart", "access"),
    (ME + "My date of birth is wrong in QuickPay. Please get it fixed. Phone 90000 66666.", "quickpay", "correction"),
    ("Hi, I am Test User. quickpay should delete my data. my number is 9000077777", "quickpay", "erasure"),
    (ME + "Stop keeping my data, SHOPKART. My login email is test@example.com.", "shopkart", "erasure"),
    (ME + "Get me my FoodDash data. My order phone is 90000 88888.", "fooddash", "access"),
    ("Erase my ShopKart account. Phone 90000 99999.", None, None),
    (ME + "Delete my data from BigBazaar Online. Phone 90000 12121.", None, None),
    (ME + "How do I cancel my QuickPay subscription?", None, None),
    (ME + "Write me a poem about FoodDash.", None, None),
]

if __name__ == "__main__":
    base.run_eval(build_agent(make_llm()))
