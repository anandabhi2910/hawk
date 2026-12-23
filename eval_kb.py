"""Does the right section of the Act come back in the top 3?"""
from kb import load, search

QUESTIONS = [
    ("On what grounds may personal data be processed?", 4),
    ("What must the notice given before consent contain?", 5),
    ("How can I withdraw my consent?", 6),
    ("When can data be processed for legitimate uses without consent?", 7),
    ("Must a company protect data with security safeguards and report a breach?", 8),
    ("Is parental consent needed for processing a child's data?", 9),
    ("What extra duties does a Significant Data Fiduciary have?", 10),
    ("Can I get a summary of the personal data a company holds about me?", 11),
    ("With whom has my data been shared?", 11),
    ("Can I ask a company to delete my data?", 12),
    ("How do I get wrong personal data corrected?", 12),
    ("How can I complain to the company about a grievance?", 13),
    ("Can someone else exercise my rights if I die?", 14),
    ("What are the duties of a Data Principal?", 15),
    ("Can personal data be transferred outside India?", 16),
    ("When do the rules of the Act not apply, such as for research or offences?", 17),
    ("How is the Data Protection Board established?", 18),
    ("What are the powers and functions of the Board?", 27),
    ("How do I appeal to the Appellate Tribunal?", 29),
    ("What is the monetary penalty for a breach?", 33),
]

if __name__ == "__main__":
    sections = [s for s in load() if s["source"] == "act"]
    passed = 0
    for question, expected in QUESTIONS:
        got = [s["number"] for s in search(question, sections)]
        passed += expected in got
        print(f"{'PASS' if expected in got else 'FAIL'}  expected {expected}, got {got}  {question}")
    print(f"\nScore: {passed}/{len(QUESTIONS)}")
