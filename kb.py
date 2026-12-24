"""Knowledge base: split the DPDP PDFs into sections and search them (BM25).
Put the PDFs in data/ as act.pdf and rules.pdf."""
import math
import re
import sys
from collections import Counter
from pathlib import Path

STOP = set("a an and are as at be by can do does for from how i if in is it my of on or "
           "shall such that the their them this to what when which who will with".split())


def read_pdf(path):
    from pypdf import PdfReader
    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def split_sections(text, source):
    """A section starts with 'N.' at the start of a line. Numbers must run 1, 2, 3...
    which skips numbered lines that are not section headings."""
    end = re.search(r"(?m)^\s*(THE SCHEDULE|FIRST SCHEDULE)\s*$", text)
    if end:
        text = text[:end.start()]
    starts, expected = [], 1
    for match in re.finditer(r"(?m)^\s*(\d{1,2})\.\s+(?=\S)", text):
        if int(match.group(1)) == expected:
            starts.append(match.start())
            expected += 1
    sections = []
    for number, (a, b) in enumerate(zip(starts, starts[1:] + [len(text)]), 1):
        sections.append({"source": source, "number": number, "text": text[a:b].strip()})
    return sections


def tokens(text):
    words = re.findall(r"[a-z]+", text.lower())
    return [w[:6] for w in words if w not in STOP]  # crude stemming


SYNONYMS = {"delete": "erasure", "deleted": "erasure", "remove": "erasure", "wipe": "erasure",
            "see": "obtain summary", "wrong": "correction", "fix": "correction", "complain": "grievance"}


def expand(query):
    """Add the Act's own words for everyday ones."""
    extra = [SYNONYMS[w] for w in re.findall(r"[a-z]+", query.lower()) if w in SYNONYMS]
    return " ".join([query] + extra)


def search(query, sections, k=3):
    query = expand(query)
    docs = [Counter(tokens(s["text"])) for s in sections]
    average = sum(sum(d.values()) for d in docs) / len(docs)
    scores = []
    for i, doc in enumerate(docs):
        score = 0.0
        for word in set(tokens(query)):
            found = sum(1 for d in docs if word in d)
            if word in doc:
                idf = math.log(1 + (len(docs) - found + 0.5) / (found + 0.5))
                length = sum(doc.values()) / average
                score += idf * doc[word] * 2.5 / (doc[word] + 1.5 * (0.25 + 0.75 * length))
        scores.append((score, i))
    return [sections[i] for _, i in sorted(scores, reverse=True)[:k]]


def load(folder="data"):
    sections = []
    for name in ("act", "rules"):
        path = Path(folder) / f"{name}.pdf"
        if path.exists():
            found = split_sections(read_pdf(path), name)
            print(f"{name}: {len(found)} sections")
            sections += found
    if not sections:
        sys.exit("No sections found. Put act.pdf and rules.pdf in data/.")
    return sections


if __name__ == "__main__":
    for hit in search(" ".join(sys.argv[1:]) or "right to erasure", load()):
        print(f"\n--- {hit['source']} {hit['number']} ---\n{hit['text'][:400]}")
