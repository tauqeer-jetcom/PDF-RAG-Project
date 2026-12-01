"""
Phase 4 Mini-Eval: 10-question golden test for 12thFailJobs.pdf.
Checks retrieval (did the expected page appear in top-K?) separately from
generation (did the LLM answer accurately or refuse out-of-scope questions?).
"""

from chat import generate_answer, get_collection, retrieve_chunks
from config import get_genai_client

GOLDEN_CASES = [
    # 5 straightforward fact questions
    {
        "type": "fact",
        "question": "How do jobseekers and employers register/verify their accounts?",
        "expected_pages": [2],
    },
    {
        "type": "fact",
        "question": "Which payment gateways and payment methods are mentioned for monetization?",
        "expected_pages": [2, 3, 5],
    },
    {
        "type": "fact",
        "question": "What color scheme will the website UI use?",
        "expected_pages": [4],
    },
    {
        "type": "fact",
        "question": "Which competitors are mentioned in the document?",
        "expected_pages": [4, 5],
    },
    {
        "type": "fact",
        "question": "What backend frameworks and databases are suggested for the tech stack?",
        "expected_pages": [2],
    },
    # 3 paraphrased / conceptual questions
    {
        "type": "paraphrase",
        "question": "How does the portal plan to help workers who cannot read or write well?",
        "expected_pages": [2, 3, 4],
    },
    {
        "type": "paraphrase",
        "question": "What steps will the platform take to prevent fake job listings and fraud?",
        "expected_pages": [2, 3, 5],
    },
    {
        "type": "paraphrase",
        "question": "What Indian languages will the user interface support?",
        "expected_pages": [3],
    },
    # 2 out-of-scope "trick" questions (must NOT hallucinate)
    {
        "type": "out_of_scope",
        "question": "What is the exact monthly subscription price in rupees for employers?",
        "expected_pages": [],
    },
    {
        "type": "out_of_scope",
        "question": "Who is the CEO of 12thFailJobs.com?",
        "expected_pages": [],
    },
]


def main() -> None:
    client = get_genai_client()
    collection = get_collection()

    retrieval_hits = 0
    in_scope_total = 0

    for idx, case in enumerate(GOLDEN_CASES, start=1):
        chunks = retrieve_chunks(client, collection, case["question"], source_filter="12thFailJobs.pdf")
        retrieved_pages = [c["page"] for c in chunks]
        answer = generate_answer(client, case["question"], chunks)

        if case["expected_pages"]:
            in_scope_total += 1
            hit = any(p in retrieved_pages for p in case["expected_pages"])
            if hit:
                retrieval_hits += 1
            status = "HIT" if hit else "MISS"
        else:
            status = "REFUSAL_CHECK"

        print(f"[{idx:02d} | {case['type']} | {status}] Q: {case['question']}")
        print(f"    Retrieved pages: {retrieved_pages} (expected any of: {case['expected_pages']})")
        print(f"    Answer: {answer}\n")

    print(f"Retrieval Recall@{len(chunks)} on in-scope cases: {retrieval_hits}/{in_scope_total}")


if __name__ == "__main__":
    main()
