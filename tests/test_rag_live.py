"""Live, read-only smoke test for the existing Temple RAG + claim-level judge.

Run from the repository root:
    python3 tests/test_rag_live.py --start 1 --limit 5
    python3 tests/test_rag_live.py --start 6 --limit 5 --output tests/live_rag_results_06_10.json

Requires the existing ChromaDB collection and local Ollama llama3.2:3b.
This script never changes the retrieval, generation, or confidence logic.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# These questions are examples, not assertions that a particular answer is true.
# Human review of answers and supporting evidence is still required.
TEST_CASES = [
    ("Parking", "What is the overnight parking rate for Main Campus?"),
    ("Tuition", "What is the graduate tuition rate at Temple University?"),
    ("Academic Calendar", "When do Fall 2026 classes begin?"),
    ("Health Insurance", "What health insurance options are available for Temple students?"),
    ("ISSS", "Where can an international student get help with F-1 visa questions?"),
    ("Parking", "What is the Main Campus student Flex Parking rate per entry?"),
    ("Parking", "Which Main Campus garages or lots offer student overnight parking?"),
    ("Tuition", "What is the one-time matriculation fee for graduate students?"),
    ("Tuition", "What factors determine a Temple student's tuition rate?"),
    ("Academic Calendar", "When is Fall Break in the Fall 2026 semester?"),
    ("Academic Calendar", "When does Temple University typically begin its fall semester?"),
    ("Health Insurance", "What minimum health insurance coverage is required for F-1 and J-1 students?"),
    ("Health Insurance", "Can students with an HMO plan use Student Health Services for routine care?"),
    ("ISSS", "How many credits must an F-1 graduate student normally take during fall and spring to maintain full-time status?"),
    ("ISSS", "How many hours per week may an F-1 student work on campus while school is in session?"),
]


def json_safe(value):
    """Convert unexpected return types without concealing that they occurred."""
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        return repr(value)


def run_one(category, question, ask_rag, evaluate_confidence, student_id):
    record = {"category": category, "question": question, "student_id": student_id}
    try:
        answer, sources, documents = ask_rag(question, student_id=student_id)
        record["answer"] = answer
        record["sources"] = sources
        record["retrieved_documents"] = documents
    except Exception as exc:
        record["status"] = "RAG_ERROR"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record

    try:
        from src.rag import get_student_context
        confidence = evaluate_confidence(
            question, answer, documents,
            student_profile=get_student_context(student_id),
        )
        record["confidence"] = json_safe(confidence)
        record["status"] = "EVALUATED"
    except Exception as exc:
        record["status"] = "JUDGE_ERROR"
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def print_record(record, show_evidence=False):
    print("\n" + "=" * 76)
    print(f"{record['category']} | {record['question']}")
    print("=" * 76)
    if record.get("status") != "EVALUATED":
        print("Status:", record["status"])
        print("Error:", record.get("error", "Unknown error"))
        if "answer" not in record:
            return

    print("\nANSWER:\n" + str(record.get("answer", "")))
    print("\nRETRIEVED SOURCES:")
    for source in record.get("sources", []):
        print(" -", source)

    result = record.get("confidence")
    if isinstance(result, dict):
        print("\nCONFIDENCE:", result.get("level", "(missing)"))
        print("JUDGE LABEL:", result.get("judge_label", "(missing)"))
        print("REASONS:", result.get("reasons", result.get("reason", "(none)")))
        claims = result.get("claims", [])
        print("CLAIMS:", len(claims) if isinstance(claims, list) else "invalid format")
        if isinstance(claims, list):
            for i, item in enumerate(claims, start=1):
                print(f"  [{i}] {item.get('label', '(missing)')}")
                print("      Claim:", item.get("claim", ""))
                print("      Answer quote:", item.get("answer_quote", ""))
                print("      Evidence quote:", item.get("evidence_quote", ""))
                print("      Reason:", item.get("reason", ""))
                if item.get("quote_issues"):
                    print("      Quote issues:", item["quote_issues"])
    else:
        print("\nCONFIDENCE RESULT:", result)

    if show_evidence:
        print("\nFULL RETRIEVED EVIDENCE:")
        for i, doc in enumerate(record.get("retrieved_documents", []), start=1):
            print(f"\n[Document {i}]\n{doc}")


def main():
    parser = argparse.ArgumentParser(description="Live Temple RAG confidence evaluation")
    parser.add_argument("--student", default=None, help="Optional test profile (e.g., S003)")
    parser.add_argument("--start", type=int, default=1, help="1-based starting case number (1-15)")
    parser.add_argument("--limit", type=int, default=5, help="Number of cases to run (default: 5)")
    parser.add_argument("--show-evidence", action="store_true", help="Print retrieved chunks")
    parser.add_argument("--output", default="tests/live_rag_results.json", help="JSON output path")
    args = parser.parse_args()
    if not 1 <= args.start <= len(TEST_CASES):
        parser.error(f"--start must be between 1 and {len(TEST_CASES)}")
    if not 1 <= args.limit <= len(TEST_CASES) - args.start + 1:
        parser.error("--limit must be positive and fit within the remaining test cases")

    # Import triggers loading the existing embedding model + vector store.
    from src.rag import ask_rag
    from src.confidence import evaluate_confidence

    print("Running live RAG + Ollama evaluation; this may invoke the model twice per case.")
    results = []
    selected_cases = TEST_CASES[args.start - 1:args.start - 1 + args.limit]
    for category, question in selected_cases:
        record = run_one(category, question, ask_rag, evaluate_confidence, args.student)
        results.append(record)
        print_record(record, show_evidence=args.show_evidence)

    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "llama3.2:3b",
        "note": "Automated output is NOT a human-verified correctness score.",
        "results": results,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=repr), encoding="utf-8")
    print("\nResults saved:", output)
    print("Test cases run:", len(results))
    print("Completed evaluations:", sum(r.get("status") == "EVALUATED" for r in results))
    print("Manual review needed: inspect accuracy, unsupported claims and evidence excerpts.")


if __name__ == "__main__":
    main()
