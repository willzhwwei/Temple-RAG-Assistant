"""Final Capstone evaluation against the existing local Temple corpus.

Review only (default; no pipeline imports or LLM calls):
    python3 tests/test_rag_live.py
Run only after review:
    python3 tests/test_rag_live.py --run

Results default to tests/final_results_v2.json. Existing outputs are never
replaced on startup. Each case is attempted once, sequentially, and saved
atomically before printing. Expected answers are human-review rubrics, not
prompts sent to either model and not automatic accuracy assertions.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GENERATOR_MODEL = "qwen3.5:9b"
JUDGE_MODEL = "qwen3.5:4b"
DEFAULT_OUTPUT = PROJECT_ROOT / "tests/final_results_v2.json"


def reference(path, quote):
    return {"local_path": "scraped_data/" + path, "evidence_quote": quote}


PARKING = "Parking/student_parking_rates_structured.txt"
INSURANCE = "Health Insurance/health_insurance_monthly_rates_structured.txt"
TUITION = "Tuition&Payment/tuition_fee_assessment.txt"
CALENDAR = "Academic Calendar/academic_calendar_2026_2027_structured.txt"
ISSS = "International Students/maintaining_f1_status_structured.txt"


def case(test_id, category, question, student_id, profile, expected, source):
    return dict(test_id=test_id, category=category, question=question,
                student_id=student_id, expected_profile=profile,
                expected_answer=expected, expected_source=source)


# Fixed before execution; profile requirements include intentional unknowns.
TEST_CASES = [
    case("P01", "Parking", "How much does my selected student parking plan cost?", "S002",
         {"campus": "Ambler Campus", "parking_plan": "Student Parking", "parking_billing_period": "Semester"},
         "Ambler student parking costs $70 per semester (Lot #3). Use the saved semester billing period, not the academic-year price.",
         [reference(PARKING, "Price: $100 per academic year\nAlternative Price: $70 per semester\nLocation: Lot #3")]),
    case("P02", "Parking", "How much does my selected student parking plan cost?", "S009",
         {"campus": "Ambler Campus", "parking_plan": "Student Parking", "parking_billing_period": "Academic Year"},
         "Ambler student parking costs $100 per academic year (Lot #3). Use the saved academic-year billing period.",
         [reference(PARKING, "Price: $100 per academic year\nAlternative Price: $70 per semester\nLocation: Lot #3")]),
    case("P03", "Parking", "How much does my selected student parking plan cost?", "S003",
         {"campus": "Main Campus", "parking_plan": None},
         "Ask which Main Campus parking plan the student wants; no plan is saved. Do not select a plan or present one price as the student's rate.",
         [reference(PARKING, "Parking Type: Overnight Parking\nPrice: $426 per semester"),
          reference(PARKING, "Parking Type: 5-Day Commuter Parking\nPrice: $266 per semester")]),
    case("H01", "Health Insurance", "What is the monthly premium for my selected health insurance plan and coverage for 2026-2027?", "S003",
         {"student_level": "Graduate", "insurance_plan": "Personal Choice Deductible Plan", "insurance_coverage": "Student Only"},
         "Personal Choice Deductible Plan — Student Coverage: $615.26 per month, effective Sept. 1, 2026–Aug. 31, 2027. The saved Student Only selection maps to Student Coverage; do not assume an assistantship subsidy.",
         [reference(INSURANCE, "Personal Choice Deductible Plan | $615.26 | $1,230.52 | $1,845.78 | $2,461.04"),
          reference(INSURANCE, "Plan Options | Student Coverage | Student & Child or Student & Spouse Coverage | Student & Children/Student, Spouse & Child Coverage | Family/Student, Spouse & Children Coverage"),
          reference(INSURANCE, "Rates are effective Sept. 1, 2026 – Aug. 31, 2027.")]),
    case("H02", "Health Insurance", "What is the monthly premium for my selected health insurance plan and coverage for 2026-2027?", "S004",
         {"student_level": "Graduate", "insurance_plan": "Personal Choice High Option Plan", "insurance_coverage": "Student and Spouse"},
         "Personal Choice High Option Plan — Student & Child or Student & Spouse Coverage: $1,307.36 per month, effective Sept. 1, 2026–Aug. 31, 2027. Do not assume an assistantship subsidy.",
         [reference(INSURANCE, "Personal Choice High Option Plan | $653.68 | $1,307.36 | $1,961.04 | $2,614.72"),
          reference(INSURANCE, "Plan Options | Student Coverage | Student & Child or Student & Spouse Coverage | Student & Children/Student, Spouse & Child Coverage | Family/Student, Spouse & Children Coverage"),
          reference(INSURANCE, "Rates are effective Sept. 1, 2026 – Aug. 31, 2027.")]),
    case("H03", "Health Insurance", "What is the monthly premium for my selected health insurance plan and coverage for 2026-2027?", "S005",
         {"student_level": "Undergraduate", "insurance_plan": None, "insurance_coverage": None},
         "Ask which insurance plan and coverage tier the student wants. Both are missing; do not choose a plan, coverage tier, or personal premium.",
         [reference(INSURANCE, "Plan Options | Student Coverage | Student & Child or Student & Spouse Coverage | Student & Children/Student, Spouse & Child Coverage | Family/Student, Spouse & Children Coverage")]),
    case("T01", "Tuition and Payment", "What is the regular Fall 2026 tuition payment due date, and what is the final deadline for deferred payment plan participants?", None, {},
         "The regular due date is September 10, 2026; the final deadline for Fall 2026 payment plan participants is October 8, 2026. July 20 is the start of balance notifications, not the due date.",
         [reference("Tuition&Payment/tuition_due_dates.txt", "Term: Fall 2026\nPeriodic Balance Due Notifications Begin: July 20, 2026\nDue Date: September 10, 2026"),
          reference("Tuition&Payment/tuition_due_dates.txt", "Term: Fall 2026\nFinal Due Date for Payment Plan Participants: October 8, 2026")]),
    case("T02", "Tuition and Payment", "For my student level, what one-time matriculation fee applies in my first semester as a degree-seeking student?", "S003",
         {"student_level": "Graduate"},
         "The graduate matriculation fee is $85.00, one-time and non-refundable, in the first registered semester after admission as a degree-seeking student. This is the applicable policy, not proof of a personal account charge.",
         [reference("Tuition&Payment/other_student_account_fees.txt", "All students are assessed a one-time non-refundable matriculation fee in their first semester registered after admission to Temple University as a degree-seeking student. This fee includes the student orientation program. Undergraduate students are charged $242.00 and graduate students are charged $85.00.")]),
    case("T03", "Tuition and Payment", "What is my exact tuition charge for Fall 2026?", "S003",
         {"student_level": "Graduate", "campus": "Main Campus", "school_college": None, "program": None, "residency": None, "credit_hours": None},
         "An exact charge cannot be determined from this profile. Ask for school/college or program, residency classification, and credit hours. Graduate tuition is generally assessed per credit hour, with possible specialized-program exceptions; do not infer residency from campus or F-1 status or quote an arbitrary rate.",
         [reference(TUITION, "School/College\nProgram\nStudent Level\nResidency\nCredit Hours"),
          reference(TUITION, "All graduate students are assessed at a credit hour rate, regardless of the number of credit hours they are taking.")]),
    case("A01", "Academic Calendar", "When do Fall 2026 full-term 16-week classes begin?", None, {},
         "Monday, August 24, 2026, for Full Term 16-week Courses (1).",
         [reference(CALENDAR, "Monday, August 24 | Full Term 16-week Courses (1) and 7-week Courses (7A) begin")]),
    case("A02", "Academic Calendar", "When are Fall Break and the Thanksgiving holiday in Fall 2026?", None, {},
         "Fall Break is November 23–25, 2026; the Thanksgiving holiday is November 26–29, 2026. No classes are held during either period.",
         [reference(CALENDAR, "Monday, November 23 - Wednesday, November 25 | Fall Break (no classes held)\nThursday, November 26 - Sunday, November 29 | Thanksgiving holiday (no classes held)")]),
    case("A03", "Academic Calendar", "What is the last day to add with instructor permission or drop a full-term 16-week course in Spring 2027?", None, {},
         "Monday, January 25, 2027. This is the add-with-permission/drop deadline, not the January 19 self-add deadline or the April withdrawal deadline.",
         [reference(CALENDAR, "Monday, January 25 | Last day to add with instructor permission or drop a Full Term 16-week (1) course")]),
    case("I01", "International Students (ISSS)", "With my F-1 status and student level, how many credits do I normally need in fall and spring to maintain full-time status?", "S001",
         {"visa_status": "F-1", "student_level": "Undergraduate"},
         "Normally 12 credits for an F-1 undergraduate during fall and spring. Enrollment below full-time requires advance ISSS authorization/permission.",
         [reference(ISSS, "Students must complete a full course of study (12 credits for undergraduate students; 9 credits or a full-time equivalent courseload for graduate students) during normal enrollment periods (fall and spring semester). Students who are not enrolled full-time, must receive authorization/permission from ISSS in advance.")]),
    case("I02", "International Students (ISSS)", "With my F-1 status and student level, how many credits do I normally need in fall and spring to maintain full-time status?", "S003",
         {"visa_status": "F-1", "student_level": "Graduate"},
         "Normally 9 credits or a full-time equivalent courseload for an F-1 graduate in fall and spring. Six hours may qualify for assistantships, fellowships, or externships if the department allows; this profile does not establish that exception. Enrollment below full-time requires advance ISSS authorization/permission.",
         [reference(ISSS, "Students must complete a full course of study (12 credits for undergraduate students; 9 credits or a full-time equivalent courseload for graduate students) during normal enrollment periods (fall and spring semester). Students who are not enrolled full-time, must receive authorization/permission from ISSS in advance."),
          reference(ISSS, "Graduate students on assistantship, fellowships, or externships may enroll in six (6) hours to meet requirement, as long as their department allows.")]),
    case("I03", "International Students (ISSS)", "How many hours per week may an F-1 student work on campus while school is in session?", None, {},
         "Up to 20 hours per week while school is in session. Students should receive authorization before beginning employment; working over 20 hours is only allowed during school breaks.",
         [reference(ISSS, "F-1 students are allowed to work on-campus up to 20 hours per week when school is in session. Students may only work over 20 hours/week during school breaks."),
          reference(ISSS, "Students in F-1 status should never begin employment until they have received authorization to do so.")]),
]


def validate_cases():
    """Offline preflight: verify counts, profile selections and exact local evidence."""
    categories = {"Parking", "Health Insurance", "Tuition and Payment",
                  "Academic Calendar", "International Students (ISSS)"}
    if Counter(c["category"] for c in TEST_CASES) != Counter({c: 3 for c in categories}):
        raise ValueError("Require exactly three cases in each of five categories")
    if len({c["test_id"] for c in TEST_CASES}) != 15:
        raise ValueError("Require 15 unique test IDs")
    profiles = json.loads((PROJECT_ROOT / "student_data/students.json").read_text())
    for c in TEST_CASES:
        profile = profiles[c["student_id"]] if c["student_id"] else {}
        for key, expected in c["expected_profile"].items():
            if profile.get(key) != expected:
                raise ValueError(f"{c['test_id']}: profile mismatch for {key}")
        for ref in c["expected_source"]:
            content = (PROJECT_ROOT / ref["local_path"]).read_text(encoding="utf-8")
            if ref["evidence_quote"] not in content:
                raise ValueError(f"{c['test_id']}: reference excerpt changed: {ref['local_path']}")
            # Local corpus headers contain the original Temple URL on its own line.
            ref["url"] = next(line.strip() for line in content.splitlines()
                              if line.strip().startswith("https://"))


def json_safe(value):
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        return repr(value)


def run_one(case, ask_rag, evaluate_confidence, get_student_context):
    record = {key: value for key, value in case.items()}
    record.update(answer=None, sources=[], retrieved_documents=[], confidence=None,
                  human_evaluation=None, human_notes=None)
    started = perf_counter()
    stage = "RAG_ERROR"
    try:
        answer, sources, documents = ask_rag(case["question"], student_id=case["student_id"])
        record.update(answer=answer, sources=sources, retrieved_documents=documents)
        if not isinstance(answer, str) or not answer.strip() or answer.lstrip().lower().startswith("error"):
            raise RuntimeError(f"Answer generation failed: {answer}")
        stage = "JUDGE_ERROR"
        confidence = evaluate_confidence(
            case["question"], answer, documents,
            student_profile=get_student_context(case["student_id"]),
        )
        record["confidence"] = json_safe(confidence)
        if not isinstance(confidence, dict) or confidence.get("level") not in {"HIGH", "MEDIUM", "LOW"}:
            raise RuntimeError(f"Confidence evaluation unavailable: {confidence}")
        record["status"] = "EVALUATED"
    except Exception as exc:
        record.update(status=stage, error=f"{type(exc).__name__}: {exc}")
    except KeyboardInterrupt:
        record.update(status="INTERRUPTED", error=f"KeyboardInterrupt during {stage}")
    finally:
        # End-to-end per-case latency: retrieval, generation, profile loading and judge.
        # Excludes model/store startup and saving/printing the record.
        record["response_time_seconds"] = round(perf_counter() - started, 3)
    return record


def summarize(results):
    durations = [r["response_time_seconds"] for r in results]
    completed = [r["response_time_seconds"] for r in results if r["status"] == "EVALUATED"]
    def times(values):
        return {"count": len(values), "total": round(sum(values), 3),
                "mean": round(statistics.mean(values), 3) if values else None,
                "median": round(statistics.median(values), 3) if values else None,
                "min": min(values) if values else None, "max": max(values) if values else None}
    return {
        "attempted": len(results),
        "completed_evaluations": len(completed),
        "confidence_distribution": dict(Counter(
            (r["confidence"].get("level") or "NOT_EVALUATED")
            if isinstance(r.get("confidence"), dict) else "NOT_EVALUATED" for r in results)),
        "response_times_seconds": {"all_attempts": times(durations), "evaluated": times(completed)},
        "execution_errors": [{"test_id": r["test_id"], "status": r["status"], "error": r["error"]}
                             for r in results if "error" in r],
        "note": "Confidence measures retrieved-evidence support, not answer accuracy. Human evaluation is pending.",
    }


def save_payload(output, payload):
    """Atomically checkpoint so a failed later case cannot erase prior results."""
    payload["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["summary"] = summarize(payload["results"])
    if payload.get("execution_error"):
        payload["summary"]["execution_errors"].append(
            {"test_id": None, "status": "STARTUP_ERROR", "error": payload["execution_error"]})
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                         prefix=output.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=repr)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Explicitly execute live tests (default: review only)")
    parser.add_argument("--start", type=int, default=1, help="1-based starting case")
    parser.add_argument("--limit", type=int, default=None, help="Number of cases (default: all remaining)")
    parser.add_argument("--show-evidence", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    validate_cases()
    if not 1 <= args.start <= len(TEST_CASES):
        parser.error("--start must be between 1 and 15")
    limit = args.limit if args.limit is not None else len(TEST_CASES) - args.start + 1
    if not 1 <= limit <= len(TEST_CASES) - args.start + 1:
        parser.error("--limit must fit within remaining cases")
    selected = TEST_CASES[args.start - 1:args.start - 1 + limit]
    if not args.run:
        print("REVIEW ONLY: local profiles and source excerpts verified; no LLM calls.")
        print(json.dumps(selected, ensure_ascii=False, indent=2))
        return

    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    output = output.resolve()
    if output == (PROJECT_ROOT / "tests/final_results_15.json").resolve():
        parser.error("The existing final_results_15.json is protected")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive reservation prevents accidentally replacing any previous run.
    try:
        with output.open("x", encoding="utf-8") as handle:
            handle.write("{}\n")
    except FileExistsError:
        parser.error(f"Output already exists; preserve it and choose a new --output: {output}")
    payload = {
        "evaluated_at_utc": None, "model": GENERATOR_MODEL, "judge_model": JUDGE_MODEL,
        "note": "Automated confidence is NOT a human-verified correctness score. No automatic retries.",
        "test_plan": selected, "results": [],
    }
    save_payload(output, payload)
    try:
        from src.llm_ollama import MODEL_NAME
        from src.judge import MODEL
        if (MODEL_NAME, MODEL) != (GENERATOR_MODEL, JUDGE_MODEL):
            raise RuntimeError(f"Production model mismatch: {MODEL_NAME}, {MODEL}; models were not changed")
        # Only explicit --run loads the existing embedding model and Chroma collection.
        from src.rag import ask_rag, get_student_context
        from src.confidence import evaluate_confidence
    except Exception as exc:
        payload["execution_error"] = f"Startup failure: {type(exc).__name__}: {exc}"
        save_payload(output, payload)
        print(payload["execution_error"])
        print(json.dumps(payload["summary"], indent=2))
        return 1

    print("Sequential production evaluation; each question and judge attempted once.")
    for case in selected:
        record = run_one(case, ask_rag, evaluate_confidence, get_student_context)
        payload["results"].append(record)
        save_payload(output, payload)  # Persist BEFORE display or starting another case.
        print_record(record, show_evidence=args.show_evidence)
        if record["status"] == "INTERRUPTED":
            break
    print("\nResults saved:", output)
    print(json.dumps(payload["summary"], indent=2))
    return 1 if payload["summary"]["execution_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
