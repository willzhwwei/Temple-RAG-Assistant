"""Qualitative evidence support, not a probability of real-world correctness."""
import re
from typing import Any, Dict, List

import requests

if __package__:
    from .judge import judge_case
else:
    from judge import judge_case

MAX_EVIDENCE_CHARS = 14000
MAX_ANSWER_CHARS = 5000

# Exclude frequent words from relevance ranking, not from the evidence itself.
_STOP_WORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
               "from", "how", "in", "is", "it", "of", "on", "or", "the", "to",
               "what", "when", "where", "which", "who", "with", "you", "your"}


def _clean_documents(documents: Any) -> List[str]:
    if not isinstance(documents, (list, tuple)):
        return []
    return [doc.strip() for doc in documents if isinstance(doc, str) and doc.strip()]


def _unavailable(reason):
    return {"level": "UNAVAILABLE", "reasons": [reason], "judge_label": None}


def _tokens(text: str):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - _STOP_WORDS


def _split_long_paragraph(paragraph: str, limit: int):
    """Break oversized paragraphs at line/sentence boundaries, not character offsets."""
    if len(paragraph) <= limit:
        return [paragraph]
    parts = []
    for line in paragraph.splitlines():
        if len(line) <= limit:
            parts.append(line)
        else:
            parts.extend(re.split(r"(?<=[.!?])\s+", line))
    # Extremely long indivisible lines/sentences are skipped rather than truncated.
    return [part.strip() for part in parts if part.strip() and len(part.strip()) <= limit]


def _select_relevant_evidence(question: str, answer: str, documents: List[str]):
    """Return bounded, source-labelled excerpts and an explicit reduction flag.

    This is heuristic selection, NOT a proof that omitted context is irrelevant.
    """
    query_words = _tokens(question + " " + answer)
    candidates = []
    max_piece = MAX_EVIDENCE_CHARS - 128  # reserve room for chunk labels

    for doc_index, doc in enumerate(documents, start=1):
        paragraphs = re.split(r"\n\s*\n", doc)
        for paragraph_index, paragraph in enumerate(paragraphs):
            for piece_index, piece in enumerate(_split_long_paragraph(paragraph.strip(), max_piece)):
                score = len(query_words & _tokens(piece))
                # Stable ordering for ties: retrieval order, then document order.
                candidates.append((-score, doc_index, paragraph_index, piece_index, piece))

    candidates.sort()
    selected = []
    total_length = 0
    for negative_score, doc_index, _paragraph_index, _piece_index, piece in candidates:
        if negative_score == 0:
            continue
        excerpt = f"[Retrieved chunk {doc_index}]\n{piece}"
        extra = len(excerpt) + (2 if selected else 0)
        if total_length + extra > MAX_EVIDENCE_CHARS:
            continue
        selected.append(excerpt)
        total_length += extra

    return "\n\n".join(selected)


def evaluate_confidence(question: str, answer: str, documents: List[str], *,
                        student_profile=None) -> Dict[str, Any]:
    """Estimate support from retrieved evidence; incomplete checks never yield HIGH."""
    if not isinstance(question, str) or not isinstance(answer, str) or not question.strip():
        return _unavailable("Invalid question or answer input.")
    if answer.strip().lower().startswith("error"):
        return _unavailable("Answer generation failed; evidence was not evaluated.")
    if not answer.strip():
        return _unavailable("No generated answer to evaluate.")
    evidence = _clean_documents(documents)
    if not evidence:
        return {"level": "LOW", "reasons": ["No usable retrieved evidence."],
                "judge_label": "INSUFFICIENT"}
    if len(answer) > MAX_ANSWER_CHARS:
        return _unavailable("Answer exceeds verification limit.")

    combined_evidence = "\n\n".join(
        f"[Retrieved chunk {index}]\n{doc}"
        for index, doc in enumerate(evidence, start=1)
    )
    evidence_reduced = len(combined_evidence) > MAX_EVIDENCE_CHARS
    if evidence_reduced:
        combined_evidence = _select_relevant_evidence(question, answer, evidence)

    if not combined_evidence or len(combined_evidence) > MAX_EVIDENCE_CHARS:
        return _unavailable("Could not select relevant evidence within verification limit.")

    try:
        judged = judge_case({
            "question": question,
            "answer": answer,
            "evidence": combined_evidence,
            "student_profile": student_profile,
        })
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        return _unavailable(f"Evidence evaluation could not complete ({type(exc).__name__}): {exc}")

    # Turn the evidence assessment into a displayed confidence level.
    level_map = {
        "SUPPORTED": "HIGH",
        "PARTIALLY_SUPPORTED": "MEDIUM",
        "CONTRADICTED": "LOW",
        "INSUFFICIENT": "LOW",
    }
    level = level_map[judged["label"]]
    reasons = list(judged["reasons"])
    if evidence_reduced:
        reasons.append("Evidence was reduced due to length; omitted context was not verified.")
        if level == "HIGH":
            level = "MEDIUM"  # conservative display cap, not a PARTIALLY_SUPPORTED judge label

    return {
        "level": level,
        "reasons": reasons,
        "attempts": judged["attempts"],
        "retry_reasons": judged["retry_reasons"],
        "judge_label": judged["label"],
        "claims": judged["claims"],
        "evidence_reduced": evidence_reduced,
    }


def format_confidence(result):
    lines = [f"Confidence: {result['level']}", "Why:"]
    if "judge_label" in result and result["judge_label"]:
        lines.insert(1, f"Evidence assessment: {result['judge_label']}")
    lines.extend(f"- {reason}" for reason in result.get("reasons", []))
    return "\n".join(lines)
