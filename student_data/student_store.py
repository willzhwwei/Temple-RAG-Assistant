import json
import hashlib
import hmac
import secrets
from pathlib import Path


STUDENTS_PATH = Path(__file__).resolve().parent / "students.json"


def load_students():
    """Load and validate the fictional student dataset."""
    with STUDENTS_PATH.open("r", encoding="utf-8") as file:
        students = json.load(file)

    if not isinstance(students, dict):
        raise ValueError(
            "students.json must contain an object indexed by student ID."
        )

    for student_id, profile in students.items():
        if not isinstance(profile, dict):
            raise ValueError(
                f"Invalid profile format for student: {student_id}"
            )

        for field, value in profile.items():
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"Field '{field}' for {student_id} "
                    "must be a string or null."
                )

    return students


def get_student_profile(student_id):
    """Return a student profile without the password."""
    students = load_students()

    if student_id not in students:
        raise ValueError(f"Student ID not found: {student_id}")

    # Keep usable profile details and leave out credentials.
    profile = {
        field: value.strip()
        for field, value in students[student_id].items()
        if field not in {"password", "password_hash"}
        and isinstance(value, str)
        and value.strip()
    }

    return {
        **profile,
        "student_id": student_id,
    }


def hash_password(password):
    """Salted PBKDF2 for fictional demo credentials (stdlib only)."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600000)
    return f"pbkdf2_sha256$600000${salt}${digest.hex()}"


def authenticate_student(student_id, password):
    """Verify a local demo account; plaintext credentials are not accepted."""
    student = load_students().get(student_id)
    if student is None or not isinstance(password, str):
        return False
    try:
        algorithm, rounds, salt, expected = student.get("password_hash", "").split("$")
        if algorithm != "pbkdf2_sha256" or int(rounds) != 600000:
            return False
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), bytes.fromhex(salt), int(rounds)
        ).hex()
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError, AttributeError):
        return False
