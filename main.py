"""Start the Temple RAG assistant after test credential verification."""

from getpass import getpass

from student_data.student_store import authenticate_student


def main():
    # Accept a demo login or continue as a guest.
    while True:
        student_id = input(
            "Enter your student ID (or 'guest' for General Q&A, 'exit' to quit): "
        ).strip().upper()

        if student_id == "EXIT":
            return

        if student_id == "GUEST":
            student_id = None
            break

        if not student_id:
            print("Please enter a student ID.")
            continue

        password = getpass("Enter your password: ")

        try:
            authenticated = authenticate_student(
                student_id,
                password,
            )
        except (OSError, ValueError) as error:
            print(f"Could not read student data: {error}")
            return

        if not authenticated:
            print("Invalid student ID or password.")
            continue

        print(f"Login successful. Welcome, {student_id}!")

        break

    try:
        from src.app_runtime import check_runtime
        check_runtime()
        from src.rag import interactive_rag
        interactive_rag(student_id=student_id, authenticated=True)
    except Exception as error:
        print(f"Could not start the assistant: {error}")


if __name__ == "__main__":
    main()