# Temple RAG Assistant

A master's Computer Science Capstone prototype for local, personalized Temple University information retrieval. Streamlit is the primary demonstration interface; the CLI remains available. This is a simulated academic project, not a university student information system.

## Architecture and features

```text
Streamlit / CLI → question + optional authenticated demo profile
               → all-MiniLM-L6-v2 embeddings → existing ChromaDB collection
               → profile-aware retrieval → Qwen 3.5 9B answer
               → Qwen 3.5 4B evidence evaluation
               → answer + confidence explanation + retrieved source URLs
```

The existing retrieval, filtering, generation, source extraction, and confidence logic are retained. Confidence is qualitative (HIGH, MEDIUM, LOW, UNAVAILABLE), not a probability of correctness. Student profiles remain in local JSON. No paid APIs, registration, or real student database are used.

Streamlit provides guest General Q&A, password-based demo login, profile display, logout, clickable sources, loading indicators, and recoverable errors. Answers survive ordinary reruns and failed questions. Login/logout clears the previous result. Logged-in users cannot choose another profile without logging out.

## Installation

The current local environment uses Python 3.9.6. `requirements.txt` pins the directly used packages to the installed versions; it is not a complete transitive lockfile. Reuse the working environment for the demonstration. For a separate environment:

```bash
git clone https://github.com/willzhwwei/Temple-RAG-Assistant.git
cd Temple-RAG-Assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Alternatively, use GitHub's **Code → Download ZIP**, extract the archive, and open a terminal in the extracted `Temple-RAG-Assistant-main` folder. Skip the `git clone` and `cd Temple-RAG-Assistant` lines, then run the environment and dependency commands above. Python and Ollama must be installed on the computer; initial dependency and model downloads require internet access.

Install Ollama separately, start the Ollama application (or `ollama serve`), then download the required models once:

```bash
ollama pull qwen3.5:9b
ollama pull qwen3.5:4b
```

The embedding model must also be cached before offline startup. With network access during initial setup:

```bash
python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

The submission includes the public-source `scraped_data/` snapshot and the prepared `vector_db/` directory, containing the existing `temple_campus_data` collection. Keep both directories in the cloned project. Normal startup uses this database without scraping or rebuilding it. Model weights are downloaded separately using the commands above. No database is introduced for student accounts.

The shell commands here target macOS/Linux. On Windows PowerShell, create the environment with `py -m venv .venv`, activate it with `.\.venv\Scripts\Activate.ps1`, and use `python` in place of `python3`. Run all application commands from the cloned project root.

## Start Streamlit

```bash
# From the cloned project root, with the environment prepared above:
./start_assistant.command
```

The launcher chooses `.venv/bin/python3`, then `venv/bin/python3`, then the `python3` on PATH. It opens Streamlit on localhost, uses the cached embedding model, and never scrapes or rebuilds data. Double-clicking the command file on macOS is also supported.

Equivalent direct command, using your prepared Python environment:

```bash
HF_HUB_OFFLINE=1 python3 -m streamlit run app.py --server.address localhost
```

Windows PowerShell equivalent, after activating the environment:

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m streamlit run app.py --server.address localhost
```

Open `http://localhost:8501`. Use General Q&A immediately or log in from the sidebar. Ollama/model and local-data checks run when a question is submitted, so login and the interface remain usable when inference is unavailable. First inference loads the embedding model and can take longer. If collection/model loading fails, the interface displays the error and setup guidance.

To test guest mode, leave the sidebar logged out, enter “When do Fall 2026 full-term classes begin?” in **Ask a Question**, and click **Ask Assistant**. To test personalization, enter **S003** and password **0000** in the sidebar, click **Log in**, and ask “What is the monthly premium for my selected health insurance plan and coverage for 2026-2027?” All ten demo accounts listed below are available. Click **Log out** to return to guest mode. Keep Ollama running while asking questions; stop the Streamlit server with Ctrl+C in its terminal.

## CLI alternative

```bash
HF_HUB_OFFLINE=1 python3 main.py
```

Enter a demo ID and password, or `guest`. Enter `exit` to end the session; restart to log in as another student. Authenticated CLI sessions cannot switch profiles.

The existing developer interface remains available with `HF_HUB_OFFLINE=1 python3 src/rag.py` or `--student S003`. Its `/student` command is an explicit test-profile selector, not authentication; use `main.py` for authenticated demonstrations.

## Simulated accounts

All accounts below are fictional and use password **0000**. Passwords are stored as individually salted PBKDF2-HMAC-SHA256 hashes with 600,000 iterations. `authenticate_student()` preserves its boolean interface; plaintext password storage has been removed. Neither passwords nor hashes are returned by `get_student_profile()` or displayed in Streamlit. Shared public demo credentials are not production authentication.

The original S001–S005 profile values are preserved. Null optional values mean unknown; a null visa status does not prove domestic status.

| ID | Fictional name | Level | Campus | Example scenario |
|---|---|---|---|---|
| S001 | Alex Chen | Undergraduate | Main Campus | F-1, 5-Day Commuter, insurance unspecified |
| S002 | Jamie Lin | Undergraduate | Ambler Campus | Student Parking, semester billing |
| S003 | Taylor Wang | Graduate | Main Campus | F-1, Deductible Plan, Student Only |
| S004 | Morgan Lee | Graduate | Main Campus | High Option Plan, Student and Spouse |
| S005 | Casey Huang | Undergraduate | Main Campus | F-1, parking and insurance unspecified |
| S006 | Jordan Brooks | Undergraduate | Main Campus | 7-Day Commuter, semester billing |
| S007 | Sam Rivera | Graduate | Health Sciences Center | Rotation parking, Deductible Plan, Student and Child |
| S008 | Avery Patel | Graduate | Temple University Center City | J-1, High Option Plan, family coverage |
| S009 | Riley Davis | Undergraduate | Ambler Campus | Student Parking, academic-year billing |
| S010 | Quinn Kim | Graduate | Main Campus | F-1, Overnight parking, Deductible Plan, children coverage |

**Domestic and residency scenarios:** the existing personalization schema does not include domestic status or residency. To respect that schema and preserve filtering behavior, these are supplied explicitly in demo questions rather than invented profile attributes. For S006, try “I am a domestic Pennsylvania resident undergraduate. What tuition information is available for me?” For S009, try “I am a domestic out-of-state undergraduate at Ambler. What tuition information is available?” The application must not infer residency from campus or visa status. Saved insurance choices are background only, not proof of eligibility. Missing information may require a clarification question.

## Data updates (explicit maintenance only)

Skip this section for normal installation, demonstration, or reproduction using the submitted snapshot. These commands change the corpus or index.

Back up `scraped_data/` and `vector_db/` before maintenance. Stop the app first. The existing builder replaces the collection; it is not a transactional update.

To preserve the original startup's tuition refresh, structured-table validation, student-data check, and vector rebuilding as a separate operation:

```bash
./maintain_data.command
```

This refreshes tuition due dates, requires `[TABLE RECORD]` and `[/TABLE RECORD]` markers, and rebuilds the index from all current local documents using the cached embedding model. It requires network access for the refresh. It is never invoked by normal startup.

For a deliberate full corpus refresh, from the project root:

```bash
python3 crawler/fetch_all.py
./maintain_data.command
```

The crawler runner uses the same Python interpreter and stops if a crawler exits unsuccessfully. Review crawler output and refreshed documents before relying on the data. To rebuild only from reviewed existing files, without downloading:

```bash
HF_HUB_OFFLINE=1 python3 build_rag.py
```

That rebuild-only entry point does not run tuition validation; the maintenance command does. Existing experimental results under `tests/` are retained.

## Preserved experiments

`tests/final_results_15.json` preserves the historical `llama3.2:3b` evaluation. `tests/final_results_v2.json` preserves the Qwen evaluation: 15 attempts, 13 completed evaluations, and two recorded errors. These are automated outputs, not human-verified accuracy scores. Keep both files unchanged.

The original `tests/capstone/` artifacts, including `annotations.json`, are currently missing and will be restored separately. The retrieval-ablation study is not reproducible until its original annotations, frozen pool, review files, and results have been restored. This directory is not ignored by Git. Do not regenerate replacement artifacts or rebuild the submitted database to fill this gap.

`tests/retrieval_ablation.py prepare` requires an existing annotation plan and writes review artifacts; `run` requires the original reviewed annotations and frozen pool and refuses to overwrite existing results. `tests/test_rag_live.py --run` performs new model calls; use a distinct `--output` path for any separately authorized new evaluation. Neither experiment command is needed to start the application. Model outputs and timings can vary by environment; the dependency file is not a complete environment lock.

## Offline tests

```bash
python3 -m unittest discover -s tests -p 'test_*unit.py'
bash -n start_assistant.command maintain_data.command
```

The UI tests use Streamlit AppTest with mocked inference/readiness checks. They cover login rejection, valid accounts, profile display, guest and personalized calls, logout, rerun persistence, error persistence, answer/confidence/source rendering, and readiness failures. Existing judge tests remain offline. These tests do not establish live model accuracy. Do not run `tests/test_rag_live.py` as part of routine UI checks.

## Limitations

- Local snapshot data may be stale; verify policies, fees, deadlines, and eligibility with the linked official sources.
- Retrieval and generated answers can be incomplete or incorrect; confidence evaluation can also make mistakes.
- Retrieved URLs are not independently verified claim-level citations.
- Residency is not a supported saved personalization field; provide it in the question.
- The UI handles one question at a time and retains only the latest successful result, not a conversation history. Browser sessions are temporary; restarting the server loses login state.
- This is a localhost demo, without production authentication, registration, rate limiting, or real student records.
- Both local LLMs require adequate memory and may respond slowly. Unit tests mock inference; a live presentation rehearsal is still advisable.
- The current Apple Python environment emits a urllib3/LibreSSL compatibility warning. Offline tests can run, but crawler HTTPS access should be checked before maintenance; a Python build using OpenSSL may be needed if HTTPS fails.
