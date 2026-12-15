# Vocabulary Flashcard Builder (Assignment AI-31)

## 1. Problem and dataset source

Students need a simple way to turn a vocabulary list into study cards, contextual
examples, synonym/antonym references, and a fill-in-the-blank revision quiz.
The bundled CSV is a synthetic educational dataset with the columns
`word`, `part_of_speech`, `meaning`, `level`, and `learned`. It contains no
personal data.

## 2. AI workflow and prompts

1. pandas validates and filters the uploaded CSV; pandas calculates all study
   progress and selection counts.
2. The app sends only the vocabulary fields needed for each request to Groq.
3. Groq returns JSON for examples, synonyms/antonyms, or quiz questions.
4. The app validates/parses responses, checks example meaning consistency, and
   computes quiz scores locally.

Prompt templates are in [`prompts/`](prompts/):
[example sentences](prompts/example_sentences.txt),
[synonyms and antonyms](prompts/synonyms_antonyms.txt), and
[quiz questions](prompts/quiz.txt).

## 3. Model name used

The app uses Groq model `llama-3.3-70b-versatile`, configured by the
`MODEL_NAME` constant in `app.py`.

## Setup and run locally

Use Python 3.10-3.13 with the pinned dependency versions in `requirements.txt`.

```powershell
cd vocab-flashcard-builder
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and replace `your_key_here` with your own Groq API key. Never commit
`.env`. Then run:

```powershell
streamlit run app.py
```

The app also works without a key for CSV preview, progress, and downloading;
AI-generation actions require a key. On Streamlit Community Cloud, open the
deployed app's **Settings → Secrets** and add:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

Do not put the key in source code or commit it.

## 4. Test results

| Check | Result | Notes |
|---|---|---|
| Python syntax / editor diagnostics | Pass | Checked after implementation. |
| Bundled CSV schema and allowed values | Pass | Included dataset is validated against all five required columns and allowed level/learned values. |
| Dependency installation in this workspace | Blocked (environment) | The available Python was 3.15.3; pinned pandas 2.2.3 attempted a source build, but Visual Studio Build Tools were unavailable. Use Python 3.10-3.13. |
| Full Streamlit interaction test | Not run | Requires launching the app in a browser. |
| Live Groq response test | Not run | Requires a valid user-provided API key and network access. |

Use the blank test log in [`test-log.md`](test-log.md) to record manual and
live-AI checks.

## 5. Improvement and re-test

| Before | Change | After | Did it help? |
|---|---|---|---|
| The example prompt could leave ambiguous word senses open to interpretation. | Added an explicit rule to use only the CSV meaning for ambiguous words such as “bank”, and require `meaning_used` in the JSON response. | The app compares that returned meaning with the CSV definition and flags possible mismatches. | Improves the prompt and adds a detectable consistency check; live model behavior still needs re-testing with a configured API key. |

## 6. Responsible AI checks

- Prompts require neutral, exam-appropriate content and prohibit offensive,
  violent, sexual, or discriminatory examples.
- The app sends only word, part of speech, meaning, and (for quiz generation)
  selected distractor words. It never sends the full CSV.
- Progress, filters, quiz scoring, and data validation are computed locally,
  not by the LLM.
- Users are warned not to upload personal or confidential data.
- Generated text is subject to errors; review it before relying on it for study.

## 7. Live app link

https://<your-app>.streamlit.app
