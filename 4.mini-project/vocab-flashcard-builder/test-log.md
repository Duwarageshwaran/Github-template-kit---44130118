# Test Log

Fill in **Actual** and **Pass/Fail** after running each test. Do not use a real
API key in this file.

| ID | Input | Expected | Actual | Pass/Fail |
|---|---|---|---|---|
| T01 | Empty CSV file | Clear error says the CSV is empty; app remains usable. |  |  |
| T02 | CSV missing `meaning` column | Clear error names the missing required column. |  |  |
| T03 | Row with level `Expert` | Clear error reports the invalid level and allowed values. |  |  |
| T04 | Row with learned value `Maybe` | Clear error reports invalid learned value; only Yes/No accepted. |  |  |
| T05 | Word `bank`, CSV meaning “financial institution” | Example uses the financial meaning; mismatched `meaning_used` gets a warning and both meanings are shown. |  |  |
| T06 | Misspelt word `recieve` | The prompt keeps the supplied spelling; malformed output is rejected clearly. |  |  |
| T07 | AI returns malformed JSON | Clear invalid-JSON error and retry action; no stack trace. |  |  |
| T08 | No `GROQ_API_KEY` in Secrets or `.env` | API status explains missing key and AI generation controls are disabled. |  |  |
| T09 | All rows have learned=`Yes` | No unlearned words message; flashcard and quiz generation are unavailable. |  |  |
| T10 | Quiz response has answer absent from options | Quiz response is rejected with a clear validation message. |  |  |
| T11 | Valid CSV with all three levels and mixed learned values | Preview, level filter, metrics, and per-level breakdown match the CSV. |  |  |
| T12 | Mark an unlearned card as learned, then download | Learned value changes to Yes, progress updates, and download preserves the five columns in order. |  |  |

## Prompt improvement

| Before | Change | After | Did it help? |
|---|---|---|---|
|  |  |  |  |

## Synonym dictionary check

Compare model suggestions to a trusted learner dictionary or thesaurus; record
the dictionary consulted and whether the result fits the supplied meaning.

| # | Word | Expected synonym | Expected antonym | Dictionary / notes | Pass/Fail |
|---|---|---|---|---|---|
| 1 | achieve |  |  |  |  |
| 2 | analyze |  |  |  |  |
| 3 | compare |  |  |  |  |
| 4 | efficient |  |  |  |  |
| 5 | flexible |  |  |  |  |
| 6 | mitigate |  |  |  |  |
| 7 | scrutinize |  |  |  |  |
| 8 | resilient |  |  |  |  |
| 9 | profound |  |  |  |  |
| 10 | ubiquitous |  |  |  |  |
