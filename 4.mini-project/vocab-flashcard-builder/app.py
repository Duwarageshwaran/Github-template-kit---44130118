"""Vocabulary Flashcard Builder powered by Streamlit and Groq."""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

MODEL_NAME = "llama-3.3-70b-versatile"
REQUIRED_COLUMNS = ["word", "part_of_speech", "meaning", "level", "learned"]
LEVELS = ["Basic", "Intermediate", "Advanced"]
LEARNED_VALUES = {"Yes", "No"}
APP_DIR = Path(__file__).resolve().parent
PROMPT_DIR = APP_DIR / "prompts"
SAMPLE_CSV = APP_DIR / "data" / "word_list.csv"

load_dotenv(APP_DIR / ".env")


def load_prompt(prompt_name: str) -> str:
    """Load a prompt template from the project's prompts directory."""
    return (PROMPT_DIR / prompt_name).read_text(encoding="utf-8")


def validate_df(df: pd.DataFrame) -> tuple[bool, str]:
    """Validate the required CSV columns and allowed categorical values."""
    if df.empty:
        return False, "The CSV file is empty or contains no data rows."

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        return False, f"Missing required columns: {', '.join(missing_columns)}."

    invalid_levels = df.loc[
        df["level"].isna() | ~df["level"].isin(LEVELS), "level"
    ].drop_duplicates()
    if not invalid_levels.empty:
        values = ", ".join(repr(value) for value in invalid_levels.tolist())
        return (
            False,
            f"Invalid level value(s): {values}. Allowed values: {', '.join(LEVELS)}.",
        )

    invalid_learned = df.loc[
        df["learned"].isna() | ~df["learned"].isin(LEARNED_VALUES), "learned"
    ].drop_duplicates()
    if not invalid_learned.empty:
        values = ", ".join(repr(value) for value in invalid_learned.tolist())
        return (
            False,
            f"Invalid learned value(s): {values}. Allowed values: Yes, No.",
        )

    return True, ""


def get_api_key() -> str | None:
    """Load the Groq key from Streamlit secrets or .env without exposing it."""
    api_key = None
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:  # no secrets file, or the key is not set
        api_key = None

    if not api_key:
        load_dotenv(APP_DIR / ".env")
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return None
    api_key = str(api_key).strip()
    if not api_key or api_key == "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":
        return None
    return api_key


@st.cache_resource
def get_client(api_key: str) -> Groq:
    """Return a cached Groq client for the configured API key."""
    return Groq(api_key=api_key)


def test_groq_connection(client: Groq) -> tuple[bool, str]:
    """Make a tiny request and return a safe, user-friendly connection result."""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Reply with OK."}],
            max_tokens=5,
            timeout=15,
        )
    except AuthenticationError:
        return False, "Groq rejected the API key. Check that it is valid and active."
    except RateLimitError:
        return False, "Groq rate limit reached. Wait briefly, then test again."
    except (APITimeoutError, APIConnectionError):
        return False, "Could not reach Groq. Check your network and try again."
    except APIStatusError as exc:
        return False, f"Groq could not complete the test (HTTP {exc.status_code})."

    if not response.choices or not response.choices[0].message.content:
        return False, "Groq returned an empty test response. Please try again."
    return True, "Groq connection successful."


def call_groq(client: Groq, prompt: str) -> str | None:
    """Send a JSON-mode chat completion and report API failures in the UI."""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.2,
            timeout=30,
        )
    except AuthenticationError:
        st.error("Groq authentication failed. Check the configured GROQ_API_KEY.")
        return None
    except RateLimitError:
        st.error("Groq rate limit reached. Wait briefly, then retry generation.")
        return None
    except APITimeoutError:
        st.error("The Groq request timed out. Please retry.")
        return None
    except APIConnectionError:
        st.error("Could not connect to Groq. Check your network and retry.")
        return None
    except APIStatusError as exc:
        st.error(f"Groq returned an API error (HTTP {exc.status_code}). Please retry.")
        return None
    except (TypeError, ValueError) as exc:
        st.error(f"Could not create the Groq request: {exc}")
        return None

    if not response.choices or not response.choices[0].message.content:
        st.warning("Groq returned an empty response. Please retry.")
        return None
    return response.choices[0].message.content


def parse_json_safely(response_text: str) -> Any | None:
    """Parse JSON after removing optional Markdown code fences."""
    content = response_text.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
    content = re.sub(r"\s*```$", "", content)
    if not content:
        st.warning("The AI response was empty. Please retry.")
        return None

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        st.error("The AI returned invalid JSON. Please retry generation.")
        return None


def check_meaning_consistency(csv_meaning: str, meaning_used: str) -> bool:
    """Return whether the AI meaning is sufficiently similar to the CSV meaning."""
    ratio = difflib.SequenceMatcher(
        None, csv_meaning.casefold().strip(), meaning_used.casefold().strip()
    ).ratio()
    return ratio >= 0.78


def _row_key(row: pd.Series) -> str:
    """Build a stable cache key from the fields sent to the model."""
    return json.dumps(
        [str(row["word"]), str(row["part_of_speech"]), str(row["meaning"])],
        ensure_ascii=False,
    )


def _row_payload(row: pd.Series) -> dict[str, str]:
    """Select only the vocabulary fields needed by an AI prompt."""
    return {
        "word": str(row["word"]),
        "part_of_speech": str(row["part_of_speech"]),
        "meaning": str(row["meaning"]),
    }


def _contains_word(text: str, word: str) -> bool:
    """Check for the exact vocabulary token, ignoring case."""
    return re.search(
        rf"(?<!\w){re.escape(word)}(?!\w)", text, flags=re.IGNORECASE
    ) is not None


def generate_examples(client: Groq, row: pd.Series) -> dict[str, Any] | None:
    """Generate and cache two example sentences for one vocabulary row."""
    cache = st.session_state.setdefault("examples_cache", {})
    key = _row_key(row)
    if key in cache:
        return cache[key]

    try:
        prompt = load_prompt("example_sentences.txt").replace(
            "{word_data}", json.dumps(_row_payload(row), ensure_ascii=False)
        )
    except OSError as exc:
        st.error(f"Could not load the example-sentence prompt: {exc}")
        return None

    response_text = call_groq(client, prompt)
    if response_text is None:
        return None
    result = parse_json_safely(response_text)
    if not isinstance(result, dict):
        st.error("The example response must be a JSON object. Please retry.")
        return None

    sentences = result.get("sentences")
    if (
        result.get("word") != str(row["word"])
        or not isinstance(result.get("meaning_used"), str)
        or not result["meaning_used"].strip()
        or not isinstance(sentences, list)
        or len(sentences) != 2
        or not all(isinstance(sentence, str) and sentence.strip() for sentence in sentences)
        or not all(_contains_word(sentence, str(row["word"])) for sentence in sentences)
    ):
        st.error(
            "The example response must include the requested word, meaning_used, "
            "and exactly two non-empty sentences. Please retry."
        )
        return None

    cache[key] = result
    return result


def generate_synonyms(client: Groq, row: pd.Series) -> dict[str, list[str]] | None:
    """Generate and cache synonyms and antonyms for one vocabulary row."""
    cache = st.session_state.setdefault("synonyms_cache", {})
    key = _row_key(row)
    if key in cache:
        return cache[key]

    try:
        prompt = load_prompt("synonyms_antonyms.txt").replace(
            "{word_data}", json.dumps(_row_payload(row), ensure_ascii=False)
        )
    except OSError as exc:
        st.error(f"Could not load the synonyms prompt: {exc}")
        return None

    response_text = call_groq(client, prompt)
    if response_text is None:
        return None
    result = parse_json_safely(response_text)
    if not isinstance(result, dict) or result.get("word") != str(row["word"]):
        st.error("The synonym response must include the requested word. Please retry.")
        return None

    synonyms = result.get("synonyms")
    antonyms = result.get("antonyms")
    if (
        not isinstance(synonyms, list)
        or not isinstance(antonyms, list)
        or not all(isinstance(item, str) for item in synonyms + antonyms)
    ):
        st.error(
            "The synonym response must contain string lists for synonyms and antonyms. "
            "Please retry."
        )
        return None

    cleaned = {
        "synonyms": [item.strip() for item in synonyms if item.strip()],
        "antonyms": [item.strip() for item in antonyms if item.strip()],
    }
    cache[key] = cleaned
    return cleaned


def generate_quiz(
    client: Groq, selected_words: pd.DataFrame, word_bank: pd.DataFrame
) -> list[dict[str, Any]] | None:
    """Generate one validated fill-in-the-blank question per selected word."""
    targets = [
        _row_payload(row)
        for _, row in selected_words[["word", "part_of_speech", "meaning"]].iterrows()
    ]
    cache_key = json.dumps(targets, ensure_ascii=False, sort_keys=True)
    cache = st.session_state.setdefault("quiz_cache", {})
    if cache_key in cache:
        return cache[cache_key]

    available_words = sorted(
        {
            str(word)
            for word in word_bank["word"].dropna().tolist()
            if str(word).strip()
        }
    )
    quiz_input = []
    candidate_map: dict[str, set[str]] = {}
    for target in targets:
        candidates = [
            word for word in available_words if word.casefold() != target["word"].casefold()
        ]
        if len(candidates) < 3:
            st.warning("At least four distinct words are needed to create quiz options.")
            return None
        distractors = random.sample(candidates, 3)
        candidate_map[target["word"]] = set(distractors)
        quiz_input.append({**target, "distractor_candidates": distractors})

    try:
        prompt = load_prompt("quiz.txt").replace(
            "{quiz_data}", json.dumps(quiz_input, ensure_ascii=False)
        )
    except OSError as exc:
        st.error(f"Could not load the quiz prompt: {exc}")
        return None

    response_text = call_groq(client, prompt)
    if response_text is None:
        return None
    result = parse_json_safely(response_text)
    if not isinstance(result, dict) or not isinstance(result.get("questions"), list):
        st.error("The quiz response must contain a questions list. Please retry.")
        return None

    questions = result["questions"]
    if len(questions) != len(targets):
        st.error("The quiz response did not contain one question per selected word.")
        return None

    validated_questions: list[dict[str, Any]] = []
    for target, question in zip(targets, questions):
        if not isinstance(question, dict):
            st.error("A quiz question was not a JSON object. Please retry.")
            return None
        text = question.get("question")
        options = question.get("options")
        answer = question.get("answer")
        if (
            not isinstance(text, str)
            or "_____" not in text
            or _contains_word(text, target["word"])
            or not isinstance(options, list)
            or len(options) != 4
            or not all(isinstance(option, str) for option in options)
            or len({option.casefold() for option in options}) != 4
            or answer != target["word"]
            or answer not in options
        ):
            st.error(
                f"The quiz question for '{target['word']}' has invalid options or answer. "
                "Please retry."
            )
            return None
        if not set(options) - {answer} <= candidate_map[target["word"]]:
            st.error(
                f"The quiz distractors for '{target['word']}' were not selected from "
                "the supplied word list. Please retry."
            )
            return None

        shuffled_options = list(options)
        random.shuffle(shuffled_options)
        validated_questions.append(
            {"question": text.strip(), "options": shuffled_options, "answer": answer}
        )

    cache[cache_key] = validated_questions
    return validated_questions


def render_progress(df: pd.DataFrame) -> None:
    """Render pandas-calculated learning totals and level breakdown."""
    total = len(df)
    learned = int(df["learned"].eq("Yes").sum())
    unlearned = int(df["learned"].eq("No").sum())
    percent_learned = float(df["learned"].eq("Yes").mean() * 100) if total else 0.0

    metric_columns = st.columns(4)
    metric_columns[0].metric("Total words", total)
    metric_columns[1].metric("Learned", learned)
    metric_columns[2].metric("Unlearned", unlearned)
    metric_columns[3].metric("% learned", f"{percent_learned:.1f}%")
    st.progress(percent_learned / 100)

    breakdown = (
        df.assign(is_learned=df["learned"].eq("Yes"))
        .groupby("level", observed=False)
        .agg(
            total_words=("word", "size"),
            learned=("is_learned", "sum"),
        )
        .reindex(LEVELS, fill_value=0)
    )
    breakdown["unlearned"] = breakdown["total_words"] - breakdown["learned"]
    breakdown["percent_learned"] = (
        breakdown["learned"].div(breakdown["total_words"].replace(0, pd.NA)).fillna(0) * 100
    ).round(1)
    st.subheader("Progress by level")
    st.dataframe(breakdown, use_container_width=True)


def _toggle_card() -> None:
    st.session_state["card_flipped"] = not st.session_state.get("card_flipped", False)


def _move_card(offset: int) -> None:
    st.session_state["card_index"] = st.session_state.get("card_index", 0) + offset
    st.session_state["card_flipped"] = False


def _mark_current_as_learned(row_index: int) -> None:
    df = st.session_state["vocab_df"]
    df.loc[row_index, "learned"] = "Yes"
    st.session_state["vocab_df"] = df
    st.session_state["card_flipped"] = False


def render_flashcards(study_df: pd.DataFrame, client: Groq | None) -> None:
    """Render a navigable flashcard and its cached AI-generated study details."""
    if study_df.empty:
        st.info("No unlearned words match the selected level filters.")
        return

    index = min(max(int(st.session_state.get("card_index", 0)), 0), len(study_df) - 1)
    st.session_state["card_index"] = index
    row = study_df.iloc[index]
    row_index = study_df.index[index]
    key = _row_key(row)
    flipped = st.session_state.get("card_flipped", False)

    with st.container(border=True):
        if flipped:
            st.subheader("Meaning")
            st.write(str(row["meaning"]))
        else:
            st.caption("Word")
            st.title(str(row["word"]))
            st.write(str(row["part_of_speech"]))
    st.caption(f"Card {index + 1} of {len(study_df)}")

    navigation = st.columns([1, 1, 2, 1, 1])
    navigation[0].button(
        "Previous",
        disabled=index == 0,
        on_click=_move_card,
        args=(-1,),
        use_container_width=True,
    )
    navigation[1].button(
        "Next",
        disabled=index >= len(study_df) - 1,
        on_click=_move_card,
        args=(1,),
        use_container_width=True,
    )
    navigation[2].button(
        "Flip" if not flipped else "Show front",
        on_click=_toggle_card,
        use_container_width=True,
    )
    navigation[3].button(
        "Mark as learned",
        on_click=_mark_current_as_learned,
        args=(row_index,),
        use_container_width=True,
        disabled=row["learned"] == "Yes",
    )

    if not flipped:
        return

    if client is None:
        st.info("Add a Groq API key to generate examples, synonyms, and antonyms.")
        return

    attempted = st.session_state.setdefault("flashcard_ai_attempted", set())
    retry = st.button("Retry AI details", key=f"retry_details_{hash(key)}")
    if key not in attempted or retry:
        attempted.add(key)
        examples = generate_examples(client, row)
        synonyms = generate_synonyms(client, row)
    else:
        examples = st.session_state.get("examples_cache", {}).get(key)
        synonyms = st.session_state.get("synonyms_cache", {}).get(key)

    if examples:
        if not check_meaning_consistency(str(row["meaning"]), examples["meaning_used"]):
            st.warning("Possible meaning mismatch")
            meanings = st.columns(2)
            meanings[0].markdown("**CSV meaning**")
            meanings[0].write(str(row["meaning"]))
            meanings[1].markdown("**Meaning used by AI**")
            meanings[1].write(examples["meaning_used"])
        st.markdown("**Example sentences**")
        for sentence in examples["sentences"]:
            st.write(f"- {sentence}")
    elif key in attempted:
        st.info("Example sentences are unavailable. Use Retry AI details to try again.")

    if synonyms:
        st.markdown("**Synonyms**")
        st.write(", ".join(synonyms["synonyms"]) if synonyms["synonyms"] else "None returned")
        st.markdown("**Antonyms**")
        st.write(", ".join(synonyms["antonyms"]) if synonyms["antonyms"] else "None returned")
    elif key in attempted:
        st.info("Synonyms and antonyms are unavailable. Use Retry AI details to try again.")


def render_quiz(
    study_df: pd.DataFrame, word_bank: pd.DataFrame, client: Groq | None
) -> None:
    """Render the generated quiz and calculate submitted scores in Python."""
    if study_df.empty:
        st.info("No unlearned words match the selected level filters.")
        return
    if client is None:
        st.info("Add a Groq API key to generate a quiz.")
        return

    if st.button("Generate / retry quiz", key="generate_quiz"):
        quiz = generate_quiz(client, study_df, word_bank)
        if quiz is not None:
            st.session_state["active_quiz"] = quiz
            st.session_state["quiz_result"] = None
            st.session_state["quiz_round"] = st.session_state.get("quiz_round", 0) + 1

    quiz = st.session_state.get("active_quiz")
    if not quiz:
        st.caption("Generate a quiz to begin. Your score is calculated in Python.")
        return

    quiz_id = hashlib.sha256(
        (
            json.dumps(quiz, sort_keys=True, ensure_ascii=False)
            + str(st.session_state.get("quiz_round", 0))
        ).encode("utf-8")
    ).hexdigest()[:10]
    for question_index, question in enumerate(quiz):
        st.markdown(f"**{question_index + 1}. {question['question']}**")
        st.radio(
            "Choose an answer",
            question["options"],
            index=None,
            key=f"quiz_{quiz_id}_{question_index}",
            label_visibility="collapsed",
        )

    if st.button("Submit quiz", key=f"submit_quiz_{quiz_id}"):
        selected_answers = [
            st.session_state.get(f"quiz_{quiz_id}_{index}")
            for index in range(len(quiz))
        ]
        score = sum(
            answer == question["answer"]
            for answer, question in zip(selected_answers, quiz)
        )
        st.session_state["quiz_result"] = (score, selected_answers)

    result = st.session_state.get("quiz_result")
    if result:
        score, selected_answers = result
        st.metric("Quiz score", f"{score} / {len(quiz)}")
        for index, (question, answer) in enumerate(zip(quiz, selected_answers), start=1):
            if answer == question["answer"]:
                st.success(f"Question {index}: Correct")
            else:
                st.error(
                    f"Question {index}: Incorrect. Correct answer: {question['answer']}"
                )


def _request_sample_load() -> None:
    """Schedule loading the bundled sample instead of the current upload."""
    st.session_state["load_sample_requested"] = True
    st.session_state["prefer_sample"] = True


def _upload_changed() -> None:
    """Prefer a newly selected upload over a previously selected sample."""
    st.session_state["prefer_sample"] = False


def _store_dataset(df: pd.DataFrame, source_id: str) -> None:
    """Store a new validated dataset and reset data-dependent UI state."""
    if st.session_state.get("dataset_id") == source_id:
        return
    st.session_state["vocab_df"] = df.loc[:, REQUIRED_COLUMNS].copy().reset_index(drop=True)
    st.session_state["dataset_id"] = source_id
    st.session_state["card_index"] = 0
    st.session_state["card_flipped"] = False
    st.session_state["examples_cache"] = {}
    st.session_state["synonyms_cache"] = {}
    st.session_state["quiz_cache"] = {}
    st.session_state["active_quiz"] = None
    st.session_state["quiz_result"] = None
    st.session_state["flashcard_ai_attempted"] = set()


def _read_and_validate_csv(csv_bytes: bytes, source_label: str) -> None:
    """Read CSV bytes, validate them, and store the normalized dataset."""
    try:
        frame = pd.read_csv(io.BytesIO(csv_bytes))
    except pd.errors.EmptyDataError:
        st.error("The CSV file is empty.")
        st.session_state.pop("vocab_df", None)
        st.session_state["dataset_id"] = None
        return
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        st.error(f"Could not read the CSV file: {exc}")
        st.session_state.pop("vocab_df", None)
        st.session_state["dataset_id"] = None
        return

    valid, message = validate_df(frame)
    if not valid:
        st.error(message)
        st.session_state.pop("vocab_df", None)
        st.session_state["dataset_id"] = None
        return
    _store_dataset(frame, source_label)


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(page_title="Vocabulary Flashcard Builder", layout="wide")
    st.title("Vocabulary Flashcard Builder")
    st.caption(f"AI model: `{MODEL_NAME}`")
    st.info("Do not upload personal or confidential data.")

    with st.sidebar:
        st.header("Study setup")
        uploaded_file = st.file_uploader(
            "Upload your word list CSV",
            type="csv",
            key="csv_upload",
            on_change=_upload_changed,
            help="Required columns: word, part_of_speech, meaning, level, learned.",
        )
        st.button(
            "Use sample CSV",
            on_click=_request_sample_load,
            use_container_width=True,
        )

        if st.session_state.pop("load_sample_requested", False):
            try:
                _read_and_validate_csv(SAMPLE_CSV.read_bytes(), "sample")
            except OSError as exc:
                st.error(f"Could not read the bundled sample CSV: {exc}")
        elif uploaded_file is not None and not st.session_state.get("prefer_sample", False):
            upload_bytes = uploaded_file.getvalue()
            source_id = hashlib.sha256(upload_bytes).hexdigest()
            if st.session_state.get("dataset_id") != source_id:
                _read_and_validate_csv(upload_bytes, source_id)

        api_key = get_api_key()
        client = get_client(api_key) if api_key else None
        st.subheader("API status")
        if client is None:
            st.caption("Key missing")
            st.error(
                "GROQ_API_KEY not found. Add it to .env (local) or Streamlit Secrets (deployed)."
            )
        else:
            st.caption("Key loaded")

        if st.button("Test connection", disabled=client is None, use_container_width=True):
            connected, connection_message = test_groq_connection(client)
            if connected:
                st.success(connection_message)
            else:
                st.error(connection_message)

        df = st.session_state.get("vocab_df")
        if df is None:
            st.caption("Upload a CSV or load the sample to begin.")
            levels = st.multiselect("Filter by level", LEVELS, default=LEVELS)
            st.slider("Number of words to study", 1, 1, 1, disabled=True)
            study_df = pd.DataFrame(columns=REQUIRED_COLUMNS)
        else:
            levels = st.multiselect("Filter by level", LEVELS, default=LEVELS)
            filtered_unlearned = df.loc[
                df["learned"].eq("No") & df["level"].isin(levels)
            ]
            if filtered_unlearned.empty:
                st.caption("No unlearned words match these levels.")
                st.slider("Number of words to study", 1, 1, 1, disabled=True)
                study_df = filtered_unlearned
            else:
                count = st.slider(
                    "Number of words to study",
                    min_value=1,
                    max_value=len(filtered_unlearned),
                    value=min(10, len(filtered_unlearned)),
                )
                study_df = filtered_unlearned.head(count)

    data_tab, cards_tab, quiz_tab, download_tab = st.tabs(
        ["Data and Progress", "Flashcards", "Quiz", "Download"]
    )
    df = st.session_state.get("vocab_df")

    with data_tab:
        if df is None:
            st.info("Upload a CSV or choose Use sample CSV in the sidebar.")
        else:
            st.subheader("Word list preview")
            st.dataframe(df, use_container_width=True, hide_index=True)
            render_progress(df)

    with cards_tab:
        if df is None:
            st.info("Load a word list to create flashcards.")
        else:
            render_flashcards(study_df, client)

    with quiz_tab:
        if df is None:
            st.info("Load a word list to create a revision quiz.")
        else:
            render_quiz(study_df, df, client)

    with download_tab:
        if df is None:
            st.info("Load a word list before downloading an updated CSV.")
        else:
            csv_data = df.loc[:, REQUIRED_COLUMNS].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download updated CSV",
                data=csv_data,
                file_name="vocabulary_word_list.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
