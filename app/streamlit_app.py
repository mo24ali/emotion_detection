import json
import pickle
import sys
import textwrap
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.cleaner import clean_text  # noqa: E402

TOKENIZER_DIR = PROJECT_ROOT / "artifacts" / "tokenizer"
MODEL_BASE_DIR = PROJECT_ROOT / "artifacts" / "models"
TOKENIZER_PATH = TOKENIZER_DIR / "tokenizer.pkl"
CONFIG_PATH = TOKENIZER_DIR / "preprocessing_config.json"

MAX_FILE_SIZE_MB = 10
MAX_MESSAGES = 10000
SHORT_TEXT_WORD_LIMIT = 3
OOV_WARNING_THRESHOLD = 0.50

MODEL_OPTIONS = {
    "Skip-Gram + LSTM": "skipgram_lstm",
    "Skip-Gram + SimpleRNN": "skipgram_simple_rnn",
}

BUSINESS_ACTIONS = {
    "sadness": {
        "title": "Empathetic customer support",
        "action": (
            "Respond with empathy, acknowledge the customer's "
            "negative experience and consider a commercial gesture."
        ),
        "icon": "💙",
    },
    "joy": {
        "title": "Customer loyalty",
        "action": (
            "Thank the customer, encourage a review and consider "
            "offering a loyalty reward."
        ),
        "icon": "🎉",
    },
    "love": {
        "title": "Customer ambassador program",
        "action": (
            "Recognize the customer's enthusiasm and consider "
            "inviting them to become a brand ambassador."
        ),
        "icon": "❤️",
    },
    "anger": {
        "title": "Priority support escalation",
        "action": (
            "Escalate the issue to the support team, acknowledge "
            "the complaint and prioritize its resolution."
        ),
        "icon": "🚨",
    },
    "fear": {
        "title": "Reassurance and dedicated assistance",
        "action": (
            "Provide clear information, reassure the customer "
            "and offer dedicated assistance."
        ),
        "icon": "🤝",
    },
    "surprise": {
        "title": "Manual analysis and product feedback",
        "action": (
            "Review the customer's unexpected experience and "
            "consider collecting feedback for product improvement."
        ),
        "icon": "💡",
    },
}


# ============================================================
# 2. PAGE CONFIG & THEME-ADAPTIVE STYLING
# ============================================================

st.set_page_config(
    page_title="Emotion AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
:root {
    --bg-glow-1: #e5eaff;
    --bg-glow-2: #fce5ff;
    --bg-grad-start: #f8faff;
    --bg-grad-end: #f5f3ff;
    --sidebar-grad-start: #eef1ff;
    --sidebar-grad-end: #f8edff;
    --border-subtle: #e2e5f5;
    --surface-card: rgba(255, 255, 255, 0.85);
    --surface-chat: rgba(255, 255, 255, 0.90);
    --surface-result: linear-gradient(120deg, #e9edff, #f8eaff);
    --border-result: #dedcff;
    --text-primary: #272b42;
    --text-secondary: #5c627d;
    --text-muted: #868ca6;
    --accent: #6954ce;
    --shadow-card: 0 4px 15px rgba(75, 85, 150, 0.06);
}

@media (prefers-color-scheme: dark) {
    :root {
        --bg-glow-1: rgba(71, 118, 230, 0.20);
        --bg-glow-2: rgba(214, 93, 177, 0.16);
        --bg-grad-start: #0e111a;
        --bg-grad-end: #141221;
        --sidebar-grad-start: #141826;
        --sidebar-grad-end: #1b162b;
        --border-subtle: rgba(148, 163, 219, 0.18);
        --surface-card: rgba(24, 28, 43, 0.82);
        --surface-chat: rgba(26, 30, 47, 0.88);
        --surface-result: linear-gradient(120deg, rgba(82, 121, 237, 0.22), rgba(146, 85, 219, 0.22));
        --border-result: rgba(155, 135, 245, 0.35);
        --text-primary: #eef1ff;
        --text-secondary: #b8bed8;
        --text-muted: #8b91ad;
        --accent: #b49bff;
        --shadow-card: 0 6px 20px rgba(0, 0, 0, 0.35);
    }
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, var(--bg-glow-1) 0%, transparent 42%),
        radial-gradient(ellipse at 90% 10%, var(--bg-glow-2) 0%, transparent 38%),
        linear-gradient(135deg, var(--bg-grad-start) 0%, var(--bg-grad-end) 100%);
    color: var(--text-primary);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--sidebar-grad-start), var(--sidebar-grad-end));
    border-right: 1px solid var(--border-subtle);
}

.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    letter-spacing: -1.5px;
    background: linear-gradient(90deg, #5b86ff, #9d6bff, #e372c3);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.3rem;
}

.hero-subtitle {
    text-align: center;
    color: var(--text-secondary);
    font-size: 1.05rem;
    margin-bottom: 2rem;
}

div[data-testid="stChatMessage"] {
    background: var(--surface-chat);
    border: 1px solid var(--border-subtle);
    border-radius: 20px;
    padding: 1rem;
    box-shadow: var(--shadow-card);
    margin-bottom: 1rem;
}

div[data-testid="stChatMessage"],
div[data-testid="stChatMessage"] p,
div[data-testid="stMarkdownContainer"] {
    color: var(--text-primary);
}

div[data-testid="stChatInput"] {
    border-radius: 22px;
}

.stButton > button,
.stDownloadButton > button {
    border: none;
    border-radius: 14px;
    background: linear-gradient(100deg, #5279ed, #9255db);
    color: #ffffff;
    font-weight: 600;
    padding: 0.6rem 1.2rem;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    color: #ffffff;
    border: none;
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(110, 90, 220, 0.35);
}

.emotion-result {
    background: var(--surface-result);
    border: 1px solid var(--border-result);
    border-radius: 18px;
    padding: 18px;
    margin: 12px 0;
    box-shadow: var(--shadow-card);
}

.emotion-kicker {
    color: var(--text-muted);
    font-size: 0.85rem;
    letter-spacing: 0.04em;
}

.emotion-heading {
    font-size: 1.8rem;
    font-weight: 800;
    color: var(--accent);
    margin: 5px 0;
}

.emotion-confidence {
    color: var(--text-secondary);
}

.action-title {
    color: var(--accent);
    font-size: 1.15rem;
    font-weight: 700;
}

.action-body {
    color: var(--text-secondary);
    margin-top: 10px;
    margin-bottom: 0;
}

.info-card {
    background: var(--surface-card);
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 18px;
    margin: 10px 0;
    box-shadow: var(--shadow-card);
}

.info-card h3 {
    color: var(--accent);
    margin-top: 0;
}

.info-card p,
.info-meta {
    color: var(--text-secondary);
    margin-bottom: 0;
}

.welcome-box {
    text-align: center;
    padding: 20px 0 30px;
}

.welcome-box h2 {
    color: var(--text-primary);
}

.welcome-box p {
    color: var(--text-muted);
}

.footer {
    text-align: center;
    color: var(--text-muted);
    font-size: 0.8rem;
    margin-top: 3rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# 3. ARTIFACT LOADING & VALIDATION
# ============================================================

def find_model_file(model_directory: Path) -> Path:
    for candidate in (
        model_directory / "best_model.keras",
        model_directory / "final_model.keras",
    ):
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"No saved model found in: {model_directory}\n"
        "Expected best_model.keras or final_model.keras."
    )


@st.cache_resource
def load_model(model_path: str):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Selected model does not exist: {path}")
    return tf.keras.models.load_model(path)


@st.cache_resource
def load_tokenizer():
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_PATH}")
    with open(TOKENIZER_PATH, "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Configuration not found: {CONFIG_PATH}")
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def get_label_mapping(cfg: dict) -> dict[int, str]:
    mapping = cfg.get("label_mapping")
    if not mapping:
        raise ValueError("Missing label_mapping in preprocessing_config.json.")

    converted = {
        int(class_id): str(label).strip().lower()
        for class_id, label in mapping.items()
    }
    if set(converted.keys()) != set(range(6)):
        raise ValueError("The label mapping must contain class IDs 0 through 5.")

    return converted


try:
    tokenizer = load_tokenizer()
    config = load_config()
    LABEL_MAPPING = get_label_mapping(config)
except Exception as error:
    st.error(f"Unable to load preprocessing artifacts: {error}")
    st.stop()


# ============================================================
# 4. PREDICTION & FILE HELPERS
# ============================================================

def analyze_text_quality(message: str):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a non-empty message.")

    cleaned = clean_text(message)
    if not cleaned:
        raise ValueError("The message contains no usable text after preprocessing.")

    words = cleaned.split()
    warnings = []

    if len(words) < SHORT_TEXT_WORD_LIMIT:
        warnings.append(
            "This message is very short. Its prediction may be "
            "less reliable because it contains little context."
        )

    vocabulary = tokenizer.word_index
    known_words = [word for word in words if word in vocabulary]
    oov_ratio = (len(words) - len(known_words)) / len(words)

    if oov_ratio >= OOV_WARNING_THRESHOLD:
        warnings.append(
            f"{oov_ratio:.0%} of the words are outside the "
            "training vocabulary. The prediction may be unreliable."
        )

    if not known_words:
        warnings.append("None of the words were found in the training vocabulary.")

    return cleaned, warnings, oov_ratio


def predict_messages(messages: list[str]) -> list[dict]:
    if not messages:
        raise ValueError("No messages were provided.")

    results = []
    for original_message in messages:
        cleaned, warnings, oov_ratio = analyze_text_quality(original_message)
        results.append(
            {
                "message": original_message,
                "cleaned_message": cleaned,
                "warnings": warnings,
                "oov_ratio": oov_ratio,
            }
        )

    sequences = tokenizer.texts_to_sequences([item["cleaned_message"] for item in results])
    padded_sequences = pad_sequences(
        sequences,
        maxlen=int(config["max_length"]),
        padding=config.get("padding_type", config.get("padding", "post")),
        truncating=config.get("truncating_type", config.get("truncating", "post")),
    )

    probabilities = model.predict(padded_sequences, verbose=0)
    if probabilities.ndim != 2 or probabilities.shape[1] != 6:
        raise ValueError(
            "The selected model must return six class probabilities. "
            f"Received output shape: {probabilities.shape}"
        )
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("The model returned invalid numerical predictions.")

    for result, scores in zip(results, probabilities):
        predicted_class = int(np.argmax(scores))
        if predicted_class not in LABEL_MAPPING:
            raise ValueError(f"Unknown predicted class: {predicted_class}")

        emotion = LABEL_MAPPING[predicted_class]
        if emotion not in BUSINESS_ACTIONS:
            raise ValueError(f"No business action configured for {emotion}.")

        result["emotion"] = emotion
        result["confidence"] = float(scores[predicted_class])
        result["probabilities"] = {LABEL_MAPPING[i]: float(scores[i]) for i in range(6)}
        result["business_action"] = BUSINESS_ACTIONS[emotion]

    return results


def validate_uploaded_file(uploaded_file) -> str:
    if uploaded_file is None:
        raise ValueError("Please upload a file.")

    extension = Path(uploaded_file.name).suffix.lower()
    if extension not in [".txt", ".csv"]:
        raise ValueError("Unsupported file format. Please upload a TXT or CSV file.")
    if uploaded_file.size == 0:
        raise ValueError("The uploaded file is empty.")
    if uploaded_file.size > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise ValueError(f"File too large. Maximum size: {MAX_FILE_SIZE_MB} MB.")

    return extension


def read_txt_file(uploaded_file) -> list[str]:
    content = uploaded_file.getvalue()
    for encoding in ["utf-8-sig", "utf-8", "cp1252"]:
        try:
            decoded = content.decode(encoding)
            messages = [line.strip() for line in decoded.splitlines() if line.strip()]
            if not messages:
                raise ValueError("No valid messages found. Add one message per line.")
            return messages
        except UnicodeDecodeError:
            continue

    raise ValueError("Unable to decode TXT file. Please use UTF-8 encoding.")


def read_csv_file(uploaded_file) -> pd.DataFrame:
    content = uploaded_file.getvalue()
    dataframe = None

    for encoding in ["utf-8-sig", "utf-8", "cp1252"]:
        try:
            dataframe = pd.read_csv(BytesIO(content), encoding=encoding, on_bad_lines="error")
            break
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            raise ValueError("CSV file does not contain a header or data.")
        except pd.errors.ParserError:
            raise ValueError("Malformed CSV. Check its column separators and structure.")

    if dataframe is None:
        raise ValueError("Unable to decode CSV. Please use UTF-8 encoding.")
    if dataframe.empty:
        raise ValueError("CSV file contains no data rows.")
    if len(dataframe.columns) == 0:
        raise ValueError("CSV file contains no columns.")

    dataframe.columns = [str(col).strip() for col in dataframe.columns]
    if any(not col or col.startswith("Unnamed:") for col in dataframe.columns):
        raise ValueError("Invalid CSV header. Every column must have a valid name.")
    if dataframe.columns.duplicated().any():
        raise ValueError("CSV contains duplicate column names. Rename them.")

    return dataframe


def display_prediction(result: dict) -> None:
    emotion = result["emotion"].capitalize()
    confidence = result["confidence"]
    action = result["business_action"]

    st.markdown(
        textwrap.dedent(
            f"""
            <div class="emotion-result">
                <div class="emotion-kicker">DETECTED EMOTION</div>
                <div class="emotion-heading">✨ {emotion}</div>
                <div class="emotion-confidence">Confidence: {confidence:.2%}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    for warning in result.get("warnings", []):
        st.warning(warning)

    st.markdown("#### Emotion probability distribution")
    probability_df = (
        pd.DataFrame(
            [
                {"Emotion": label.capitalize(), "Probability": prob}
                for label, prob in result["probabilities"].items()
            ]
        )
        .sort_values("Probability", ascending=False)
    )

    for _, row in probability_df.iterrows():
        st.write(f"**{row['Emotion']} — {row['Probability']:.2%}**")
        st.progress(float(np.clip(row["Probability"], 0, 1)))

    st.markdown("#### Recommended business action")
    st.markdown(
        textwrap.dedent(
            f"""
            <div class="emotion-result">
                <div class="action-title">{action["icon"]} {action["title"]}</div>
                <p class="action-body">{action["action"]}</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


# ============================================================
# 5. SIDEBAR & MODEL SELECTION
# ============================================================

with st.sidebar:
    st.markdown("## ✨ Emotion AI")
    st.caption("Customer emotion intelligence assistant")
    st.divider()

    st.markdown("### Select your model")
    selected_model_name = st.selectbox(
        "Deep learning architecture",
        options=list(MODEL_OPTIONS.keys()),
        index=0,
    )
    selected_model_dir = MODEL_BASE_DIR / MODEL_OPTIONS[selected_model_name]

    try:
        selected_model_path = find_model_file(selected_model_dir)
        model = load_model(str(selected_model_path))
        st.success("Model loaded successfully.")
    except Exception as error:
        st.error(f"Model loading failed: {error}")
        st.stop()

    st.caption(f"Model: {selected_model_path.name}")
    st.divider()

    st.markdown("### Navigation")
    page = st.radio(
        "Choose a workspace",
        ["AI Chat", "Batch Analysis", "About"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### Model information")
    st.markdown(
        textwrap.dedent(
            f"""
            <div class="info-card">
                <b>Architecture</b><br>
                <span class="info-meta">{selected_model_name}</span>
                <br><br>
                <b>Task</b><br>
                <span class="info-meta">Six-class emotion classification</span>
                <br><br>
                <b>Classes</b><br>
                <span class="info-meta">Sadness, Joy, Love, Anger, Fear, Surprise</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ============================================================
# 6. SESSION STATE & WORKSPACES
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_message" not in st.session_state:
    st.session_state.pending_message = None


if page == "AI Chat":
    st.markdown('<div class="hero-title">Understand every emotion.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-subtitle">'
        "Chat with your AI assistant and discover the emotions behind customer messages."
        "</div>",
        unsafe_allow_html=True,
    )

    if not st.session_state.messages:
        st.markdown(
            textwrap.dedent(
                """
                <div class="welcome-box">
                    <div style="font-size:3.5rem;">💬</div>
                    <h2>Hello! How can I help?</h2>
                    <p>Send me a customer message and I'll analyze its emotion.</p>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        st.markdown("#### Try a sample message:")
        suggestions = [
            "I absolutely love your product!",
            "I am very disappointed with this service.",
            "I am worried about my recent order.",
        ]
        columns = st.columns(3)
        for index, suggestion in enumerate(suggestions):
            with columns[index]:
                if st.button(suggestion, key=f"suggestion_{index}", use_container_width=True):
                    st.session_state.pending_message = suggestion
                    st.rerun()

    for chat in st.session_state.messages:
        with st.chat_message(chat["role"]):
            st.markdown(chat["content"])
            if chat["role"] == "assistant" and chat.get("result") is not None:
                display_prediction(chat["result"])

    prompt = st.chat_input("Write a customer message...")
    if st.session_state.pending_message:
        prompt = st.session_state.pending_message
        st.session_state.pending_message = None

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Analyzing emotion..."):
                    result = predict_messages([prompt])[0]
                st.markdown("Here is the emotion analysis for your message:")
                display_prediction(result)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": "Here is the emotion analysis:",
                        "result": result,
                    }
                )
            except Exception as error:
                st.error(f"Prediction failed: {error}")

        st.rerun()


elif page == "Batch Analysis":
    st.markdown('<div class="hero-title">Batch Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-subtitle">Analyze multiple customer messages at once.</div>',
        unsafe_allow_html=True,
    )

    st.info(
        """
        **TXT:** One customer message per line.

        **CSV:** A header row is required. Select the column
        containing customer messages. Common column names:
        `message`, `text`, `content`.
        """
    )

    uploaded_file = st.file_uploader(
        "Upload your TXT or CSV file",
        type=["txt", "csv"],
        key="batch_file",
    )

    if uploaded_file is not None:
        try:
            extension = validate_uploaded_file(uploaded_file)

            if extension == ".txt":
                messages = read_txt_file(uploaded_file)
            else:
                dataframe = read_csv_file(uploaded_file)
                st.markdown("#### CSV preview")
                st.dataframe(dataframe.head(), use_container_width=True)

                preferred_names = ["message", "text", "content"]
                column_lookup = {
                    str(column).strip().lower(): column for column in dataframe.columns
                }
                suggested_column = next(
                    (column_lookup[name] for name in preferred_names if name in column_lookup),
                    dataframe.columns[0],
                )

                selected_column = st.selectbox(
                    "Select the customer message column",
                    options=list(dataframe.columns),
                    index=list(dataframe.columns).index(suggested_column),
                )

                messages = [
                    str(value).strip()
                    for value in dataframe[selected_column]
                    if pd.notna(value) and str(value).strip()
                ]

            if not messages:
                raise ValueError("No non-empty customer messages were found.")
            if len(messages) > MAX_MESSAGES:
                raise ValueError(f"Too many messages. Maximum allowed: {MAX_MESSAGES}.")

            st.success(f"File validated. {len(messages)} messages are ready.")

            if st.button("✨ Analyze all messages", type="primary"):
                with st.spinner("Analyzing customer messages..."):
                    results = predict_messages(messages)

                results_df = pd.DataFrame(
                    [
                        {
                            "Message": item["message"],
                            "Predicted Emotion": item["emotion"],
                            "Confidence": item["confidence"],
                            "OOV Ratio": item["oov_ratio"],
                            "Business Action": item["business_action"]["title"],
                            "Warnings": " | ".join(item["warnings"]),
                        }
                        for item in results
                    ]
                )

                st.success(f"Successfully analyzed {len(results_df)} messages!")
                st.markdown("#### Analysis summary")

                warning_count = sum(bool(item["warnings"]) for item in results)
                oov_count = sum(item["oov_ratio"] >= OOV_WARNING_THRESHOLD for item in results)

                col1, col2, col3 = st.columns(3)
                col1.metric("Messages analyzed", len(results))
                col2.metric("Messages with warnings", warning_count)
                col3.metric("OOV-heavy messages", oov_count)

                st.markdown("#### Prediction results")
                display_df = results_df.copy()
                display_df["Confidence"] = (display_df["Confidence"] * 100).round(2).astype(
                    str
                ) + "%"
                display_df["OOV Ratio"] = (display_df["OOV Ratio"] * 100).round(2).astype(
                    str
                ) + "%"
                st.dataframe(display_df, use_container_width=True)

                st.markdown("#### Emotion distribution")
                st.bar_chart(results_df["Predicted Emotion"].value_counts())

                st.markdown("#### Business action distribution")
                st.bar_chart(results_df["Business Action"].value_counts())

                csv_data = results_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="⬇️ Download prediction results",
                    data=csv_data,
                    file_name="emotion_predictions.csv",
                    mime="text/csv",
                )

        except Exception as error:
            st.error(f"File processing error: {error}")


elif page == "About":
    st.markdown('<div class="hero-title">About Emotion AI</div>', unsafe_allow_html=True)

    st.markdown(
        textwrap.dedent(
            """
            <div class="info-card">
                <h3>What does this application do?</h3>
                <p>
                    Emotion AI is an NLP application that analyzes
                    customer messages and predicts the emotion expressed
                    in each message.
                </p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    st.markdown("### Supported emotions")
    emotions = [
        ("😢", "Sadness"),
        ("😊", "Joy"),
        ("❤️", "Love"),
        ("😠", "Anger"),
        ("😨", "Fear"),
        ("😲", "Surprise"),
    ]
    for emoji, emotion in emotions:
        st.markdown(f"**{emoji} {emotion}**")

    st.markdown("### Emotion-to-business actions")
    for emotion, action in BUSINESS_ACTIONS.items():
        st.markdown(f"**{action['icon']} {emotion.capitalize()}**")
        st.write(action["action"])

    st.markdown("### Technology stack")
    st.write("Python · TensorFlow · Keras · Word2Vec · LSTM · SimpleRNN · Pandas · Streamlit")

    st.caption(
        "This application performs educational and customer-service "
        "text classification. Predictions are model estimates, not "
        "definitive assessments of a person's feelings."
    )


# ============================================================
# 7. FOOTER
# ============================================================

st.markdown(
    '<div class="footer">✨ Emotion AI · NLP & Deep Learning Project</div>',
    unsafe_allow_html=True,
)