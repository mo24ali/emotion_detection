
from io import BytesIO
from pathlib import Path

import pandas as pd


MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


def extract_messages(uploaded_file):
    """
    Extract messages from a TXT or CSV upload.

    TXT: one message per line.
    CSV: requires a column named 'message' (case-insensitive).
    """
    filename = Path(uploaded_file.name)
    extension = filename.suffix.lower()

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError("File is too large. Maximum allowed size is 10 MB.")

    if extension == ".txt":
        try:
            content = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError(
                "Unable to read TXT file. Please upload a UTF-8 encoded file."
            )

        messages = [
            line.strip()
            for line in content.splitlines()
            if line.strip()
        ]

    elif extension == ".csv":
        try:
            df = pd.read_csv(BytesIO(file_bytes), encoding="utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError(
                "Unable to read CSV file. Please save it using UTF-8 encoding."
            )
        except pd.errors.EmptyDataError:
            raise ValueError("The CSV file contains no data or headers.")
        except pd.errors.ParserError:
            raise ValueError(
                "Invalid CSV format. Check the file's columns and delimiters."
            )

        # Match the message column regardless of capitalization or spaces.
        message_columns = {
            str(column).strip().lower(): column
            for column in df.columns
        }

        if "message" not in message_columns:
            raise ValueError(
                "CSV must contain a column named 'message'. "
                "Example: message, customer_id"
            )

        message_column = message_columns["message"]

        messages = [
            str(value).strip()
            for value in df[message_column].dropna()
            if str(value).strip()
        ]

    else:
        raise ValueError(
            "Unsupported file format. Please upload a .txt or .csv file."
        )

    if not messages:
        raise ValueError("No non-empty messages were found in the file.")

    return messages


def predict_uploaded_file(uploaded_file, model, tokenizer, config, predict_fn):
    """
    Run the existing single-message prediction function on every message.
    """
    messages = extract_messages(uploaded_file)

    results = []

    for message in messages:
        prediction = predict_fn(message, model, tokenizer, config)

        results.append({
            "message": message,
            "predicted_emotion": prediction["emotion"],
            "confidence": prediction["confidence"]
        })

    return pd.DataFrame(results)
