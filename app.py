from flask import Flask, render_template, request
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import time
import os

import fitz   # PyMuPDF
from docx import Document

app = Flask(__name__)

# For Development (Local Machine)
MODEL_NAME = "facebook/bart-large-cnn"

# google/mt5-small {Good multilingual model, Hindi ok}

"""
English → facebook/bart-large-cnn
Hindi → google/mt5-small (or mt5-base)
"""

# Model Deployment (Render)
# MODEL_NAME = "t5-small"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.eval()

print("Model loaded successfully.")


SUPPORTED_FILES = [
    ".pdf",
    ".docx",
    ".txt"
]


# ---------------- Validation Functions ----------------

def validate_file(file):
    """
    Check file extension is supported before we try to read it.
    """
    extension = os.path.splitext(file.filename)[1].lower()

    if extension not in SUPPORTED_FILES:
        raise ValueError(f"Unsupported file format: {extension}")

    return True


def validate_text(text):
    """
    Validate user input text.
    """
    if text is None:
        raise ValueError("Input cannot be None.")

    if len(text.strip()) == 0:
        raise ValueError("Input text is empty.")

    return True


# def check_minimum_length(text, minimum_words=40): # Model Deployment (Render)
def check_minimum_length(text, minimum_words=50):
    """
    Ensure enough words are present to generate a meaningful summary.
    """
    words = len(text.split())

    if words < minimum_words:
        raise ValueError(
            f"Document must contain at least {minimum_words} words."
        )

    return True

# For Development (Local Machine)
def truncate_document(text, max_input_tokens=1024):
    """
    Truncate the input document based on the model's maximum
    supported input tokens.
    """
    inputs = tokenizer(
        text,
        max_length=max_input_tokens,
        truncation=True,
        return_tensors="pt"
    )

    truncated_text = tokenizer.decode(
        inputs["input_ids"][0],
        skip_special_tokens=True
    )

    return truncated_text

# Model Deployment (Render)
# def truncate_document(text, max_input_tokens=512):

#     encoded = tokenizer.encode(
#         text,
#         truncation=True,
#         max_length=max_input_tokens
#     )

#     return tokenizer.decode(
#         encoded,
#         skip_special_tokens=True
#     )

# ---------------- Core Logic Functions ----------------

# For Development (Local Machine)
def summarize_text(text):

    inputs = tokenizer(
        text,
        max_length=1024,
        truncation=True,
        return_tensors="pt"
    )

    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=150,
        min_length=40,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary

# Model Deployment (Render)
# def summarize_text(text):

#     # T5 requires a task prefix
#     text = "summarize: " + text

#     inputs = tokenizer(
#         text,
#         max_length=512,
#         truncation=True,
#         return_tensors="pt"
#     )

#     with torch.no_grad():                # skip gradient tracking, saves memory + time
#         summary_ids = model.generate(
#             inputs["input_ids"],
#             max_length=150,
#             min_length=40,
#             length_penalty=2.0,
#             num_beams=2,                  # reduced from 4, faster + less memory
#             early_stopping=True
#         )

#     summary = tokenizer.decode(
#         summary_ids[0],
#         skip_special_tokens=True
#     )

#     return summary


def extract_text_from_document(file):

    filename = file.filename.lower()

    text = ""

    # PDF extraction
    if filename.endswith(".pdf"):

        pdf = fitz.open(stream=file.read(), filetype="pdf")

        for page in pdf:
            text += page.get_text()


    # DOCX extraction
    elif filename.endswith(".docx"):

        doc = Document(file)

        for para in doc.paragraphs:
            text += para.text + "\n"


    # TXT extraction
    elif filename.endswith(".txt"):

        text = file.read().decode("utf-8")


    return text


# ---------------- Complete Validation + Summarization Pipeline ----------------

def process_document(file, text_input):
    """
    Runs full pipeline: validate file/text -> extract -> validate ->
    truncate -> summarize. Returns (original_text, summary).
    """

    if file and file.filename != "":

        validate_file(file)                        # check extension before reading

        text = extract_text_from_document(file)    # extract text from pdf/docx/txt

    else:

        text = text_input                          # fallback: use pasted text

    validate_text(text)                            # check not empty/None

    check_minimum_length(text)                     # check enough words present

    text = truncate_document(text)                 # cut down to model's max tokens

    summary = summarize_text(text)

    return text, summary


# ---------------- Routes ----------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/summarize", methods=["POST"])
def summarize():

    text_input = request.form.get("text", "")

    file = request.files.get("document")

    try:

        start = time.time()

        text, summary = process_document(file, text_input)

        end = time.time()

        original_words = len(text.split())

        summary_words = len(summary.split())

        compression_percentage = round(
            ((original_words - summary_words) / original_words) * 100, 2
        )

        inference_time = round(end - start, 2)

        return render_template(
            "index.html",
            summary=summary,
            input_text=text,
            original_words=original_words,
            summary_words=summary_words,
            compression_percentage=compression_percentage,
            inference_time=inference_time
        )

    except ValueError as e:

        # shows a clean error message on the page instead of crashing
        return render_template(
            "index.html",
            error=str(e),
            input_text=text_input
        )


if __name__ == "__main__":
    app.run(debug=True)