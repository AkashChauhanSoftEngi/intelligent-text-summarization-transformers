# 📄 Intelligent Document Summarization System (NLP + Transformers)

**Abstractive text summarization comparing BART vs T5 head-to-head on ROUGE, inference time, and model size — deployed as a live web app that accepts PDF, DOCX, TXT, and pasted text.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render)](https://intelligent-text-summarization.onrender.com/)
[![Demo Video](https://img.shields.io/badge/Demo-YouTube-red?style=for-the-badge&logo=youtube)](https://youtu.be/5SnR-ALn2_c)
[![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Backend-black?style=for-the-badge&logo=flask)](https://flask.palletsprojects.com/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-BART%20%7C%20T5-yellow?style=for-the-badge)](https://huggingface.co/transformers/)

**🔗 Try it live:** [intelligent-text-summarization.onrender.com](https://intelligent-text-summarization.onrender.com/) *(hosted on Render's free tier, 512MB RAM — see [Deployment Constraints](#deployment-constraints--why-t5-small) below)*

**🎥 Full demo (local, BART-large):** [Watch on YouTube](https://youtu.be/5SnR-ALn2_c)

---

## The Problem

Reading a long article, report, or research paper just to extract the key points doesn't scale. This project builds an **abstractive summarizer** — one that generates new sentences capturing the meaning, rather than just extracting existing ones — using transformer models (BART, T5), wrapped in a Flask app that accepts real documents (PDF/DOCX/TXT) or pasted text and returns a summary with compression stats.

---

## Dataset

**Source:** [CNN/DailyMail Dataset (3.0.0)](https://huggingface.co/datasets/abisee/cnn_dailymail) via Hugging Face `datasets`

| Subset used | Rows | Columns |
|---|---|---|
| `train[:1000]` | 1,000 | `article`, `highlights` (reference summary), `id` |

| Stat | Article length (chars) | Summary length (chars) |
|---|---|---|
| Mean | 3,529 | 252 |
| Min | 258 | 133 |
| Max | 10,022 | 372 |

A 1,000-row slice was used deliberately — the full ArXiv summarization dataset (~5-10GB, ~203,000 docs) was too large for local development; CNN/DailyMail kept the notebook fast to iterate on while still giving a real, human-written reference summary (`highlights`) for ROUGE scoring.

---

## What This Project Demonstrates

This isn't one model trained once — it's a **systematic comparison** across two transformer families before choosing what to ship:

| Stage | What was done |
|---|---|
| **EDA** | Article/summary length distributions, duplicate checks, character & word stats |
| **Tokenization** | Input preparation for BART, truncation to the model's max sequence length |
| **Summarization** | Beam-search generation (`num_beams`, `length_penalty`, `min/max_length`) |
| **Model Comparison** | BART (`facebook/bart-large-cnn`) vs T5-Small (`t5-small`) benchmarked on the same article |
| **ROUGE Evaluation** | ROUGE-1, ROUGE-2, ROUGE-L computed against the human-written reference summary |
| **Multi-format Support** | PDF (PyMuPDF), DOCX (`python-docx`), TXT extraction added to the pipeline |
| **Validation & Error Handling** | File-type checks, empty/short-input checks, token-length truncation, graceful error messages |
| **Deployment Prep** | Same functions from the notebook reused directly in `app.py` |

### Model comparison (single-article benchmark)

| Model | Inference Time | Summary Words | Compression | Model Size | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|---|---|---|
| **BART** (`facebook/bart-large-cnn`) | 43.09s | 46 | 10% | 2.6 GB | **0.614** | **0.372** | **0.545** |
| **T5-Small** (`t5-small`) | 11.77s | 71 | 16% | 242 MB | 0.107 | 0.000 | 0.089 |

BART wins decisively on summary quality (ROUGE-L 0.545 vs 0.089) — expected, since `bart-large-cnn` is fine-tuned specifically on CNN/DailyMail-style news summarization, while base `t5-small` is not task-tuned for this dataset. T5-Small wins on speed (~3.7x faster) and is roughly **11x smaller on disk**.

---

## Deployment Constraints — Why T5-Small?

This is the most instructive part of the project, honestly documented rather than glossed over:

- **`facebook/bart-large-cnn`** (~1.6-2.6GB loaded) needs 2-3GB+ RAM for inference — far beyond Render's free-tier **512MB** limit. Deploying it caused repeated `Out of memory` crashes.
- **`sshleifer/distilbart-cnn-12-6`** (~300MB) was tried next as a distilled middle ground — still too tight against 512MB once Flask, gunicorn, and PyTorch's own overhead are added on top.
- **`t5-small`** (~242MB, ~60M parameters) was the version that reliably fits and runs inference within the free-tier memory budget on CPU.

Other memory optimizations applied for deployment:
- CPU-only PyTorch build (`torch==2.2.2+cpu`) — the default GPU/CUDA build pulls in several unnecessary NVIDIA packages that bloat both install size and runtime memory.
- `torch.no_grad()` around inference — disables gradient tracking, which isn't needed outside training.
- `num_beams` reduced from 4 → 2, and input truncated to 512 tokens — smaller memory footprint per request, at a small cost to output quality.
- Single gunicorn worker/thread with an extended `--timeout=120` — free-tier CPU is slow enough that the default 30s timeout killed requests mid-generation.

**The live deployment therefore trades some summary quality for the ability to run at all on free hosting.** The notebook's model comparison and ROUGE table above reflect BART's full quality; the [demo video](https://youtu.be/5SnR-ALn2_c) shows the app running locally with `facebook/bart-large-cnn` for reference.

---

## Architecture

```
User (PDF / DOCX / TXT / pasted text)
  │
  ▼
Flask Web Interface
  │
  ▼
validate_file()  →  extract_text_from_document()  →  validate_text()
  │
  ▼
check_minimum_length()  →  truncate_document() (tokenizer-based truncation)
  │
  ▼
summarize_text()  →  AutoModelForSeq2SeqLM.generate()  (T5-Small in production)
  │
  ▼
Summary + Original/Summary Word Count + Compression % + Inference Time
  │
  ▼
HTML Response
```

---

## Tech Stack

- **Backend:** Python, Flask, Gunicorn (production WSGI)
- **NLP / Modeling:** Hugging Face `transformers` (BART, T5), PyTorch (CPU-only build), SentencePiece
- **Evaluation:** `evaluate` (ROUGE-1/2/L), `rouge_score`
- **Document Parsing:** PyMuPDF (`fitz`) for PDF, `python-docx` for DOCX
- **Data / EDA:** Pandas, NumPy, Matplotlib, Hugging Face `datasets`
- **Deployment:** Render (free tier), CPU-only PyTorch, gunicorn with tuned worker/timeout settings

---

## Project Structure

```
project/
│
├── app.py                                  # Flask app: validation pipeline + summarization
├── 02_document_summarization_pipeline.ipynb # Full EDA + tokenization + model comparison + ROUGE
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   └── script.js
├── sample_documents/
│   └── bbc_news.pdf
├── model_comparison_results.csv            # Saved BART vs T5-Small + ROUGE results
├── requirements.txt                        # CPU-only torch pinned for Render
└── README.md
```

---

## Run It Locally

```
git clone https://github.com/AkashChauhanSoftEngi/intelligent-text-summarization-transformers.git
cd intelligent-text-summarization-transformers
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

App runs at `http://localhost:5000`.

By default, `app.py` is set to the deployment-friendly `t5-small`. To reproduce the higher-quality local results shown in the [demo video](https://youtu.be/5SnR-ALn2_c), swap `MODEL_NAME` to `facebook/bart-large-cnn` (needs more RAM/disk, not recommended on constrained free-tier hosting).

For production:
```
gunicorn app:app --workers=1 --threads=1 --timeout=120
```

---

## Notebook vs. App

The notebook (`02_document_summarization_pipeline.ipynb`) contains the complete experiment: dataset EDA, tokenization, BART-based summarization, a head-to-head BART vs T5-Small comparison with ROUGE scoring, multi-format document support (PDF/DOCX/TXT), and the same validation/error-handling functions later moved into `app.py`. The deployed app reuses those exact functions — the summarization behavior in production traces back to a documented comparison, not a single untested model choice.

---

## Known Limitations & Next Steps

- **T5-Small's ROUGE scores are noticeably lower than BART's** on this dataset, since it isn't fine-tuned for news-style summarization — a summarization-tuned small/distilled model (or a paid hosting tier that fits distilbart/BART) would close this gap.
- **Single-article benchmark.** The model comparison table reflects one CNN/DailyMail article; averaging ROUGE across a larger sample would give a more statistically reliable comparison.
- **Free-tier cold starts.** The Render free instance spins down after inactivity — first request after idle time can take 30-60+ seconds while the model reloads.
- **Fine-tuning t5-small on CNN/DailyMail** (rather than using it zero-shot) is a natural next step to meaningfully close the quality gap with BART while keeping the small memory footprint.

---

## Author

**Akash Chauhan** · [GitHub](https://github.com/AkashChauhanSoftEngi) · Assistant Professor, CSE Department

---

*Dataset: [CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail) via Hugging Face `datasets`. Model comparison, ROUGE evaluation, multi-format document pipeline, and full web deployment in this repository are original work.*
