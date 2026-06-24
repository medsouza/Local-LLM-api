# Local PDF RAG Chat Application

A local Retrieval-Augmented Generation (RAG) chat application for asking questions of a PDF, or chatting with a local model without a document. It uses Ollama for local model inference, FastAPI for the backend and, Streamlit for the interface.

![Local PDF RAG Chat Application](assets/screenshot.png)

## Features

- Runs entirely on your machine with Ollama
- Select between Qwen3 8B and 4B chat models
- Choose the response language
- Upload a PDF, embed its text, and retrieve relevant passages for each question
- Display retrieval-confidence diagnostics and response time

## Architecture

```text
Streamlit UI (app.py) -> FastAPI API (main.py) -> Ollama
                         |
                         +-> Qwen3 chat model
                         +-> mxbai-embed-large embedding model
```

## Prerequisites

- Python 3.10 or later
- [Ollama](https://ollama.com/) installed and running

Pull the models used by the application:

```bash
ollama pull qwen3:8b
ollama pull qwen3:4b
ollama pull mxbai-embed-large
```

## Setup

Clone the repository, then create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with `.venv\Scripts\Activate.ps1`.

Install the Python packages:

```bash
pip install -r requirements.txt
```

## Run the application

Keep Ollama running, then use two terminals from the project directory.

Start the API backend:

```bash
python main.py
```

Start the Streamlit interface in the other terminal:

```bash
streamlit run app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`.

## Configuration

All services default to local addresses, but you can change them with environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server used by the API and embedding requests |
| `OLLAMA_MODEL` | `qwen3:8b` | Backend fallback model when a model is not sent by the UI |
| `BACKEND_URL` | `http://127.0.0.1:8000` | FastAPI server used by the Streamlit interface |

For example:

```bash
BACKEND_URL=http://localhost:8000 streamlit run app.py
```

## Troubleshooting

- **Cannot connect to Ollama:** Start the Ollama service and check `OLLAMA_HOST`.
- **Model not found:** Run the relevant `ollama pull` command above.
- **Cannot connect to the backend:** Start `python main.py` before the Streamlit application, or set `BACKEND_URL`.
- **PDF cannot be indexed:** Encrypted, damaged, or image-only PDFs may not contain extractable text. Use an unencrypted PDF with selectable text.

## Limitations

- Document chunks and embeddings are held in Streamlit session memory only.
- The application currently supports one PDF at a time and does not retain chat history.
- Retrieved chunks do not yet include page-level citations.

## Future Improvements

- Add page-level citations for retrieved PDF passages.
- Support multiple documents.
- Add persistent chat history.
- Use a vector database such as FAISS or Chroma for larger document collections.
