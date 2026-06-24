import hashlib
import io
import os

import requests
import streamlit as st
from pypdf import PdfReader
from pypdf.errors import PdfReadError


OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
EMBEDDING_MODEL = "mxbai-embed-large"

LANGUAGE_OPTIONS = {
    "English UK": "Respond in British English. Use British spelling, grammar, punctuation, and vocabulary.",
    "English US": "Respond in American English. Use American spelling, grammar, punctuation, and vocabulary.",
    "German": "Respond in German.",
    "Spanish": "Respond in European Spanish.",
    "Italian": "Respond in Italian.",
    "French": "Respond in French.",
}

MODEL_OPTIONS = {
    "Qwen3 8B (better quality, slower)": "qwen3:8b",
    "Qwen3 4B (faster, lower quality)": "qwen3:4b",
}


def chunk_text(text, chunk_size=1200, overlap=200):
    """Split text into overlapping chunks for RAG retrieval."""
    chunk = [
        text[start : start + chunk_size].strip()
        for start in range(0, len(text), chunk_size - overlap)
        if text[start : start + chunk_size].strip()
    ]
    
    return chunk


def get_embedding(text):
    response = requests.post(
        f"{OLLAMA_HOST}/api/embed",
        json={"model": EMBEDDING_MODEL, "input": text},
        timeout=120,
    )
    response.raise_for_status()
    
    embedding = response.json()["embeddings"][0] #Retrieving from 1D vector
    
    return embedding


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    magnitude_a = sum(a * a for a in vector_a) ** 0.5
    magnitude_b = sum(b * b for b in vector_b) ** 0.5
    cosine = dot_product / (magnitude_a * magnitude_b) if magnitude_a and magnitude_b else 0
    return cosine


def show_ollama_error(error):
    if isinstance(error, requests.ConnectionError):
        st.error("Could not connect to Ollama. Start Ollama and check `OLLAMA_HOST`.")
    elif isinstance(error, requests.Timeout):
        st.error("Ollama took too long to respond. Check that the model is available and try again.")
    else:
        st.error(
            "Ollama could not complete the request. Confirm that the required model is installed "
            "with `ollama pull` and try again."
        )


st.title("Local Language Model")

model_column, language_column = st.columns([2, 1])

with model_column:
    selected_model_label = st.selectbox("Model", list(MODEL_OPTIONS))
    selected_model = MODEL_OPTIONS[selected_model_label]

    load_button_column, model_status_column = st.columns([1, 2])

    with load_button_column:
        load_model_clicked = st.button("Load model")

    with model_status_column:
        model_status = st.empty()

with language_column:
    selected_language = st.selectbox(
        "Response language",
        list(LANGUAGE_OPTIONS),
    )

if load_model_clicked:
    try:
        with st.spinner(f"Loading {selected_model}..."):
            response = requests.post(
                f"{OLLAMA_HOST}/api/generate",
                json={"model": selected_model, "prompt": "", "keep_alive": "10m"},
                timeout=300,
            )
            response.raise_for_status()
        model_status.success(f"Model {selected_model} loaded.")
    except requests.RequestException as error:
        show_ollama_error(error)

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
pdf_text = ""

if uploaded_file is not None:
    #Retrieving the complete uploaded PDF file as raw bytes
    pdf_bytes = uploaded_file.getvalue()
    
    #Turning the whole PDF into a fixed-length identifier using sha256, creating a unique fingerprint of the bytes that lets the app check whether this exact PDF was already indexed using st.session_state to check per-browser-session memory (see below)
    file_signature = hashlib.sha256(pdf_bytes).hexdigest()

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        if reader.is_encrypted:
            st.error("This PDF is encrypted. Upload an unencrypted PDF to index it.")
        else:
            pages = [page.extract_text() for page in reader.pages]
            
            #Combining text from pages after deleting empty pages and separated by \n\n
            pdf_text = "\n\n".join(text for text in pages if text)

            if not pdf_text.strip():
                st.warning("No readable text was found in this PDF. Image-only PDFs need OCR before upload.")
            else:
                st.success(f"PDF loaded: {len(reader.pages)} pages, {len(pdf_text)} characters extracted.")
                if st.session_state.get("file_signature") != file_signature:
                    with st.spinner("Creating document embeddings..."):
                        pdf_chunks = chunk_text(pdf_text)
                        chunk_embeddings = [get_embedding(chunk) for chunk in pdf_chunks]
                    
                    #Adding key session constants into per-browser-memory
                    st.session_state.update(
                        file_signature=file_signature,
                        pdf_chunks=pdf_chunks,
                        chunk_embeddings=chunk_embeddings,
                    )
                st.info(f"RAG index ready: {len(st.session_state['pdf_chunks'])} chunks embedded.")
    except (PdfReadError, ValueError) as error:
        st.error(f"This PDF could not be read: {error}")
    except requests.RequestException as error:
        show_ollama_error(error)

prompt = st.text_area("Enter your prompt:")

if st.button("Send"):
    if not prompt.strip():
        st.warning("Please enter a prompt.")
    else:
        full_prompt = prompt
        try:
            try:
                with st.spinner(f"Loading {selected_model}..."):
                    response = requests.post(
                        f"{OLLAMA_HOST}/api/generate",
                        json={"model": selected_model, "prompt": "", "keep_alive": "10m"},
                        timeout=300,
                    )
                    response.raise_for_status()
                
                model_status.success(f"Model {selected_model} loaded.")
            except requests.RequestException as error:
                show_ollama_error(error)
                st.stop()

            if pdf_text and "pdf_chunks" in st.session_state:
                question_embedding = get_embedding(prompt)
                scored_chunks = [
                    (cosine_similarity(question_embedding, embedding), chunk)
                    for chunk, embedding in zip(
                        st.session_state["pdf_chunks"], st.session_state["chunk_embeddings"]
                    )
                ]
                sorted_chunks = sorted(scored_chunks, reverse=True)
                best_score = sorted_chunks[0][0]
                top_chunks = [chunk for _, chunk in sorted_chunks[:4]]
                st.caption(f"Best retrieval score: {best_score:.2f}")
                st.caption(f"Top chunk scores: {[round(score, 2) for score, _ in sorted_chunks[:5]]}")

                if best_score < 0.45:
                    st.warning(
                        f"Low retrieval confidence (similarity score: {best_score:.2f}). "
                        "The PDF may not contain enough relevant information."
                    )

                retrieved_context = "\n\n---\n\n".join(top_chunks)
                full_prompt = (
                    "Use the following retrieved excerpts from the PDF as context. "
                    "If the answer is not supported by the excerpts, say so. At the end of your "
                    "answer, include a RAG Confidence: High or Medium label only when the excerpts "
                    "support the answer.\n\n"
                    f"Retrieved excerpts:\n\n{retrieved_context}\n\n"
                    f"User request:\n{prompt}"
                )

            language_instruction = LANGUAGE_OPTIONS[selected_language]
            with st.spinner("Thinking..."):
                response = requests.post(
                    f"{BACKEND_URL}/generate",
                    json={"prompt": f"{language_instruction}\n\n{full_prompt}", "model": selected_model},
                    timeout=300,
                )
                response.raise_for_status()

            data = response.json() #Retrieving model output dictionary
            st.subheader("Response")
            st.write(data.get("response", "No response"))
            if "response_time_secs" in data:
                st.caption(f"Response time: {data['response_time_secs']} secs")
        except requests.ConnectionError:
            st.error("Could not connect to the backend. Start `python main.py` and check `BACKEND_URL`.")
        except requests.HTTPError as error:
            try:
                detail = error.response.json().get("detail", "The backend could not complete the request.")
            except ValueError:
                detail = "The backend returned an unexpected response."
            st.error(detail)
        except requests.RequestException as error:
            show_ollama_error(error)
