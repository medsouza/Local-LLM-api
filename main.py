import json
import os
import time

import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


app = FastAPI(title="Local LLM API")


class Prompt(BaseModel):
    prompt: str
    model: str | None = None


@app.get("/health")
def health_check():
    """Confirm that the API process is running."""
    return {"status": "ok"}


@app.post("/generate")
def generate_text(prompt: Prompt):
    """Generate a response from the configured Ollama server."""
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    ollama_model = prompt.model or os.getenv("OLLAMA_MODEL", "qwen3:8b")

    try:
        start = time.time()
        response = requests.post(
            f"{ollama_host}/api/generate",
            json={
                "model": ollama_model,
                "prompt": prompt.prompt,
                "system": "Answer naturally, accurately, and concisely. Prefer short responses unless more detail is needed.",
            },
            stream=True,
            timeout=120,
        )
        response.raise_for_status()

        output = ""
        for line in response.iter_lines():
            if not line:
                continue

            try:
                chunk = json.loads(line.decode("utf-8"))
            except json.JSONDecodeError as error:
                raise HTTPException(
                    status_code=502,
                    detail="Ollama returned an invalid response.",
                ) from error

            output += chunk.get("response", "")
            if chunk.get("done"):
                break
        
        ollama_response = {
            "response": output.strip() or "(Empty response from model)",
            "response_time_secs": round(time.time() - start, 2),
        }

        return ollama_response
    
    except requests.ConnectionError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not connect to Ollama. Start Ollama and check OLLAMA_HOST.",
        ) from error
    except requests.Timeout as error:
        raise HTTPException(
            status_code=504,
            detail="Ollama took too long to respond.",
        ) from error
    except requests.HTTPError as error:
        detail = "Ollama rejected the request. Confirm that the selected model is installed."
        raise HTTPException(status_code=502, detail=detail) from error
    except requests.RequestException as error:
        raise HTTPException(status_code=502, detail="The request to Ollama failed.") from error


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
