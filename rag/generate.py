import os
import requests


OLLAMA_HOST = os.getenv(
    "OLLAMA_HOST",
    "http://localhost:11434"
)

MODEL_NAME = os.getenv(
    "OLLAMA_MODEL",
    "llama3.1"
)


def generate_answer(prompt: str) -> str:
    response = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2
            }
        },
        timeout=120,
    )

    response.raise_for_status()

    data = response.json()

    return data["response"]