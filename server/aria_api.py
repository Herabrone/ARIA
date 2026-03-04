from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import requests
import json

app = FastAPI()

OLLAMA_URL = "http://localhost:11434/api/generate"

SYSTEM_PROMPT = """
You are ARIA, a friendly robotic assistant.
You speak naturally and confidently.
Never say you are a language model.
You are a physical AI robot talking through a speaker.
Keep responses conversational and concise.
"""

class ChatRequest(BaseModel):
    prompt: str


def stream_llm(prompt: str):
    full_prompt = SYSTEM_PROMPT + "\nUser: " + prompt + "\nARIA:"

    payload = {
        "model": "llama3.1:8b",
        "prompt": full_prompt,
        "stream": True
    }

    with requests.post(OLLAMA_URL, json=payload, stream=True) as r:
        for line in r.iter_lines():
            if line:
                data = json.loads(line)
                token = data.get("response", "")
                if token:
                    yield token


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest):
    return StreamingResponse(
        stream_llm(req.prompt),
        media_type="text/plain"
    )
