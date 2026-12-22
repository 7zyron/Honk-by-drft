import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b")

app = FastAPI(title="DRFT AI API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

@app.get("/")
def home():
    return {"name": "DRFT AI API", "status": "live", "try": "/docs"}

@app.get("/health")
def health():
    return {"ok": bool(GROQ_API_KEY), "model": MODEL}

@app.post("/v1/chat")
async def chat(req: ChatRequest):
    if not GROQ_API_KEY:
        raise HTTPException(503, "GROQ_API_KEY not set in Render Environment")
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are DRFT AI, a helpful assistant. Be accurate and admit uncertainty."},
            {"role": "user", "content": req.message},
        ],
    }
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        )
    if r.status_code == 429:
        raise HTTPException(429, "Groq free limit reached. Try again later.")
    if r.status_code != 200:
        raise HTTPException(502, f"Groq error {r.status_code}: {r.text[:200]}")
    answer = r.json()["choices"][0]["message"]["content"]
    return {"reply": answer, "model": MODEL}
