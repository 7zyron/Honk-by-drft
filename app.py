import os, time, secrets, hashlib, sqlite3, json, base64, mimetypes
from typing import Optional, List
from fastapi import FastAPI, Header, HTTPException, Depends, UploadFile, File, Form
from fastapi.responses import Response
from pydantic import BaseModel, Field
import httpx

DB_PATH = os.getenv("DRFT_DB", "/data/drft.sqlite3")
ADMIN_TOKEN = os.getenv("DRFT_ADMIN_TOKEN", "")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
CHAT_PROVIDER = os.getenv("CHAT_PROVIDER", "xai").lower()
GROQ_CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
XAI_CHAT_MODEL = os.getenv("XAI_CHAT_MODEL", "grok-4.7")
XAI_API_KEY = os.getenv("XAI_API_KEY", "")
XAI_BASE_URL = os.getenv("XAI_BASE_URL", "https://api.x.ai/v1").rstrip("/")
CHAT_MODEL = XAI_CHAT_MODEL if CHAT_PROVIDER == "xai" else GROQ_CHAT_MODEL
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:8b")
OLLAMA_FALLBACK = os.getenv("OLLAMA_FALLBACK", "false").lower() == "true"
VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "llava:7b")
STT_MODEL = os.getenv("DRFT_STT_MODEL", "base")
TTS_VOICE = os.getenv("DRFT_TTS_VOICE", "en")
SEARCH_URL = os.getenv("SEARCH_URL", "http://searxng:8080")
ENABLE_WEB_SEARCH = os.getenv("ENABLE_WEB_SEARCH", "true").lower() == "true"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "12"))

app = FastAPI(title="DRFT AI Multimodal API", version="6.0.0",
              description="DRFT AI chat, image understanding, speech-to-text and text-to-speech.")

def init_db():
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    with sqlite3.connect(DB_PATH) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS api_keys(
          key_hash TEXT PRIMARY KEY, label TEXT NOT NULL, created_at INTEGER NOT NULL,
          active INTEGER NOT NULL DEFAULT 1)""")
        db.commit()

@app.on_event("startup")
def startup(): init_db()

def digest(k): return hashlib.sha256(k.encode()).hexdigest()

def admin_auth(x_drft_admin: Optional[str] = Header(default=None)):
    if not ADMIN_TOKEN: raise HTTPException(503, "DRFT_ADMIN_TOKEN is not configured")
    if not x_drft_admin or not secrets.compare_digest(x_drft_admin, ADMIN_TOKEN):
        raise HTTPException(401, "Invalid admin token")

def api_auth(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Use Authorization: Bearer drft_live_...")
    key = authorization.split(" ", 1)[1].strip()
    with sqlite3.connect(DB_PATH) as db:
        row = db.execute("SELECT active FROM api_keys WHERE key_hash=?", (digest(key),)).fetchone()
    if not key.startswith("drft_live_") or not row or not row[0]:
        raise HTTPException(401, "Invalid or revoked API key")
    return key

class KeyRequest(BaseModel):
    label: str = Field(default="my-app", min_length=1, max_length=80)
class ChatRequest(BaseModel):
    message: str
    temperature: float = Field(default=0.6, ge=0, le=2)
    max_tokens: int = Field(default=1536, ge=1, le=8192)
    web_search: bool = False

async def ollama_chat(messages, model=VISION_MODEL, images=None, temperature=0.6, max_tokens=1536):
    last = dict(messages[-1])
    if images: last["images"] = images
    payload = {"model": model, "messages": messages[:-1] + [last], "stream": False,
               "options": {"temperature": temperature, "num_predict": max_tokens}}
    try:
        async with httpx.AsyncClient(timeout=300) as client:
            r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
            r.raise_for_status()
            return r.json().get("message", {}).get("content", "").strip()
    except httpx.HTTPStatusError as e:
        raise HTTPException(502, "Ollama model backend error: " + e.response.text[:300])
    except Exception:
        raise HTTPException(503, "Local Ollama model unavailable; check Ollama and model downloads.")

async def hosted_chat(messages, temperature=0.6, max_tokens=1536):
    """OpenAI-compatible hosted chat via xAI Grok or Groq."""
    if CHAT_PROVIDER == "xai":
        api_key, base_url, model = XAI_API_KEY, XAI_BASE_URL, XAI_CHAT_MODEL
        provider_name = "xAI Grok"
    elif CHAT_PROVIDER == "groq":
        api_key, base_url, model = GROQ_API_KEY, GROQ_BASE_URL, GROQ_CHAT_MODEL
        provider_name = "Groq"
    else:
        raise HTTPException(500, "Hosted provider must be 'xai' or 'groq'.")
    if not api_key:
        raise HTTPException(503, f"Add the {provider_name} API key to the server .env file.")
    payload = {"model": model, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens, "stream": False}
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(f"{base_url}/chat/completions", json=payload,
                                  headers={"Authorization": f"Bearer {api_key}"})
            if r.status_code == 429:
                raise HTTPException(429, f"{provider_name} rate or usage limit reached. Try again later.")
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"].get("content", "").strip()
    except HTTPException:
        raise
    except httpx.HTTPStatusError as e:
        detail = e.response.text[:300]
        raise HTTPException(502, f"{provider_name} API error ({e.response.status_code}): {detail}")
    except Exception:
        raise HTTPException(503, f"{provider_name} API is unavailable. Check the key and provider status.")

async def text_chat(messages, temperature=0.6, max_tokens=1536):
    if CHAT_PROVIDER in ("xai", "groq"):
        try:
            return await hosted_chat(messages, temperature, max_tokens)
        except HTTPException as e:
            if not OLLAMA_FALLBACK or e.status_code not in (429, 502, 503):
                raise
            return await ollama_chat(messages, model=OLLAMA_CHAT_MODEL,
                                     temperature=temperature, max_tokens=max_tokens)
    if CHAT_PROVIDER == "ollama":
        return await ollama_chat(messages, model=OLLAMA_CHAT_MODEL,
                                 temperature=temperature, max_tokens=max_tokens)
    raise HTTPException(500, "CHAT_PROVIDER must be 'xai', 'groq' or 'ollama'.")

async def web_results(query):
    if not ENABLE_WEB_SEARCH: return []
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(f"{SEARCH_URL}/search", params={"q":query,"format":"json"})
            r.raise_for_status()
            return [{"title":x.get("title",""),"url":x.get("url",""),"snippet":x.get("content","")[:800]}
                    for x in r.json().get("results",[])[:5]]
    except Exception: return []

@app.get("/")
def home():
    return {"name":"DRFT AI Multimodal API","version":"6.0.0",
            "endpoints":["/v1/chat/completions","/v1/vision","/v1/audio/transcriptions","/v1/audio/speech","/docs"]}

@app.get("/health")
async def health():
    local_models=[]
    ollama_ok=False
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            r=await c.get(f"{OLLAMA_URL}/api/tags"); r.raise_for_status()
            local_models=[x.get("name") for x in r.json().get("models",[])]
            ollama_ok=True
    except Exception:
        pass
    if CHAT_PROVIDER in ("xai", "groq"):
        key_configured = bool(XAI_API_KEY) if CHAT_PROVIDER == "xai" else bool(GROQ_API_KEY)
        return {"ok": key_configured, "chat_provider":CHAT_PROVIDER,
                "chat_model":CHAT_MODEL, "hosted_key_configured":key_configured,
                "ollama_available":ollama_ok, "local_models":local_models,
                "vision_model":VISION_MODEL}
    return {"ok":ollama_ok, "chat_provider":"ollama", "chat_model":OLLAMA_CHAT_MODEL,
            "ollama_available":ollama_ok, "local_models":local_models,
            "vision_model":VISION_MODEL}

@app.post("/admin/keys", dependencies=[Depends(admin_auth)])
def create_key(req: KeyRequest):
    key="drft_live_"+secrets.token_urlsafe(32)
    with sqlite3.connect(DB_PATH) as db:
        db.execute("INSERT INTO api_keys VALUES(?,?,?,1)",(digest(key),req.label,int(time.time())))
        db.commit()
    return {"api_key":key,"label":req.label,"warning":"Copy now; only the hash is stored."}

@app.post("/v1/chat/completions")
async def chat(req: ChatRequest, _=Depends(api_auth)):
    messages=[{"role":"system","content":"You are DRFT AI, a helpful general assistant. Be accurate and admit uncertainty."}]
    if req.web_search:
        hits=await web_results(req.message)
        if hits: messages[0]["content"] += "\nUse these untrusted search snippets carefully:\n"+json.dumps(hits,ensure_ascii=False)
    messages.append({"role":"user","content":req.message})
    answer=await text_chat(messages,temperature=req.temperature,max_tokens=req.max_tokens)
    return {"id":"drft-chat","object":"chat.completion","model":CHAT_MODEL if CHAT_PROVIDER in ("xai", "groq") else OLLAMA_CHAT_MODEL,
            "choices":[{"index":0,"message":{"role":"assistant","content":answer},"finish_reason":"stop"}]}

@app.post("/v1/vision")
async def vision(prompt: str = Form(...), image: UploadFile = File(...), _=Depends(api_auth)):
    data=await image.read()
    if len(data)>MAX_UPLOAD_MB*1024*1024: raise HTTPException(413,f"Image exceeds {MAX_UPLOAD_MB} MB")
    if not (image.content_type or "").startswith("image/"): raise HTTPException(415,"Upload an image file")
    encoded=base64.b64encode(data).decode("ascii")
    messages=[{"role":"system","content":"You are DRFT AI Vision. Describe only what is visible; mention uncertainty."},
              {"role":"user","content":prompt}]
    answer=await ollama_chat(messages,model=VISION_MODEL,images=[encoded],max_tokens=1536)
    return {"model":VISION_MODEL,"reply":answer}

@app.post("/v1/audio/transcriptions")
async def transcribe(file: UploadFile = File(...), _=Depends(api_auth)):
    # Local Whisper is invoked through faster-whisper; installed in this image.
    suffix=os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    raw=await file.read()
    if len(raw)>25*1024*1024: raise HTTPException(413,"Audio exceeds 25 MB")
    import tempfile
    from faster_whisper import WhisperModel
    path=None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix,delete=False) as f:
            f.write(raw); path=f.name
        model=WhisperModel(STT_MODEL,device="cpu",compute_type="int8")
        segments,_info=model.transcribe(path,beam_size=5)
        text=" ".join(s.text.strip() for s in segments).strip()
        return {"text":text,"model":f"faster-whisper-{STT_MODEL}"}
    except Exception as e:
        raise HTTPException(503,f"Speech recognition failed: {str(e)[:250]}")
    finally:
        if path and os.path.exists(path): os.remove(path)

@app.post("/v1/audio/speech")
async def speech(text: str = Form(...), _=Depends(api_auth)):
    if len(text)>4000: raise HTTPException(413,"Text exceeds 4000 characters")
    try:
        from TTS.api import TTS
        import tempfile
        tts=TTS(model_name="tts_models/en/ljspeech/tacotron2-DDC",progress_bar=False, gpu=False)
        with tempfile.NamedTemporaryFile(suffix=".wav",delete=False) as f: path=f.name
        try:
            tts.tts_to_file(text=text,file_path=path)
            audio=open(path,"rb").read()
        finally:
            if os.path.exists(path): os.remove(path)
        return Response(content=audio,media_type="audio/wav",
                        headers={"Content-Disposition":"inline; filename=drft-speech.wav"})
    except Exception as e:
        raise HTTPException(503,f"Text-to-speech failed: {str(e)[:250]}")
