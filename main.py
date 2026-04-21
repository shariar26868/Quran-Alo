import os
import time
import logging
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from openai import OpenAI
from groq import Groq

from indexer import load_index
from matcher import find_ayah

# -------------------------------------------------------
# Config
# -------------------------------------------------------
load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# -------------------------------------------------------
# Global in-memory index (loaded once at startup)
# -------------------------------------------------------
ayah_index: list[dict] = []
openai_client: OpenAI = None
groq_client: Groq = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load JSON index and OpenAI/Groq clients once at server startup."""
    global ayah_index, openai_client, groq_client

    logger.info("Server starting — loading Quran index into memory...")
    ayah_index = load_index(DATA_DIR)
    logger.info(f"Ready. {len(ayah_index)} ayahs indexed.")

    if not OPENAI_API_KEY:
        logger.warning("OPENAI_API_KEY not set! OpenAI Whisper transcription will fail.")
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    
    if not GROQ_API_KEY:
        logger.warning("GROQ_API_KEY not set! Groq transcription will fail.")
    else:
        groq_client = Groq(api_key=GROQ_API_KEY)

    yield  # server runs here

    logger.info("Server shutting down.")


# -------------------------------------------------------
# App
# -------------------------------------------------------
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

app = FastAPI(
    title="Quran Alo API",
    description="Real-time Quran ayah recognition via voice → Whisper → fuzzy match",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------------
# Endpoints
# -------------------------------------------------------

@app.get("/", include_in_schema=False)
def serve_ui():
    """Serve the demo UI."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if not os.path.exists(index_path):
        return JSONResponse(status_code=404, content={"detail": "Frontend not found. Create frontend/index.html."})
    return FileResponse(index_path)

@app.get("/api/health")
def health():
    """Check server status and how many ayahs are indexed."""
    return {
        "status": "ok",
        "indexed_ayahs": len(ayah_index),
        "openai_ready": openai_client is not None and bool(OPENAI_API_KEY),
        "groq_ready": groq_client is not None and bool(GROQ_API_KEY),
    }


@app.post("/api/recognize")
async def recognize(
    audio: UploadFile = File(...),
    provider: str = Form("groq")
):
    """
    Main endpoint.

    1. Receive audio file (WebM/MP3/WAV/M4A — any format Whisper supports)
    2. Send to Groq or OpenAI Whisper with language='ar'
    3. Fuzzy-match transcription against in-memory Quran index
    4. Return matched ayah + tafsir

    Test via Swagger UI at /docs — upload any audio file.
    """
    t_start = time.perf_counter()

    if not ayah_index:
        raise HTTPException(
            status_code=503,
            detail="Quran index not loaded. Place JSON files in backend/data/ and restart.",
        )

    # --- Step 1: Save uploaded file to a temp file ---
    suffix = os.path.splitext(audio.filename or "audio.webm")[-1] or ".webm"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            contents = await audio.read()
            tmp.write(contents)
            tmp_path = tmp.name
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read audio: {e}")

    # --- Step 2: Whisper transcription ---
    try:
        t_whisper = time.perf_counter()
        with open(tmp_path, "rb") as audio_file:
            if provider == "groq":
                if not groq_client:
                    raise HTTPException(status_code=500, detail="GROQ_API_KEY is not configured.")
                transcription = groq_client.audio.transcriptions.create(
                    model="whisper-large-v3-turbo",
                    file=("audio.webm", audio_file.read()),
                    language="ar",          # force Arabic
                    response_format="text", 
                )
            else:
                if not openai_client:
                    raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured.")
                transcription = openai_client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language="ar",          # force Arabic
                    response_format="text", 
                )
        whisper_ms = round((time.perf_counter() - t_whisper) * 1000)
        logger.info(f"[{provider.upper()}] Whisper transcription ({whisper_ms}ms): '{transcription}'")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Whisper API error ({provider}): {e}")
    finally:
        os.unlink(tmp_path)  # cleanup temp file

    transcribed_text = transcription.strip() if isinstance(transcription, str) else ""

    if not transcribed_text:
        raise HTTPException(
            status_code=422,
            detail="Whisper could not transcribe any text from the audio.",
        )

    # --- Step 3: Fuzzy match against index ---
    t_match = time.perf_counter()
    match = find_ayah(transcribed_text, ayah_index)
    match_ms = round((time.perf_counter() - t_match) * 1000)

    total_ms = round((time.perf_counter() - t_start) * 1000)

    if not match:
        return JSONResponse(
            status_code=404,
            content={
                "matched": False,
                "transcribed_text": transcribed_text,
                "message": "কোনো আয়াত match হয়নি। আরেকটু স্পষ্ট করে পড়ুন।",
                "timing_ms": {"total": total_ms, "whisper": whisper_ms, "match": match_ms},
            },
        )

    return {
        "matched": True,
        "transcribed_text": transcribed_text,
        "surah_number": match["surah_number"],
        "surah_name": match["surah_name"],
        "surah_name_en": match["surah_name_en"],
        "ayah_number": match["ayah_number"],
        "ayah_text": match["ayah_text"],
        "confidence": match["confidence"],
        "tafsir": match["tafsir"],
        "timing_ms": {
            "total": total_ms,
            "whisper": whisper_ms,
            "match": match_ms,
        },
    }


@app.get("/api/surah/{number}")
def get_surah(number: int):
    """Return all ayahs of a specific surah by number (1–114)."""
    if number < 1 or number > 114:
        raise HTTPException(status_code=400, detail="Surah number must be between 1 and 114.")

    # Pull from index (avoid reloading disk)
    ayahs = [a for a in ayah_index if a["surah_number"] == number]

    if not ayahs:
        raise HTTPException(status_code=404, detail=f"Surah {number} not found in index.")

    return {
        "surah_number": number,
        "surah_name": ayahs[0]["surah_name"],
        "total_ayahs": len(ayahs),
        "ayahs": [
            {
                "ayah_number": a["ayah_number"],
                "text": a["text"],
                "tafsir": a["tafsir"],
            }
            for a in ayahs
        ],
    }
