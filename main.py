import asyncio, logging, os, re, tempfile, uuid
from pathlib import Path
from typing import Literal
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import edge_tts
from pydub import AudioSegment

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("noqte")

app = FastAPI(title="NOQTE STUDIO")
jobs = {}
BASE = Path(__file__).parent
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=30000)
    engine: Literal["edge", "elevenlabs"] = "edge"
    voice: Literal["fa-IR-FaridNeural", "fa-IR-DilaraNeural"] = "fa-IR-FaridNeural"
    rate: int = Field(default=-2, ge=-30, le=30)
    pitch: int = Field(default=0, ge=-15, le=15)
    volume: int = Field(default=0, ge=-20, le=20)
    pause_ms: int = Field(default=450, ge=0, le=2000)
    bitrate: Literal["128", "192"] = "192"
    elevenlabs_api_key: str | None = None
    elevenlabs_voice_id: str | None = None

class VoicesRequest(BaseModel):
    api_key: str = Field(min_length=10, max_length=300)

def split_text(text, limit=600):
    # Keep paragraph boundaries intact; split only very long paragraphs at sentence boundaries.
    paragraphs = re.split(r"\n\s*\n", text.strip())
    chunks = []
    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        if len(paragraph) <= limit:
            chunks.append(paragraph)
            continue
        sentences = re.split(r"(?<=[.!?؟۔])\s+", paragraph)
        current = ""
        for sentence in sentences:
            sentence = sentence.strip()
            while len(sentence) > limit:
                cut = sentence.rfind(" ", 0, limit)
                if cut < 1:
                    cut = limit
                piece, sentence = sentence[:cut].strip(), sentence[cut:].strip()
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(piece)
            if len(current) + len(sentence) + 1 <= limit:
                current = (current + " " + sentence).strip()
            else:
                if current:
                    chunks.append(current)
                current = sentence
        if current:
            chunks.append(current)
    return chunks

@app.get("/")
async def home():
    return FileResponse(BASE / "static" / "index.html")

@app.get("/manifest.json")
async def manifest():
    return FileResponse(BASE / "static" / "manifest.json", media_type="application/manifest+json")

@app.get("/sw.js")
async def service_worker():
    return FileResponse(BASE / "static" / "sw.js", media_type="application/javascript")

@app.get("/api/health")
async def health():
    return {"ok": True, "service": "NOQTE STUDIO", "engines": ["edge", "elevenlabs"]}

@app.post("/api/elevenlabs/voices")
async def elevenlabs_voices(req: VoicesRequest):
    try:
        async with httpx.AsyncClient(timeout=25) as client:
            response = await client.get(
                "https://api.elevenlabs.io/v2/voices",
                headers={"xi-api-key": req.api_key}
            )
        if response.status_code != 200:
            raise HTTPException(response.status_code, "اتصال به ElevenLabs ناموفق بود؛ کلید API را بررسی کن.")
        data = response.json()
        voices = []
        for v in data.get("voices", []):
            labels = v.get("labels") or {}
            voices.append({
                "voice_id": v.get("voice_id"),
                "name": v.get("name") or "Voice",
                "gender": labels.get("gender", ""),
                "accent": labels.get("accent", ""),
                "description": labels.get("description", "")
            })
        return {"voices": voices}
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(502, "ارتباط با سرویس صدا برقرار نشد.")

async def synthesize(req: TTSRequest, job_id: str | None = None):
    parts = split_text(req.text)
    if not parts:
        raise HTTPException(400, "متن قابل تبدیل نیست.")
    if req.engine == "elevenlabs" and (not req.elevenlabs_api_key or not req.elevenlabs_voice_id):
        raise HTTPException(400, "کلید API و گوینده ElevenLabs را انتخاب کن.")
    try:
        with tempfile.TemporaryDirectory() as td:
            combined = AudioSegment.empty()
            pause = AudioSegment.silent(duration=req.pause_ms)
            for i, part in enumerate(parts):
                path = os.path.join(td, f"part_{i}.mp3")
                if job_id:
                    jobs[job_id].update(progress=max(8, int(i / len(parts) * 80)), message=f"در حال اتصال به موتور صدا؛ بخش {i+1} از {len(parts)}...")
                if req.engine == "elevenlabs":
                    payload = {"text": part, "model_id": "eleven_multilingual_v2", "language_code": "fa",
                        "voice_settings": {"stability": 0.42, "similarity_boost": 0.82, "style": 0.25,
                        "use_speaker_boost": True, "speed": max(0.7, min(1.2, 1 + req.rate / 100))}}
                    async with httpx.AsyncClient(timeout=120) as client:
                        response = await client.post(
                            f"https://api.elevenlabs.io/v1/text-to-speech/{req.elevenlabs_voice_id}?output_format=mp3_44100_128",
                            headers={"xi-api-key": req.elevenlabs_api_key, "Content-Type": "application/json"}, json=payload)
                    if response.status_code != 200:
                        detail = "سرویس ElevenLabs خطا داد؛ کلید، اعتبار حساب و دسترسی گوینده را بررسی کن."
                        if response.status_code == 401: detail = "کلید API معتبر نیست."
                        elif response.status_code == 429: detail = "سهمیه یا محدودیت درخواست ElevenLabs تمام شده است."
                        raise HTTPException(response.status_code, detail)
                    with open(path, "wb") as audio_file: audio_file.write(response.content)
                else:
                    comm = edge_tts.Communicate(part, req.voice, rate=f"{req.rate:+d}%", pitch=f"{req.pitch:+d}Hz", volume=f"{req.volume:+d}%")
                    await comm.save(path)
                if job_id:
                    jobs[job_id].update(progress=max(25, int((i + 0.35) / len(parts) * 85)), message=f"صدا ساخته شد؛ در حال پردازش بخش {i+1} از {len(parts)}...")
                segment = await asyncio.to_thread(AudioSegment.from_file, path, format="mp3")
                combined += segment
                if i < len(parts) - 1: combined += pause
                if job_id: jobs[job_id].update(progress=int((i + 1) / len(parts) * 90), message=f"در حال ساخت بخش {i+1} از {len(parts)}...")
            if job_id: jobs[job_id].update(progress=95, message="در حال ترکیب و آماده‌سازی فایل نهایی...")
            final = os.path.join(tempfile.gettempdir(), f"noqte-{uuid.uuid4().hex}.mp3")
            await asyncio.to_thread(combined.export, final, format="mp3", bitrate=f"{req.bitrate}k")
        if job_id: jobs[job_id].update(status="done", progress=100, message="نریشن آماده شد", path=final)
        return final
    except Exception as e:
        if job_id:
            logger.exception("Narration generation failed")
            detail = e.detail if isinstance(e, HTTPException) else str(e)
            jobs[job_id].update(status="failed", error=str(detail)[:250], message="ساخت نریشن با خطا روبه‌رو شد")
        raise

@app.post("/api/tts/jobs")
async def start_tts_job(req: TTSRequest):
    parts = split_text(req.text)
    if not parts: raise HTTPException(400, "متن قابل تبدیل نیست.")
    if req.engine == "elevenlabs" and (not req.elevenlabs_api_key or not req.elevenlabs_voice_id):
        raise HTTPException(400, "کلید API و گوینده ElevenLabs را انتخاب کن.")
    job_id = uuid.uuid4().hex
    jobs[job_id] = {"status": "running", "progress": 0, "message": "در حال شروع موتور صدا..."}
    async def runner():
        try: await synthesize(req, job_id)
        except Exception: pass
    asyncio.create_task(runner())
    return {"job_id": job_id}

@app.get("/api/tts/jobs/{job_id}")
async def get_tts_job(job_id: str):
    job = jobs.get(job_id)
    if not job: raise HTTPException(404, "درخواست ساخت پیدا نشد.")
    return {k: v for k, v in job.items() if k != "path"}

@app.get("/api/tts/jobs/{job_id}/audio")
async def get_tts_audio(job_id: str):
    job = jobs.get(job_id)
    if not job or job.get("status") != "done" or not job.get("path"):
        raise HTTPException(404, "فایل صوتی هنوز آماده نیست.")
    return FileResponse(job["path"], media_type="audio/mpeg", filename="noqte-narration.mp3")

@app.post("/api/tts")
async def make_tts(req: TTSRequest):
    final = await synthesize(req)
    return FileResponse(final, media_type="audio/mpeg", filename="noqte-narration.mp3")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
