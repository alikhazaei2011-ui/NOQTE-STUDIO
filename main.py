import asyncio, os, re, tempfile
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import edge_tts
from pydub import AudioSegment

app = FastAPI(title="NOQTE STUDIO")
BASE = Path(__file__).parent
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=30000)
    voice: Literal["fa-IR-FaridNeural", "fa-IR-DilaraNeural"] = "fa-IR-FaridNeural"
    rate: int = Field(default=-8, ge=-30, le=30)
    pitch: int = Field(default=-2, ge=-15, le=15)
    volume: int = Field(default=0, ge=-20, le=20)
    pause_ms: int = Field(default=400, ge=0, le=2000)
    bitrate: Literal["128", "192"] = "192"

def split_text(text, limit=1800):
    chunks, current = [], ""
    parts = re.split(r'(?<=[.!?؟۔])\s+|\n+', text.replace("\r\n","\n").strip())
    for part in parts:
        part = part.strip()
        if not part: continue
        while len(part) > limit:
            cut = part.rfind(" ", 0, limit)
            if cut < 1: cut = limit
            piece, part = part[:cut].strip(), part[cut:].strip()
            if current: chunks.append(current); current = ""
            chunks.append(piece)
        if len(current) + len(part) + 1 <= limit:
            current = (current + " " + part).strip()
        else:
            if current: chunks.append(current)
            current = part
    if current: chunks.append(current)
    return chunks

@app.get("/")
async def home():
    return FileResponse(BASE / "static" / "index.html")

@app.get("/manifest.json")
async def manifest():
    return {"name":"NOQTE STUDIO","short_name":"NOQTE","start_url":"/","display":"standalone","background_color":"#0d0e12","theme_color":"#101116","icons":[{"src":"/static/icon.svg","sizes":"any","type":"image/svg+xml","purpose":"any maskable"}]}

@app.get("/sw.js")
async def service_worker():
    return FileResponse(BASE / "static" / "sw.js", media_type="application/javascript")

@app.post("/api/tts")
async def make_tts(req: TTSRequest):
    parts = split_text(req.text)
    if not parts: raise HTTPException(400, "متن قابل تبدیل نیست.")
    try:
        with tempfile.TemporaryDirectory() as td:
            combined = AudioSegment.empty()
            pause = AudioSegment.silent(duration=req.pause_ms)
            for i, part in enumerate(parts):
                path = os.path.join(td, f"part_{i}.mp3")
                comm = edge_tts.Communicate(part, req.voice, rate=f"{req.rate:+d}%", pitch=f"{req.pitch:+d}Hz", volume=f"{req.volume:+d}%")
                await comm.save(path)
                combined += AudioSegment.from_file(path, format="mp3")
                if i < len(parts)-1: combined += pause
            final = os.path.join(tempfile.gettempdir(), f"noqte-{next(tempfile._get_candidate_names())}.mp3")
            combined.export(final, format="mp3", bitrate=f"{req.bitrate}k")
        return FileResponse(final, media_type="audio/mpeg", filename="noqte-narration.mp3")
    except Exception as e:
        raise HTTPException(502, f"خطا در موتور تبدیل گفتار: {str(e)[:250]}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
