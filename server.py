"""Online mode server. pip install "audio-separator[gpu]" fastapi uvicorn soundfile numpy
(use audio-separator[cpu] without an NVIDIA GPU; ffmpeg must be installed)
Run: VR_KEY=yourpassword uvicorn server:app --host 0.0.0.0 --port 8000"""
import asyncio, io, os, secrets, tempfile, zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
from audio_separator.separator import Separator
from fastapi import FastAPI, HTTPException, Request, Response

KEY = os.environ["VR_KEY"]
ALLOWED = {"UVR-MDX-NET-Inst_HQ_3.onnx", "UVR-MDX-NET-Voc_FT.onnx", "Kim_Vocal_2.onnx"}
app = FastAPI()
lock = asyncio.Lock()

def process(data, suffix, models):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / ("input" + suffix)
        src.write_bytes(data)
        stems = {"Vocals": [], "Instrumental": []}
        for i, model in enumerate(models):
            out = Path(tmp) / str(i)
            sep = Separator(output_dir=str(out), output_format="WAV")
            sep.load_model(model_filename=model)
            for name in sep.separate(str(src)):
                stem = "Vocals" if "(Vocals)" in name else "Instrumental"
                audio, rate = sf.read(out / Path(name).name, always_2d=True)
                stems[stem].append(audio)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for stem, parts in stems.items():
                n = min(len(p) for p in parts)
                wav = io.BytesIO()
                sf.write(wav, np.mean([p[:n] for p in parts], axis=0), rate, format="WAV", subtype="PCM_16")
                z.writestr(stem + ".wav", wav.getvalue())
        return buf.getvalue()

@app.post("/separate")
async def separate(request: Request, models: str, name: str = "song.mp3"):
    if not secrets.compare_digest(request.headers.get("x-key", "").encode(), KEY.encode()):
        raise HTTPException(401)
    chosen = models.split(",")
    if not set(chosen) <= ALLOWED:
        raise HTTPException(400)
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > 100_000_000:
            raise HTTPException(413)
    suffix = Path(name).suffix
    if not suffix[1:].isalnum():
        suffix = ".mp3"
    async with lock:
        result = await asyncio.to_thread(process, bytes(data), suffix, chosen)
    return Response(result, media_type="application/zip")
