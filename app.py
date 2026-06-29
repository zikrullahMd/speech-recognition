import os
import tempfile
import torch

from fastapi import FastAPI, UploadFile, File, HTTPException
from transformers import pipeline

MODEL_NAME = os.getenv("WHISPER_MODEL", "openai/whisper-large-v3")

app = FastAPI(title="Whisper Transcription Service")

device = 0 if torch.cuda.is_available() else -1
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

asr_pipeline = pipeline(
    task="automatic-speech-recognition",
    model=MODEL_NAME,
    torch_dtype=torch_dtype,
    device=device,
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    suffix = os.path.splitext(file.filename)[1] or ".audio"

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        result = asr_pipeline(
            tmp_path,
            return_timestamps=True,
            generate_kwargs={
                "task": "transcribe",
            },
        )

        return {
            "filename": file.filename,
            "text": result.get("text", ""),
            "chunks": result.get("chunks", []),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if "tmp_path" in locals() and os.path.exists(tmp_path):
            os.remove(tmp_path)