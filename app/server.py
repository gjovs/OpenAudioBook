import argparse
import subprocess
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, jobs

STATIC_DIR = Path(__file__).resolve().parent / "static"

_gpu_cache = {"ts": 0.0, "data": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    jobs.warm_magpie_in_background()
    yield


app = FastAPI(title="OpenAudioBook", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"), headers={"Cache-Control": "no-cache"})


@app.get("/api/system")
def system_info():
    now = time.time()
    if _gpu_cache["data"] is None or now - _gpu_cache["ts"] > 1.5:
        gpu = {}
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=5,
            )
            if out.returncode == 0 and out.stdout.strip():
                parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
                gpu = {
                    "name": parts[0],
                    "vram_used_mb": int(parts[1]),
                    "vram_total_mb": int(parts[2]),
                    "gpu_util_pct": int(parts[3]),
                    "temp_c": int(parts[4]),
                }
        except Exception:
            pass
        _gpu_cache.update(ts=now, data=gpu)

    magpie_ready = False
    try:
        magpie_ready = jobs.runtime.ready()
    except Exception:
        pass

    return {
        "gpu": _gpu_cache["data"],
        "magpie_server_ready": magpie_ready,
        "voices": config.MAGPIE_VOICES,
        "default_ref_wav": config.DEFAULT_REF_WAV.is_file(),
    }


@app.get("/api/sample")
def sample_pdf():
    sample = config.PROJECT_ROOT / "samples" / "sample_book_en.pdf"
    if not sample.is_file():
        raise HTTPException(status_code=404, detail="PDF de exemplo ainda não foi gerado.")
    return FileResponse(str(sample), media_type="application/pdf", filename="sample_book_en.pdf")


@app.post("/api/jobs")
async def create_job_endpoint(
    file: UploadFile = File(...),
    engine: str = Form("magpie"),
    voice: str = Form("sofia"),
    lang_mode: str = Form("auto"),
    start_page: int | None = Form(None),
    end_page: int | None = Form(None),
    exaggeration: float = Form(0.5),
    cfg_weight: float = Form(0.5),
    precision: str = Form("fp16"),
    ref_audio: UploadFile | None = File(None),
):
    if engine not in ("magpie", "chatterbox"):
        raise HTTPException(status_code=400, detail="engine deve ser 'magpie' ou 'chatterbox'.")
    if lang_mode not in ("auto", "en", "pt"):
        raise HTTPException(status_code=400, detail="lang_mode inválido.")
    if precision not in ("fp16", "fp32"):
        raise HTTPException(status_code=400, detail="precision deve ser fp16 ou fp32.")

    filename = Path(file.filename or "book.pdf").name
    ext = Path(filename).suffix.lower()
    if ext not in (".pdf", ".epub", ".md", ".markdown", ".txt"):
        raise HTTPException(status_code=400, detail="Envie um arquivo .pdf, .epub, .md ou .txt.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Arquivo vazio.")
    if len(file_bytes) > 120 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Arquivo muito grande (máximo 120 MB).")

    ref_bytes = None
    ref_ext = ".wav"
    if ref_audio is not None and ref_audio.filename:
        ref_bytes = await ref_audio.read()
        ref_ext = Path(ref_audio.filename).suffix.lower() or ".wav"

    try:
        job = jobs.create_job(
            filename,
            file_bytes,
            engine=engine,
            voice=voice,
            lang_mode=lang_mode,
            start_page=start_page if start_page and start_page > 0 else None,
            end_page=end_page if end_page and end_page > 0 else None,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            precision=precision,
            ref_audio_bytes=ref_bytes,
            ref_audio_ext=ref_ext,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erro ao processar PDF: {e}") from e

    return JSONResponse(jobs.public_job(job), status_code=202)


@app.get("/api/jobs")
def list_jobs_endpoint():
    return {"jobs": jobs.list_jobs()}


@app.get("/api/jobs/{job_id}")
def get_job_endpoint(job_id: str):
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job não encontrado.")
    return jobs.public_job(job)


@app.get("/api/jobs/{job_id}/download")
def download_job_endpoint(job_id: str):
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job não encontrado.")
    wav_path = config.JOBS_DIR / job_id / "audiobook.wav"
    if not wav_path.is_file():
        raise HTTPException(status_code=404, detail="Áudio completo ainda não disponível.")
    stem = Path(job.get("filename", "audiobook")).stem
    return FileResponse(str(wav_path), media_type="audio/wav", filename=f"{stem}_ptbr.wav")


@app.get("/api/jobs/{job_id}/segments/{idx}.wav")
def segment_audio_endpoint(job_id: str, idx: int):
    wav_path = config.JOBS_DIR / job_id / "segments" / f"seg_{idx:04d}.wav"
    if not wav_path.is_file():
        raise HTTPException(status_code=404, detail="Segmento ainda não sintetizado.")
    return FileResponse(str(wav_path), media_type="audio/wav")


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job_endpoint(job_id: str):
    ok = jobs.request_cancel(job_id)
    if not ok:
        raise HTTPException(status_code=400, detail="Job não está ativo ou não existe.")
    return {"ok": True}


def main():
    parser = argparse.ArgumentParser(description="OpenAudioBook local server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Abrir navegador automaticamente")
    args = parser.parse_args()

    if args.open:
        webbrowser.open(f"http://{args.host}:{args.port}")

    import uvicorn
    uvicorn.run("app.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
