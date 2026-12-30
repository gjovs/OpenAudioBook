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
from .voice_profiles import (
    create_custom_clone_profile,
    delete_custom_profile,
    list_profiles,
    public_profile,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

_gpu_cache = {"ts": 0.0, "data": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    jobs.start_idle_watchdog()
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


@app.post("/api/system/free-vram")
def free_vram_endpoint():
    try:
        jobs.free_vram_now()
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return {"ok": True, "magpie_server_ready": False}


@app.post("/api/system/stop-and-free")
def stop_and_free_endpoint():
    return jobs.stop_all_and_free()


@app.post("/api/jobs/cancel_all")
def cancel_all_jobs_endpoint():
    n = jobs.cancel_all_jobs()
    return {"ok": True, "cancelled_jobs": n}


@app.get("/api/sample")
def sample_pdf():
    sample = config.PROJECT_ROOT / "samples" / "sample_book_en.pdf"
    if not sample.is_file():
        raise HTTPException(status_code=404, detail="PDF de exemplo ainda não foi gerado.")
    return FileResponse(str(sample), media_type="application/pdf", filename="sample_book_en.pdf")


@app.post("/api/jobs")
async def create_job_endpoint(
    file: UploadFile = File(...),
    engine: str = Form("omnivoice"),
    voice: str = Form("sofia"),
    lang_mode: str = Form("auto"),
    start_page: int | None = Form(None),
    end_page: int | None = Form(None),
    exaggeration: float = Form(0.5),
    cfg_weight: float = Form(0.5),
    precision: str = Form("fp16"),
    sample_rate: int = Form(44100),
    num_steps: int = Form(16),
    use_sr: bool = Form(True),
    instruct: str = Form(""),
    profile_id: str = Form("sofia_natural"),
    prosody_mode: str = Form("subtle"),
    keep_warm: bool = Form(False),
    skip_front_matter: bool = Form(True),
    ref_audio: UploadFile | None = File(None),
):
    if engine not in ("magpie", "chatterbox", "omnivoice"):
        raise HTTPException(status_code=400, detail="engine deve ser 'omnivoice', 'magpie' ou 'chatterbox'.")
    if not (44100 <= sample_rate <= 96000):
        raise HTTPException(status_code=400, detail="sample_rate deve ser entre 44100 e 96000 Hz (mínimo 44,1 kHz).")
    if num_steps not in (16, 32):
        raise HTTPException(status_code=400, detail="num_steps deve ser 16 (rápido) ou 32 (qualidade extra).")
    if prosody_mode not in ("off", "subtle", "moderado"):
        raise HTTPException(status_code=400, detail="prosody_mode deve ser off, subtle ou moderado.")
    if instruct.strip():
        from .voice_profiles import validate_instruct
        try:
            validate_instruct(instruct)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve)) from ve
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
            sample_rate=sample_rate,
            num_steps=num_steps,
            use_sr=use_sr,
            instruct=instruct,
            profile_id=profile_id,
            prosody_mode=prosody_mode,
            keep_warm=keep_warm,
            skip_front_matter=skip_front_matter,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erro ao processar PDF: {e}") from e

    return JSONResponse(jobs.public_job(job), status_code=202)


@app.get("/api/voice-profiles")
def list_voice_profiles_endpoint():
    from .voice_profiles import INSTRUCT_GROUPS
    return {"profiles": [public_profile(p) for p in list_profiles()], "instruct_groups": INSTRUCT_GROUPS}


@app.post("/api/voice-profiles")
async def create_voice_profile_endpoint(
    name: str = Form(...),
    audio: UploadFile = File(...),
):
    if jobs.is_any_job_running():
        raise HTTPException(status_code=409, detail="Há um job usando a GPU agora. Aguarde terminar ou cancele antes de criar perfis.")
    data = await audio.read()
    ext = Path(audio.filename or "ref.wav").suffix.lower() or ".wav"
    try:
        prof = create_custom_clone_profile(name, data, ext)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Falha ao criar perfil: {e}") from e
    return JSONResponse(public_profile(prof), status_code=201)


@app.delete("/api/voice-profiles/{profile_id}")
def delete_voice_profile_endpoint(profile_id: str):
    if jobs.is_any_job_running():
        raise HTTPException(status_code=409, detail="Aguarde o job em execução terminar antes de remover perfis.")
    ok = delete_custom_profile(profile_id)
    if not ok:
        raise HTTPException(status_code=400, detail="Perfil não encontrado ou é um perfil padrão do sistema (não removível).")
    return {"ok": True}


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
