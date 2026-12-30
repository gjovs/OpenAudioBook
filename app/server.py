import argparse
import hashlib
import json
import re
import subprocess
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import soundfile as sf

from . import config, jobs
from .fluid_runtime import fluid_runtime
from .mastering import master_waveform
from .voice_profiles import (
    create_custom_clone_profile,
    delete_custom_profile,
    get_profile,
    list_profiles,
    public_profile,
)

PREVIEW_DIR = config.DATA_DIR / "previews"
PREVIEW_SAMPLE_TEXT = (
    "Quando a noite desceu sobre o vale, ela abriu a janela e respirou fundo. "
    "As estrelas brilhavam em silêncio sobre as montanhas, e uma brisa suave anunciava que algo extraordinário estava prestes a acontecer."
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
    speech_speed: float = Form(1.0),
    compress_flac: bool = Form(False),
    compress_m4a: bool = Form(False),
    compress_bitrate: str = Form("96k"),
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
    if not (0.7 <= speech_speed <= 1.5):
        raise HTTPException(status_code=400, detail="speech_speed deve estar entre 0.7 e 1.5 (1.0 = velocidade natural).")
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
            speech_speed=speech_speed,
            compress_flac=compress_flac,
            compress_m4a=compress_m4a,
            compress_bitrate=compress_bitrate,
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


@app.post("/api/voice-profiles/{profile_id}/preview")
def generate_profile_preview(profile_id: str, speed: float = 1.0, refresh: bool = False, instruct_override: str | None = None):
    profile = get_profile(profile_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Perfil de voz não encontrado.")
    if not (0.7 <= speed <= 1.5):
        raise HTTPException(status_code=400, detail="speed deve estar entre 0.7 e 1.5.")
    if jobs.is_any_job_running():
        raise HTTPException(status_code=409, detail="Há um audiobook em geração na GPU agora. Aguarde terminar ou pare o job antes de ouvir amostras.")

    kind = profile["kind"]
    ref_wav = profile.get("ref_wav") or ""
    ref_text = profile.get("ref_text", "") if kind == "clone" else ""
    instruct = (profile.get("instruct") or "") if kind == "design" else ""
    if kind == "design" and instruct_override is not None and instruct_override.strip():
        from .voice_profiles import validate_instruct
        try:
            validate_instruct(instruct_override)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve)) from ve
        instruct = instruct_override.strip()
    ref_mtime = Path(ref_wav).stat().st_mtime if ref_wav and Path(ref_wav).is_file() else 0
    raw_key = f"{profile['id']}|{kind}|{instruct}|{ref_wav}|{ref_mtime}|{ref_text}|{round(speed, 3)}"
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{profile_id}_{digest}"
    wav_path = PREVIEW_DIR / f"{stem}.wav"
    meta_path = PREVIEW_DIR / f"{stem}.json"

    if not refresh and wav_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {**meta, "ok": True, "cached": True, "audio_url": f"/api/voice-previews/{wav_path.name}"}

    preset_name = profile["id"] if (kind == "clone" and profile.get("builtin")) else None
    raw_wav = PREVIEW_DIR / f"{stem}_raw.wav"
    try:
        gen_s, _dur_tts, native_sr = fluid_runtime.synthesize_omnivoice(
            PREVIEW_SAMPLE_TEXT, raw_wav,
            kind=kind, preset_name=preset_name,
            ref_wav=ref_wav or None, ref_text=ref_text,
            steps=16, seed=7, instruct=instruct or None, speed=speed,
        )
        arr, sr = sf.read(str(raw_wav), dtype="float32")
        mastered = master_waveform(arr, sr)
        sf.write(str(wav_path), mastered, sr, subtype="PCM_16")
        duration_s = len(mastered) / float(sr)
        words = len(PREVIEW_SAMPLE_TEXT.split())
        meta = {
            "profile_id": profile_id,
            "profile_name": profile["name"],
            "kind": kind,
            "text": PREVIEW_SAMPLE_TEXT,
            "duration_s": round(duration_s, 2),
            "wpm": round(words / max(duration_s, 0.1) * 60, 1),
            "gen_s": round(gen_s, 2),
            "speed": round(speed, 3),
            "sample_rate": sr,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        old_wavs = sorted(
            [p for p in PREVIEW_DIR.glob(f"{profile_id}_*.wav") if p != wav_path],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for extra in old_wavs[7:]:
            for victim in (extra, extra.with_suffix(".json")):
                try:
                    victim.unlink(missing_ok=True)
                except OSError:
                    pass
        return {**meta, "ok": True, "cached": False, "audio_url": f"/api/voice-previews/{wav_path.name}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Falha ao gerar amostra de voz: {e}") from e
    finally:
        raw_wav.unlink(missing_ok=True)


@app.get("/api/voice-previews/{name}")
def get_profile_preview_wav(name: str):
    if not re.fullmatch(r"[A-Za-z0-9_]+\.wav", name or ""):
        raise HTTPException(status_code=400, detail="Nome de arquivo inválido.")
    wav_path = PREVIEW_DIR / name
    if not wav_path.is_file():
        raise HTTPException(status_code=404, detail="Amostra não encontrada (gere novamente).")
    return FileResponse(str(wav_path), media_type="audio/wav")


FREEZE_ANCHOR_TEXT = (
    "Naquela manhã tranquila, a cidade acordou devagar sob um céu azul e limpo, "
    "enquanto uma brisa suave passava pelas árvores da praça central."
)


@app.post("/api/voice-profiles/freeze-design")
def freeze_design_profile(payload: dict = Body(...)):
    from .voice_profiles import validate_instruct
    if jobs.is_any_job_running():
        raise HTTPException(status_code=409, detail="Há um audiobook em geração na GPU. Aguarde terminar ou cancele antes de congelar uma voz.")

    instruct = str(payload.get("instruct") or "").strip()
    if not instruct:
        raise HTTPException(status_code=400, detail="Informe os atributos instruct (ex.: female, young adult, moderate pitch).")
    try:
        validate_instruct(instruct)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve

    speed = float(payload.get("speed") or 1.0)
    if not (0.7 <= speed <= 1.5):
        raise HTTPException(status_code=400, detail="speed deve estar entre 0.7 e 1.5.")
    seed = int(payload.get("seed", 7))

    tmp_dir = config.DATA_DIR / "freeze_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(f"{instruct}|{speed}|{seed}|{time.time()}".encode("utf-8")).hexdigest()[:10]
    raw_wav = tmp_dir / f"design_{tag}.wav"
    try:
        fluid_runtime.synthesize_omnivoice(
            FREEZE_ANCHOR_TEXT, raw_wav,
            kind="design", instruct=instruct, steps=32, seed=seed, speed=speed,
        )
        name = str(payload.get("name") or "").strip() or f"Voz Fixa ({instruct[:22]})"
        prof = create_custom_clone_profile(
            name, raw_wav.read_bytes(), ".wav",
            description=f"Voz sintética do Voice Design ({instruct}) congelada e fixada por referência de clonagem.",
        )
        return JSONResponse(public_profile(prof), status_code=201)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Falha ao congelar voz do Voice Design: {e}") from e
    finally:
        raw_wav.unlink(missing_ok=True)


@app.get("/api/voice-profiles/{profile_id}/ref-audio")
def get_profile_reference_audio(profile_id: str):
    profile = get_profile(profile_id)
    if not profile or profile.get("kind") != "clone" or not profile.get("ref_wav"):
        raise HTTPException(status_code=404, detail="Perfil sem áudio de referência.")
    p = Path(profile["ref_wav"])
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Arquivo de referência não encontrado no disco.")
    return FileResponse(str(p), media_type="audio/wav")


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
def download_job_endpoint(job_id: str, variant: str = "master", fmt: str = "wav"):
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job não encontrado.")
    fmt_clean = fmt.lower() if fmt.lower() in ("wav", "flac", "m4a") else "wav"
    base = "audiobook_no_sr" if variant == "no_sr" else "audiobook"
    wav_path = config.JOBS_DIR / job_id / f"{base}.{fmt_clean}"
    if not wav_path.is_file() and fmt_clean != "wav":
        alt_names = (
            ("audiobook_nosr.flac",) if fmt_clean == "flac" and variant == "no_sr"
            else ("audiobook_nosr.m4a",) if fmt_clean == "m4a" and variant == "no_sr"
            else ("audiobook_sr.flac",) if fmt_clean == "flac"
            else ("audiobook_sr.m4a",)
        )
        wav_path = next((config.JOBS_DIR / job_id / a for a in alt_names if (config.JOBS_DIR / job_id / a).is_file()), wav_path)
    if not wav_path.is_file():
        raise HTTPException(status_code=404, detail=f"Áudio ({fmt_clean}) ainda não disponível.")
    stem = Path(job.get("filename", "audiobook")).stem
    suffix = "_ptbr_sem_sr" if variant == "no_sr" else "_ptbr"
    media = {"wav": "audio/wav", "flac": "audio/flac", "m4a": "audio/mp4"}[fmt_clean]
    return FileResponse(str(wav_path), media_type=media, filename=f"{stem}{suffix}.{fmt_clean}")


@app.get("/api/jobs/{job_id}/segments/{idx}.wav")
def segment_audio_endpoint(job_id: str, idx: int):
    wav_path = config.JOBS_DIR / job_id / "segments" / f"seg_{idx:04d}.wav"
    if not wav_path.is_file():
        raise HTTPException(status_code=404, detail="Segmento ainda não sintetizado.")
    return FileResponse(str(wav_path), media_type="audio/wav")


@app.post("/api/jobs/{job_id}/resume")
def resume_job_endpoint(job_id: str):
    try:
        job = jobs.resume_job(job_id)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    return JSONResponse(jobs.public_job(job), status_code=202)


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
