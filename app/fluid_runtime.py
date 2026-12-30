"""Persistent OmniVoice Fluido + MossFormer2 SR runtime via audio.cpp C++ server.

Features verified on RTX 2060 6 GB:
- Server process with lazy_load=True starts using ~0 model VRAM.
- max_loaded_models=1 keeps a single model resident in VRAM at a time.
- /v1/tasks/unload_all_models releases VRAM to baseline without killing the server.
- Native --idle-unload-ms unloads resident weights automatically after inactivity.
- Parakeet-TDT 0.6B v3 ASR auto-transcribes user reference audio and trims to a
  complete sentence with exact transcript alignment.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import time
import wave
from pathlib import Path

import librosa
import requests
import soundfile as sf

from . import config
from .engines import ACTIVE_CHILD_PROCS, _kill_process_tree

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class FluidVoiceRuntime:
    def __init__(self):
        self.port = config.AUDIOCPP_SERVER_PORT
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.session = requests.Session()
        self.proc: subprocess.Popen | None = None
        self.pid_file = config.DATA_DIR / "audiocpp_serve.pid"
        self.log_path = config.DATA_DIR / "audiocpp_serve.log"
        self.cfg_path = config.DATA_DIR / "audiocpp_fluid_config.json"

    def _loaded_preset_names(self) -> set[str]:
        try:
            cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
            for m in cfg.get("models", []):
                if m.get("id") == "omnivoice":
                    return set((m.get("voice_presets") or {}).keys())
        except Exception:
            pass
        return set()

    def _server_alive(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/health", timeout=(0.25, 0.5))
            return r.status_code == 200
        except Exception:
            return False

    def ensure_running(self) -> None:
        if self._server_alive():
            return
        for p in (config.OMNI_GGUF, config.SR_GGUF):
            if not Path(p).is_file():
                raise FileNotFoundError(f"Modelo GGUF ausente: {p}. Execute bootstrap.ps1 para baixar os modelos fluidos.")

        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cfg = {
            "host": "127.0.0.1",
            "port": self.port,
            "backend": "cuda",
            "device": 0,
            "threads": 8,
            "lazy_load": True,
            "max_loaded_models": 1,
            "models": [
                {
                    "id": "omnivoice",
                    "family": "omnivoice",
                    "path": str(config.OMNI_GGUF.resolve()).replace("\\", "/"),
                    "task": "tts",
                    "mode": "offline",
                    "session_options": {
                        "omnivoice.perf_mode": "flash_attention",
                        "omnivoice.generator_weight_type": "f16",
                        "omnivoice.audio_tokenizer_weight_type": "f16",
                    },
                },
                {
                    "id": "mossformer-sr",
                    "family": "mossformer2",
                    "path": str(config.SR_GGUF.resolve()).replace("\\", "/"),
                    "task": "s2s",
                    "mode": "offline",
                },
            ],
        }
        # Named voice_presets for clone profiles; default_voice_preset is intentionally omitted
        # so Voice Design and Auto Voice requests never inherit a clone reference by default.
        from .voice_profiles import all_clone_presets_for_server
        cfg["models"][0]["voice_presets"] = all_clone_presets_for_server()

        self.cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        srv_exe = config.find_runtime_binary("audiocpp_server.exe")
        cmd = [
            str(srv_exe), "--config", str(self.cfg_path),
            "--no-ui", "--idle-unload-ms", str(config.AUDIOCPP_IDLE_UNLOAD_MS),
        ]
        log_f = open(self.log_path, "ab")
        self.proc = subprocess.Popen(
            cmd, cwd=str(config.PROJECT_ROOT), stdout=log_f, stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
        )
        ACTIVE_CHILD_PROCS.add(self.proc)
        try:
            self.pid_file.write_text(str(self.proc.pid))
        except Exception:
            pass

        deadline = time.time() + 120
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"audiocpp_server encerrou (código {self.proc.returncode}). Veja {self.log_path}")
            if self._server_alive():
                return
            time.sleep(0.8)
        raise TimeoutError("audiocpp_server não ficou pronto em 120s.")

    def synthesize_omnivoice(
        self,
        text: str,
        out_wav: Path,
        *,
        kind: str = "clone",
        preset_name: str | None = None,
        ref_wav: str | None = None,
        ref_text: str = "",
        steps: int = 16,
        seed: int = 42,
        instruct: str | None = None,
        speed: float = 1.0,
    ) -> tuple[float, float, int]:
        self.ensure_running()
        options = {"language": "pt", "num_inference_steps": int(steps), "seed": int(seed), "speed": float(speed)}
        payload = {"model": "omnivoice", "input": text, "options": options}
        if kind == "clone":
            if preset_name and preset_name in self._loaded_preset_names():
                payload["voice"] = preset_name
            elif ref_wav:
                payload["voice_ref"] = str(Path(ref_wav).resolve()).replace("\\", "/")
                payload["reference_text"] = ref_text
        elif kind == "design":
            options["instruct"] = instruct or "female, young adult, moderate pitch"
        # kind == "auto": no voice_ref and no instruct (server has no default_voice_preset)

        t0 = time.perf_counter()
        r = self.session.post(f"{self.base_url}/v1/audio/speech", json=payload, timeout=180)
        wall = time.perf_counter() - t0
        if r.status_code != 200:
            raise RuntimeError(f"Falha OmniVoice HTTP ({r.status_code}): {r.text[:400]}")
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(r.content)
        with wave.open(str(out_wav), "rb") as w:
            sr = w.getframerate()
            dur = w.getnframes() / float(sr)
        return wall, dur, sr

    def super_resolve_48k(self, in_wav: Path, out_wav: Path) -> float:
        self.ensure_running()
        dur_s = float(sf.info(str(in_wav)).duration) if Path(in_wav).is_file() else 60.0
        read_timeout = max(600.0, dur_s * 2.5)
        t0 = time.perf_counter()
        r = self.session.post(
            f"{self.base_url}/v1/tasks/run",
            json={"model": "mossformer-sr", "request": {"audio": str(Path(in_wav).resolve()).replace("\\", "/"), "options": {"audio_chunk_duration_sec": 16.0}}},
            timeout=(10.0, read_timeout),
        )
        wall = time.perf_counter() - t0
        if r.status_code != 200:
            raise RuntimeError(f"Falha SR MossFormer2 ({r.status_code}): {r.text[:400]}")
        data = r.json()
        b64 = data.get("audio") or (data.get("result") or {}).get("audio") or ""
        if not b64:
            raise RuntimeError("Resposta de SR sem campo de áudio base64.")
        if b64.startswith("data:") and "," in b64:
            b64 = b64.split(",", 1)[1]
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(base64.b64decode(b64))
        return wall

    def unload_models(self, model_ids: list[str] | None = None) -> None:
        try:
            if model_ids:
                self.session.post(f"{self.base_url}/v1/tasks/unload_models", json={"model_ids": model_ids}, timeout=60)
            else:
                self.session.post(f"{self.base_url}/v1/tasks/unload_all_models", timeout=60)
            time.sleep(1.5)
        except Exception:
            pass

    def stop(self, force: bool = False) -> None:
        proc = self.proc
        self.proc = None
        ACTIVE_CHILD_PROCS.discard(proc)
        if not force and proc is not None and proc.poll() is None and self._server_alive():
            self.unload_models(None)
        if proc is not None and proc.poll() is None:
            if force:
                _kill_process_tree(proc)
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    _kill_process_tree(proc)
        elif self.pid_file.is_file():
            try:
                pid = int(self.pid_file.read_text().strip())
                check = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True, timeout=5)
                if "audiocpp_server" in check.stdout.lower():
                    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            except Exception:
                pass
        try:
            self.pid_file.unlink(missing_ok=True)
        except Exception:
            pass



fluid_runtime = FluidVoiceRuntime()


def transcribe_and_trim_reference(ref_wav: Path, work_dir: Path) -> tuple[Path, str]:
    """Auto-transcribe arbitrary reference audio via NVIDIA Parakeet ASR and cut a clean sentence."""
    cli_exe = config.find_runtime_binary("audiocpp_cli.exe")
    work_dir.mkdir(parents=True, exist_ok=True)
    txt_path = work_dir / "ref_asr_text.txt"
    words_path = work_dir / "ref_asr_words.json"

    cmd = [
        str(cli_exe), "--task", "asr", "--family", "parakeet_tdt",
        "--model", str(config.ASR_GGUF), "--backend", "cuda", "--threads", "6",
        "--audio", str(ref_wav.resolve()),
        "--text-out", str(txt_path), "--words-out", str(words_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, creationflags=CREATE_NO_WINDOW)
    if proc.returncode != 0 or not words_path.is_file():
        raise RuntimeError(f"Falha ao transcrever referência com Parakeet ASR: {proc.stderr[-300:]}")

    import re
    words = json.loads(words_path.read_text(encoding="utf-8"))
    if not words:
        raise RuntimeError("Parakeet ASR não detectou fala no áudio de referência.")

    # Estimate timestamp sample rate from last word end vs audio duration.
    audio_full, _ = librosa.load(str(ref_wav), sr=24000)
    total_dur = len(audio_full) / 24000.0
    last_end_raw = float(words[-1]["end_sample"])
    sr_assumed = last_end_raw / max(total_dur, 1e-3)
    if abs(sr_assumed - 16000) / 16000 > 0.25:
        sr_word = last_end_raw / max(total_dur, 1e-3)
    else:
        sr_word = 16000.0

    cut_words = []
    chosen_end = None
    start_word_sec = float(words[0]["start_sample"]) / sr_word
    for w in words:
        st_s = float(w["start_sample"]) / sr_word
        en_s = float(w["end_sample"]) / sr_word
        if st_s < start_word_sec:
            continue
        if st_s - start_word_sec > 12.0 and cut_words:
            chosen_end = float(cut_words[-1]["end_sample"]) / sr_word
            break
        cut_words.append(w)
        span = en_s - start_word_sec
        if span >= 4.2 and re.search(r"[.?!]$", str(w["word"])):
            chosen_end = en_s
            break
    if chosen_end is None:
        chosen_end = min(float(cut_words[-1]["end_sample"]) / sr_word, start_word_sec + 12.0)

    start_sec = max(0.0, start_word_sec - 0.08)
    end_sec = min(total_dur, chosen_end + 0.08)
    s0 = int(start_sec * 24000)
    s1 = min(len(audio_full), int(end_sec * 24000))
    clip = audio_full[s0:s1]
    out_wav = work_dir / "ref_auto_24k.wav"
    sf.write(str(out_wav), clip, 24000, subtype="PCM_16")
    exact_text = " ".join(str(w["word"]) for w in cut_words).strip()
    exact_text = re.sub(r"\s+", " ", exact_text)
    (work_dir / "ref_auto_24k.txt").write_text(exact_text, encoding="utf-8")
    return out_wav, exact_text


def resample_wav_file(in_wav: Path, target_sr: int, out_wav: Path) -> None:
    import soxr

    data, sr = sf.read(str(in_wav), dtype="float32")
    if sr != target_sr:
        data = soxr.resample(data, sr, target_sr, quality="VHQ")
    peak = float(abs(data).max()) if len(data) else 0.0
    if peak > 0.99:
        data = data / peak * 0.99
    sf.write(str(out_wav), data, target_sr, subtype="PCM_16")
