import json
import os
import subprocess
import time
import wave
from pathlib import Path

import requests

from . import config

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ACTIVE_CHILD_PROCS: set[subprocess.Popen] = set()


def kill_all_active_children() -> None:
    for proc in list(ACTIVE_CHILD_PROCS):
        _kill_process_tree(proc)
    ACTIVE_CHILD_PROCS.clear()


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def merge_wavs(wav_paths: list[Path], out_path: Path, pauses_s: list[float] | None = None, pause_s: float = 0.18) -> float:
    wav_paths = [Path(p) for p in wav_paths if Path(p).is_file()]
    if not wav_paths:
        raise FileNotFoundError("Nenhum segmento de áudio gerado para mesclar.")
    total_frames = 0
    with wave.open(str(wav_paths[0]), "rb") as first:
        params = first.getparams()
        sr = params.framerate
        sampwidth = params.sampwidth
        nchannels = params.nchannels
    frame_bytes = sampwidth * nchannels

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as out:
        out.setnchannels(nchannels)
        out.setsampwidth(sampwidth)
        out.setframerate(sr)
        for idx, p in enumerate(wav_paths):
            if idx > 0:
                pause = pauses_s[idx - 1] if pauses_s and idx - 1 < len(pauses_s) else pause_s
                n_sil = int(sr * pause)
                out.writeframesraw(b"\x00" * (n_sil * frame_bytes))
                total_frames += n_sil
            with wave.open(str(p), "rb") as w:
                frames = w.readframes(w.getnframes())
                out.writeframesraw(frames)
                total_frames += w.getnframes()
    return total_frames / float(sr)


class MagpieRuntime:
    """Manages the persistent native C++ NeMo-Speech.cpp server (Magpie + Riva Translate).

    Key anti-swapping settings:
    - Both models stay resident in VRAM on cuda:0 (fits ~5.1 GiB on a 6 GB RTX 2060).
    - UMA (CUDA managed memory) forced off so pages never migrate CPU<->GPU.
    - KV cache and CUDA graph decode remain enabled by the native engine.
    - No model reload per request; HTTP keep-alive via a single requests.Session.
    """

    def __init__(self):
        self.base_url = f"http://{config.NEMO_SERVE_HOST}:{config.NEMO_SERVE_PORT}"
        self.proc: subprocess.Popen | None = None
        self.session = requests.Session()
        self.log_path = config.DATA_DIR / "nemo_serve.log"
        self.pid_file = config.DATA_DIR / "nemo_serve.pid"
        self.adopted_pid: int | None = None
        self.last_activity = time.time()

    def _models_ok(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/v1/models", timeout=(0.25, 2.0))
            if r.status_code != 200:
                return False
            caps = {m.get("capability") for m in r.json().get("data", [])}
            return {"speech", "translation"}.issubset(caps)
        except Exception:
            return False

    def ready(self) -> bool:
        if not self._models_ok():
            return False
        try:
            r = self.session.get(f"{self.base_url}/ready", timeout=(0.25, 2.0))
            return r.status_code == 200 and bool(r.json().get("ready", True))
        except Exception:
            return False

    def _adopt_existing_pid(self) -> None:
        try:
            if self.pid_file.is_file():
                self.adopted_pid = int(self.pid_file.read_text().strip())
        except Exception:
            self.adopted_pid = None

    def ensure_running(self, timeout_s: float = 180.0) -> None:
        if self.ready():
            if self.proc is None:
                self._adopt_existing_pid()
            return
        exe = config.find_nemo_exe()
        if not config.NMT_GGUF.is_file():
            raise FileNotFoundError(f"GGUF do tradutor ausente: {config.NMT_GGUF}. Rode bootstrap.ps1.")
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(exe), "serve",
            "--tts-model", "magpie",
            "--nmt.model.path", str(config.NMT_GGUF),
            "--port", str(config.NEMO_SERVE_PORT),
            "--host", config.NEMO_SERVE_HOST,
            "--device", config.NEMO_DEVICE,
            "--tts.uma-mode", "off",
            "--tts.use-kv-cache",
            "--tts.lt-backend", "cuda",
            "--nmt.model.n_ctx", "1024",
        ]
        log_f = open(self.log_path, "ab")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(config.PROJECT_ROOT),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
        )
        try:
            self.pid_file.write_text(str(self.proc.pid))
        except Exception:
            pass
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"nemo-speech serve encerrou com código {self.proc.returncode}. Veja log em {self.log_path}"
                )
            if self.ready():
                self.last_activity = time.time()
                return
            time.sleep(1.0)
        raise TimeoutError(f"Servidor NMT+TTS não ficou pronto em {timeout_s}s. Veja {self.log_path}")

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _kill_process_tree(proc)
        elif self.pid_file.is_file():
            try:
                pid = int(self.pid_file.read_text().strip())
                check = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True, timeout=5)
                if "nemo-speech" in check.stdout.lower():
                    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            except Exception:
                pass
        try:
            self.pid_file.unlink(missing_ok=True)
        except Exception:
            pass
        self.adopted_pid = None


    def _server_port_alive(self) -> bool:
        try:
            self.session.get(f"{self.base_url}/health", timeout=(0.2, 0.3))
            return True
        except Exception:
            return False

    def translate(self, text: str, src: str = "en", dst: str = "pt-BR") -> str:
        r = self.session.post(
            f"{self.base_url}/v1/translations",
            json={"input": text, "source_language": src, "target_language": dst},
            timeout=120,
        )
        r.raise_for_status()
        items = r.json().get("translations", [])
        if not items or not items[0].get("text"):
            raise RuntimeError(f"Tradução vazia do servidor: {r.text[:300]}")
        self.last_activity = time.time()
        return items[0]["text"].strip()

    def synthesize_magpie(self, text_ptbr: str, out_wav: Path, voice: str = "sofia", timeout_s: float = 180.0) -> tuple[float, float]:
        voice_info = config.MAGPIE_VOICES.get(voice, config.MAGPIE_VOICES["sofia"])
        t0 = time.perf_counter()
        r = self.session.post(
            f"{self.base_url}/v1/audio/speech",
            json={
                "input": text_ptbr,
                "voice": voice_info["speaker"],
                "language": "pt-BR",
                "response_format": "wav",
            },
            timeout=timeout_s,
        )
        elapsed = time.perf_counter() - t0
        if r.status_code != 200:
            raise RuntimeError(f"Falha TTS Magpie ({r.status_code}): {r.text[:400]}")
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(r.content)
        self.last_activity = time.time()
        return elapsed, wav_duration(out_wav)


def _kill_process_tree(proc: subprocess.Popen) -> None:
    try:
        if proc.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        else:
            proc.kill()
        try:
            proc.wait(timeout=8)
        except Exception:
            pass
    except Exception:
        pass


def translate_lines_via_cli(lines: list[str], log_path: Path | None = None, cancel_check=None) -> tuple[list[str], float]:
    """One-shot batch translation for Chatterbox mode (frees NMT VRAM on process exit)."""
    if not lines:
        return [], 0.0
    tmp_dir = config.DATA_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{int(time.time() * 1000)}_{os.getpid()}"
    in_path = tmp_dir / f"nmt_in_{stamp}.txt"
    out_path = tmp_dir / f"nmt_out_{stamp}.txt"
    clean_lines = [" ".join(s.split()) for s in lines]
    in_path.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")

    exe = config.find_nemo_exe()
    cmd = [
        str(exe), "translate",
        "--model", str(config.NMT_GGUF),
        "-i", str(in_path),
        "-o", str(out_path),
        "--from", "en", "--to", "pt-BR",
        "--device", config.NEMO_DEVICE,
        "--force",
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        cwd=str(config.PROJECT_ROOT), creationflags=CREATE_NO_WINDOW,
    )
    ACTIVE_CHILD_PROCS.add(proc)
    stdout_buf = []
    stderr_buf = []

    def _read_out():
        try:
            stdout_buf.append(proc.stdout.read() if proc.stdout else "")
        except Exception:
            pass

    def _read_err():
        try:
            stderr_buf.append(proc.stderr.read() if proc.stderr else "")
        except Exception:
            pass

    import threading
    threading.Thread(target=_read_out, daemon=True).start()
    threading.Thread(target=_read_err, daemon=True).start()

    cancelled = False
    while proc.poll() is None:
        if cancel_check is not None and cancel_check():
            cancelled = True
            _kill_process_tree(proc)
            break
        time.sleep(0.25)

    elapsed = time.perf_counter() - t0
    try:
        if cancelled:
            return [], elapsed
        if proc.returncode != 0 or not out_path.is_file():
            err_txt = ''.join(stderr_buf)
            raise RuntimeError(f"Tradução em lote falhou (exit {proc.returncode}): {err_txt[-500:]}")
        out_lines = [ln.strip() for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(out_lines) != len(clean_lines):
            # Rare line-split mismatch: retry individually so alignment is never corrupted.
            results = []
            for ln in clean_lines:
                if cancel_check is not None and cancel_check():
                    return [], elapsed
                r = subprocess.run(
                    [str(exe), "translate", ln, "--model", str(config.NMT_GGUF), "--from", "en", "--to", "pt-BR", "--device", config.NEMO_DEVICE, "--json"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW,
                )
                start = r.stdout.find("[")
                data = json.loads(r.stdout[start:]) if start != -1 else []
                results.append(data[0]["text"].strip() if data else ln)
            return results, elapsed
        return out_lines, elapsed
    finally:
        ACTIVE_CHILD_PROCS.discard(proc)
        for p in (in_path, out_path):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

class PersistentNmt:
    """Persistent NMT-only NeMo-Speech server (Riva Translate 4B warm on GPU, no Magpie TTS).

    Measured on RTX 2060 6 GB alongside OmniVoice: ~1.4 s warm translation per ~65-word
    paragraph, stable VRAM plateau, zero per-segment model reload. Uses bounded n_ctx=768
    and max_new_tokens=384 to cap KV/graph memory footprint.
    """

    def __init__(self):
        self.port = config.NMT_SERVER_PORT
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.session = requests.Session()
        self.proc: subprocess.Popen | None = None
        self.pid_file = config.DATA_DIR / f"nmt_serve_{self.port}.pid"
        self.log_path = config.DATA_DIR / f"nmt_serve_{self.port}.log"
        self.last_activity = time.time()

    def _server_alive(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/ready", timeout=(0.25, 2.0))
            return r.status_code == 200 and bool(r.json().get("ready", True))
        except Exception:
            return False

    def _has_translation(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/v1/models", timeout=(0.25, 2.0))
            return any(m.get("capability") == "translation" for m in r.json().get("data", []))
        except Exception:
            return False

    def ensure_running(self, timeout_s: float = 120.0) -> None:
        if self._server_alive() and self._has_translation():
            return
        if not config.NMT_GGUF.is_file():
            raise FileNotFoundError(f"GGUF do tradutor ausente: {config.NMT_GGUF}")
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(config.find_nemo_exe()), "serve",
            "--nmt-model", str(config.NMT_GGUF),
            "--nmt.model.n_ctx", "768",
            "--nmt.generation.max_new_tokens", "384",
            "--port", str(self.port),
            "--host", "127.0.0.1",
            "--device", config.NEMO_DEVICE,
            "--no-ui",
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
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Servidor NMT encerrou (código {self.proc.returncode}). Veja {self.log_path}")
            if self._server_alive() and self._has_translation():
                self.last_activity = time.time()
                return
            time.sleep(1.0)
        raise TimeoutError("Servidor NMT não ficou pronto a tempo.")

    def translate(self, text: str, src: str = "en", dst: str = "pt-BR") -> str:
        t0 = time.perf_counter()
        r = self.session.post(
            f"{self.base_url}/v1/translations",
            json={"input": text, "source_language": src, "target_language": dst},
            timeout=120,
        )
        r.raise_for_status()
        items = r.json().get("translations", [])
        if not items or not items[0].get("text"):
            raise RuntimeError("Tradução vazia do servidor NMT quente.")
        self.last_activity = time.time()
        return items[0]["text"].strip()

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        ACTIVE_CHILD_PROCS.discard(proc)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _kill_process_tree(proc)
        elif self.pid_file.is_file():
            try:
                pid = int(self.pid_file.read_text().strip())
                check = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True, timeout=5)
                if "nemo-speech" in check.stdout.lower():
                    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            except Exception:
                pass
        try:
            self.pid_file.unlink(missing_ok=True)
        except Exception:
            pass

