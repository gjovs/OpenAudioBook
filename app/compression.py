"""Audio master compression helpers (FLAC lossless and AAC M4A) using ffmpeg.

Compression is atomic (.part -> os.replace), runs with BelowNormal priority and a
small thread count so it never starves GPU-serving processes, and never raises into
the caller's mastering flow (errors are reported in the returned dict).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import soundfile as sf

ALLOWED_BITRATES = ("48k", "64k", "80k", "96k", "128k")
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
CREATE_NO_WINDOW = 0x08000000


def find_ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return str(exe)
    except Exception:
        pass
    return shutil.which("ffmpeg")


def compress_master_file(
    wav_in: Path,
    formats: list[str] | tuple[str, ...],
    m4a_bitrate: str = "96k",
    threads: int = 2,
) -> dict:
    wav_in = Path(wav_in)
    result: dict = {"outputs": {}, "errors": {}}
    if not wav_in.is_file():
        result["errors"]["all"] = f"WAV inexistente: {wav_in}"
        return result
    exe = find_ffmpeg()
    if not exe:
        result["errors"]["all"] = "ffmpeg não encontrado (instale imageio-ffmpeg ou ffmpeg no PATH)."
        return result
    if m4a_bitrate not in ALLOWED_BITRATES:
        m4a_bitrate = "96k"
    sr = int(sf.info(str(wav_in)).samplerate)

    for fmt in formats:
        if fmt not in ("flac", "m4a"):
            continue
        out_path = wav_in.with_suffix(f".{fmt}")
        tmp_path = wav_in.with_suffix(f".{fmt}.part")
        tmp_path.unlink(missing_ok=True)
        if fmt == "flac":
            codec_args = ["-c:a", "flac", "-compression_level", "8", "-f", "flac"]
        else:
            codec_args = [
                "-c:a", "aac", "-b:a", m4a_bitrate, "-ar", str(sr), "-ac", "1",
                "-movflags", "+faststart", "-f", "mp4",
            ]
        cmd = [
            exe, "-hide_banner", "-y", "-i", str(wav_in), "-vn",
            *codec_args, "-threads", str(max(1, int(threads))), str(tmp_path),
        ]
        try:
            import os as _os
            cf = (CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS) if _os.name == "nt" else 0
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=cf)
            _stdout, stderr = p.communicate()
            if p.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                msg = (stderr or b"").decode("utf-8", errors="replace")[-400:]
                raise RuntimeError(f"ffmpeg rc={p.returncode}: {msg}")
            out_path.unlink(missing_ok=True)
            tmp_path.replace(out_path)
            result["outputs"][fmt] = str(out_path)
        except Exception as e:
            tmp_path.unlink(missing_ok=True)
            result["errors"][fmt] = str(e)[:300]
    return result
