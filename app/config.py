import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("OPENAUDIOBOOK_DATA_DIR", PROJECT_ROOT / "data"))
JOBS_DIR = DATA_DIR / "jobs"
RUNTIME_DIR = Path(os.environ.get("NEMO_RUNTIME_DIR", PROJECT_ROOT / "runtime"))
MODELS_DIR = Path(os.environ.get("OPENAUDIOBOOK_MODELS_DIR", PROJECT_ROOT / "models"))

NMT_GGUF = Path(os.environ.get("OPENAUDIOBOOK_NMT_GGUF", MODELS_DIR / "riva-translate-4b-instruct-v2-Q4_K_M.gguf"))
CB_CKPT_DIR = Path(os.environ.get("OPENAUDIOBOOK_CB_CKPT", MODELS_DIR / "cb-ptbr"))
CB_VENDOR_DIR = Path(os.environ.get("OPENAUDIOBOOK_CB_VENDOR", PROJECT_ROOT / "vendor" / "cb"))
DEFAULT_REF_WAV = Path(os.environ.get("OPENAUDIOBOOK_DEFAULT_REF", PROJECT_ROOT / "refs" / "pt_br_f2.wav"))

AUDIOCPP_SERVER_PORT = int(os.environ.get("AUDIOCPP_SERVER_PORT", "8770"))
AUDIOCPP_IDLE_UNLOAD_MS = int(os.environ.get("AUDIOCPP_IDLE_UNLOAD_MS", "90000"))
OMNI_GGUF = Path(os.environ.get("OPENAUDIOBOOK_OMNI_GGUF", MODELS_DIR / "omnivoice" / "omnivoice-q8_0.gguf"))
SR_GGUF = Path(os.environ.get("OPENAUDIOBOOK_SR_GGUF", MODELS_DIR / "mossformer-sr" / "mossformer2-sr-48k-f16.gguf"))
ASR_GGUF = Path(os.environ.get("OPENAUDIOBOOK_ASR_GGUF", MODELS_DIR / "asr" / "parakeet-tdt-0.6b-v3-q8_0.gguf"))
DEFAULT_FLUID_REF = Path(os.environ.get("OPENAUDIOBOOK_FLUID_REF", PROJECT_ROOT / "refs" / "fem_br_natural_1.wav"))
DEFAULT_FLUID_REF_TXT = DEFAULT_FLUID_REF.with_suffix(".txt")

NEMO_SERVE_HOST = os.environ.get("NEMO_SERVE_HOST", "127.0.0.1")
NEMO_SERVE_PORT = int(os.environ.get("NEMO_SERVE_PORT", "8765"))
NMT_SERVER_PORT = int(os.environ.get("NMT_SERVER_PORT", "8766"))
NEMO_DEVICE = os.environ.get("NEMO_DEVICE", "cuda:0")


def find_nemo_exe() -> Path:
    env_exe = os.environ.get("NEMO_SPEECH_EXE")
    if env_exe:
        p = Path(env_exe)
        if p.is_file():
            return p
        raise FileNotFoundError(f"NEMO_SPEECH_EXE aponta para arquivo inexistente: {p}")
    candidates = sorted(RUNTIME_DIR.rglob("nemo-speech.exe"))
    if not candidates:
        raise FileNotFoundError(
            "nemo-speech.exe nao encontrado em runtime/. Execute bootstrap.ps1 ou defina NEMO_SPEECH_EXE."
        )
    return candidates[0]


def find_runtime_binary(exe_name: str) -> Path:
    env_key = "AUDIOCPP_SERVER_EXE" if exe_name == "audiocpp_server.exe" else "AUDIOCPP_CLI_EXE"
    env_exe = os.environ.get(env_key)
    if env_exe:
        p = Path(env_exe)
        if p.is_file():
            return p
        raise FileNotFoundError(f"{env_key} aponta para arquivo inexistente: {p}")
    candidates = sorted(RUNTIME_DIR.rglob(exe_name))
    if not candidates:
        raise FileNotFoundError(f"{exe_name} nao encontrado em runtime/. Execute bootstrap.ps1.")
    return candidates[0]


# Magpie v2607 speaker IDs. The prebuilt GGUF stores v2602-era speaker *names* in its
# metadata (Sofia->1, Aria->2), which point to male speakers in v2607. Always pass
# numeric indices for named voices: 4 = Sofia (female), 0 = Aria (female).
MAGPIE_VOICES = {
    "sofia": {"label": "Sofia (Feminina)", "speaker": "4"},
    "aria": {"label": "Aria (Feminina)", "speaker": "0"},
}
