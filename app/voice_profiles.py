"""Voice profiles: Brazilian native cloning (voice_ref + exact reference_text),
Voice Design presets (instruct), and auto voice (no ref, no instruct).

Built-in profiles ship with the repository; user-created clone profiles are
persisted in data/voice_profiles.json with their Parakeet-transcribed reference
WAVs stored in data/voice_refs/ (both gitignored, local-only).
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path

from . import config
from .fluid_runtime import transcribe_and_trim_reference

_lock = threading.RLock()
PROFILES_JSON = config.DATA_DIR / "voice_profiles.json"
REF_DIR = config.DATA_DIR / "voice_refs"

# Exact token sets validated by audio.cpp's OmniVoice prompt_builder.cpp
INSTRUCT_GROUPS = [
    {"label": "Gênero", "items": ["female", "male"]},
    {"label": "Idade", "items": ["child", "teenager", "young adult", "middle-aged", "elderly"]},
    {"label": "Pitch", "items": ["very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"]},
    {"label": "Estilo", "items": ["whisper"]},
    {"label": "Sotaque", "items": ["american accent", "british accent", "australian accent", "canadian accent", "indian accent", "korean accent", "portuguese accent", "russian accent", "japanese accent"]},
]
ALLOWED_INSTRUCT_ITEMS = {item for g in INSTRUCT_GROUPS for item in g["items"]}


def validate_instruct(text: str) -> None:
    items = [s.strip().lower() for s in (text or "").split(",") if s.strip()]
    bad = [s for s in items if s not in ALLOWED_INSTRUCT_ITEMS]
    if bad:
        raise ValueError(f"Atributos instruct não suportados pelo OmniVoice: {bad}. Válidos: {sorted(ALLOWED_INSTRUCT_ITEMS)}")


def _builtin_profiles() -> list[dict]:
    ref1 = config.PROJECT_ROOT / "refs" / "fem_br_natural_1.wav"
    ref1_txt = config.PROJECT_ROOT / "refs" / "fem_br_natural_1.txt"
    ref2 = config.PROJECT_ROOT / "refs" / "fem_br_natural_2.wav"
    ref2_txt = config.PROJECT_ROOT / "refs" / "fem_br_natural_2.txt"
    pub1 = config.PROJECT_ROOT / "refs" / "public_clara_livros.wav"
    pub1_txt = config.PROJECT_ROOT / "refs" / "public_clara_livros.txt"
    pub3 = config.PROJECT_ROOT / "refs" / "public_lucia_clara.wav"
    pub3_txt = config.PROJECT_ROOT / "refs" / "public_lucia_clara.txt"
    return [
        {
            "id": "sofia_natural",
            "name": "Sofia Natural",
            "kind": "clone",
            "builtin": True,
            "description": "Clonagem de voz feminina brasileira real (fala natural e coloquial). Timbre e sotaque estáveis do 1º ao último capítulo.",
            "ref_wav": str(ref1),
            "ref_text": ref1_txt.read_text(encoding="utf-8").strip() if ref1_txt.is_file() else "",
            "instruct": "",
        },
        {
            "id": "sofia_narradora",
            "name": "Sofia Narradora (frase alt.)",
            "kind": "clone",
            "builtin": True,
            "description": "Segundo ponto de referência real da mesma falante brasileira (entonação narrativa alternativa).",
            "ref_wav": str(ref2),
            "ref_text": ref2_txt.read_text(encoding="utf-8").strip() if ref2_txt.is_file() else "",
            "instruct": "",
        },
        {
            "id": "clara_livros",
            "name": "Clara Livros (audiolivro BR)",
            "kind": "clone",
            "builtin": True,
            "description": "Narradora feminina de audiolivro (fábulas/prosa literária). Referência pública LibriVox/MLS CC BY 4.0, transcrita com Parakeet. Ritmo de narração calmo e constante.",
            "ref_wav": str(pub1),
            "ref_text": pub1_txt.read_text(encoding="utf-8").strip() if pub1_txt.is_file() else "",
            "instruct": "",
        },
        {
            "id": "lucia_clara",
            "name": "Lúcia Clara (jovem BR)",
            "kind": "clone",
            "builtin": True,
            "description": "Voz feminina jovem e articulada. Referência pública Google FLEURS pt-BR (CC BY 4.0) com 0% de divergência no Parakeet ASR e pitch claro (~226 Hz).",
            "ref_wav": str(pub3),
            "ref_text": pub3_txt.read_text(encoding="utf-8").strip() if pub3_txt.is_file() else "",
            "instruct": "",
        },
        {
            "id": "helena_jovem",
            "name": "Helena Jovem Clara",
            "kind": "design",
            "builtin": True,
            "description": "Voice Design por atributos — voz feminina jovem, tom claro e médio. (Clone BR é mais estável para sotaque; descrição varia estilo/idade.)",
            "ref_wav": "",
            "ref_text": "",
            "instruct": "female, young adult, moderate pitch",
        },
        {
            "id": "dona_lucia_calma",
            "name": "Dona Lúcia Calma",
            "kind": "design",
            "builtin": True,
            "description": "Voice Design por atributos — narradora madura, calma e quente, ideal para leitura tranquila.",
            "ref_wav": "",
            "ref_text": "",
            "instruct": "female, middle-aged, low pitch",
        },
        {
            "id": "voz_sussurro",
            "name": "Voz Suave Sussurrada",
            "kind": "design",
            "builtin": True,
            "description": "Voice Design por atributos — sussurro suave e delicado (ótimos para textos leves ou relaxamento).",
            "ref_wav": "",
            "ref_text": "",
            "instruct": "female, young adult, whisper",
        },
        {
            "id": "auto_voice",
            "name": "Voz Automática (auto voice)",
            "kind": "auto",
            "builtin": True,
            "description": "Sem voice_ref e sem instruct — o modelo escolhe a voz pelo texto. Rápido para testes, sem personagem fixo.",
            "ref_wav": "",
            "ref_text": "",
            "instruct": "",
        },
    ]


def public_profile(p: dict) -> dict:
    return {
        "id": p["id"],
        "name": p["name"],
        "kind": p["kind"],
        "builtin": bool(p.get("builtin", False)),
        "description": p.get("description", ""),
        "instruct": p.get("instruct", ""),
        "ref_text": p.get("ref_text", ""),
    }


def _load_custom() -> list[dict]:
    with _lock:
        if not PROFILES_JSON.is_file():
            return []
        try:
            data = json.loads(PROFILES_JSON.read_text(encoding="utf-8"))
            return data.get("profiles", []) if isinstance(data, dict) else []
        except Exception:
            return []


def _save_custom(profiles: list[dict]) -> None:
    with _lock:
        PROFILES_JSON.parent.mkdir(parents=True, exist_ok=True)
        tmp = PROFILES_JSON.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"profiles": profiles}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(PROFILES_JSON)


def list_profiles() -> list[dict]:
    return _builtin_profiles() + _load_custom()


def get_profile(profile_id: str | None) -> dict | None:
    if not profile_id:
        return None
    for p in list_profiles():
        if p["id"] == profile_id:
            return p
    return None


def all_clone_presets_for_server() -> dict[str, dict]:
    presets = {}
    for p in list_profiles():
        if p["kind"] == "clone" and p.get("ref_wav") and Path(p["ref_wav"]).is_file():
            presets[p["id"]] = {
                "voice_ref": str(Path(p["ref_wav"]).resolve()).replace("\\", "/"),
                "reference_text": p.get("ref_text", ""),
            }
    return presets


def create_custom_clone_profile(name: str, audio_bytes: bytes, ext: str = ".wav", description: str | None = None) -> dict:
    name = (name or "").strip()
    if len(name) < 2:
        raise ValueError("Dê um nome com pelo menos 2 caracteres para o perfil.")
    if not audio_bytes:
        raise ValueError("Envie um arquivo de áudio de referência para o perfil.")

    clean_ext = ext.lower() if ext and ext.startswith(".") else ".wav"
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:24] or "voz"
    if not slug.startswith("perfil"):
        slug = "perfil_" + slug
    profile_id = slug + "_" + uuid.uuid4().hex[:5]
    REF_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = REF_DIR / f"{profile_id}_raw{clean_ext}"
    raw_path.write_bytes(audio_bytes)

    work_dir = REF_DIR / f"{profile_id}_work"
    cut_wav, exact_txt = transcribe_and_trim_reference(raw_path, work_dir)

    final_wav = REF_DIR / f"{profile_id}.wav"
    final_wav.write_bytes(cut_wav.read_bytes())
    try:
        import shutil
        shutil.rmtree(work_dir, ignore_errors=True)
        raw_path.unlink(missing_ok=True)
    except Exception:
        pass

    profile = {
        "id": profile_id,
        "name": name[:60],
        "kind": "clone",
        "builtin": False,
        "description": description or "Perfil personalizado criado por você (clonagem com transcrição Parakeet ASR).",
        "ref_wav": str(final_wav),
        "ref_text": exact_txt,
        "instruct": "",
    }
    customs = _load_custom()
    customs.append(profile)
    _save_custom(customs)
    return profile


def delete_custom_profile(profile_id: str) -> bool:
    customs = _load_custom()
    target = next((p for p in customs if p["id"] == profile_id), None)
    if not target:
        return False
    _save_custom([p for p in customs if p["id"] != profile_id])
    try:
        Path(target["ref_wav"]).unlink(missing_ok=True)
    except Exception:
        pass
    return True
