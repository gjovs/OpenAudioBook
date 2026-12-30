"""End-to-end checks for voice profiles (named presets, custom clone profiles,
Voice Design, auto voice), subtle prosody breaths, and >=44.1 kHz WAV outputs.

Run against an already-running OpenAudioBook server (default http://127.0.0.1:8000).
"""

import json
import os
import re
import subprocess
import time
import wave
from pathlib import Path

import requests

BASE = os.environ.get("OPENAUDIOBOOK_TEST_URL", "http://127.0.0.1:8000")
ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "data" / "e2e_profiles_results.json"
CLI = str(ROOT / "runtime" / "audio-cpp" / "app" / "audiocpp_cli.exe")
ASR_GGUF = str(ROOT / "models" / "asr" / "parakeet-tdt-0.6b-v3-q8_0.gguf")


def gpu_vram() -> int:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(r.stdout.strip().splitlines()[0])


def wav_sr(path: Path):
    with wave.open(str(path), "rb") as w:
        return w.getframerate(), w.getnframes() / float(w.getframerate())


def norm(s: str):
    return re.sub(r"[^\w\sáàâãéêíóôõúç]", " ", s.lower()).split()


def edit_dist(a, b):
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, len(b) + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != b[j - 1]))
            prev = cur
    return dp[-1]


def asr_text(wav_path: Path) -> str:
    txt = ROOT / "data" / "profiles_e2e_asr.txt"
    subprocess.run(
        [CLI, "--task", "asr", "--family", "parakeet_tdt", "--model", ASR_GGUF, "--backend", "cuda", "--threads", "6", "--audio", str(wav_path), "--text-out", str(txt)],
        capture_output=True, timeout=120,
    )
    return txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""


def wer_for(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    return round(edit_dist(r, h) / max(len(r), 1) * 100, 2)


def poll(jid: str, timeout: int = 360):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        j = requests.get(f"{BASE}/api/jobs/{jid}", timeout=20).json()
        if j["stage_label"] != last:
            last = j["stage_label"]
            print(f"  [{int(time.time() - t0):3d}s] {j['progress']['done']}/{j['progress']['total']} | {last}", flush=True)
        if j["status"] not in ("running", "queued"):
            return j, round(time.time() - t0, 2)
        time.sleep(1.5)
    raise TimeoutError(jid)


def main():
    results = {}
    vram_boot = gpu_vram()
    profs = requests.get(f"{BASE}/api/voice-profiles", timeout=10).json()["profiles"]
    assert any(p["id"] == "sofia_natural" for p in profs)
    assert any(p["kind"] == "design" for p in profs) and any(p["kind"] == "auto" for p in profs)
    results["startup"] = {"vram_mib": vram_boot, "profiles_count": len(profs)}
    print("Profiles list OK:", len(profs), "VRAM boot:", vram_boot, flush=True)

    # 0. Create custom clone profile BEFORE any job runs (GPU idle for Parakeet ASR).
    pdf = ROOT / "samples" / "sample_book_en.pdf"
    ref_full = ROOT / "refs" / "pt_br_f2.wav"
    with open(ref_full, "rb") as rf:
        rc = requests.post(f"{BASE}/api/voice-profiles", data={"name": "Perfil Teste E2E Clara"}, files={"audio": ("ref.wav", rf, "audio/wav")}, timeout=120)
    assert rc.status_code == 201, rc.text
    custom_prof = rc.json()
    assert custom_prof["kind"] == "clone" and len(custom_prof["ref_text"]) > 20
    results["created_custom_profile"] = {"id": custom_prof["id"], "ref_text": custom_prof["ref_text"]}
    print("Custom profile created:", custom_prof["id"], "| transcript:", custom_prof["ref_text"][:80], flush=True)

    # A. Built-in named preset (sofia_natural via voice_presets) + subtle prosody + SR -> 44.1 kHz
    with open(pdf, "rb") as f:
        r = requests.post(f"{BASE}/api/jobs", files={"file": ("sample.pdf", f, "application/pdf")}, data={
            "engine": "omnivoice", "profile_id": "sofia_natural", "prosody_mode": "subtle",
            "lang_mode": "auto", "start_page": "1", "end_page": "2",
            "sample_rate": "44100", "num_steps": "16", "use_sr": "true",
        }, timeout=30)
    assert r.status_code == 202, r.text
    jA, wA = poll(r.json()["id"])
    assert jA["status"] == "completed", jA.get("error")
    mA = ROOT / "data" / "profiles_master_A.wav"
    mA.write_bytes(requests.get(BASE + jA["audio_url"], timeout=60).content)
    srA, durA = wav_sr(mA)
    assert srA == 44100
    seg_body_A = next(s for s in jA["segments"] if not s["is_heading"])
    spA = ROOT / "data" / "profiles_seg_A.wav"
    spA.write_bytes(requests.get(BASE + seg_body_A["audio_url"], timeout=30).content)
    ssrA, _ = wav_sr(spA)
    assert ssrA == 44100
    hypA = asr_text(spA)
    werA = wer_for(seg_body_A["text_ptbr"], hypA)
    results["A_builtin_preset_prosody_44k1"] = {
        "wall_s": wA, "master_sr": srA, "master_audio_s": round(durA, 2),
        "seg_wer_pct": werA, "breaths_added": jA["stats"]["breaths_added"],
        "profile_name": jA.get("profile_name"),
    }
    print("Result A:", results["A_builtin_preset_prosody_44k1"], flush=True)

    # B. Custom clone profile job with prosody subtle -> 48 kHz master
    with open(pdf, "rb") as f:
        r = requests.post(f"{BASE}/api/jobs", files={"file": ("sample.pdf", f, "application/pdf")}, data={
            "engine": "omnivoice", "profile_id": custom_prof["id"], "prosody_mode": "subtle",
            "lang_mode": "en", "start_page": "1", "end_page": "1",
            "sample_rate": "48000", "num_steps": "16", "use_sr": "false",
        }, timeout=30)
    assert r.status_code == 202, r.text
    jB, wB = poll(r.json()["id"])
    assert jB["status"] == "completed", jB.get("error")
    mB = ROOT / "data" / "profiles_master_B.wav"
    mB.write_bytes(requests.get(BASE + jB["audio_url"], timeout=60).content)
    srB, durB = wav_sr(mB)
    assert srB == 48000
    results["B_custom_profile_48k"] = {"wall_s": wB, "master_sr": srB, "master_audio_s": round(durB, 2), "breaths_added": jB["stats"]["breaths_added"]}
    print("Result B:", results["B_custom_profile_48k"], flush=True)

    # Delete custom profile afterwards and verify removal
    rd = requests.delete(f"{BASE}/api/voice-profiles/{custom_prof['id']}", timeout=15)
    assert rd.status_code == 200, rd.text
    after_ids = [p["id"] for p in requests.get(f"{BASE}/api/voice-profiles", timeout=10).json()["profiles"]]
    assert custom_prof["id"] not in after_ids
    results["custom_profile_deleted"] = True

    # C. Voice Design profile (helena_jovem) - verify no clone ref injected
    with open(pdf, "rb") as f:
        r = requests.post(f"{BASE}/api/jobs", files={"file": ("sample.pdf", f, "application/pdf")}, data={
            "engine": "omnivoice", "profile_id": "helena_jovem", "prosody_mode": "off",
            "lang_mode": "pt", "start_page": "4", "end_page": "4",
            "sample_rate": "44100", "num_steps": "16", "use_sr": "false",
        }, timeout=30)
    jC, wC = poll(r.json()["id"])
    assert jC["status"] == "completed", jC.get("error")
    assert not jC.get("ref_transcript_used"), "Design profile should not use clone reference transcript"
    results["C_voice_design"] = {"wall_s": wC, "profile_name": jC.get("profile_name")}
    print("Result C:", results["C_voice_design"], flush=True)

    # D. Auto voice profile - no ref and no instruct
    with open(pdf, "rb") as f:
        r = requests.post(f"{BASE}/api/jobs", files={"file": ("sample.pdf", f, "application/pdf")}, data={
            "engine": "omnivoice", "profile_id": "auto_voice", "prosody_mode": "off",
            "lang_mode": "pt", "start_page": "4", "end_page": "4",
            "sample_rate": "44100", "num_steps": "16", "use_sr": "false",
        }, timeout=30)
    jD, wD = poll(r.json()["id"])
    assert jD["status"] == "completed", jD.get("error")
    results["D_auto_voice"] = {"wall_s": wD, "profile_name": jD.get("profile_name")}
    print("Result D:", results["D_auto_voice"], flush=True)

    rf = requests.post(f"{BASE}/api/system/free-vram", timeout=60)
    results["after_free_vram"] = {"status": rf.status_code, "vram_mib": gpu_vram()}
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL PROFILE/PROSODY E2E PASSED:\n" + json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
