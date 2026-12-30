"""E2E verification for pipelined translation+synthesis streaming, loudness
mastering and isolated test execution against a test server instance.

Env vars:
  OPENAUDIOBOOK_TEST_URL (default http://127.0.0.1:8012)
"""

import io
import json
import os
import time
import wave
from pathlib import Path

import requests

BASE = os.environ.get("OPENAUDIOBOOK_TEST_URL", "http://127.0.0.1:8012")
ROOT = Path(__file__).resolve().parent.parent


def active_rms(arr):
    import numpy as np
    win = max(64, len(arr) // 200)
    rms = []
    for i in range(0, len(arr) - win, win):
        v = float((arr[i:i + win] ** 2).mean() ** 0.5)
        if v > 0.005:
            rms.append(v)
    return sum(rms) / max(len(rms), 1)


def main():
    pdf = ROOT / "samples" / "sample_book_en.pdf"
    with open(pdf, "rb") as f:
        r = requests.post(f"{BASE}/api/jobs", files={"file": ("sample.pdf", f, "application/pdf")}, data={
            "engine": "omnivoice", "profile_id": "sofia_natural", "prosody_mode": "subtle",
            "lang_mode": "auto", "start_page": "1", "end_page": "2",
            "sample_rate": "44100", "num_steps": "16", "use_sr": "true",
        }, timeout=30)
    assert r.status_code == 202, r.text
    job = r.json()
    jid = job["id"]
    total = job["progress"]["total"]
    assert total >= 6, f"Expected multi-batch segments (>=6 for batch size 6), got {total}"
    print(f"Streaming job {jid} with {total} segments", flush=True)

    t0 = time.time()
    first_audio_time = None
    partial_while_running = False
    saw_progress_updates = 0
    last_done = -1

    while True:
        j = requests.get(f"{BASE}/api/jobs/{jid}", timeout=15).json()
        done = j["progress"]["done"]
        tr = j["progress"]["translated"]
        elapsed = time.time() - t0
        if done != last_done:
            print(f"  [{elapsed:5.1f}s] translated={tr}/{total} with_audio={done}/{total} stage={j['stage']} label={j['stage_label'][:80]}", flush=True)
            last_done = done
            if done > 0:
                saw_progress_updates += 1

        if done >= 1 and first_audio_time is None:
            first_audio_time = elapsed
            # Verify a completed segment is fetchable and valid at target sample rate
            seg = next(s for s in j["segments"] if s["status"] == "done" and s.get("audio_url"))
            rw = requests.get(BASE + seg["audio_url"], timeout=20)
            assert rw.status_code == 200 and rw.content[:4] == b"RIFF"
            with wave.open(io.BytesIO(rw.content)) as w:
                sr = w.getframerate()
                frames = w.getnframes()
                raw = w.readframes(frames)
            import numpy as np
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            assert sr == 44100, f"Segment sample rate {sr}, expected 44100"
            assert float(abs(samples).max()) <= 0.89 + 1e-4, "Segment exceeds mastering ceiling"

        if done > 0 and done < total:
            partial_while_running = True
        if j["status"] not in ("running", "queued"):
            assert j["status"] == "completed", j.get("error")
            break
        time.sleep(0.8)

    wall_s = time.time() - t0
    assert first_audio_time is not None and first_audio_time < 35.0, f"First audio took too long: {first_audio_time}"
    assert partial_while_running, "Job never had partially-available audio while still running (not streaming!)"

    master = ROOT / "data" / "streaming_e2e_master.wav" if "data_e2e" not in BASE else Path(rf"C:\Users\syste\AppData\Local\Temp\oab_e2e_master.wav")
    master = Path(os.environ["TEMP"]) / "oab_e2e_master.wav"
    master.write_bytes(requests.get(BASE + j["audio_url"], timeout=60).content)
    with wave.open(str(master), "rb") as w:
        msr = w.getframerate()
        mdur = w.getnframes() / float(msr)
    assert msr == 44100, f"Master sample rate {msr}, expected 44100"

    results = {
        "job_id": jid,
        "total_segments": total,
        "total_wall_s": round(wall_s, 2),
        "first_playable_audio_after_s": round(first_audio_time, 2),
        "partial_streaming_confirmed": partial_while_running,
        "progress_updates_observed": saw_progress_updates,
        "master_sample_rate": msr,
        "master_duration_s": round(mdur, 2),
        "effective_tts_rtfx": j["stats"]["effective_rtfx"],
        "sr_s": j["stats"]["sr_s"],
        "breaths_added": j["stats"]["breaths_added"],
        "peak_progress_translated": j["progress"]["translated"],
    }
    print("STREAMING E2E PASSED:\n" + json.dumps(results, indent=2), flush=True)
    Path(os.environ["TEMP"], "oab_streaming_e2e_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
