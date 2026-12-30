(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    file: null,
    engine: "omnivoice",
    voice: "sofia",
    profiles: [],
    instructGroups: [],
    profileId: "sofia_natural",
    job: null,
    pollTimer: null,
    playMode: "none",
    queueIndex: 0,
    currentSegmentIndex: null,
    audioCtx: null,
    analyser: null,
    mediaSource: null,
    lastSegSignature: "",
    renderedJobId: null,
    instructDirty: false,
    segPage: 0,
    segPageSize: 30,
    segFilter: "",
    followJob: true,
    listPaused: false,
    pollGen: 0,
  };

  const audioEl = $("audio-el");
  const statusLabels = {
    queued: "Na fila",
    queued_synth: "Aguardando TTS",
    synthesizing: "Sintetizando...",
    translating: "Traduzindo...",
    translated: "Pronto p/ TTS",
    done: "Pronto ✓",
    cancelled: "Cancelado",
  };

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}:${String(s).padStart(2, "0")}`;
  }

  function fmtMMSS(sec) {
    if (!Number.isFinite(sec) || sec <= 0) return "00:00";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  // --- Neural starfield canvas ---
  const canvas = $("neural-canvas");
  const ctx = canvas.getContext("2d");
  let particles = [];
  function resizeBg() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    const count = Math.min(95, Math.floor((canvas.width * canvas.height) / 18000));
    particles = Array.from({ length: count }, () => ({
      x: Math.random() * canvas.width,
      y: Math.random() * canvas.height,
      vx: (Math.random() - 0.5) * 0.35,
      vy: (Math.random() - 0.5) * 0.35,
      r: Math.random() * 1.6 + 0.6,
    }));
  }
  window.addEventListener("resize", resizeBg);
  resizeBg();

  function drawBg() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (const p of particles) {
      p.x += p.vx;
      p.y += p.vy;
      if (p.x < 0 || p.x > canvas.width) p.vx *= -1;
      if (p.y < 0 || p.y > canvas.height) p.vy *= -1;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(0, 245, 255, 0.55)";
      ctx.fill();
    }
    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const a = particles[i];
        const b = particles[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < 17000) {
          const alpha = (1 - d2 / 17000) * 0.16;
          ctx.strokeStyle = `rgba(179, 71, 255, ${alpha.toFixed(3)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
      }
    }
    requestAnimationFrame(drawBg);
  }
  drawBg();

  // --- Audio context + spectrum ---
  function ensureAudioGraph() {
    if (!state.audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      state.audioCtx = new AC();
      state.analyser = state.audioCtx.createAnalyser();
      state.analyser.fftSize = 128;
      state.mediaSource = state.audioCtx.createMediaElementSource(audioEl);
      state.mediaSource.connect(state.analyser);
      state.analyser.connect(state.audioCtx.destination);
    }
    if (state.audioCtx.state === "suspended") state.audioCtx.resume();
  }

  const specCanvas = $("spectrum-canvas");
  const sctx = specCanvas.getContext("2d");
  function drawSpectrum(t) {
    sctx.clearRect(0, 0, specCanvas.width, specCanvas.height);
    const bars = 32;
    const bw = specCanvas.width / bars;
    let values;
    if (state.analyser && !audioEl.paused) {
      const data = new Uint8Array(state.analyser.frequencyBinCount);
      state.analyser.getByteFrequencyData(data);
      values = Array.from({ length: bars }, (_, i) => data[i] / 255);
    } else {
      values = Array.from({ length: bars }, (_, i) => 0.08 + 0.06 * Math.sin(t / 600 + i * 0.45));
    }
    for (let i = 0; i < bars; i++) {
      const h = Math.max(2, values[i] * specCanvas.height);
      const grad = sctx.createLinearGradient(0, specCanvas.height, 0, 0);
      grad.addColorStop(0, "#b347ff");
      grad.addColorStop(1, "#00f5ff");
      sctx.fillStyle = grad;
      sctx.shadowBlur = 8;
      sctx.shadowColor = "rgba(0,245,255,0.6)";
      sctx.fillRect(i * bw + 1, specCanvas.height - h, bw - 2.5, h);
    }
    requestAnimationFrame(drawSpectrum);
  }
  requestAnimationFrame(drawSpectrum);

  audioEl.addEventListener("timeupdate", () => {
    if (!audioEl.duration || Number.isNaN(audioEl.duration)) return;
    $("t-current").textContent = fmtTime(audioEl.currentTime);
    $("t-total").textContent = fmtTime(audioEl.duration);
    if (!seekDragging) $("seek-bar").value = Math.round((audioEl.currentTime / audioEl.duration) * 1000);
  });
  let seekDragging = false;
  $("seek-bar").addEventListener("input", () => { seekDragging = true; });
  $("seek-bar").addEventListener("change", (e) => {
    if (audioEl.duration) audioEl.currentTime = (Number(e.target.value) / 1000) * audioEl.duration;
    seekDragging = false;
  });

  audioEl.addEventListener("play", () => {
    $("master-play-btn").textContent = "❚❚";
    highlightPlayingCard();
  });
  audioEl.addEventListener("pause", () => {
    $("master-play-btn").textContent = "▶";
  });
  audioEl.addEventListener("ended", () => {
    if (state.playMode === "queue" && state.job) {
      const ready = state.job.segments.filter((s) => s.audio_url).sort((a, b) => a.index - b.index);
      const pos = ready.findIndex((s) => s.index === state.currentSegmentIndex);
      if (pos !== -1 && pos + 1 < ready.length) {
        playSegment(ready[pos + 1].index, true);
        return;
      }
    }
    state.playMode = "none";
    $("master-play-btn").textContent = "▶";
    highlightPlayingCard();
  });

  function playSegment(idx, keepQueueMode = false) {
    const seg = state.job && state.job.segments.find((s) => s.index === idx);
    if (!seg || !seg.audio_url) return;
    ensureAudioGraph();
    if (!keepQueueMode) state.playMode = "segment";
    state.currentSegmentIndex = idx;
    $("np-title").textContent = `Trecho #${idx + 1} · ${seg.chapter || state.job.filename}`;
    $("np-sub").textContent = (seg.text_ptbr || seg.orig_text || "").slice(0, 95);
    if (audioEl.src !== location.origin + seg.audio_url && audioEl.src !== seg.audio_url) {
      audioEl.src = seg.audio_url;
    }
    audioEl.play().catch(() => {});
    highlightPlayingCard();
  }

  function playFullOrQueue() {
    if (!state.job) return;
    ensureAudioGraph();
    if (state.job.audio_url) {
      state.playMode = "full";
      state.currentSegmentIndex = null;
      $("np-title").textContent = state.job.filename;
      $("np-sub").textContent = "Audiobook completo (voz feminina pt-BR)";
      if (!audioEl.src.endsWith(state.job.audio_url)) audioEl.src = state.job.audio_url;
      audioEl.play().catch(() => {});
      highlightPlayingCard();
      return;
    }
    const ready = state.job.segments.filter((s) => s.audio_url).sort((a, b) => a.index - b.index);
    if (ready.length) {
      state.playMode = "queue";
      playSegment(ready[0].index, true);
    }
  }

  $("master-play-btn").addEventListener("click", () => {
    ensureAudioGraph();
    if (audioEl.src && !audioEl.paused) {
      audioEl.pause();
    } else if (audioEl.src) {
      audioEl.play().catch(() => {});
    } else {
      playFullOrQueue();
    }
  });

  function hasSelectionInside(el) {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || sel.rangeCount === 0) return false;
    try {
      return el.contains(sel.getRangeAt(0).commonAncestorContainer);
    } catch (_) {
      return false;
    }
  }

  function highlightPlayingCard() {
    document.querySelectorAll(".seg-card").forEach((el) => {
      const idx = Number(el.dataset.segIdx);
      const segAudio = el.querySelector("audio");
      const segPlaying = segAudio && !segAudio.paused;
      const masterCurrent = (state.currentSegmentIndex === idx && state.playMode !== "none") || (state.playMode === "full" && idx === 0);
      el.classList.toggle("is-playing", Boolean(segPlaying || (masterCurrent && !audioEl.paused)));
    });
  }

  // --- GPU system HUD ---
  async function pollSystem() {
    try {
      const r = await fetch("/api/system");
      const d = await r.json();
      if (d.gpu && d.gpu.name) {
        $("gpu-name").textContent = d.gpu.name;
        $("gpu-temp").textContent = `${d.gpu.temp_c}°C`;
        $("gpu-util").textContent = `GPU ${d.gpu.gpu_util_pct}%`;
        const pct = Math.min(100, (d.gpu.vram_used_mb / Math.max(d.gpu.vram_total_mb, 1)) * 100);
        $("vram-fill").style.width = `${pct.toFixed(1)}%`;
        $("vram-text").textContent = `VRAM ${d.gpu.vram_used_mb}/${d.gpu.vram_total_mb} MiB`;
        $("gpu-dot").classList.toggle("busy", d.gpu.gpu_util_pct > 85);
      }
      const pill = $("engine-pill");
      pill.textContent = d.magpie_server_ready ? "MAGPIE SERVER ON" : "VRAM LIVRE (IDLE)";
      pill.classList.toggle("loading", !d.magpie_server_ready);
    } catch (_) {}
  }
  pollSystem();
  setInterval(pollSystem, 2000);

  $("free-vram-btn").addEventListener("click", async () => {
    $("free-vram-btn").disabled = true;
    try {
      const r = await fetch("/api/system/free-vram", { method: "POST" });
      const d = await r.json();
      if (!r.ok) {
        $("form-error").textContent = d.detail || "Não foi possível liberar VRAM agora.";
      } else {
        $("form-error").textContent = "";
        $("np-sub").textContent = "VRAM do servidor Magpie/NMT liberada.";
      }
      setTimeout(pollSystem, 1500);
    } catch (_) {
      $("form-error").textContent = "Falha de conexão ao liberar VRAM.";
    } finally {
      setTimeout(() => { $("free-vram-btn").disabled = false; }, 1500);
    }
  });

  // --- File selection ---
  const dropzone = $("dropzone");
  const fileInput = $("file-input");

  function setFile(f) {
    if (!f) return;
    const okExts = [".pdf", ".epub", ".md", ".markdown", ".txt"];
    if (!okExts.some((ext) => f.name.toLowerCase().endsWith(ext))) {
      $("form-error").textContent = "Formato inválido. Use PDF, EPUB, MD ou TXT.";
      return;
    }
    $("form-error").textContent = "";
    state.file = f;
    $("sf-name").textContent = f.name;
    $("sf-size").textContent = `${(f.size / 1024 / 1024).toFixed(2)} MB`;
    $("selected-file").hidden = false;
    const lowerName = f.name.toLowerCase();
    const isPdf = lowerName.endsWith(".pdf");
    const isEpub = lowerName.endsWith(".epub");
    $("page-range-box").hidden = !(isPdf || isEpub);
    dropzone.hidden = true;
    const labelText = isPdf ? "página" : "seção";
    $("range-unit-from").textContent = labelText;
    $("range-unit-to").textContent = labelText;
    $("range-hint").textContent = isEpub
      ? "Índices, bibliografia e sumário são pulados automaticamente. Seções contam capítulos/seções narráveis (1..N). Preencher 'Da seção' manual sobrepõe o pulo automático."
      : "Opcional — deixe vazio para converter o livro inteiro (ou a partir do fim do front matter detectado).";
    $("start-btn").disabled = false;
  }

  dropzone.addEventListener("click", (e) => {
    if (e.target.closest("button")) return;
    fileInput.click();
  });
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
  });
  $("pick-file-btn").addEventListener("click", (e) => { e.stopPropagation(); fileInput.click(); });
  fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
  $("clear-file-btn").addEventListener("click", () => {
    state.file = null;
    fileInput.value = "";
    $("selected-file").hidden = true;
    $("page-range-box").hidden = true;
    dropzone.hidden = false;
    $("start-btn").disabled = true;
  });

  ["dragenter", "dragover"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("dragover"); })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("dragover"); })
  );
  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
  });

  $("use-sample-btn").addEventListener("click", async (e) => {
    e.stopPropagation();
    try {
      const r = await fetch("/api/sample");
      if (!r.ok) throw new Error("PDF de exemplo indisponível no servidor");
      const blob = await r.blob();
      const f = new File([blob], "sample_book_en.pdf", { type: "application/pdf" });
      setFile(f);
    } catch (err) {
      $("form-error").textContent = err.message;
    }
  });

  // --- Controls ---
  document.querySelectorAll(".engine-card").forEach((card) => {
    card.addEventListener("click", () => {
      document.querySelectorAll(".engine-card").forEach((c) => c.classList.remove("active"));
      card.classList.add("active");
      state.engine = card.dataset.engine;
      const isCb = state.engine === "chatterbox";
      const isOmni = state.engine === "omnivoice";
      $("cb-options").hidden = !isCb;
      $("omni-options").hidden = !isOmni;
      $("magpie-voice-box").hidden = state.engine !== "magpie";
    });
  });
  function currentProfile() {
    return state.profiles.find((p) => p.id === state.profileId) || state.profiles[0] || null;
  }

  function renderProfileDetail() {
    const p = currentProfile();
    if (!p) return;
    state.profileId = p.id;
    state.instructDirty = false;
    $("profile-desc").textContent = p.description || "";
    const isDesign = p.kind === "design";
    const isClone = p.kind === "clone";
    $("profile-instruct-box").hidden = !isDesign;
    $("instruct-chips-box").hidden = !isDesign;
    if (isDesign) setTimeout(renderInstructChips, 0);
    if (isDesign) $("profile-instruct").value = p.instruct || "";
    $("profile-ref-box").hidden = !isClone;
    if (isClone) $("profile-ref-text").textContent = p.ref_text || "(transcrição carregada do servidor)";
    $("delete-profile-btn").hidden = Boolean(p.builtin);
    const mw = $("mode-warning");
    if (mw) {
      if (p.kind === "clone") {
        mw.className = "mode-warning clone-ok";
        mw.hidden = false;
        mw.textContent = "✓ Modo Clonagem: a mesma referência de áudio ancora timbre e sotaque em todos os trechos (sem troca de voz e sem sotaque de Portugal).";
      } else if (p.kind === "design") {
        mw.className = "mode-warning";
        mw.hidden = false;
        mw.textContent = "⚠ Voice Design usa só texto (sem voice_ref): a voz pode trocar de timbre entre trechos. Evite 'portuguese accent' se quiser sotaque brasileiro — ele puxa sotaque de Portugal. Para voz fixa BR, escolha Sofia Natural (Clonagem).";
      } else {
        mw.className = "mode-warning";
        mw.hidden = false;
        mw.textContent = "⚠ Voz Automática (auto voice) não trava personagem nem referência de sotaque — a voz e o sotaque podem variar de trecho para trecho. Use apenas para testes rápidos.";
      }
    }
    $("design-freeze-box").hidden = !isDesign;
    $("profile-actions-row").hidden = Boolean(p.builtin);
    syncSpeedChips();
    const pAudio = $("profile-preview-audio");
    if (pAudio && pAudio.dataset.forProfile !== p.id) {
      pAudio.pause();
      pAudio.removeAttribute("src");
      pAudio.hidden = true;
      pAudio.dataset.forProfile = p.id;
      $("preview-status").className = "preview-status";
      $("preview-status").textContent = "Ouça uma frase nova em pt-BR com este perfil. Clique em um ritmo abaixo para comparar velocidades com a mesma voz.";
      $("refresh-preview-btn").hidden = true;
    }
    const refLink = $("ref-audio-link");
    if (refLink) {
      refLink.hidden = !isClone;
      refLink.href = isClone ? `/api/voice-profiles/${p.id}/ref-audio` : "#";
    }
  }

  function syncSpeedChips() {
    const cur = parseFloat(($("speech-speed") && $("speech-speed").value) || "1") || 1.0;
    document.querySelectorAll(".pspeed-chip").forEach((c) => {
      c.classList.toggle("active", Math.abs(parseFloat(c.dataset.speed) - cur) < 0.001);
    });
  }

  async function runProfilePreview(refresh) {
    const sel = $("omni-profile-select");
    const pid = sel ? sel.value : state.profileId;
    if (!pid) return;
    const btn = $("preview-profile-btn");
    const status = $("preview-status");
    const audio = $("profile-preview-audio");
    const speed = parseFloat(($("speech-speed") && $("speech-speed").value) || "1") || 1.0;
    const prof = (state.profiles || []).find((x) => x.id === pid);
    syncSpeedChips();
    btn.disabled = true;
    status.className = "preview-status";
    status.textContent = refresh
      ? "Gerando nova amostra na GPU (sem cache)..."
      : `Gerando amostra a ${speed.toFixed(2)}× (na 1ª vez pode levar ~15–25 s se a GPU estiver fria; depois é instantâneo)...`;
    try {
      let url = `/api/voice-profiles/${encodeURIComponent(pid)}/preview?speed=${speed}&refresh=${refresh ? "true" : "false"}`;
      if (prof && prof.kind === "design" && $("profile-instruct").value.trim()) {
        url += `&instruct_override=${encodeURIComponent($("profile-instruct").value.trim())}`;
      }
      const r = await fetch(url, { method: "POST" });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
      if ($("omni-profile-select").value !== pid) return;
      audio.pause();
      audio.src = d.audio_url + "?v=" + Date.now();
      audio.dataset.forProfile = pid;
      audio.hidden = false;
      status.textContent = `Amostra: ${d.duration_s.toFixed(1)} s · Ritmo falado: ~${Math.round(d.wpm)} palavras/min · Velocidade ${d.speed.toFixed(2)}× · Síntese em ${d.gen_s.toFixed(1)} s${d.cached ? " (cache)" : ""}`;
      $("refresh-preview-btn").hidden = false;
      try { await audio.play(); } catch (_) {}
    } catch (e) {
      status.className = "preview-status error";
      status.textContent = `Não foi possível gerar a amostra: ${e.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  async function loadVoiceProfiles(preferId) {
    try {
      const r = await fetch("/api/voice-profiles");
      const d = await r.json();
      state.profiles = d.profiles || [];
      state.instructGroups = d.instruct_groups || [];
      renderInstructChips();
      const sel = $("omni-profile-select");
      if (document.activeElement === sel && preferId === undefined) {
        return;
      }
      sel.innerHTML = "";
      const groups = [
        { label: "Clonagem — MESMA voz e sotaque BR fixos (recomendado)", filter: (p) => p.kind === "clone" && p.builtin },
        { label: "Meus perfis de clonagem — mesma voz fixa", filter: (p) => p.kind === "clone" && !p.builtin },
        { label: "Voice Design — voz varia entre trechos (instruct)", filter: (p) => p.kind === "design" },
        { label: "Voz automática — sem voz fixa (só p/ teste)", filter: (p) => p.kind === "auto" },
      ];
      for (const g of groups) {
        const items = state.profiles.filter(g.filter);
        if (!items.length) continue;
        const og = document.createElement("optgroup");
        og.label = g.label;
        for (const p of items) {
          const opt = document.createElement("option");
          opt.value = p.id;
          opt.textContent = p.name + (p.kind === "clone" ? " · Clone BR" : p.kind === "design" ? " · Descrição" : " · Auto");
          og.appendChild(opt);
        }
        sel.appendChild(og);
      }
      const wanted = preferId || state.profileId;
      state.profileId = state.profiles.some((p) => p.id === wanted) ? wanted : (state.profiles[0]?.id || "sofia_natural");
      sel.value = state.profileId;
      renderProfileDetail();
    } catch (_) {}
  }

  if ($("resume-btn")) {
    $("resume-btn").addEventListener("click", async () => {
      const j = state.job;
      if (!j) return;
      const rb = $("resume-btn");
      rb.disabled = true;
      try {
        const r = await fetch(`/api/jobs/${encodeURIComponent(j.id)}/resume`, { method: "POST" });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
        sessionStorage.setItem("openaudiobook_active_job_id", d.id);
        acceptJob(d, true);
        startPolling();
      } catch (e) {
        $("form-error").textContent = `Não foi possível retomar: ${e.message}`;
      } finally {
        rb.disabled = false;
      }
    });
  }

  $("preview-profile-btn").addEventListener("click", () => runProfilePreview(false));
  $("refresh-preview-btn").addEventListener("click", () => runProfilePreview(true));
  document.querySelectorAll(".pspeed-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("speech-speed").value = chip.dataset.speed;
      syncSpeedChips();
      runProfilePreview(false);
    });
  });

  function defaultFreezeName(instruct) {
    const toks = instruct.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);
    const map = {
      "female": "Feminina", "male": "Masculina", "young adult": "Jovem", "middle-aged": "Madura",
      "elderly": "Madura", "teenager": "Jovem", "low pitch": "Calma", "very low pitch": "Grave",
      "high pitch": "Clara", "moderate pitch": "Clara", "whisper": "Sussurrada",
    };
    const parts = [...new Set(toks.map((t) => map[t]).filter(Boolean))];
    return (parts.length ? parts.join(" ") : "Voz Design") + " (Fixa)";
  }

  $("freeze-design-btn").addEventListener("click", async () => {
    const instruct = $("profile-instruct").value.trim();
    const fStatus = $("freeze-status");
    fStatus.className = "preview-status";
    if (!instruct) {
      fStatus.textContent = "Escolha ao menos um atributo instruct (ex.: female, young adult, moderate pitch).";
      return;
    }
    const name = $("freeze-profile-name").value.trim() || defaultFreezeName(instruct);
    const btn = $("freeze-design-btn");
    btn.disabled = true;
    fStatus.textContent = "Sintetizando referência única com este instruct e alinhando com Parakeet ASR (pode levar ~30–50 s)...";
    try {
      const r = await fetch("/api/voice-profiles/freeze-design", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, instruct, speed: parseFloat($("speech-speed").value || "1") || 1.0, seed: 7 }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
      $("freeze-profile-name").value = "";
      fStatus.textContent = `Perfil fixo "${d.name}" criado!`;
      await loadVoiceProfiles(d.id);
      $("preview-status").className = "preview-status";
      $("preview-status").textContent = `✓ "${d.name}" virou perfil de Clonagem fixa. Gerando amostra para você conferir...`;
      runProfilePreview(false);
    } catch (e) {
      fStatus.className = "preview-status error";
      fStatus.textContent = `Não foi possível congelar a voz: ${e.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  $("speech-speed").addEventListener("change", () => {
    syncSpeedChips();
    const audio = $("profile-preview-audio");
    if (audio && audio.dataset.forProfile) {
      audio.pause();
      audio.removeAttribute("src");
      audio.hidden = true;
      audio.dataset.forProfile = "";
      $("refresh-preview-btn").hidden = true;
      $("preview-status").className = "preview-status";
      $("preview-status").textContent = "Velocidade da fala alterada — clique em Ouvir amostra do perfil para ouvir o novo ritmo.";
    }
  });

  $("omni-profile-select").addEventListener("change", (e) => {
    state.profileId = e.target.value;
    renderProfileDetail();
  });

  $("create-profile-btn").addEventListener("click", async () => {
    const name = $("new-profile-name").value.trim();
    const file = $("new-profile-audio").files[0];
    $("profile-status").textContent = "";
    if (!name || !file) {
      $("profile-status").textContent = "Informe um nome e um arquivo de áudio.";
      return;
    }
    $("create-profile-btn").disabled = true;
    $("profile-status").textContent = "Transcrevendo com Parakeet ASR e criando perfil...";
    try {
      const fd = new FormData();
      fd.append("name", name);
      fd.append("audio", file);
      const r = await fetch("/api/voice-profiles", { method: "POST", body: fd });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || "Falha ao criar perfil");
      $("new-profile-name").value = "";
      $("new-profile-audio").value = "";
      await loadVoiceProfiles(d.id);
      $("profile-status").textContent = `Perfil "${d.name}" criado e selecionado!`;
    } catch (err) {
      $("profile-status").textContent = err.message;
    } finally {
      $("create-profile-btn").disabled = false;
    }
  });

  $("delete-profile-btn").addEventListener("click", async () => {
    const p = currentProfile();
    if (!p || p.builtin) return;
    try {
      await fetch(`/api/voice-profiles/${encodeURIComponent(p.id)}`, { method: "DELETE" });
      await loadVoiceProfiles("sofia_natural");
      $("profile-status").textContent = `Perfil "${p.name}" removido.`;
    } catch (_) {}
  });

  function parseInstructTokens() {
    return $("profile-instruct").value.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);
  }

  function renderInstructChips() {
    const box = $("instruct-chips");
    box.innerHTML = "";
    const selected = new Set(parseInstructTokens());
    (state.instructGroups || []).forEach((grp) => {
      grp.items.forEach((tag) => {
        const chip = document.createElement("span");
        chip.className = "tag-chip" + (selected.has(tag) ? " on" : "");
        chip.textContent = tag === "portuguese accent" ? "portuguese accent (PT-PT)" : tag;
        if (tag === "portuguese accent") chip.title = "Rótulo 'portuguese accent' no OmniVoice costuma dar sotaque europeu (Portugal), não brasileiro. Para sotaque BR use um perfil de Clonagem BR.";
        chip.title = grp.label;
        chip.addEventListener("click", () => {
          let tokens = parseInstructTokens();
          if (tokens.includes(tag)) {
            tokens = tokens.filter((x) => x !== tag);
          } else {
            const groupTags = new Set(grp.items);
            tokens = tokens.filter((x) => !groupTags.has(x));
            tokens.push(tag);
          }
          $("profile-instruct").value = tokens.join(", ");
          state.instructDirty = true;
          renderInstructChips();
        });
        box.appendChild(chip);
      });
    });
  }

  $("profile-instruct").addEventListener("input", () => { state.instructDirty = true; renderInstructChips(); });

  loadVoiceProfiles();

  function fmtEta(sec) {
    if (sec == null || !isFinite(sec)) return "--";
    const s = Math.max(0, Math.round(sec / 10) * 10);
    if (s === 0) return "quase lá";
    const h = Math.floor(s / 3600);
    const m = Math.round((s % 3600) / 60);
    if (h > 0) return `${h}h ${String(m).padStart(2, "0")}min`;
    const mOnly = Math.floor(s / 60);
    if (mOnly > 0) return `${mOnly}min`;
    return `${s}s`;
  }

  function computeEtaSeconds(j) {
    if (!j || (j.status !== "running" && j.status !== "queued")) return null;
    const segs = j.segments || [];
    const done = segs.filter((s) => s.status === "done");
    const total = (j.progress && j.progress.total) || segs.length;
    const doneCount = done.length || (j.progress && j.progress.done) || 0;
    const rem = Math.max(0, total - doneCount);

    if (j.stage === "super_resolving") {
      if (!state._srStageStart) state._srStageStart = Date.now() / 1000;
      const avgAudio = doneCount ? ((j.stats.total_audio_s || 0) / doneCount) : 0;
      const estSrTotal = (avgAudio * Math.max(1, total)) / 5.8 + 30;
      return Math.max(0, estSrTotal - (Date.now() / 1000 - state._srStageStart));
    }
    state._srStageStart = null;
    if (rem === 0 && j.status === "queued") return null;

    const recent = done.slice(-12).filter((s) => s.gen_s);
    const avgGen = recent.length
      ? recent.reduce((a, s) => a + (s.gen_s || 0), 0) / recent.length
      : 8.0;
    const avgAudio = doneCount ? ((j.stats.total_audio_s || 0) / doneCount) : 18.0;

    // Two-phase pipeline: during Phase 1 (translating, before TTS loop) include remaining
    // translation for ALL pending EN segments plus full synthesis estimate for the whole book.
    const isPhase1 = j.stage === "translating" || (doneCount < 3 && segs.some((s) => s.status === "translating"));
    if (isPhase1) {
        const trAll = segs.filter((s) => s.needs_translation);
        const trDone = trAll.filter((s) => s.status === "translated" || s.status === "synthesizing" || s.status === "done").length;
        const trRem = Math.max(0, trAll.length - trDone);
        const avgTr = trDone > 3 ? (j.stats.translation_s || 0) / trDone : 1.2;
        const rtEst = j.num_steps === 32 ? 3.7 : 5.8; // f16 session options measured warm RTFx on <=32-word phrases
        const wordsArr = segs.map((s) => ((s.text_ptbr || s.orig_text || "").trim().split(/\s+/).filter(Boolean).length)).filter((n) => n > 0);
        const avgWords = wordsArr.length ? wordsArr.reduce((a, b) => a + b, 0) / wordsArr.length : 42;
        const sp = j.speech_speed || 1.0;
        const estAudioPerSeg = doneCount >= 3 ? avgAudio : Math.max(3.0, avgWords / (2.45 * sp));
        const genPerSegEst = doneCount >= 3 ? avgGen : Math.max(1.0, estAudioPerSeg / rtEst);
        const synthAllEta = total * (genPerSegEst + 0.5);
        let srAllEta = 0;
        if (j.use_sr && j.engine === "omnivoice") srAllEta = (estAudioPerSeg * total) / 5.8 + 45;
        return trRem * (avgTr + 0.15) + synthAllEta + srAllEta;
    }

    // Phase 2: all texts already translated -> no translation time remains in the loop.
    const stillUntranslated = segs.filter((s) => s.status !== "done" && s.needs_translation && !s.text_ptbr).length;
    const trAvgAll = (j.stats.translation_s || 0) / Math.max(1, doneCount);
    const trPerRemSeg = stillUntranslated > 0 ? trAvgAll : 0;

    const segLoopEta = rem * (avgGen + trPerRemSeg + 0.4);
    let srTailEta = 0;
    if (j.use_sr && !j.sr_applied && j.engine === "omnivoice") {
      const estTotalAudio = avgAudio * total;
      srTailEta = estTotalAudio / 5.8 + 45; // SR com janela 16s medido ~6× RT quente + margem de merge
    }
    return segLoopEta + srTailEta;
  }

  function updateEtaHud() {
    const j = state.job;
    const el = $("m-eta");
    if (!el) return;
    if (!j || !j.started_ts) {
      el.textContent = "--";
      el.title = "";
      return;
    }
    if (j.status === "completed") {
      el.textContent = "Concluído";
      el.title = "";
      return;
    }
    if (j.status !== "running" && j.status !== "queued") {
      el.textContent = "--";
      el.title = "";
      return;
    }
    const eta = computeEtaSeconds(j);
    el.textContent = eta != null ? `~${fmtEta(eta)}` : "--";
    if (eta != null) {
      const finish = new Date(Date.now() + eta * 1000);
      const clock = `${String(finish.getHours()).padStart(2, "0")}:${String(finish.getMinutes()).padStart(2, "0")}`;
      el.title = `Previsão de conclusão: ${clock} (inclui tradução e SR final)`;
      el.dataset.finishClock = clock;
    } else {
      el.title = "";
    }
  }

  setInterval(() => {
    const j = state.job;
    if (!j || !j.started_ts) {
      $("live-timer").textContent = "Tempo: 00:00";
      updateEtaHud();
      return;
    }
    const end = (j.status === "running" || j.status === "queued") ? (Date.now() / 1000) : (j.finished_ts || Date.now() / 1000);
    const sec = Math.max(0, Math.floor(end - j.started_ts));
    const hh = Math.floor(sec / 3600);
    const mm = Math.floor((sec % 3600) / 60);
    const ss = sec % 60;
    const label = hh > 0 ? `${hh}:${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}` : `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
    const clock = state.job && (state.job.status === "running" || state.job.status === "queued") ? ($("m-eta").dataset.finishClock || "") : "";
    $("live-timer").textContent = `Tempo: ${label}${clock ? " · Fim previsto: " + clock : ""}`;
    updateEtaHud();
  }, 1000);
  document.querySelectorAll(".pill[data-voice]").forEach((p) => {
    p.addEventListener("click", () => {
      document.querySelectorAll(".pill[data-voice]").forEach((x) => x.classList.remove("active"));
      p.classList.add("active");
      state.voice = p.dataset.voice;
    });
  });
  document.querySelectorAll('input[name="lang"]').forEach((r) => {
    r.addEventListener("change", () => {
      document.querySelectorAll(".lang-opt").forEach((l) => l.classList.remove("active"));
      r.closest(".lang-opt").classList.add("active");
    });
  });
  $("cb-exag").addEventListener("input", (e) => { $("exag-val").textContent = Number(e.target.value).toFixed(2); });

  // --- Job creation & polling ---
  $("start-btn").addEventListener("click", async () => {
    if (!state.file) return;
    $("form-error").textContent = "";
    if (state.engine === "omnivoice") {
      const prof = currentProfile();
      if (prof && prof.kind === "design" && state.instructDirty) {
        const allowed = new Set();
        state.instructGroups.forEach((g) => g.items.forEach((x) => allowed.add(x)));
        const toks = $("profile-instruct").value.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);
        const bad = toks.filter((x) => !allowed.has(x));
        if (bad.length) {
          $("form-error").textContent = "Atributos instruct não suportados: " + bad.join(", ") + ". Use as tags abaixo.";
          return;
        }
      }
    }
    const fd = new FormData();
    fd.append("file", state.file);
    fd.append("engine", state.engine);
    fd.append("voice", state.voice);
    fd.append("profile_id", state.profileId || "sofia_natural");
    fd.append("lang_mode", document.querySelector('input[name="lang"]:checked').value);
    const sp = $("start-page").value.trim();
    const ep = $("end-page").value.trim();
    if (sp) fd.append("start_page", sp);
    if (ep) fd.append("end_page", ep);
    fd.append("skip_front_matter", $("skip-front-matter").checked ? "true" : "false");
    fd.append("exaggeration", $("cb-exag").value);
    fd.append("cfg_weight", "0.5");
    fd.append("precision", $("cb-precision").value);
    fd.append("sample_rate", state.engine === "omnivoice" ? $("sample-rate").value : $("cb-sample-rate").value);
    fd.append("num_steps", $("omni-steps").value);
    fd.append("use_sr", $("use-sr").checked ? "true" : "false");
    const activeProf = currentProfile();
    const sendInstruct = state.engine === "omnivoice" && activeProf && activeProf.kind === "design" && state.instructDirty
      ? $("profile-instruct").value : "";
    fd.append("instruct", sendInstruct);
    fd.append("prosody_mode", $("prosody-mode").value);
    fd.append("keep_warm", $("keep-warm").checked ? "true" : "false");
    if ($("compress-flac")) fd.append("compress_flac", $("compress-flac").checked ? "true" : "false");
    if ($("compress-m4a")) fd.append("compress_m4a", $("compress-m4a").checked ? "true" : "false");
    if ($("speech-speed")) fd.append("speech_speed", $("speech-speed").value || "1.0");
    if (state.engine === "chatterbox" && $("ref-audio-input").files[0]) {
      fd.append("ref_audio", $("ref-audio-input").files[0]);
    }

    $("start-btn").disabled = true;
    try {
      const r = await fetch("/api/jobs", { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Falha ao criar job");
      sessionStorage.setItem("openaudiobook_active_job_id", data.id);
      acceptJob(data, true);
      startPolling();
    } catch (err) {
      $("form-error").textContent = err.message;
      $("start-btn").disabled = !state.file;
    }
  });

  $("cancel-btn").addEventListener("click", async () => {
    if (!state.job) return;
    $("cancel-btn").disabled = true;
    $("stage-label").textContent = "Cancelando job (interrompendo tradução e voz)...";
    try {
      await fetch(`/api/jobs/${state.job.id}/cancel`, { method: "POST" });
    } catch (_) {}
    setTimeout(() => { $("cancel-btn").disabled = false; }, 2000);
  });

  $("stop-all-btn").addEventListener("click", async () => {
    $("stop-all-btn").disabled = true;
    try {
      const r = await fetch("/api/system/stop-and-free", { method: "POST" });
      const d = await r.json();
      $("np-sub").textContent = `Parar tudo: ${d.cancelled_jobs || 0} job(s) cancelado(s) e VRAM liberada.`;
      setTimeout(pollSystem, 1500);
      setTimeout(pollSystem, 4000);
      if (state.job && (state.job.status === "running" || state.job.status === "queued")) {
        setTimeout(async () => {
          try {
            const jr = await fetch(`/api/jobs/${state.job.id}`);
            if (jr.ok) acceptJob(await jr.json(), false);
            loadHistory();
          } catch (_) {}
        }, 2500);
      }
    } catch (_) {} finally {
      setTimeout(() => { $("stop-all-btn").disabled = false; }, 2500);
    }
  });

  $("play-all-btn").addEventListener("click", () => playFullOrQueue());

  $("history-select").addEventListener("change", async (e) => {
    const id = e.target.value;
    if (!id) return;
    try {
      const r = await fetch(`/api/jobs/${id}`);
      if (!r.ok) return;
      const job = await r.json();
      sessionStorage.setItem("openaudiobook_active_job_id", job.id);
      stopPolling();
      acceptJob(job, true);
      startPolling();
    } catch (_) {}
  });

  function list_reset_cards() {
    const list = $("segments-list");
    list.querySelectorAll(".seg-card").forEach((el) => el.remove());
  }

  function acceptJob(job, resetAudio) {
    const jobChanged = state.renderedJobId !== job.id;
    state.job = job;
    if (resetAudio || jobChanged) {
      state.renderedJobId = job.id;
      state.listPaused = false;
      if ($("pause-list-btn")) $("pause-list-btn").textContent = "⏸ Pausar lista";
      state.followJob = job.status === "running" || job.status === "queued";
      state.segPage = 0;
      list_reset_cards();
      state.lastSegSignature = "";
      audioEl.pause();
      audioEl.removeAttribute("src");
      audioEl.load();
      $("master-play-btn").textContent = "▶";
      state.currentSegmentIndex = null;
      state.playMode = "none";
    }
    renderJob(job);
  }

  function updatePipeline(job) {
    const active = job.status === "queued" || job.status === "running";
    $("pipe-flow").closest("svg").classList.toggle("active", active);
    const nodes = { pdf: "off", lang: "off", translate: "off", synthesize: "off" };
    if (job.stage === "translating") {
      nodes.pdf = "done"; nodes.lang = "done"; nodes.translate = "active";
    } else if (job.stage === "transcribing_ref") {
      nodes.pdf = "done"; nodes.lang = "active";
    } else if (job.stage === "synthesizing" || job.stage === "super_resolving" || job.stage === "compressing" || job.stage === "mastering_audio" || job.stage === "starting_engine" || job.stage === "freeing_vram") {
      nodes.pdf = "done"; nodes.lang = "done";
      nodes.translate = "done";
      nodes.synthesize = "active";
    } else if (job.status === "completed" || job.stage === "done") {
      Object.keys(nodes).forEach((k) => { nodes[k] = "done"; });
    } else if (active) {
      nodes.pdf = "active";
    }
    document.querySelectorAll(".pnode").forEach((n) => {
      const st = nodes[n.dataset.node] || "off";
      n.classList.toggle("active", st === "active");
      n.classList.toggle("done", st === "done");
    });
  }

  // Pause sibling native segment players when one starts playing
  document.addEventListener("play", (e) => {
    if (e.target && e.target.tagName === "AUDIO") {
      document.querySelectorAll("audio").forEach((other) => {
        if (other !== e.target && !other.paused) other.pause();
      });
      highlightPlayingCard();
    }
  }, true);

  function renderSegments(segs) {
    if (state.listPaused) return;
    const list = $("segments-list");

    // Filter segments (by text or segment number)
    const q = state.segFilter.trim().toLowerCase();
    const filtered = q
      ? segs.filter((s) => {
          if (String(s.index + 1) === q) return true;
          return (s.text_ptbr || "").toLowerCase().includes(q) ||
                 (s.orig_text || "").toLowerCase().includes(q) ||
                 (s.chapter || "").toLowerCase().includes(q);
        })
      : segs;

    const pageSize = state.segPageSize;
    const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));

    if (state.followJob) {
      // Follow page containing the most recent active/done segment in the filtered list
      let targetIdx = 0;
      for (let i = filtered.length - 1; i >= 0; i--) {
        const st = filtered[i].status;
        if (st === "synthesizing" || st === "translating" || st === "done") { targetIdx = i; break; }
      }
      state.segPage = Math.min(totalPages - 1, Math.floor(targetIdx / pageSize));
    } else {
      state.segPage = Math.max(0, Math.min(state.segPage, totalPages - 1));
    }

    const startIdx = state.segPage * pageSize;
    const pageItems = filtered.slice(startIdx, startIdx + pageSize);
    const pageSet = new Set(pageItems.map((s) => s.index));

    $("empty-state") && $("empty-state").remove();

    $("seg-page-info").textContent = filtered.length
      ? `${startIdx + 1}–${Math.min(startIdx + pageSize, filtered.length)} / ${filtered.length}`
      : `0 / ${segs.length} (filtro)`;
    $("seg-prev-btn").disabled = state.segPage <= 0;
    $("seg-next-btn").disabled = state.segPage >= totalPages - 1;
    $("follow-job-check").checked = state.followJob;

    // Map existing cards once (O(N))
    const cardMap = new Map();
    list.querySelectorAll(".seg-card").forEach((el) => cardMap.set(Number(el.dataset.segIdx), el));

    // Remove cards outside current page UNLESS their native audio is currently playing
    for (const [idx, el] of cardMap.entries()) {
      if (!pageSet.has(idx)) {
        const a = el.querySelector("audio");
        const isPlaying = a && !a.paused;
        if (!isPlaying && !hasSelectionInside(el) && !el.contains(document.activeElement)) {
          el.remove(); cardMap.delete(idx);
        }
      }
    }

    // Render or insert page cards in order using insertBefore (never moves existing playing nodes)
    let anchor = null;
    for (const s of pageItems) {
      const cardSig = `${s.status}|${s.audio_url || ""}|${(s.text_ptbr || "").length}|${s.gen_s || ""}|${s.t3_tok_s || ""}|${s.breaths || 0}|${s.wpm || ""}`;
      let card = cardMap.get(s.index) || null;

      if (!card) {
        card = document.createElement("div");
        card.dataset.segIdx = String(s.index);
        card.className = "seg-card" + (s.is_heading ? " is-heading" : "");
      }

      // Position card right after anchor without moving any actively playing <audio>
      const refNode = anchor ? anchor.nextSibling : list.firstElementChild;
      const playingInCard = card.querySelector("audio") && !card.querySelector("audio").paused;
      if (card.parentNode !== list) {
        list.insertBefore(card, refNode || null);
      } else if (refNode !== card && !playingInCard) {
        list.insertBefore(card, refNode || null);
      }
      anchor = card;

      if (card.dataset.renderSig === cardSig) continue;
      if (card.parentNode === list && (hasSelectionInside(card) || card.contains(document.activeElement))) continue;
      card.dataset.renderSig = cardSig;

      const stClass = `st-${s.status}`;
      const metaParts = [];
      if (s.audio_s) metaParts.push(`${s.audio_s.toFixed(1)}s áudio`);
      if (s.gen_s) metaParts.push(`${s.gen_s.toFixed(1)}s TTS`);
      if (s.rtfx) metaParts.push(`${s.rtfx}x RT`);
      if (s.t3_tok_s) metaParts.push(`T3 ${s.t3_tok_s} tok/s`);
      if (s.breaths) metaParts.push(`${s.breaths} respiro(s)`);
      if (s.wpm) metaParts.push(`~${Math.round(s.wpm)} palavras/min`);
      const origHtml = s.needs_translation && s.text_ptbr ? `<p class="seg-text orig">EN: ${escapeHtml(s.orig_text)}</p>` : "";
      const audioHtml = s.audio_url
        ? `<div class="seg-audio-wrap"><audio class="seg-native-audio" controls preload="none" src="${s.audio_url}"></audio></div>`
        : "";
      card.innerHTML = `
        <div class="seg-top">
          <span class="seg-id">${s.is_heading ? "◆ CAPÍTULO" : "TRECHO #" + (s.index + 1)}</span>
          <span class="seg-chap">pág./seção ${s.page}${s.chapter && !s.is_heading ? " · " + escapeHtml(s.chapter) : ""}</span>
          <span class="seg-status ${stClass}">${statusLabels[s.status] || s.status}</span>
          ${metaParts.length ? `<span class="seg-meta">${metaParts.join(" · ")}</span>` : ""}
        </div>
        ${origHtml}
        <p class="seg-text pt">${escapeHtml(s.text_ptbr || s.orig_text)}</p>
        ${audioHtml}
      `;
      card.querySelectorAll("audio").forEach((a) => {
        a.addEventListener("play", () => {
          state.currentSegmentIndex = s.index;
          $("np-title").textContent = `Trecho #${s.index + 1} · ${s.chapter || state.job?.filename || ""}`;
          $("np-sub").textContent = "Reproduzindo trecho selecionado";
          highlightPlayingCard();
        });
      });
    }

    if (!filtered.length) {
      let note = list.querySelector(".seg-filter-empty");
      if (!note) {
        note = document.createElement("div");
        note.className = "seg-filter-empty empty-state";
        note.textContent = "Nenhum trecho encontrado para este filtro.";
        list.appendChild(note);
      }
    } else {
      const note = list.querySelector(".seg-filter-empty");
      if (note) note.remove();
    }

    highlightPlayingCard();
  }

  $("seg-prev-btn").addEventListener("click", () => {
    state.followJob = false;
    state.segPage = Math.max(0, state.segPage - 1);
    if (state.job) renderSegments(state.job.segments);
  });
  $("seg-next-btn").addEventListener("click", () => {
    state.followJob = false;
    state.segPage += 1;
    if (state.job) renderSegments(state.job.segments);
  });
  $("seg-filter-input").addEventListener("input", (e) => {
    state.segFilter = e.target.value || "";
    state.followJob = false;
    state.segPage = 0;
    if (state.job) renderSegments(state.job.segments);
  });
  $("follow-job-check").addEventListener("change", (e) => {
    state.followJob = Boolean(e.target.checked);
    if (state.job) renderSegments(state.job.segments);
  });
  $("segments-list").addEventListener("pointerdown", () => {
    if (state.followJob) {
      state.followJob = false;
      if ($("follow-job-check")) $("follow-job-check").checked = false;
    }
  }, true);
  $("segments-list").addEventListener("focusin", () => {
    if (state.followJob) {
      state.followJob = false;
      if ($("follow-job-check")) $("follow-job-check").checked = false;
    }
  }, true);
  $("pause-list-btn").addEventListener("click", () => {
    state.listPaused = !state.listPaused;
    $("pause-list-btn").textContent = state.listPaused ? "▶ Retomar lista" : "⏸ Pausar lista";
    if (!state.listPaused && state.job) renderSegments(state.job.segments);
  });

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderJob(job) {
    const stLabel = $("stage-label");
    stLabel.classList.toggle("error", job.status === "failed");
    stLabel.textContent = job.error ? `${job.stage_label}: ${job.error}` : (job.stage_label || job.status);
    if ($("sub-progress")) {
      const fmNote = job.pages && job.pages.front_matter_skipped ? ` · Início pulado: ${job.pages.front_matter_skipped} ${job.pages.unit_label}(s) (front matter)` : "";
      $("sub-progress").textContent = `Traduzidos: ${job.progress.translated}/${job.progress.total} · Com áudio: ${job.progress.done}/${job.progress.total}${fmNote}`;
    }
    $("progress-pct").textContent = `${job.progress.pct}%`;
    $("progress-fill").style.width = `${job.progress.pct}%`;
    $("m-done").textContent = `${job.progress.done} / ${job.progress.total}`;
    $("m-audio").textContent = fmtMMSS(job.stats.total_audio_s);
    $("m-rtfx").textContent = job.stats.effective_rtfx ? `${job.stats.effective_rtfx}x RT` : (job.stats.last_rtfx ? `${job.stats.last_rtfx}x RT` : "--");
    if (job.engine === "chatterbox") {
      $("m-toks-label").textContent = "T3 tok/s";
      $("m-toks").textContent = job.stats.avg_t3_tok_s ? `${Math.round(job.stats.avg_t3_tok_s)}` : "--";
    } else {
      $("m-toks-label").textContent = `Ritmo (${(job.speech_speed || 1).toFixed(2)}×)`;
      $("m-toks").textContent = job.stats.avg_wpm ? `${Math.round(job.stats.avg_wpm)} ppm` : (job.stats.last_rtfx ? `${job.stats.last_rtfx}x RT` : "--");
    }

    const active = job.status === "running" || job.status === "queued";
    $("cancel-btn").hidden = !active;
    const canResume = (job.status === "cancelled" || job.status === "failed" || job.status === "partial") && (job.progress.done || 0) < (job.progress.total || 0);
    if ($("resume-btn")) $("resume-btn").hidden = !canResume;
    $("start-btn").disabled = active || !state.file;
    $("play-all-btn").disabled = !job.segments.some((s) => s.audio_url) && !job.audio_url;

    const dl = $("download-btn");
    if (job.audio_url) {
      dl.href = job.audio_url;
      dl.classList.remove("disabled");
      if (job.stats && job.stats.sr_applied) dl.textContent = "⬇ Baixar WAV (com SR)";
    } else {
      dl.href = "#";
      dl.classList.add("disabled");
    }
    const dlNoSr = $("download-nosr-btn");
    if (dlNoSr) {
      if (job.audio_no_sr_url) {
        dlNoSr.href = job.audio_no_sr_url;
        dlNoSr.hidden = false;
      } else {
        dlNoSr.hidden = true;
      }
    }
    const dlBar = $("downloads-bar");
    if (dlBar) {
      const items = Array.isArray(job.downloads) ? job.downloads : [];
      const sig = items.map((d) => `${d.key}:${d.size_mb}`).join("|");
      if (state._dlBarSig !== sig) {
        state._dlBarSig = sig;
        dlBar.innerHTML = items
          .map((d) => `<a class="dl-chip" href="${d.url}" download>${escapeHtml(d.label)} (${d.size_mb >= 1000 ? (d.size_mb / 1000).toFixed(2) + " GB" : d.size_mb + " MB"})</a>`)
          .join("");
      }
      dlBar.hidden = items.length === 0;
    }

    updatePipeline(job);
    updateEtaHud();
    renderSegments(job.segments);
  }

  function stopPolling() {
    state.pollGen = (state.pollGen || 0) + 1;
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function startPolling() {
    stopPolling();
    const gen = state.pollGen;
    const targetJobId = state.job ? state.job.id : null;
    if (!targetJobId) return;

    const scheduleNext = (ms) => {
      if (gen !== state.pollGen) return;
      state.pollTimer = setTimeout(tick, ms);
    };

    const tick = async () => {
      if (gen !== state.pollGen || !state.job || state.job.id !== targetJobId) return;
      const requestedId = targetJobId;
      const ctrl = new AbortController();
      const abortTimer = setTimeout(() => ctrl.abort(), 8000);
      try {
        const r = await fetch(`/api/jobs/${requestedId}`, { signal: ctrl.signal });
        clearTimeout(abortTimer);
        if (!r.ok) { scheduleNext(2000); return; }
        const job = await r.json();
        // Generation or job mismatch after await: stale chain must never reschedule or render
        if (gen !== state.pollGen || !state.job || state.job.id !== requestedId) return;
        acceptJob(job, false);
        if (job.status === "running" || job.status === "queued") {
          scheduleNext(1200);
        } else {
          state.pollTimer = null;
          $("start-btn").disabled = !state.file;
          loadHistory();
        }
      } catch (_) {
        clearTimeout(abortTimer);
        if (gen === state.pollGen && state.job && state.job.id === requestedId) {
          scheduleNext(2000);
        }
      }
    };

    scheduleNext(500);
  }

  async function loadHistory() {
    try {
      const r = await fetch("/api/jobs");
      const d = await r.json();
      const sel = $("history-select");
      if (document.activeElement === sel) {
        setTimeout(loadHistory, 2500);
        return;
      }
      const prev = sel.value;
      sel.innerHTML = `<option value="">Histórico de audiobooks...</option>`;
      (d.jobs || []).forEach((j) => {
        const opt = document.createElement("option");
        opt.value = j.id;
        opt.textContent = `${j.filename} · ${j.status} (${j.progress.done}/${j.progress.total})`;
        sel.appendChild(opt);
      });
      sel.value = prev || "";
      return d.jobs || [];
    } catch (_) {
      return [];
    }
  }

  (async () => {
    await loadHistory();
    const urlJobId = new URLSearchParams(window.location.search).get("job");
    if (urlJobId) sessionStorage.setItem("openaudiobook_active_job_id", urlJobId);
    const savedId = urlJobId || sessionStorage.getItem("openaudiobook_active_job_id");
    if (savedId) {
      try {
        const r = await fetch(`/api/jobs/${savedId}`);
        if (r.ok) {
          const job = await r.json();
          acceptJob(job, true);
          if (job.status === "running" || job.status === "queued") startPolling();
        } else {
          sessionStorage.removeItem("openaudiobook_active_job_id");
        }
      } catch (_) {}
    }
  })();
})();
