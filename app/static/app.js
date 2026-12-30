(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    file: null,
    engine: "omnivoice",
    voice: "sofia",
    profiles: [],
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
    const labelText = isPdf ? "página" : "seção";
    $("range-unit-from").textContent = labelText;
    $("range-unit-to").textContent = labelText;
    $("range-hint").textContent = isEpub
      ? "Índices, bibliografia e sumário são pulados automaticamente. Seções contam capítulos/seções narráveis (1..N)."
      : "Opcional — deixe vazio para converter o livro inteiro";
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
    $("profile-desc").textContent = p.description || "";
    const isDesign = p.kind === "design";
    const isClone = p.kind === "clone";
    $("profile-instruct-box").hidden = !isDesign;
    if (isDesign) $("profile-instruct").value = p.instruct || "";
    $("profile-ref-box").hidden = !isClone;
    if (isClone) $("profile-ref-text").textContent = p.ref_text || "(transcrição carregada do servidor)";
    $("delete-profile-btn").hidden = Boolean(p.builtin);
  }

  async function loadVoiceProfiles(preferId) {
    try {
      const r = await fetch("/api/voice-profiles");
      const d = await r.json();
      state.profiles = d.profiles || [];
      const sel = $("omni-profile-select");
      sel.innerHTML = "";
      const groups = [
        { label: "Clonagem — sotaque brasileiro estável (recomendado)", filter: (p) => p.kind === "clone" && p.builtin },
        { label: "Meus perfis de clonagem", filter: (p) => p.kind === "clone" && !p.builtin },
        { label: "Voice Design — perfis por descrição (instruct)", filter: (p) => p.kind === "design" },
        { label: "Voz automática (auto voice)", filter: (p) => p.kind === "auto" },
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

  loadVoiceProfiles();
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
    fd.append("exaggeration", $("cb-exag").value);
    fd.append("cfg_weight", "0.5");
    fd.append("precision", $("cb-precision").value);
    fd.append("sample_rate", state.engine === "omnivoice" ? $("sample-rate").value : $("cb-sample-rate").value);
    fd.append("num_steps", $("omni-steps").value);
    fd.append("use_sr", $("use-sr").checked ? "true" : "false");
    fd.append("instruct", $("profile-instruct").value);
    fd.append("prosody_mode", $("prosody-mode").value);
    if (state.engine === "chatterbox" && $("ref-audio-input").files[0]) {
      fd.append("ref_audio", $("ref-audio-input").files[0]);
    }

    $("start-btn").disabled = true;
    try {
      const r = await fetch("/api/jobs", { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Falha ao criar job");
      acceptJob(data, true);
      startPolling();
    } catch (err) {
      $("form-error").textContent = err.message;
      $("start-btn").disabled = !state.file;
    }
  });

  $("cancel-btn").addEventListener("click", async () => {
    if (!state.job) return;
    try {
      await fetch(`/api/jobs/${state.job.id}/cancel`, { method: "POST" });
    } catch (_) {}
  });

  $("play-all-btn").addEventListener("click", () => playFullOrQueue());

  $("history-select").addEventListener("change", async (e) => {
    const id = e.target.value;
    if (!id) return;
    try {
      const r = await fetch(`/api/jobs/${id}`);
      if (!r.ok) return;
      const job = await r.json();
      acceptJob(job, true);
      if (job.status === "running" || job.status === "queued") startPolling();
    } catch (_) {}
  });

  function list_reset_cards() {
    const list = $("segments-list");
    list.innerHTML = `<div class="empty-state" id="empty-state"><div class="empty-pulse"></div><p>Carregando trechos...</p></div>`;
  }

  function acceptJob(job, resetAudio) {
    state.job = job;
    if (resetAudio) {
      state.lastSegSignature = "";
      list_reset_cards();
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
    } else if (job.stage === "synthesizing" || job.stage === "super_resolving" || job.stage === "starting_engine" || job.stage === "freeing_vram") {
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
    const list = $("segments-list");
    const existingIdxs = new Set(segs.map((s) => s.index));

    $("empty-state") && $("empty-state").remove();
    segs.forEach((s) => {
      const cardSig = `${s.status}|${s.audio_url || ""}|${(s.text_ptbr || "").length}|${s.gen_s || ""}|${s.t3_tok_s || ""}|${s.breaths || 0}`;
      let card = list.querySelector(`.seg-card[data-seg-idx="${s.index}"]`);
      if (!card) {
        card = document.createElement("div");
        card.dataset.segIdx = String(s.index);
        card.className = "seg-card" + (s.is_heading ? " is-heading" : "");
        // Insert in order without touching existing cards
        const nextCard = Array.from(list.querySelectorAll(".seg-card"))
          .find((el) => Number(el.dataset.segIdx) > s.index);
        if (nextCard) list.insertBefore(card, nextCard);
        else list.appendChild(card);
      }
      // Never rebuild an unchanged card: avoids destroying native audio or click targets mid-click.
      if (card.dataset.renderSig === cardSig) return;
      card.dataset.renderSig = cardSig;

      const stClass = `st-${s.status}`;
      const metaParts = [];
      if (s.audio_s) metaParts.push(`${s.audio_s.toFixed(1)}s áudio`);
      if (s.gen_s) metaParts.push(`${s.gen_s.toFixed(1)}s TTS`);
      if (s.rtfx) metaParts.push(`${s.rtfx}x RT`);
      if (s.t3_tok_s) metaParts.push(`T3 ${s.t3_tok_s} tok/s`);
      if (s.breaths) metaParts.push(`${s.breaths} respiro(s)`);
      const origHtml = s.needs_translation && s.text_ptbr ? `<p class="seg-text orig">EN: ${escapeHtml(s.orig_text)}</p>` : "";
      const audioHtml = s.audio_url
        ? `<div class="seg-audio-wrap"><audio class="seg-native-audio" controls preload="metadata" src="${s.audio_url}"></audio></div>`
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
    });

    list.querySelectorAll(".seg-card").forEach((el) => {
      if (!existingIdxs.has(Number(el.dataset.segIdx))) el.remove();
    });
    highlightPlayingCard();
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderJob(job) {
    $("stage-label").textContent = job.stage_label || job.status;
    $("progress-pct").textContent = `${job.progress.pct}%`;
    $("progress-fill").style.width = `${job.progress.pct}%`;
    $("m-done").textContent = `${job.progress.done} / ${job.progress.total}`;
    $("m-audio").textContent = fmtMMSS(job.stats.total_audio_s);
    $("m-rtfx").textContent = job.stats.effective_rtfx ? `${job.stats.effective_rtfx}x RT` : "--";
    $("m-toks").textContent = job.stats.avg_t3_tok_s ? `${Math.round(job.stats.avg_t3_tok_s)}` : (job.engine === "chatterbox" && job.segments.some((s) => s.t3_tok_s) ? `${Math.round(job.segments.filter((s) => s.t3_tok_s).slice(-1)[0].t3_tok_s)}` : "--");

    const active = job.status === "running" || job.status === "queued";
    $("cancel-btn").hidden = !active;
    $("start-btn").disabled = active || !state.file;
    $("play-all-btn").disabled = !job.segments.some((s) => s.audio_url) && !job.audio_url;

    const dl = $("download-btn");
    if (job.audio_url) {
      dl.href = job.audio_url;
      dl.classList.remove("disabled");
    } else {
      dl.href = "#";
      dl.classList.add("disabled");
    }

    updatePipeline(job);
    renderSegments(job.segments);
  }

  function startPolling() {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      if (!state.job) return;
      try {
        const r = await fetch(`/api/jobs/${state.job.id}`);
        if (!r.ok) return;
        const job = await r.json();
        acceptJob(job, false);
        if (job.status !== "running" && job.status !== "queued") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          $("start-btn").disabled = !state.file;
          loadHistory();
        }
      } catch (_) {}
    }, 1200);
  }

  async function loadHistory() {
    try {
      const r = await fetch("/api/jobs");
      const d = await r.json();
      const sel = $("history-select");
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
    const jobs = await loadHistory();
    const running = jobs.find((j) => j.status === "running" || j.status === "queued");
    if (running) {
      try {
        const r = await fetch(`/api/jobs/${running.id}`);
        if (r.ok) {
          acceptJob(await r.json(), true);
          startPolling();
        }
      } catch (_) {}
    } else if (jobs.length) {
      try {
        const r = await fetch(`/api/jobs/${jobs[0].id}`);
        if (r.ok) acceptJob(await r.json(), true);
      } catch (_) {}
    }
  })();
})();
