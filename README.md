# OpenAudioBook

**Converta livros (PDF, EPUB, Markdown ou TXT) em audiobooks locais em voz feminina brasileira (pt-BR), com tradução automática EN → pt-BR quando necessário, perfis de voz, respiros sutis naturais, masterização sem picos e WAV final em pelo menos 44,1 kHz — tudo na sua GPU NVIDIA.**

> Local-only, zero cloud, zero Docker. Testado de ponta a ponta numa **NVIDIA GeForce RTX 2060 (6 GB VRAM, Turing sm_75)** e Intel Core i5-10400 com Windows 11.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-00f5ff?logo=python&logoColor=black)](#bootstrap-e-como-rodar)
[![CUDA](https://img.shields.io/badge/CUDA-Runtime%20C%2B%2B%20nativo-76b900?logo=nvidia&logoColor=black)](#modelos-usados)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)

> **Nota importante de licença de modelo:** o motor padrão de voz **OmniVoice** tem pesos distribuídos sob **CC-BY-NC (uso NÃO comercial)**, por restrições de dados de treino do autor (veja [Licenças](#licenças)). Para audiobooks de uso pessoal, estudo e testes locais ele é excelente. Se você precisa de áudio para **uso comercial**, use os motores com licença comercial permitida do app: **Chatterbox pt-BR (MIT)** ou **Magpie (NVIDIA Open Model License — o modelo permite uso comercial)**.

---

## Sumário

- [Por que EPUB e PDF → Markdown?](#por-que-epub-e-pdf--markdown)
- [Motores de voz e arquitetura](#motores-de-voz-e-arquitetura)
- [Perfis de voz (clone BR, Voice Design e auto voice)](#perfis-de-voz-clone-br-voice-design-e-auto-voice)
- [Respiros sutis e pausas por pontuação (prosódia humana)](#respiros-sutis-e-pausas-por-pontuação-prosódia-humana)
- [Masterização sem spikes e saída em pelo menos 44,1 kHz](#masterização-sem-spikes-e-saída-em-pelo-menos-441-khz)
- [Modelos usados](#modelos-usados)
- [Inferência, VRAM, streaming e cancelamento (otimizações medidas)](#inferência-vram-streaming-e-cancelamento-otimizações-medidas)
- [Benchmarks medidos na RTX 2060](#benchmarks-medidos-na-rtx-2060)
- [Bootstrap e como rodar](#bootstrap-e-como-rodar)
- [Uso pela interface e API REST](#uso-pela-interface-e-api-rest)
- [Testes e benchmark reproduzível](#testes-e-benchmark-reproduzível)
- [Licenças e privacidade](#licenças-e-privacidade)

---

## Por que EPUB e PDF → Markdown?

Quando você tem **EPUB**, ele costuma ser a melhor fonte: guarda capítulos e parágrafos estruturados, sem cabeçalho/rodapé repetido e número de página quebrado a cada linha.

Para **PDF**, extração simples de texto junta títulos com parágrafos e traz hifenização quebrada. Por isso o app converte **PDF → Markdown com layout awareness (`pymupdf4llm`)**:

- Títulos viram `# Capítulo ...` e viram **segmentos próprios de título**, narrados com ponto final e pausa própria — nunca lidos como `#` nem grudados na frase seguinte.
- Remove negrito/markdown, links, imagens e marcadores antes de traduzir e sintetizar.
- Cada parágrafo é preservado (com flag `para_break_before`) e dividido em segmentos alinhados por frase (~80 palavras alvo, até ~105 palavras / 480 caracteres), mantendo `.`, `?`, `!` e vírgulas para prosódia.

### Leitor EPUB para livros comerciais

Testado também com um EPUB comercial real (Penguin — *Five Billion Years of Solitude*, Lee Billings):

- Lê `spine` na ordem do livro (`ebooklib`) e limpa HTML com `BeautifulSoup`/`lxml`.
- Reconhece títulos por `h1`–`h4` ou classes de editora (`...Chapter-Title`, etc.).
- **Une drop caps** (`<span>O</span>n` vira `"On"`, não `"O n"`).
- **Pula sumário (`TOC`), índice remissivo (`Index`) e bibliografia (`Biblio`)** — não lê centenas de entradas de índice.
- Permite escolher **intervalo de seções** (ex.: gerar só as seções 4 a 10 primeiro).
- **Pulo automático de front matter** (ligado por padrão, pode ser desmarcado na UI): no EPUB usa primeiro o marco editorial oficial `guide` (`type: text` / "Start") e cai para heurística de copyright/dedicatória/sumário se o livro não tiver marco. No PDF, analisa as primeiras 15 páginas com PyMuPDF e pula folha de rosto, copyright/ISBN, sumário e dedicatória, parando em `Chapter 1`/`Capítulo 1`/prólogo ou no primeiro texto corrido substancial. Preencher "Da página/seção" manual sobrepõe o pulo automático. O total pulado aparece no HUD (`sub-progress`) e em `job.pages.front_matter_skipped`.

---

## Motores de voz e arquitetura

```mermaid
flowchart LR
    A["PDF / EPUB / MD / TXT"] --> B{"PDF?"}
    B -- sim --> C["pymupdf4llm<br/>PDF → Markdown por página"]
    B -- não --> D["EPUB / MD / TXT<br/>limpeza HTML/MD e capítulos"]
    C --> E["Segmentos por parágrafo/frase<br/>+ títulos separados"]
    D --> E
    E --> F{"Detector de idioma"}
    F -- EN --> G["Riva Translate 4B Instruct v2<br/>servidor NMT persistente quente na GPU<br/>~0,7–1,4 s por trecho, sem reload"]
    F -- PT --> H["Texto pt-BR direto"]
    G --> I{"Motor TTS"}
    H --> I
    I -- OmniVoice Fluido --> J["audiocpp_server (C++ ggml CUDA)<br/>Perfil de voz + 16 passos + flash attention<br/>Prosódia sutil de respiros/pausas"]
    I -- Chatterbox / Magpie --> K["Chatterbox pt-BR (CUDA Graph T3)<br/>ou Magpie C++ (rápido, sotaque EN)"]
    J --> L["Masterização por trecho<br/>loudness igual + compressor + limiter"]
    K --> L
    L --> M["MossFormer2 SR (opcional)<br/>reconstrução neural de agudos<br/>+ resample VHQ para 44,1 / 48 kHz"]
    M --> N["Frontend futurista<br/>stream progressivo + perfis + espectro"]
```

### Os três motores disponíveis

| Motor | Quando usar | Notas medidas na RTX 2060 |
|---|---|---|
| **OmniVoice Fluido ★ (padrão recomendado)** | Melhor fluidez, sotaque brasileiro nativo e perfis de voz | Clonagem de referência brasileira real ou Voice Design/auto. ~7× RT em trechos longos (~5,8× RT por parágrafo inteiro warm), **44,1/48 kHz com SR neural**. Pesos CC-BY-NC (**uso não comercial**). |
| **Chatterbox Express** | Clonagem pt-BR MIT (uso comercial permitido) | Fine-tune dedicado pt-BR (V3), acelerado pelo nosso **CUDA Graph T3** (~79 tok/s vs 18,5 do baseline). Subprocesso isolado com VRAM zerada ao sair. Saída masterizada em 44,1 kHz. |
| **Magpie Turbo** | Rascunho rápido / máxima velocidade | C++ oficial NVIDIA (`NeMo-Speech.cpp`), ~8–9× RT de síntese. **Observação real:** usa vozes nativas de inglês falando pt-BR — nossos testes ouvidos confirmaram sotaque estrangeiro perceptível, por isso virou opção de rascunho, não padrão. |

---

## Perfis de voz (clone BR, Voice Design e auto voice)

No frontend, o painel **Perfis de voz** lista perfis agrupados por família (carregados de `GET /api/voice-profiles`):

### 1. Perfis por clonagem (`kind = clone`) — mais fiéis ao sotaque brasileiro nativo (recomendado)

- Cada perfil guarda o par **`voice_ref` (WAV de referência)** + **`reference_text` (transcrição exata da referência)**.
- Perfis embutidos prontos com transcrição real verificada via Parakeet ASR:
  - **`sofia_natural`** (*Sofia Natural*): clipe de 9,88 s da fala feminina brasileira real, texto `"E aí, sempre minha vida foi toda, tanto que eu, né, eu sou praticamente autodidata em falar inglês, porque eu sonhava, né?"` — validado com **0,0% de WER** no trecho de teste de 90 palavras.
  - **`sofia_narradora`** (*Sofia Narradora — frase alt.*): segundo trecho real da mesma falante (`"Então, quando eu era criança, adolescente, ... iria pra Hollywood."`), 7,36 s, transcrição exata.
- **Servidor `server.json` com `voice_presets`:** o `FluidVoiceRuntime` gera o config do `audiocpp_server` contendo todos os presets de clone em `voice_presets` com nomes fixos (`sofia_natural`, etc.). Perfis built-in são usados por nome (`"voice": "sofia_natural"`) e perfis personalizados recebem `voice_ref`/`reference_text` explícitos (override por requisição).
- Por que `default_voice_preset` **não** é fixado globalmente no servidor: se houvesse um preset padrão de clonagem, o próprio servidor injetaria `voice_ref` automaticamente também nos pedidos de *Voice Design* e *auto voice*! Omitindo o default global e selecionando o preset por requisição, cada modo de perfil recebe exatamente o que pediu — confirmado em testes (`ref_transcript_used` vazio em design/auto).
- **Criar seus próprios perfis pela UI (ou API):** clique em **"+ Criar perfil de clonagem com seu áudio"**, dê um nome e envie um WAV/MP3 de voz feminina. O backend roda **NVIDIA Parakeet-TDT 0.6B v3 ASR** com timestamps de palavras, corta automaticamente a primeira frase completa alinhada (4–12 s) e grava o par `(WAV cortado 24 kHz + transcrição exata)` em `data/voice_refs/` e `data/voice_profiles.json` (local, nunca commitado). Você pode excluir seus perfis pela UI ou `DELETE /api/voice-profiles/{id}`.

### 2. Perfis por descrição — Voice Design (`kind = design`, via `instruct`)

- O OmniVoice valida `instruct` contra um **conjunto fechado de tokens** (fonte: `prompt_builder.cpp` do `audio.cpp`). Categorias mutuamente exclusivas (no máximo 1 item por grupo):
  - Gênero: `female`, `male`
  - Idade: `child`, `teenager`, `young adult`, `middle-aged`, `elderly`
  - Pitch: `very low pitch`, `low pitch`, `moderate pitch`, `high pitch`, `very high pitch`
  - Estilo: `whisper`
  - Sotaque (rótulos do modelo): `american accent`, `british accent`, `australian accent`, `canadian accent`, `indian accent`, `korean accent`, `portuguese accent`, `russian accent`, `japanese accent`
- Presets prontos testados:
  - **`helena_jovem`** (*Helena Jovem Clara*): `female, young adult, moderate pitch`
  - **`dona_lucia_calma`** (*Dona Lúcia Calma*): `female, middle-aged, low pitch`
  - **`voz_sussurro`** (*Voz Suave Sussurrada*): `female, young adult, whisper`
- A UI tem **chips clicáveis** para montar/remover atributos respeitando exclusão por categoria. O campo só substitui o preset do perfil quando você **edita manualmente** (`instructDirty`) — selecionar um perfil sempre parte do preset limpo dele. Validação em três camadas: chips, front-end e HTTP 400 imediato no backend (em vez de falhar 10 s depois com HTTP 500 do servidor de modelo).
- Nota honesta: para sotaque brasileiro uniforme capítulo a capítulo, **clonagem com referência brasileira é mais estável**; descrição é ótima para variar idade, pitch e estilo.

### 3. Voz automática — `auto voice` (`kind = auto`, preset `auto_voice`)

- Envia apenas `text` e `language="pt"` — **sem `voice_ref` e sem `instruct`**. O modelo escolhe uma voz adequada ao texto. Simples para testes rápidos, sem personagem fixo.

---

## Respiros sutis e pausas por pontuação (prosódia humana)

Implementado em `app/prosody.py` para dar naturalidade de locução sem ficar exagerado ("não fique muito forte"):

- Três níveis na UI:
  - **Sutil (padrão)** — respiros leves e raros;
  - **Moderado** — pausas/respiros um pouco mais perceptíveis;
  - **Desligado** — sem pausas extras (1 chamada de TTS por trecho inteiro, máxima velocidade).
- **Divisão por frases:** mantém frases completas intactas e só quebra frases longas em vírgulas (`;`, `—`) quando passam de ~48 palavras. A pontuação original é preservada para a entonação do modelo.
- **Pausas guiadas pela pontuação** com jitter aleatório controlado e seed reproduzível:
  - Modo **sutil** (faixas em ms, ±8% extra): vírgula ~120–200 ms · frase (`.`) ~240–340 ms · pergunta ~260–360 ms · exclamação ~230–340 ms · reticências ~380–520 ms · parágrafo ~450–650 ms · título de capítulo ~750–1000 ms.
- **Respiros dentro do orçamento da pausa:**
  - O respiro fica **dentro** da janela da pausa (não soma duração desnecessária) e só ocorre em pausas ≥300 ms — **nunca** em vírgulas.
  - Probabilidade por tipo no modo sutil: frase ~20%, pergunta ~18%, reticências ~22%, parágrafo ~38%, título ~45% (ou seja, respiros esporádicos como um narrador real, não em toda frase).
  - Som do respiro: ruído filtrado por **band-pass suave (220–1050 Hz)**, envelope assométrico de cosseno elevado (ataque suave 38% / soltura 62%), fades de 6 ms anti-clique, RMS alvo de ~20% do RMS da fala (~14 dB mais baixo que a voz) e **teto duro de amplitude 0,044** — sutil e sem chiado agressivo.
- Resultado do master e dos trechos reflete a duração real com pausas e respiros; o contador `breaths_added` aparece no rótulo final do job e nos cartões dos trechos.

---

## Masterização sem spikes e saída em pelo menos 44,1 kHz

Implementado em `app/mastering.py` (DSP vetorizado numpy/scipy, custo de milissegundos por trecho na CPU, sem gastar VRAM):

1. **Remoção de offset DC** e sanitização anti-NaN (`nan_to_num`).
2. **Equalização de loudness por RMS de fala ativa:** mede o RMS dos quadros de voz ativa (ignorando silêncios) e aplica ganho para levar cada segmento ao mesmo nível alvo (~`0.115` RMS de fala). Testado em trechos reais: RMS ativo de `0,0637` e `0,0651` convergiram para **`0,1150` e `0,1148`** — volume uniforme do início ao fim, sem picos de um trecho para outro.
3. **Compressor RMS suave** (razão ~2,4:1 acima do limiar de 0,30, envelope alisado) para suavizar picos internos de intensidade sem "esmagar" a dinâmica.
4. **Limitador de pico lookahead** (`maximum_filter1d` com antecipação e liberação suave de ganho) com teto rígido de **0,89 (~ -1 dBFS)** — nunca há clipping. Aplicado também **depois** da super-resolução.

### Frequência de amostragem e banda audível

- Nyquist: 22,05 kHz (Magpie) só reproduz até ~11 kHz (deixa sibilantes abafados); 24 kHz (OmniVoice/Chatterbox) vai a ~12 kHz; **44,1 kHz / 48 kHz cobrem a banda audível inteira (~20–24 kHz)**.
- A taxa de amostragem sozinha não recupera harmônicos acima de 12 kHz se eles não existirem no áudio base. Por isso, sobre a síntese 24 kHz, aplicamos no audiobook mestre a **super-resolução neural MossFormer2 SR 48K**:
  - Modelo leve F16 de **~210 MB** (ClearVoice/Alibaba) que usa rede de mel-features + vocoder Snake para reconstruir agudos e preserva a banda grave do áudio original.
  - **Verificação espectral medida por FFT:** antes do SR, a energia na faixa **12–20 kHz era 0,0%** (limite de Nyquist dos 24 kHz); após o MossFormer2 SR, passou a **~0,20%** dessa faixa — harmônicos altos reais adicionados, não apenas interpolados.
  - Em seguida, para `44100 Hz` selecionado, reamostragem sinc **soxr VHQ** de 48 kHz → 44,1 kHz exatos. Para `48000 Hz`, fica direto na taxa nativa do SR.
- **Garantia verificada em E2E:** o WAV mestre e os WAVs dos trechos saem na taxa escolhida (**44.100 Hz** padrão ou **48.000 Hz**), com pico limitado ≤0,89.

---

## Modelos usados

| Modelo | Função | Peso / formato | Licença (pesos) | Link Hugging Face |
|---|---|---|---|---|
| **k2-fsa/OmniVoice** (GGUF Q8_0 via `audio.cpp`) | Motor padrão de TTS — clonagem zero-shot BR (`voice_ref`+`reference_text`), Voice Design (`instruct`) e auto voice; 600+ idiomas | 0,6B · GGUF Q8_0 (~1,29 GB) · saída nativa 24 kHz | **CC-BY-NC (não comercial)** — código Apache 2.0 | [link](https://huggingface.co/k2-fsa/OmniVoice) · [GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf) |
| **alibabasglab/MossFormer2_SR_48K** (GGUF F16) | Super-resolução neural de fala → 48 kHz com harmônicos restaurados | ~210 MB F16 | Apache 2.0 (arquivo LICENSE do pacote) | [link](https://huggingface.co/alibabasglab/MossFormer2_SR_48K) · [GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf) |
| **nvidia/parakeet-tdt-0.6b-v3** (GGUF Q8_0 via `audio.cpp`) | ASR em `pt` e 24 línguas: transcreve referências customizadas com timestamps e mede WER nos testes | 0,6B · Q8_0 (~873 MB) | CC BY 4.0 | [link](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) · [GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf) |
| **nvidia/Riva-Translate-4B-Instruct-v2** | Tradução neural EN → **pt-BR** (tag `en-pt-br`) | GGUF Q4_K_M (~2,63 GB) · runtime C++ `NeMo-Speech.cpp` | NVIDIA Open Model License | [link](https://huggingface.co/nvidia/Riva-Translate-4B-Instruct-v2) · [GGUF](https://huggingface.co/bankiel-nv/Riva-Translate-4B-Instruct-v2-GGUF) |
| **nvidia/magpie_tts_multilingual_357m** (v2607) + **NanoCodec** | Motor opcional Magpie Turbo (rascunho rápido) | GGUF F16 (~542 MiB) + NanoCodec (~75 MiB) · 22,05 kHz | NVIDIA Open Model License | [link](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) |
| **ResembleAI/Chatterbox-Multilingual-pt-br** | Motor opcional Chatterbox pt-BR MIT | T3 500M + S3Gen (~3,2 GB) · 24 kHz | MIT (+ marca d'água PerTh no áudio) | [link](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-br) |

Runtimes nativos C++ usados:
- **[`audio.cpp`](https://github.com/0xShug0/audio.cpp)** (`v0.9.10-preview` Windows x64 CUDA 12.4, Apache 2.0) para OmniVoice, MossFormer2 SR e Parakeet ASR — servidor HTTP persistente (`audiocpp_server`) com lazy load, sessões reutilizadas e `voice_presets`.
- **[`NeMo-Speech.cpp`](https://github.com/NVIDIA/NeMo-Speech.cpp)** (`v0.4.0` Windows CUDA, Apache 2.0) para tradução Riva Translate persistente e Magpie.

---

## Inferência, VRAM, streaming e cancelamento (otimizações medidas)

### 1. Tradutor e voz quentes na GPU, carregados UMA vez por job (zero reload por lote)

Antes usávamos tradução por mini-lotes via CLI descartável, pagando ~5 s de carregamento do modelo a cada 6 frases. Depois de medir o consumo e a velocidade reais, mudamos para:

- Servidor **NMT-only persistente** do NeMo (`nemo-speech serve --nmt-model ...` — sem carregar Magpie TTS, o que economiza ~1 GB de VRAM) com contexto contido `n_ctx=768` e `max_new_tokens=384`.
- Servidor persistente **`audiocpp_server`** para OmniVoice (`lazy_load: true`, `max_loaded_models: 1`).
- Antes do loop do livro, o backend faz **um único pré-aquecimento** de tradução e de síntese (incluindo captura/construção de grafos e carregamento do modelo de voz na VRAM) — assim o **primeiro segmento do livro já roda na velocidade máxima**, não no preço de cold load.
- O loop padrão agora roda em **2 fases com VRAM exclusiva (sem Riva 4B e OmniVoice disputando os mesmos 6 GB)**:
  1. **Fase 1 (tradução):** carrega só o Riva Translate 4B (`nemo-speech`) na GPU e traduz **todos os segmentos EN** de uma vez (~0,7–1,5 s/trecho, sem TTS na VRAM). Salva `text_ptbr` no manifest periodicamente e atualiza o contador `Traduzidos` ao vivo.
  2. **Descarga do NMT:** chama `nmt_runtime.stop()` para encerrar o processo do tradutor e devolver a VRAM antes de carregar a voz (mesmo com `keep_warm` marcado — `keep_warm` vale só para o TTS após o livro terminar).
  3. **Fase 2 (síntese):** carrega o OmniVoice **sozinho na VRAM**, faz um aquecimento único e sintetiza todos os trechos já traduzidos. Frases de clonagem são fatiadas em até **32 palavras** **mesmo com `prosody` em `off`** (o modo `off` só remove respiros/pausas extras na montagem; não sintetiza mais parágrafos de 60–80 palavras num único passo). O manifest e os WAVs de cada segmento são gravados imediatamente para escuta em streaming.

Medido em teste isolado com GPU limpa (8 segmentos EN → PT-BR):
- **Tempo médio de tradução por trecho traduzido: 0,73 s** (zero reloads!).
- **Primeiro trecho pronto para ouvir em 17,8 s** (contando carregar e pré-aquecer os dois modelos do zero) e os próximos trechos ficando prontos a cada **~3,2–4 segundos** — você ouve o trecho 1 enquanto os trechos 2..N ainda estão sendo gerados (`partial_streaming_confirmed: true`).

### 2. Sem "lixo" de VRAM na placa depois de terminar

- O app **não pré-carrega Magpie/NMT na inicialização** — servidor abre usando só VRAM de desktop (~550–600 MiB totais).
- Por padrão (`keep_warm` desmarcado na UI), **ao final de cada job (ou ao cancelar) o tradutor e os pesos do OmniVoice são descarregados automaticamente** — medido em teste: VRAM total voltou para **573 MiB**.
- Para workflows de vários lotes seguidos onde você quer velocidade máxima entre jobs, marque **"Manter modelos quentes na GPU após terminar"** (`keep_warm`) na UI — nesse caso eles ficam prontos para o próximo job. O servidor `audiocpp_server` também recebe `--idle-unload-ms 90000` (descarrega modelos ociosos após 90 s) e há watchdog para o Magpie.

### 3. Controle total de cancelamento (funciona sempre)

Dois níveis, ambos testados E2E:

- **Botão `Cancelar` do job (`POST /api/jobs/{id}/cancel`):** cancelamento cooperativo — seta flag imediata e **mata a árvore de processo da tradução CLI ou do worker Chatterbox** via `taskkill /T /F` (elimina o caso anterior em que um job de 1672 segmentos ficava preso em `Cancelamento solicitado...` dentro de uma única tradução gigante). Em teste mediu **0,82 s–1 s** até status `cancelled` e liberação de VRAM automática para ~625 MiB.
- **Botão mestre `Parar tudo / GPU` no HUD da placa (`POST /api/system/stop-and-free`):** cancela **todos** os jobs ativos (inclusive jobs disparados por scripts externos ou por mim), mata imediatamente todos os processos filhos registrados (`ACTIVE_CHILD_PROCS`) e encerra por árvore os processos dos servidores de modelo — **sem esperar lock de modelo nem rota HTTP de descarga lenta**. Medido durante síntese ativa: **HTTP de resposta em 1,22 s, job `cancelled` e VRAM em 648 MiB 3 s depois**.

### 4. Front-end fluido para livros grandes (milhares de trechos)

- **Isolamento de visualização por sessão (`sessionStorage`):** dar F5 restaura **exatamente o job que estava aberto na sua aba** — nunca anexa automaticamente a um job externo ou de teste que esteja rodando no servidor.
- **Sem remoção/recriação de cartões em polling:** o `renderSegments` usa **um único Map `O(N)`** por atualização (antes fazia `querySelector` por cartão → O(N²) DOM que congelava telas com 1672 trechos!) e só reescreve o `innerHTML` de cartões cuja assinatura mudou. Trechos já prontos nunca são destruídos, e cada um tem seu **player nativo `<audio controls>`** (nunca depende de estado JS para tocar, e tocar um pausa os outros automaticamente).
- **Feedback de vida constante:**
  - Cronômetro de tempo decorrido atualizado localmente **a cada 1 s**;
  - Sub-progresso mostrando `Traduzidos: X/N · Com áudio: Y/N` separadamente;
  - Throughput (`RTFx`) e métrica do último trecho atualizados a partir do primeiro segmento pronto;
  - Mensagem de erro completa visível em vermelho caso um job falhe (nunca mais `0/3` silencioso).

### 5. Nota técnica: Qwen3-TTS, "extrair pt-BR" e aceleração

Testamos também o **Qwen3-TTS 0.6B Base Q8_0** via `audio.cpp` na RTX 2060:
- **Por que não "extrair só o pt-BR" ou congelar os outros pesos:** os pesos do backbone de um LLM/TTS multilíngue são compartilhados entre os idiomas — não existe uma fatia isolada de pesos `pt` que possa ser recortada. E **congelar pesos** (`requires_grad=False`) só economiza memória de gradientes/estado do otimizador em **treino**, não reduz VRAM de pesos nem FLOPs no forward de inferência.
- O que de fato acelera Qwen3-TTS: tokenizer a **12 Hz** (~12,5 frames/s de áudio — 90 tokens/s equivalem a ~7× RT se sustentados), versão 0,6B, Q8_0 e preset `cuda_perf`. Nos nossos testes em C++ (`audio.cpp`) na Turing sm_75, o Qwen3-TTS 0,6B Q8 ficou entre **~1,4× e ~2,3× tempo real** (e o GGUF alvo precisou de seed/limites controlados para não gerar longo demais com temperatura 0,9), enquanto o **OmniVoice a 16 passos** entregou **~7× tempo real** com WER **0,0%**. Por isso escolhemos OmniVoice como motor fluido principal. Para pesquisa própria, o modelo suporta **VoiceDesign** (24 kHz) ou clone Base em Python (`qwen-tts`), num ambiente separado porque `qwen-tts` exige `transformers==4.57.3` (conflita com o `4.46.3` do Chatterbox).

---

## Benchmarks medidos na RTX 2060 (6 GB, i5-10400)

### Aceleração do T3 do Chatterbox (CUDA Graph + StaticCache em `app/t3_fast.py`)

| Variante | T3 tok/s | RTFx total | Pico VRAM alocada | Equivalência com baseline fp32 |
|---|---:|---:|---:|---|
| Baseline original (fp32) | ~18,5 | ~0,65× | 3,79 GiB | 100% (referência) |
| Autocast fp16 com pesos fp32 (**evitar em 6 GB**) | 18,5 → **~1,2** (paginação WDDM) | 0,07× (175 s para 12,4 s áudio) | **4,84 GiB** | degradada por swap RAM↔GPU |
| **CUDA Graph T3 fp32** | **38,3–39,5** | ~1,19× | ~4,3 GiB | **100% tokens iguais · KL 0,0 nats** |
| **CUDA Graph T3 fp16 pesos** (sampler e S3Gen fp32) | **~72–79** | **~1,87–1,92×** | **~2,95 GiB** | **KL 1,1e-5 nats · top-1 99,68%** |

### Motores e perfis E2E (servidor real FastAPI)

| Teste E2E real (GPU limpa, isolado) | Resultado medido |
|---|---|
| **OmniVoice 16 passos + flash attention (clone BR com transcrição verdadeira, segmento de 90 palavras)** | **37,52 s de áudio em 5,39 s de sessão → 6,96× tempo real** · pico de sistema ~2,65 GB · **WER = 0,0%** no ASR Parakeet |
| OmniVoice 32 passos + flash attention (mesmo trecho) | 3,73× RT · WER 1,1% |
| Qwen3-TTS 0.6B Q8 (`cuda_perf`, ref alinhada) | 2,29× RT · WER 2,2% |
| **Pipeline quente completo (tradução Riva + OmniVoice + prosódia sutil + masterização, 8 segmentos EN)** | Primeiro áudio em **17,8 s** · tradução quente média **0,73 s/trecho** · TTS efetivo **4,38× RT** · áudio mestre **44100 Hz** · **3 respiros sutis** · VRAM após descarga **573 MiB** |
| **Streaming progressivo E2E (`scripts/run_streaming_e2e.py`)** | `partial_streaming_confirmed: true` (trechos disponíveis para ouvir enquanto job ainda roda), 8 atualizações de progresso, pico do master **0,8775** (teto 0,89 respeitado) |
| **Perfis por preset nomeado `sofia_natural` + prosódia sutil + SR → 44,1 kHz** | Concluído · WER do trecho **0,0%** · **3 respiros adicionados** · mestre 103,52 s em 44100 Hz |
| **Perfil customizado criado por upload (Parakeet ASR) → 48 kHz** | Concluído em 48000 Hz · 2 respiros sutis · perfil excluído depois via API |
| **Perfis Voice Design (`helena_jovem`, `dona_lucia_calma`, `voz_sussurro`) e `auto_voice`** | Todos concluídos (`audio_s` ~26,4–27,5 s por frase de teste, `rtfx` ~4,2–4,7×, `ref_transcript_used` vazio confirmando que nenhuma referência de clone foi injetada) |
| **Instrução inválida (`'clear voice'`)** | Rejeitada imediatamente com **HTTP 400** e lista de atributos válidos (sem criar job quebrado) |
| **Cancelamento normal vs Botão `Parar tudo / GPU`** | Cancel normal → `cancelled` + VRAM 625 MiB. `Parar tudo / GPU` durante síntese ativa com `keep_warm=true` → resposta HTTP em **1,22 s**, status `cancelled`, **VRAM em 648 MiB** 3 s depois |
| **Teste real EPUB comercial EN (livro inteiro de capítulos, motor Magpie — referência de escala)** | Capítulo de 92 segmentos (~5.700 palavras) → **2.680 s (44 min 40 s)** de áudio traduzido e gerado em 477,8 s (**8,73× RT na síntese**). WAV salvo localmente para o usuário, nunca publicado. |

---

## Bootstrap e como rodar

### Pré-requisitos

- **Windows 10/11 (64-bit)** e **driver NVIDIA atualizado** (`nvidia-smi` acessível).
- **GPU NVIDIA com ~6 GB de VRAM ou mais** (testado em RTX 2060 6 GB Turing sm_75 — o caminho CUDA funciona sem kernels fundidos exclusivos de sm_80+). Com o pipeline em 2 fases, NMT e TTS não dividem VRAM simultaneamente (~3–4 GB de pico de cada vez); ainda assim feche apps pesados de GPU e use `keep_warm` desmarcado para voltar a ~0,6 GB de VRAM ao terminar.
- **~15 GB livres em disco** para runtimes, pesos e `.venv`; **16 GB de RAM** recomendados.
- Não requer `sudo` nem administração, nem Docker.

### Script automático (recomendado)

No PowerShell, dentro da pasta clonada do repositório:

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
.\bootstrap.ps1
.\start.ps1
```

O `bootstrap.ps1` é idempotente e faz:

1. Baixa `uv` localmente (`runtime/uv-bin`) se não houver no `PATH`.
2. Baixa o **NeMo-Speech.cpp v0.4.0 Windows CUDA** e **confere SHA-256** antes de extrair (usado para Riva Translate e Magpie).
3. Executa `nemo-speech pull magpie` (pesos verificados por tamanho/SHA-256).
4. Baixa o GGUF Q4_K_M do **Riva Translate 4B v2** para `models/`.
5. Baixa o **`audio.cpp` v0.9.10-preview Windows CUDA 12.4** (pacotes `bin` e `cudart`), **verificando SHA-256 publicados no GitHub Release** (`cc7571...` e `435e6c...`), e extrai em `runtime/audio-cpp/app`.
6. Baixa os GGUFs do **OmniVoice Q8_0**, **MossFormer2 SR 48K F16** e **Parakeet TDT 0.6B v3 Q8_0** em `models/omnivoice`, `models/mossformer-sr` e `models/asr`.
7. Baixa os pesos do **Chatterbox pt-BR** (pule com `.\bootstrap.ps1 -SkipChatterbox` se não pretende usar esse motor — economiza ~3,3 GB; as referências femininas de clonagem padrão do OmniVoice já vêm commitadas em `refs/`).
8. Cria `.venv` (Python 3.12 via `uv`), instala `torch==2.8.0` / `torchaudio==2.8.0` (`cu128`) e `requirements.txt`.
9. Gera `samples/sample_book_en.pdf`.

Por padrão `start.ps1` abre o navegador em **`http://127.0.0.1:8000`**. Opções: `.\start.ps1 -Port 8080 -NoBrowser`.

Variáveis de ambiente úteis:

| Variável | Função (padrão) |
|---|---|
| `OPENAUDIOBOOK_KEEP_WARM` | `"1"` mantém modelos quentes após jobs (equivale a marcar `keep_warm`) |
| `OPENAUDIOBOOK_IDLE_UNLOAD_S` | Segundos de inatividade antes do watchdog descarregar Magpie/NMT (padrão `120`) |
| `AUDIOCPP_IDLE_UNLOAD_MS` | Inatividade em ms para o servidor `audiocpp_server` descarregar pesos residentes (padrão `90000`) |
| `NMT_SERVER_PORT` / `AUDIOCPP_SERVER_PORT` / `NEMO_SERVE_PORT` | Portas dos servidores persistentes (`8766` / `8770` / `8765`) |
| `NEMO_SPEECH_EXE` / `AUDIOCPP_SERVER_EXE` / `AUDIOCPP_CLI_EXE` | Caminhos customizados dos binários |

---

## Uso pela interface e API REST

1. Solte **PDF, EPUB, MD ou TXT** (ou clique **"Testar PDF de exemplo"**) e escolha opcionalmente páginas (PDF) ou seções (EPUB).
2. Escolha o motor (**OmniVoice Fluido** já vem selecionado).
3. Escolha o **perfil de voz** no dropdown (clonagem brasileira, seus perfis customizados, Voice Design ou auto voice) e ajuste o **Respiros e pausas** (Sutil por padrão), passos, **Frequência de saída (44,1 kHz ou 48 kHz)** e SR neural.
4. Deixe **Automático** para traduzir só trechos em inglês. Ajuste `keep_warm` conforme prefira VRAM livre ao final ou modelos quentes para o próximo lote.
5. Clique em **INICIAR SÍNTESE NEURAL**: os cartões aparecem desde o primeiro segundo, os trechos vão ficando com **player próprio** assim que ficam prontos, e você acompanha timer de 1 s, traduzidos/com áudio, RTFx e VRAM ao vivo.
6. Para parar: **Cancelar** (cancela o job atual suavemente e rápido) ou **`Parar tudo / GPU`** no canto superior direito (cancela tudo e encerra modelos na hora, independente de `keep_warm`). O botão **Liberar VRAM** descarrega servidores quando estão ociosos.

### Endpoints HTTP

| Método e rota | Descrição |
|---|---|
| `GET /` | Frontend futurista estático (100% offline, sem CDNs) |
| `GET /api/system` | GPU (VRAM, uso %, °C) e status do servidor Magpie |
| `POST /api/system/free-vram` | Descarrega servidores quando ociosos (409 se houver job rodando) |
| `POST /api/system/stop-and-free` | **Emergência:** cancela todos os jobs e encerra processos de modelo imediatamente para liberar a VRAM |
| `POST /api/jobs/cancel_all` | Sinaliza cancelamento em todos os jobs ativos |
| `GET /api/voice-profiles` | Lista perfis (`profiles`) e grupos de tokens de `instruct` válidos (`instruct_groups`) |
| `POST /api/voice-profiles` | Cria perfil de clonagem personalizado (`name` + arquivo `audio`, transcrito via Parakeet ASR; retorna 201) |
| `DELETE /api/voice-profiles/{id}` | Remove um perfil personalizado (perfis built-in não são removíveis) |
| `POST /api/jobs` | `multipart/form-data`: `file`, `engine` (`omnivoice`/`chatterbox`/`magpie`), `profile_id`, `prosody_mode` (`off`/`subtle`/`moderado`), `sample_rate` (≥44100), `num_steps` (16/32), `use_sr` (bool), `keep_warm` (bool), `instruct` (opcional p/ design), `lang_mode` (`auto`/`en`/`pt`), `start_page`, `end_page`, `skip_front_matter` (bool, default `true`), `speech_speed` (float `0.7`–`1.5`, default `1.0`; parâmetro nativo `speed` do OmniVoice: `>1` fala mais rápido, `<1` mais lento), `compress_flac` (bool, default `false`), `compress_m4a` (bool, default `false`), `compress_bitrate` (str `48k`/`64k`/`80k`/`96k`/`128k`, default `96k`), `voice` (Magpie), `ref_audio` (inline p/ Chatterbox) |
| `GET /api/jobs` / `GET /api/jobs/{id}` | Lista / detalhe do job (inclui `progress.translated`, `progress.done`, `started_ts`, `stats.breaths_added`, `stats.effective_rtfx`) |
| `POST /api/jobs/{id}/cancel` | Cancela job específico |
| `GET /api/jobs/{id}/download` | Baixa `audiobook.wav` completo masterizado |
| `GET /api/jobs/{id}/segments/{idx}.wav` | Baixa áudio de um segmento |
| `GET /api/sample` | Baixa o PDF de exemplo |

---


### Vozes públicas pt-BR já baixadas (Clonagem fixa)

Além de `Sofia Natural` e `Sofia Narradora`, o perfil padrão inclui duas referências femininas brasileiras públicas de alta qualidade, **já baixadas e versionadas em `refs/`** (licença **CC BY 4.0**, fontes e créditos detalhados em [`refs/VOICE_SOURCES.md`](refs/VOICE_SOURCES.md)):

- **Clara Livros (audiolivro BR)** — narradora real de fábulas/prosa em LibriVox (dataset MLS `facebook/multilingual_librispeech`, `speaker_id=9958`). Transcrita pelo Parakeet ASR, SNR ~47 dB; ritmo de narração de livro calmo e constante.
- **Lúcia Clara (jovem BR)** — voz feminina jovem do Google FLEURS `pt_br` (`CC BY 4.0`), 0% de divergência no Parakeet ASR, pitch claro (~226 Hz).

### Congelar Voice Design em um perfil de Clonagem fixa

Voice Design (`--instruct`) sorteia um timbre novo a cada chamada, o que causa troca de voz entre trechos. Para usar a **mesma voz sintética o livro inteiro**, o painel de perfis tem o botão **"Congelar em Clone fixo"**:

1. Escolha qualquer perfil de Voice Design (ou monte o `instruct` clicando nas tags).
2. Clique em **Congelar em Clone fixo** (ou ajuste o nome antes).
3. O backend sintetiza um texto-âncora em pt-BR com `num_inference_steps=32` (`POST /api/voice-profiles/freeze-design`), transcreve a frase falada com **Parakeet ASR** (alinhamento exato `voice_ref + reference_text`) e salva um perfil customizado de `kind="clone"`, já selecionado na UI, com amostra tocando automaticamente.
4. Como perfil customizado usa `voice_ref` inline, funciona sem precisar reiniciar o `audiocpp_server`. O perfil congelado pode ser excluído pela lixeira/botão Excluir meu perfil.

### Otimizações de inferência medidas na RTX 2060 6 GB (sessão f16 + SR 16 s)

Testes controlados na mesma GPU (12–16 frases reais do livro, 32 passos, `speed=1,18`, modelo quente, sem NMT na VRAM):

- **Batch nativo `/v1/tasks/batch`:** testado com `B=1` (sequencial), `B=4` e `B=8`. Na Turing (limitada por compute) deu apenas **1,02×–1,05×** de ganho (3,23× RT seq vs 3,29× RT batch 4 e 3,41× RT batch 8) — não foi adotado para manter o código simples.
- **CUDA Graphs na sm_75:** log do `ggml-cuda` mostra `disabling CUDA graphs due to GPU architecture` (limite da arquitetura Turing no ggml).
- **Gerador + tokenizer de áudio em FP16 (`session_options`):** `omnivoice.generator_weight_type="f16"` + `omnivoice.audio_tokenizer_weight_type="f16"` (com `omnivoice.perf_mode="flash_attention"` e `threads=8`) subiu o TTS a 32 passos de **3,23× RT → 3,70–3,72× RT (+~15%)**, com pico de VRAM praticamente igual (**~2,64 GB**) e **WER Parakeet menor** (1,3% vs 4,6% em amostra de 4 frases). Pesos Q8_0 em disco são convertidos para FP16 em VRAM, aproveitando os Tensor Cores FP16 da Turing.
- **SR MossFormer2 com janela interna de 16 s:** `options.audio_chunk_duration_sec = 16` (em vez do default de 4 s para arquivos >20 s) subiu o SR quente medido em 88,4 s de áudio de **5,35× RT → 6,01× RT (+~12%)**. Combinado com o SR externo em blocos de 4 min com crossfade e fallback para `soxr`, fica mais rápido e resistente a timeout. O ETA do frontend usa `5,8× RT` para a fase de SR e `3,7× RT` (32 passos) / `5,8× RT` (16 passos) como pré-estimativa antes dos primeiros áudios.
- **Link direto para job (`/?job=<job_id>`):** abre o frontend já seguindo o job informado (prioridade sobre o `sessionStorage`).

### Retomada por checkpoint e A/B PyTorch vs C++ nativo

- **Retomada de job (`POST /api/jobs/{job_id}/resume` e botão "▶ Continuar de onde parou" na UI):** preserva **exatamente o mesmo perfil/config do job original** (`profile_id`, `num_steps`, `speech_speed`, `sample_rate`, `use_sr`, `prosody_mode`, seed/cfg inalterados — o job é recarregado do próprio manifest). Pula segmentos com status `done` **e** arquivos WAV presentes em disco (`segments/` e `native24/`), mantém textos `text_ptbr` já traduzidos e **ignora a Fase 1 inteira** quando todos os segmentos já possuem texto traduzido (NMT nem é carregado). Mantém `synth_wall_s` acumulado para não inflar o RTFx global. Bloqueia retomada duplicada do mesmo job via conjunto `_active_job_ids` de threads vivas. Verificado em produção no job real `20261230_045025_418b27` (retomou de 129 prontos direto para síntese sem re-traduzir) e por testes unitários (`tests/test_resume.py`).
- **A/B PyTorch 2.8 (`transformers` 5.x) vs C++ `audio.cpp` na RTX 2060 (sm_75), 32 passos, `speed=1,18`, mesmo `Clara Livros` (16 frases reais do livro):**
  - Premissas do ambiente respeitadas: Turing tem Tensor Cores **FP16**, sem BF16 nativo nem Tensor Cores FP8. Sem MSVC `cl.exe`, sem `nvcc` e sem `triton` no ambiente principal (Logo `torch.compile`/Inductor e `cpp_extension` não são viáveis sem toolchain). No `transformers` 5.27 precisei passar **`use_kernels=False`** para não importar `liger-kernels`/`triton`. Testei **CUDA Graph manual do PyTorch** (`torch.cuda.CUDAGraph` em side-stream com warmups, mesma técnica validada em `t3_fast.py`, que funciona sem compilador C++) capturando o `forward` completo do Qwen3 por bucket de comprimento (código reproduzível em `scripts/pt_omni_graph_runner.py` e `scripts/bench_pt_omni_ab.py`), com decode/post-process originais.
  - Resultados medidos em GPU exclusiva:

  | Backend / forma | Throughput (16 frases, áudio ~123 s) | Pico de VRAM |
  |---|---|---|
  | C++ `audio.cpp` Q8_0 + sessão `f16` (produção) | **~3,72–3,82× RT** | ~2,6 GB |
  | PyTorch 2.8 FP16 eager (`B=1`) | 2,38–2,46× RT | ~4,78 GB |
  | PyTorch 2.8 FP16 + CUDA Graph manual (`B=1`, buckets quentes) | 2,41–2,52× RT | ~4,0–4,9 GB |
  | PyTorch 2.8 FP16 + CUDA Graph (`B=2` / `B=4`) | 2,43× / 2,29× RT (buckets quentes) | ~4,45 / ~5,68 GB |

  Conclusão A/B: **o C++ nativo vence o PyTorch eager e o CUDA Graph manual por ~50% em throughput e usa metade da VRAM**, mantendo o modelo TTS em C++ (o que justificou "testar PyTorch mas só trocar se C++ for blazing-fast": C++ já era mais rápido). Também testamos `max_words` 32/48/64 no C++ (todos ~3,71–3,73× RT) e inspecionamos `generator.cpp` (`rows = 2 * batch_capacity` — CFG incondicional fixa no grafo, então alterar `guidance_scale` não reduz custo de passada).

### Throughput 16 vs 32 passos e ETA na tela (RTX 2060 6 GB)

Medições **limpas, com GPU exclusiva e modelo já quente** (A/B intercalado de 3 repetições por ponto, frases de 16 e 30 palavras, mesma referência `Clara Livros`):

- **16 passos:** ~**5,0–6,5× RT** de TTS puro (1,05 s TTS para 5,2 s de áudio; 1,63 s TTS para ~10,6 s de áudio).
- **32 passos:** ~**2,7–3,7× RT** de TTS puro (1,91 s TTS para 5,2 s de áudio; 2,98 s TTS para ~11,1 s de áudio) — custo de tempo **1,82–1,83×** o de 16 passos (o esperado de dobrar os passos de difusão quando não há paginação de VRAM).
- **Por que 32 passos parecia cair a ~0,85–1,1× RT antes:** (1) o job original intercalava tradução NMT + TTS na mesma placa chegando a **5,55–5,89 GB de VRAM** e paginando no Windows; (2) com `prosody` em `off` não fatiava frases, enviando blocos de 58–78 palavras de uma vez; (3) uma medição A/B feita logo após fim de job com `keep_warm=false` incluiu o **tempo de reload dos pesos** na primeira chamada de 32 passos.
- **Pipeline em 2 fases (atual):** tradução Riva NMT sozinha na VRAM mediu **~0,50–0,58 s/trecho** (8 segmentos de ~30–40 palavras em 3,97 s; API `/v1/translations` aceita lista, mas o `nemo-speech` processa em slot interno sequencial — medido `0,50 s/trecho` tanto sequencial quanto por lista ou 4–8 threads paralelas). NMT é totalmente descarregado antes da Fase 2 (`nemo-speech` = 0 processos, VRAM na Fase 2 caiu de 5,55 GB para **~2,45 GB**).
- **Master final em streaming (sem estouro de RAM):** após a síntese, o master 24 kHz (`master_native24.wav`) é reamostrado para `audiobook_no_sr.wav` (44,1/48 kHz via `soxr` VHQ) **janela a janela com RAM constante** (`resample_wav_file` em `app/mastering.py`) — livros de 10+ horas não carregam mais bilhões de amostras `float32` na RAM (o que causava `bad allocation` / `std::bad_alloc` em PCs com 16 GB de RAM na montagem final).
- **SR neural (`use_sr`, MossFormer2 SR):** aplicado **só no master único final**; os WAVs de trecho ouvidos na UI já saem a 44,1/48 kHz via `soxr` VHQ sem SR. O SR roda em **blocos de 2 min com overlap de 1 s e crossfade equal-power** (`stitch_sr_wav_file` em `app/mastering.py`), com **checkpoint por bloco em disco** (`sr_stream_work/blocks/block_XXXXX.wav`) — **somente blocos que receberam SR neural de verdade entram no checkpoint** (fallbacks `soxr` nunca são cacheados como SR), retries por bloco, e `audiobook_no_sr.wav` sempre disponível separadamente. Para re-finalizar ou recuperar o master de um job já sintetizado sem re-gerar os trechos:
  ```powershell
  .venv\Scripts\python.exe scripts/finalize_master.py --job-id <JOB_ID> --compress-flac --compress-m4a
  ```
  O script pula blocos de SR que já estão salvos em `sr_stream_work/blocks/` e recomputa apenas os faltantes.

### Compactação para download (`compress_flac` e `compress_m4a`)

- Flags opcionais na UI (seção **Compactação para download**), na API (`POST /api/jobs` multipart) e na CLI (`scripts/finalize_master.py --compress-flac --compress-m4a`).
- **`compress_flac`** → gera `audiobook.flac` (e `audiobook_no_sr.flac` quando há SR): **FLAC 100% lossless, bit a bit idêntico ao WAV**, tipicamente **~45–55% do tamanho** em voz narrada.
- **`compress_m4a`** → gera `audiobook.m4a` (e `audiobook_no_sr.m4a`): **AAC-LC a 96 kbps mono** (configurável via `compress_bitrate`: `48k`/`64k`/`80k`/`96k`/`128k`), o padrão perceptual de audiobooks comerciais — **~12% do tamanho do WAV** (~440 MB para 10 horas de áudio), indistinguível do WAV na fala para escuta comum.
- Usa `ffmpeg` via pacote leve `imageio-ffmpeg` (ou `ffmpeg` do `PATH` como fallback), com escrita atômica (`.part` → renomeação), `-threads 2` e prioridade abaixo do normal no Windows para não roubar CPU dos processos que alimentam a GPU. Se a compressão falhar, o WAV do job continua intacto e `completed`.
- Downloads disponíveis são listados automaticamente na UI (barra **⬇ Downloads prontos** acima dos trechos, que só re-renderiza quando a lista muda) e servidos por `GET /api/jobs/{job_id}/download?variant=master|no_sr&fmt=wav|flac|m4a` (com suporte a HTTP Range).
- **ETA ao vivo (frontend):** cartão verde **ETA (restante)** (`#m-eta`) + **`Fim previsto HH:MM`** no contador de tempo, atualizados a cada 1 s considerando a fase atual (tradução vs síntese) e o SR final (~4,6× RT quando `use_sr` está ligado).

### Pronúncia, tonicidade e ritmo (achados medidos)

- O código oficial do OmniVoice (`language_map.inc` do `audio.cpp`) usa apenas o código ISO `"pt"` (`{"pt", "Portuguese"}` — não existe `"pt-br"`); o app envia `language="pt"`.
- Esticamentos como `"apagará"` virando `"apagaraaaa"` vêm da **estimativa de orçamento de frames de áudio** do modelo: com referência muito coloquial (hesitações) e frases muito longas com múltiplas orações, a duração estimada fica acima da fala real e o modelo preenche o excesso alongando vogais ou inserindo palavras. Mitigações aplicadas:
  - Fatias internas de síntese para perfis de clonagem reduzidas de **48 para 32 palavras máximas** por chamada (`split_into_phrases`), mantendo a reunião com pausas naturais (`prosody.py`).
  - Referências de **narradoras de audiolivro** (ritmo estável) disponíveis de forma nativa, mais indicadas para prosa literária do que a referência coloquial.
- O parâmetro nativo `speed` do OmniVoice (`options.speed`) controla o ritmo (`>1` mais rápido, `<1` mais lento). Na caixa de amostra do perfil, os chips rápidos `0,85×` `0,95×` `1,00×` `1,08×` `1,18×` geram/tocam a **mesma amostra com a mesma seed** em cada ritmo para comparação A/B direta. Em perfis de Voice Design, a amostra usa as **tags `instruct` atualmente editadas** na caixa de texto (`instruct_override`).

### Amostra de perfil e velocidade da fala

- **Ouvir amostra do perfil (UI):** botão no painel de perfis de voz gera uma frase nova narrada em pt-BR com exatamente o timbre/referência daquele perfil (`POST /api/voice-profiles/{id}/preview?speed=...`), com cache em `data/previews/` para tocar instantaneamente nas próximas vezes, botão `↻` para gerar nova amostra, link para ouvir o **áudio de referência original** e proteção de GPU (retorna HTTP 409 enquanto houver job de livro rodando).
- **Velocidade da fala falada (`speech_speed`):** o OmniVoice aceita `speed` nativamente no request (`options.speed`): valores `> 1.0` geram áudio mais curto (fala mais rápida) e `< 1.0` mais lento (fonte: `docs/generation-parameters.md` do `k2-fsa/OmniVoice` e `model_specs/omnivoice.json` do `audio.cpp`). É seleção de ritmo na UI (`0,85×` a `1,18×`), enviado tanto na amostra quanto em todos os trechos do livro.
- **Ritmo medido (palavras/min):** o modelo não retorna um número de WPM pronto; o app mede `palavras / duração do TTS` de cada trecho (`wpm` no segmento) e exibe a média no HUD (`Ritmo (X.XX×)` em `ppm`) e o valor individual em cada cartão de trecho.

## Testes e benchmark reproduzível

```powershell
# Testes unitários (15 testes: idioma, markdown, prosódia sutil, perfis e masterização):
.venv\Scripts\python.exe -m unittest discover -s tests -v

# Benchmark quente do Magpie (quando usar motor Magpie):
.venv\Scripts\python.exe scripts\benchmark.py

# E2E contra servidor rodando (aponte OPENAUDIOBOOK_TEST_URL):
$env:OPENAUDIOBOOK_TEST_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe scripts\run_streaming_e2e.py
.venv\Scripts\python.exe scripts\run_profiles_e2e.py
```

---

## Licenças e privacidade

- **Código deste repositório:** [MIT](LICENSE).
- **Código vendorizado Chatterbox (`vendor/cb/`):** MIT, Copyright (c) Resemble AI — licença em `vendor/cb/LICENSE-chatterbox.txt`.
- **Pesos e modelos (baixados pelo `bootstrap.ps1`, nunca commitados):**
  - **OmniVoice (`k2-fsa/OmniVoice`):** código Apache 2.0, **pesos sob licença CC-BY-NC** (NonCommercial, devido a restrições de dados de treino como Emilia). Use para fins pessoais, educacionais e de pesquisa/teste, **não comerciais**.
  - **MossFormer2 SR 48K:** licença Apache 2.0 (arquivo LICENSE do pacote `MossFormer2-GGUF`).
  - **Parakeet-TDT 0.6B v3:** licença **CC BY 4.0**.
  - **Riva Translate 4B Instruct v2, MagpieTTS, NanoCodec:** **NVIDIA Open Model License** (o Magpie card declara "ready for commercial use" — respeite os termos da licença NVIDIA).
  - **Chatterbox e Chatterbox Multilingual pt-BR:** **MIT** (áudios contêm marca d'água perceptiva PerTh da Resemble AI).
  - **Runtimes:** `NeMo-Speech.cpp` Apache 2.0 (ver `share/licenses` no pacote) e `audio.cpp` Apache 2.0 (Copyright ShugoAI LLC).
- **Privacidade:** arquivos enviados, perfis de voz customizados, transcrições e áudios gerados ficam exclusivamente na sua máquina em `data/` (ignorado pelo Git). Nenhum texto, EPUB ou áudio de livro fornecido para teste foi commitado neste repositório. Respeite direitos autorais dos livros convertidos e use clonagem de voz apenas com áudios próprios ou consentimento do falante.
