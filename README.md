# OpenAudioBook

**Converta livros (PDF, EPUB, Markdown ou TXT) em audiobooks locais em voz feminina brasileira (pt-BR), com tradução automática EN → pt-BR quando necessário, rodando 100% na sua GPU NVIDIA.**

> Local-only, zero cloud, zero Docker. Testado de ponta a ponta numa **NVIDIA GeForce RTX 2060 (6 GB VRAM, Turing sm_75)** com Windows 11.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-00f5ff?logo=python&logoColor=black)](#bootstrap)
[![CUDA](https://img.shields.io/badge/CUDA-Native%20C%2B%2B%20%2B%20PyTorch-76b900?logo=nvidia&logoColor=black)](#modelos-usados)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)

---

## Sumário

- [Por que EPUB e PDF → Markdown?](#por-que-epub-e-pdf--markdown)
- [Arquitetura e fluxo](#arquitetura-e-fluxo)
- [Modelos usados](#modelos-usados)
- [Inferência rápida e sem CPU↔GPU swapping (otimizações NVIDIA)](#inferência-rápida-e-sem-cpugpu-swapping-otimizações-nvidia)
- [Benchmarks medidos na RTX 2060](#benchmarks-medidos-na-rtx-2060)
- [Bootstrap e como rodar](#bootstrap-e-como-rodar)
- [Uso pela interface e API REST](#uso-pela-interface-e-api-rest)
- [Testes e benchmark reproduzível](#testes-e-benchmark-reproduzível)
- [Limitações conhecidas, licenças e privacidade](#limitações-conhecidas-licenças-e-privacidade)

---

## Por que EPUB e PDF → Markdown?

Se você também tiver o livro em **EPUB**, **EPUB é o melhor formato de origem**. O EPUB guarda estrutura semântica (capítulos, títulos, parágrafos) sem cabeçalhos/rodapés repetidos, número de página a cada linha ou hifenização de quebra de linha.

Para livros em **PDF**, extração simples de texto (`get_text`) mistura colunas, cabeçalhos e junta o título do capítulo grudado na primeira frase do parágrafo (ruim para entonação do TTS). Por isso o OpenAudioBook converte **PDF → Markdown com layout awareness (`pymupdf4llm`)**:

- Títulos viram `# Capítulo ...` e são detectados separadamente do corpo.
- Marcas de formatação (`**negrito**`, links, imagens, itens de sumário) são limpas antes de traduzir/narrar.
- Cada título de capítulo vira um **segmento próprio** com ponto final e uma **pausa maior (0,65 s)** no áudio final — ele é traduzido e narrado como título de capítulo deve ser, sem virar `#` falado nem colar na frase seguinte.
- Parágrafos são reunidos em trechos alinhados por frase (~80 palavras alvo, máximo ~105 palavras / 480 caracteres), preservando `.` `?` `!` e vírgulas — pontuação é o que dá ritmo e prosódia à síntese vocal.

### Tratamento especial para EPUBs comerciais

Testamos também um EPUB comercial real (Penguin) para validar o leitor. O carregador EPUB do projeto:

- Lê os itens do `spine` na ordem do livro (`ebooklib`) e limpa HTML com `BeautifulSoup`/`lxml`.
- Reconhece capítulos por tags `h1`–`h4` **ou** por classes típicas de editora (`...Chapter-Title`, `ChapterTitle`, etc.), não apenas `<h1>`.
- **Une drop caps** corretamente (`<span>O</span>n a hillside` vira `"On a hillside"`, e não `"O n a hillside"`, usando `get_text()` sem separador entre spans inline).
- **Pula sumário (`TOC`), índice remissivo (`Index`), bibliografia (`Biblio`) e navegação** — você não quer ouvir 750 linhas de índice no audiobook.
- Permite escolher **intervalo de seções** (ex.: seções 4 a 6) para testar ou gerar capítulos específicos sem converter o livro inteiro de uma vez.

---

## Arquitetura e fluxo

```mermaid
flowchart LR
    A["PDF / EPUB / MD / TXT"] --> B{"PDF?"}
    B -- sim --> C["pymupdf4llm<br/>PDF → Markdown por página"]
    B -- não --> D["Parser EPUB / MD / TXT<br/>limpeza HTML/MD e capítulos"]
    C --> E["Segmentos alinhados por frase<br/>+ títulos de capítulo separados"]
    D --> E
    E --> F{"Detector de idioma<br/>por trecho"}
    F -- EN / precisa traduzir --> G["NVIDIA Riva-Translate-4B-v2<br/>GGUF Q4_K_M · en → pt-BR"]
    F -- já em pt-BR --> H["Texto pt-BR direto"]
    G --> I{"Motor TTS"}
    H --> I
    I -- Magpie Turbo --> J["NeMo-Speech.cpp serve<br/>C++ CUDA · Magpie 357M + NanoCodec<br/>Vozes femininas Sofia / Aria"]
    I -- Chatterbox Express --> K["Subprocesso isolado<br/>Chatterbox pt-BR · CUDA Graph T3<br/>Clonagem de voz feminina"]
    J --> L["WAV por trecho + WAV mestre<br/>pausas inteligentes por capítulo"]
    K --> L
    L --> M["Frontend futurista<br/>player Web Audio + espectro + HUD GPU"]
```

### Por que dois motores de voz?

| Motor | Quando usar | Características |
|---|---|---|
| **Magpie Turbo** *(padrão)* | Livros inteiros, velocidade máxima | Runtime oficial NVIDIA em C++ (`NeMo-Speech.cpp`) com CUDA Graphs e servidor HTTP persistente. Gera **muito mais rápido que tempo real** na RTX 2060. Vozes femininas: **Sofia** (índice `4`) e **Aria** (índice `0`). |
| **Chatterbox Express** | Máxima entonação coloquial e clonagem de voz | Fine-tune **dedicado exclusivamente a pt-BR** (V3 Single Language Pack). Aceita áudio de referência de uma voz feminina real (padrão: `refs/pt_br_f2.wav` do demo oficial) e slider de expressão (`exaggeration`). Acelerado pelo nosso **CUDA Graph T3** (`app/t3_fast.py`). |

> **Detalhe importante sobre nomes de vozes no Magpie v2607:** o GGUF publicado contém metadados antigos de `speaker_names` da versão v2602. Se pedirmos `--voice Sofia`, ele mapeia para o índice `1` (que no v2607 é uma voz masculina, Jason!). O OpenAudioBook mapeia os nomes femininos explicitamente para os índices numéricos corretos do v2607: **`4` = Sofia (feminina)** e **`0` = Aria (feminina)** — verificado em log de runtime (`speaker=4` / `speaker=0`).

---

## Modelos usados

| Modelo | Função | Peso / formato | Licença | Link Hugging Face |
|---|---|---|---|---|
| **nvidia/magpie_tts_multilingual_357m** (v2607) | TTS multilíngue com suporte nativo `pt-BR` (treinado também com corpus brasileiros `pt-br_char` e TTS-Portuguese Corpus) | 357M–364M params · GGUF F16 (~542 MiB) + NanoCodec (~75 MiB) · saída PCM16 22,05 kHz | NVIDIA Open Model License | [link](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) |
| **nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps** | Decodificador neural de tokens de áudio (vocoder NanoCodec) | GGUF F16 | NVIDIA Open Model License | [link](https://huggingface.co/nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps) |
| **nvidia/Riva-Translate-4B-Instruct-v2** | Tradução neural local EN → pt-BR (tag `en-pt-br`; FLORES-101 En→pt-BR reportado: COMET 0,91, XCOMET 0,96) | GGUF **Q4_K_M** (~2,63 GB — cabe na VRAM junto com Magpie) | NVIDIA Open Model License | [link](https://huggingface.co/nvidia/Riva-Translate-4B-Instruct-v2) · [GGUF Q4_K_M](https://huggingface.co/bankiel-nv/Riva-Translate-4B-Instruct-v2-GGUF) |
| **ResembleAI/Chatterbox-Multilingual-pt-br** | Fine-tune single-language pt-BR do Chatterbox V3 para entonação expressiva e clonagem | T3 500M (~2,14 GB safetensors) + S3Gen (~1,06 GB) + VoiceEncoder | MIT (áudio com marca d'água PerTh embutida) | [link](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-br) |
| **PyTorch 2.8.0 + cu128** | Execução do Chatterbox (somente quando o motor Chatterbox é escolhido) | Tensor Cores FP16 no T3 + sampler/S3Gen em FP32 | BSD-style | wheels oficiais `cu128` |

O pacote de inferência em C++ usado para Magpie, NanoCodec e Riva Translate é o **[NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp)** (`v0.4.0`, build oficial `windows-x86_64-cuda`), que já embute `llama.cpp` e `ggml-cuda` e baixa pesos verificados por SHA-256.

---

## Inferência rápida e sem CPU↔GPU swapping (otimizações NVIDIA)

A plataforma de referência tem **6 GB de VRAM**. Nessa realidade, "rodar o modelo maior" ou "usar fp16" não é automaticamente mais rápido — o principal inimigo de latência no Windows é a **paginação de memória WDDM** (quando a VRAM lota, o driver move páginas da GPU para a RAM do sistema via PCIe).

### 1. O gargalo real que encontramos no Chatterbox (~19 tok/s)

Medindo o loop de decodificação do T3 (`T3.inference`), descobrimos três fatores:

1. **Conversão de KV cache legado a cada token:** o loop original entrega `past_key_values` como tupla de tuplas. No Transformers 4.46 isso dispara `DynamicCache.from_legacy_cache` / `to_legacy_cache` a cada passo, copiando centenas de megabytes em dezenas de tensores.
2. **Custo de despacho Python:** depois de passar `DynamicCache` direto, os tokens gerados ficaram **100% idênticos** (KL = 0), mas a velocidade continuou ~19,5 tok/s. O modelo é pequeno (0,5B) e roda em batch pequeno (CFG batch=2): a GPU termina cada micro-kernel em microssegundos e fica esperando o Python disparar milhares de operações para as 30 camadas.
3. **Cliff de paginação WDDM em fp16 com pesos fp32:** testamos `torch.autocast("cuda", dtype=fp16)` mantendo pesos em fp32 — o pico de VRAM alocada subiu para **4,84 GiB**, encostando no teto de VRAM livre. A partir de ~134 tokens gerados a velocidade caiu de **~18,5 tok/s para 1,0–1,6 tok/s** (175 s de parede para gerar 12,4 s de áudio). Isso é exatamente o sintoma de *CPU swapping* de páginas da GPU para a RAM do Windows.

### 2. Solução implementada em `app/t3_fast.py` (CUDA Graph + StaticCache)

Implementamos um decodificador CUDA Graph manual (`FastT3Decoder`) para o T3 do Chatterbox:

- **`StaticCache` pré-alocado** (`index_copy_` in-place no índice `cache_position`) — sem realocação ou `torch.cat` de chaves/valores a cada token.
- **Grafo capturado uma única vez e reutilizado entre todas as frases:** o passo de decodificação inteiro (incremento de posição, atualização in-place da máscara causal, `speech_emb` + posição aprendida, 30 camadas Llama e `speech_head`) roda via **uma única chamada `graph.replay()`**.
- **Prefill eager por frase** no mesmo `StaticCache` (diferença de prefill vs referência sem cache medida: **0,0**).
- **Precisão numérica preservada:**
  - Modo **`fp32`**: sampler em fp32 e pesos do T3 em fp32 — sequência amostrada **100% idêntica** ao baseline original, **KL = 0,0 nats**.
  - Modo **`fp16` (padrão do Chatterbox Express):** pesos do T3 em fp16 (usando Tensor Cores Turing e metade do tráfego de leitura de pesos), mas **sampler/logits em fp32 e vocoder S3Gen em fp32**. A qualidade foi verificada com *teacher forcing* sobre os tokens gerados pelo baseline fp32:
    - Divergência KL média: **1,1e-5 nats** (praticamente zero).
    - Concordância de top-1 argmax: **99,68%**.
    - NLL médio: **2,1016** contra **2,1014** do fp32 (diferença de 0,01%).
- **VRAM máxima cai para ~2,95 GiB** (abaixo dos 3,79 GiB do baseline fp32 e muito longe do teto de paginação do Windows).

### 3. Isolamento anti-swapping por subprocesso e gestão de VRAM

No Windows com 6 GB, **dois motores grandes não podem ocupar a VRAM ao mesmo tempo**:

- **Modo Magpie Turbo:** sobe **um único servidor persistente** `nemo-speech serve` contendo MagpieTTS e Riva Translate ao mesmo tempo em `cuda:0` (~5,1 GB usados, margem de ~0,8 GB livre). Opções explícitas:
  - `--tts.uma-mode off` → desliga CUDA Managed Memory (UMA), evitando migração sob demanda de páginas entre RAM e VRAM.
  - `--tts.use-kv-cache` → cache KV ligado.
  - `--tts.lt-backend cuda` → local transformer do Magpie na GPU.
  - `--nmt.model.n_ctx 1024` → contexto de tradução dimensionado para frases/trechos (KV cache de ~136 MiB).
  - Reutilização do processo HTTP entre todos os trechos + sessão `requests.Session` com *keep-alive* (nada de carregar modelo por parágrafo).
- **Modo Chatterbox Express (fluxo anti-swap estrito):**
  1. O backend **encerra o servidor Magpie/NMT** antes de qualquer coisa e aguarda liberação da porta e das alocações de VRAM (o PID do servidor é gravado em `data/nemo_serve.pid` e só processos verificados `nemo-speech` são encerrados, mesmo se o backend tiver reiniciado).
  2. Traduz todos os trechos necessários em **um único lote via CLI** `nemo-speech translate -i entrada.txt -o saida.txt` — que carrega o tradutor, traduz tudo de uma vez e **termina o processo liberando 100% da VRAM** do tradutor.
  3. Só então dispara `app/cb_worker.py` num **subprocesso Python separado** com `FastT3Decoder`. Quando o worker termina, o sistema operacional recupera toda a VRAM e a RAM do processo — sem fragmentação residual na aplicação web.

---

## Benchmarks medidos na RTX 2060 (6 GB, i5-10400)

### Aceleração do T3 do Chatterbox (mesmo texto, mesma seed 1234, CFG preservado)

| Variante | T3 tok/s | Tempo T3 | Tempo total de áudio gerado | RTFx total | Pico VRAM alocada | Equivalência com baseline fp32 |
|---|---:|---:|---:|---:|---:|---|
| Baseline original (fp32) | ~18,5 | 16,59 s | 12,24 s áudio / 18,86 s | 0,65× | 3,79 GiB | 100% (referência) |
| Autocast fp16 (pesos fp32 — **não usar em 6 GB**) | 18,5 → **~1,2** | ~170 s | 12,40 s áudio / **175,17 s** | 0,07× | **4,84 GiB** (swap WDDM!) | degradada pelo swap |
| **CUDA Graph T3 fp32** | **38,3–39,5** | 6,92–9,26 s | ~10,8–14,1 s áudio / 9,0–11,8 s | **~1,19×** | ~4,29–4,37 GiB | **100% tokens iguais · KL 0,0** |
| **CUDA Graph T3 fp16** *(padrão no app)* | **~72–79** | 3,39–4,94 s | ~10,6–14,2 s áudio / 5,5–7,6 s | **~1,87–1,92×** | **~2,94–3,03 GiB** | **KL 1,1e-5 nats · top-1 99,68%** |

### Pipeline completo no servidor da aplicação (FastAPI + NeMo-Speech serve)

<!-- E2E_RESULTS_START -->
Execução real da bateria `scripts/run_e2e_checks.py` (três jobs em sequência na mesma RTX 2060, exercitando a transição Magpie → Chatterbox → Magpie):

| Teste E2E real | Entrada | Áudio gerado | Tempo parede total | Síntese (RTFx) | Tradução | Observações |
|---|---|---:|---:|---:|---:|---|
| **PDF → Magpie Turbo** (voz Sofia, `auto`) | PDF de exemplo (4 págs., págs. 1–3 EN + pág. 4 pt-BR) | **168,02 s** | **24,5 s** | **9,77× RT** | 7,13 s (10 trechos) | Página já em pt-BR **não** foi retraduzida; WAV completo verificado (RIFF). |
| **PDF → Chatterbox fp16 CUDA Graph** (`auto`) | PDF de exemplo (págs. 1–2, 6 segmentos) | **94,72 s** | 116,6 s¹ | **1,93× RT** | 8,42 s em lote (6 trechos) | **T3 por trecho: 76,4–79,9 tok/s**. Fluxo parou o servidor Magpie, liberou VRAM, traduziu via CLI e rodou worker isolado. VRAM após saída do worker: **635 MiB** totais no sistema. |
| **EPUB real (livro comercial EN) → Magpie Turbo** (voz Sofia, `auto`, intervalo de seções 4–4) | *Five Billion Years of Solitude* (Lee Billings), Capítulo 1 *"Looking for Longevity"* (92 trechos, ~5.700 palavras) | **2.680,36 s (44 min 40 s)** | **477,8 s (7 min 58 s)** | **8,73× RT** | 157,01 s (92 trechos) | **~6× mais rápido que o tempo real de ponta a ponta** para um livro real. Leitor reconheceu capítulo pelo título e uniu drop caps. O WAV foi salvo apenas localmente para o autor do teste (não está no repositório por direitos autorais). |

¹ O tempo de 116,6 s do Chatterbox inclui ~38 s de primeira carga do novo `.venv` (varredura inicial de antivírus em DLLs novas do PyTorch + carga dos 3,2 GB de pesos + captura do CUDA Graph e warmup). Em execuções seguintes a carga cai bastante. Ainda assim, o Chatterbox gerou ~3× mais rápido que o baseline original (~0,65× RT → ~1,93× RT) com consumo máximo de ~3 GiB de VRAM.

Os arquivos de áudio do teste ficaram somente locais (na pasta `data/` ignorada pelo Git e, no caso do EPUB comercial, na pasta `Downloads` do usuário que forneceu o arquivo).
<!-- E2E_RESULTS_END -->

---

## Bootstrap e como rodar

### Pré-requisitos

- **Windows 10 ou 11 (64-bit)** com PowerShell.
- **Driver NVIDIA atualizado** (`nvidia-smi` acessível no terminal). O runtime CUDA 13 do NeMo-Speech.cpp traz as DLLs necessárias junto — **não precisa instalar CUDA Toolkit** para o Magpie/Tradução.
- **GPU NVIDIA com ~6 GB de VRAM ou mais** (testado na RTX 2060 6 GB Turing sm_75). Em placas de 8 GB ou mais há folga ainda maior. FlashAttention 2 e os kernels fundidos do Magpie (CC ≥ 8,0) não são exigidos — o app detecta e usa o caminho CUDA compatível com sua GPU.
- Aproximadamente **12 GB livres em disco** para todos os modelos e ambiente Python, e **16 GB de RAM** recomendados.
- Não precisa de `sudo`/administrador: `uv` e tudo mais ficam instalados dentro da pasta do projeto ou no cache do usuário.

### Método 1 — Script automático (recomendado)

No PowerShell, dentro da pasta clonada do repositório:

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
.\bootstrap.ps1
.\start.ps1
```

O `bootstrap.ps1` é idempotente (pode ser executado de novo sem repetir downloads já concluídos) e faz:

1. Baixa `uv` localmente em `runtime/uv-bin` (caso não esteja no `PATH`).
2. Baixa o **NeMo-Speech.cpp v0.4.0 Windows CUDA** (544 MB), **confere o SHA-256 oficial publicado no release** e extrai em `runtime/nemo-speech`.
3. Executa `nemo-speech pull magpie` (baixa Magpie v2607 GGUF + tokenizer + NanoCodec e verifica tamanho/SHA-256 automaticamente para `%LOCALAPPDATA%\NeMoSpeech\models`).
4. Baixa o GGUF `Q4_K_M` do **Riva Translate 4B v2** para `models/`.
5. Baixa os pesos do **Chatterbox pt-BR** para `models/cb-ptbr` e a voz feminina de referência oficial para `refs/pt_br_f2.wav`. *(Use `.\bootstrap.ps1 -SkipChatterbox` para pular os ~3,3 GB do Chatterbox se quiser só o Magpie Turbo — nesse caso use o motor Magpie na interface.)*
6. Cria `.venv` com **Python 3.12** via `uv` e instala `torch==2.8.0` + `torchaudio==2.8.0` (wheels `cu128`) e `requirements.txt`.
7. Gera `samples/sample_book_en.pdf` para teste imediato.

O `start.ps1` abre o app em **`http://127.0.0.1:8000`** e já abre o navegador. Para iniciar sem abrir o navegador ou em outra porta:

```powershell
.\start.ps1 -Port 8080 -NoBrowser
```

### Método 2 — Manual

```powershell
# Crie e ative um Python 3.12 virtualenv, então instale torch cu128 e requirements:
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# Baixe NeMo-Speech.cpp CUDA para runtime/, extraia, e rode:
.venv\Scripts\nemo-speech.exe pull magpie   # ou aponte NEMO_SPEECH_EXE para o binário correto
.venv\Scripts\python.exe -m app.server --port 8000 --open
```

Variáveis de ambiente úteis (todas opcionais):

| Variável | Função |
|---|---|
| `NEMO_SPEECH_EXE` | Caminho completo para `nemo-speech.exe` alternativo |
| `NEMO_SERVE_PORT` | Porta do servidor nativo Magpie/NMT (padrão `8765`) |
| `NEMO_DEVICE` | Dispositivo CUDA (padrão `cuda:0`) |
| `OPENAUDIOBOOK_MODELS_DIR` | Pasta alternativa onde estão `models/cb-ptbr` e o GGUF do tradutor |

---

## Uso pela interface e API REST

1. Arraste um arquivo **PDF, EPUB, MD ou TXT** para a zona holográfica (ou clique em **"Testar PDF de exemplo"** para carregar o livrinho de exemplo em 1 clique).
2. Para PDF ou EPUB, ajuste opcionalmente o **intervalo de páginas/seções** (ótimo para gerar um capítulo de cada vez em livros longos).
3. Escolha o motor:
   - **Magpie Turbo**: escolha **Sofia** ou **Aria** (ambas femininas).
   - **Chatterbox Express**: escolha `fp16` (~79 tok/s T3, recomendado) ou `fp32` (exato), ajuste `Expressão` e opcionalmente envie um WAV de referência de outra voz feminina. **Use apenas voz de referência própria ou com consentimento.**
4. Deixe o idioma em **Automático** para traduzir apenas trechos em inglês para pt-BR (e não retraduzir parágrafos que já estão em português).
5. Clique em **INICIAR SÍNTESE NEURAL**. Você pode apertar **▶ Ouvir** em cada trecho assim que ele termina — sem esperar o livro inteiro. O player principal usa Web Audio API para animar o espectro de frequências em tempo real e o botão **Baixar WAV completo** baixa o audiobook unido.

### Endpoints HTTP

| Método e rota | Descrição |
|---|---|
| `GET /` | Frontend futurista estático (sem dependências externas/CDNs) |
| `GET /api/system` | Nome da GPU, VRAM usada/total, uso %, temperatura e status do servidor Magpie |
| `GET /api/sample` | Baixa o PDF de exemplo (`samples/sample_book_en.pdf`) |
| `POST /api/jobs` | `multipart/form-data`: `file`, `engine` (`magpie`/`chatterbox`), `voice` (`sofia`/`aria`), `lang_mode` (`auto`/`en`/`pt`), `start_page`, `end_page`, `exaggeration`, `precision` (`fp16`/`fp32`), `ref_audio` (opcional) |
| `GET /api/jobs` | Lista os últimos jobs (histórico lido também do disco) |
| `GET /api/jobs/{id}` | Status detalhado, progresso, métricas e trechos com URLs de áudio |
| `GET /api/jobs/{id}/download` | Baixa o `audiobook.wav` mesclado |
| `GET /api/jobs/{id}/segments/{idx}.wav` | Áudio de um segmento individual |
| `POST /api/jobs/{id}/cancel` | Cancelamento cooperativo (encerra também o worker Chatterbox ativo) |

Estrutura principal do código:

```text
app/
  server.py        # FastAPI, rotas HTTP, polling de GPU via nvidia-smi
  jobs.py          # Fila única de jobs na GPU, máquina de estágios, anti-swap e persistência
  engines.py       # MagpieRuntime (servidor persistente HTTP) + tradução em lote via CLI + merge WAV
  cb_worker.py     # Subprocesso isolado Chatterbox (garante liberação total de VRAM ao sair)
  t3_fast.py       # Decodificador T3 com CUDA Graph + StaticCache (fp32 exato ou fp16 de KL mínimo)
  documents.py     # PDF→Markdown (pymupdf4llm), EPUB nativo, MD/TXT, limpeza e chunking
  language.py      # Detector leve EN vs pt-BR por trecho para "traduzir se necessário"
  static/          # index.html, style.css, app.js (futurista, animado, 100% offline)
vendor/cb/         # Loader Python oficial do Space Chatterbox pt-BR (MIT, copyright Resemble AI)
scripts/           # Geração do PDF de exemplo, benchmark e verificação E2E
tests/             # Testes unitários (unittest padrão da biblioteca)
```

---

## Testes e benchmark reproduzível

Com o app rodando em `http://127.0.0.1:8000` (ou informando `OPENAUDIOBOOK_TEST_URL`):

```powershell
# Testes unitários rápidos (sem GPU):
.venv\Scripts\python.exe -m unittest discover -s tests -v

# Mede throughput quente do Magpie e latência do Riva Translate na sua GPU:
.venv\Scripts\python.exe scripts\benchmark.py

# Bateria E2E automatizada contra o servidor web (PDF Magpie + PDF Chatterbox anti-swap):
$env:OPENAUDIOBOOK_TEST_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe scripts\run_e2e_checks.py
```

A bateria E2E verifica que:

- Um parágrafo em português num PDF em inglês **não** é retraduzido quando `lang_mode=auto`.
- Os segmentos em inglês são traduzidos para pt-BR pelo Riva Translate.
- O motor Chatterbox encerra o servidor Magpie, libera VRAM, traduz em lote e produz áudio no subprocesso isolado com `FastT3Decoder`.
- O WAV completo baixado é um arquivo RIFF válido.

---

## Limitações conhecidas, licenças e privacidade

- **Formato de saída:** WAV PCM16 mono — **22,05 kHz** para Magpie (taxa nativa do NanoCodec neste checkpoint) e **24 kHz** para Chatterbox. Se quiser MP3/FLAC, converta com `ffmpeg` localmente (ex.: `ffmpeg -i audiobook.wav -codec:a libmp3lame -q:a 2 livro.mp3`). O WAV é intencionalmente sem perdas.
- **Text normalization de números:** os binários pré-compilados do NeMo-Speech.cpp não trazem o módulo Sparrowhawk TN (`NEMO_SPEECH_WITH_NORM`). Números simples costumam ser lidos corretamente, mas para moedas/datas/abreviações muito específicas em narração editorial, prefira escrever por extenso no texto de entrada.
- **PDF escaneado (imagem sem camada de texto):** o `pymupdf4llm` avisa sobre OCR (`RapidOCR` não instalado por padrão). PDFs escaneados puros precisam de OCR prévio — PDFs digitais e EPUBs funcionam nativamente.
- **VRAM de 6 GB:** evite jogos ou outras aplicações pesadas de GPU rodando ao mesmo tempo. O HUD no topo mostra a VRAM real em uso para você acompanhar a margem.
- **Direitos autorais:** arquivos enviados, capítulos extraídos e audiobooks gerados ficam apenas na sua máquina, na pasta `data/` (ignorada pelo Git). Nenhum texto ou áudio do livro enviado para teste é publicado neste repositório. Respeite a licença dos livros que converter.
- **Clonagem de voz e ética:** use apenas áudios de referência próprios ou com autorização. O modelo Chatterbox adiciona uma marca d'água imperceptível PerTh nos áudios gerados.

### Licenças

- **Código deste repositório:** [MIT](LICENSE).
- **Código vendorizado do Chatterbox (`vendor/cb/`):** MIT, Copyright (c) Resemble AI — licença incluída em `vendor/cb/LICENSE-chatterbox.txt` e avisos no topo de cada arquivo.
- **Pesos dos modelos (baixados separadamente via `bootstrap.ps1`, nunca commitados):**
  - MagpieTTS Multilingual, NanoCodec, Riva-Translate-4B-Instruct-v2: **NVIDIA Open Model License**.
  - Chatterbox e Chatterbox Multilingual pt-BR: **MIT**.
- O runtime **NeMo-Speech.cpp** é distribuído sob licença Apache 2.0 (ver `share/licenses` dentro do pacote extraído em `runtime/`).
