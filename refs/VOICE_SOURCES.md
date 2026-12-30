# Fontes e licenças das referências de voz públicas (`public_*.wav`)

Os dois perfis públicos de dataset abaixo (mais os dois de referência própria `sofia_*`) usam áudio público real redistribuível sob licença **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
Cada `.wav` foi processado apenas por **corte automático na fronteira de uma frase completa via timestamps do Parakeet-TDT ASR, reamostragem para 24 kHz mono PCM 16-bit** e escrita do texto falado exato em `.txt` correspondente (usado como `reference_text`).

| Perfil (`id`) | Arquivo | Fonte (dataset Hugging Face) | Identificador de origem | Licença |
|---|---|---|---|---|
| `clara_livros` | `public_clara_livros.wav` / `.txt` | [`facebook/multilingual_librispeech`](https://huggingface.co/datasets/facebook/multilingual_librispeech) (MLS `portuguese`, origem LibriVox — fábulas em português brasileiro) | `speaker_id = 9958` (região do offset 28000 do split `train`) | CC BY 4.0 |
| `lucia_clara` | `public_lucia_clara.wav` / `.txt` | [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) (`pt_br`, split `train`, linha de índice 122 do shard 0) | `id = 593` / arquivo `10817568184749704131.wav` | CC BY 4.0 |

- **Licença CC BY 4.0:** https://creativecommons.org/licenses/by/4.0/
- **Créditos dos datasets:** Multilingual LibriSpeech — Pratap et al. (Meta / LibriVox, locutores voluntários da LibriVox); Google FLEURS — Conneau et al. (Google).
- **Nota sobre clonagem de voz:** os locutores originais são voluntários de bases públicas. Use estes perfis apenas para síntese pessoal/narrativa autorizada e não para representar que o locutor original endossou conteúdo gerado. Os demais perfis (`sofia_natural`, `sofia_narradora`) já faziam parte de `refs/` com transcrição verificada por Parakeet.
