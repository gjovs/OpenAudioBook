"""PyTorch FP16 + manual CUDA Graph runner for OmniVoice (Turing sm_75 safe)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from omnivoice.models.omnivoice import (
    OmniVoiceGenerationConfig,
    _gumbel_sample,
    _get_time_steps,
)


@dataclass
class _GraphEntry:
    graph: torch.cuda.CUDAGraph
    in_ids: torch.Tensor
    audio_mask: torch.Tensor
    attn_mask: torch.Tensor
    out_logits: torch.Tensor


class OmniGraphRunner:
    def __init__(self, model, bucket_step: int = 64, max_batch: int = 4, sdpa_backend: str = "default"):
        self.model = model
        self.bucket_step = bucket_step
        self.max_batch = max_batch
        self.sdpa_backend = sdpa_backend
        self._graphs: dict[tuple[int, int], _GraphEntry] = {}
        self.graph_hits = 0
        self.graph_captures = 0
        self.tts_model_s = 0.0
        self.tts_post_s = 0.0

    def _forward_logits(self, in_ids, audio_mask, attn_mask):
        out = self.model(
            input_ids=in_ids,
            audio_mask=audio_mask,
            attention_mask=attn_mask,
        )
        return out.logits

    def _get_graph(self, B: int, L: int, sample_in, sample_am, sample_mask):
        key = (B, L)
        if key in self._graphs:
            self.graph_hits += 1
            return self._graphs[key]

        device = self.model.device
        in_ids = sample_in.clone()
        audio_mask = sample_am.clone()
        attn_mask = sample_mask.clone()

        s = torch.cuda.Stream(device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                _ = self._forward_logits(in_ids, audio_mask, attn_mask)
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.inference_mode():
            out_logits = self._forward_logits(in_ids, audio_mask, attn_mask)

        entry = _GraphEntry(g, in_ids, audio_mask, attn_mask, out_logits)
        self._graphs[key] = entry
        self.graph_captures += 1
        return entry

    @staticmethod
    def _schedules(target_lens: list[int], num_step: int, t_shift: float):
        timesteps = _get_time_steps(t_start=0.0, t_end=1.0, num_step=num_step, t_shift=t_shift).tolist()
        schedules = []
        for t_len in target_lens:
            total_mask = t_len * 8
            rem = total_mask
            sched = []
            for step in range(num_step):
                num = rem if step == num_step - 1 else min(math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])), rem)
                sched.append(int(num))
                rem -= int(num)
            schedules.append(sched)
        return schedules

    @torch.inference_mode()
    def _generate_group(self, task, gen_config: OmniVoiceGenerationConfig, use_graph: bool = True) -> list[torch.Tensor]:
        model = self.model
        B = len(task.target_lens)
        inputs_list = [
            model._prepare_inference_inputs(
                task.texts[i], task.target_lens[i], task.ref_texts[i],
                task.ref_audio_tokens[i], task.langs[i], task.instructs[i], gen_config.denoise,
            )
            for i in range(B)
        ]
        c_lens = [inp["input_ids"].size(2) for inp in inputs_list]
        t_lens = list(task.target_lens)
        max_c_len_real = max(c_lens)
        L = int(math.ceil(max_c_len_real / self.bucket_step) * self.bucket_step)
        device = model.device

        in_ids = torch.full((2 * B, model.config.num_audio_codebook, L), model.config.audio_mask_id, dtype=torch.long, device=device)
        am = torch.zeros((2 * B, L), dtype=torch.bool, device=device)
        attn_mask = torch.zeros((2 * B, 1, L, L), dtype=torch.bool, device=device)

        for i, inp in enumerate(inputs_list):
            c_len, u_len = c_lens[i], t_lens[i]
            in_ids[i, :, :c_len] = inp["input_ids"][0]
            am[i, :c_len] = inp["audio_mask"][0]
            attn_mask[i, 0, :c_len, :c_len] = True

            in_ids[B + i, :, :u_len] = inp["input_ids"][0, :, -u_len:]
            am[B + i, :u_len] = inp["audio_mask"][0, -u_len:]
            attn_mask[B + i, 0, :u_len, :u_len] = True
            diag = torch.arange(u_len, L, device=device)
            attn_mask[B + i, 0, diag, diag] = True

        tokens = torch.full((B, model.config.num_audio_codebook, max(t_lens)), model.config.audio_mask_id, dtype=torch.long, device=device)
        schedules = self._schedules(t_lens, gen_config.num_step, gen_config.t_shift)
        layer_ids = torch.arange(model.config.num_audio_codebook, device=device).view(1, -1, 1)

        entry = self._get_graph(B, L, in_ids, am, attn_mask) if use_graph else None

        for step in range(gen_config.num_step):
            if use_graph:
                entry.in_ids.copy_(in_ids)
                entry.audio_mask.copy_(am)
                entry.attn_mask.copy_(attn_mask)
                entry.graph.replay()
                batch_logits = entry.out_logits.to(torch.float32)
            else:
                batch_logits = self._forward_logits(in_ids, am, attn_mask).to(torch.float32)

            for i in range(B):
                k = schedules[i][step]
                if k <= 0:
                    continue
                c_len, t_len = c_lens[i], t_lens[i]
                c_logits = batch_logits[i:i + 1, :, c_len - t_len:c_len, :]
                u_logits = batch_logits[B + i:B + i + 1, :, :t_len, :]

                if gen_config.guidance_scale != 0:
                    c_log_probs = torch.log_softmax(c_logits, dim=-1)
                    u_log_probs = torch.log_softmax(u_logits, dim=-1)
                    log_probs = torch.log_softmax(c_log_probs + gen_config.guidance_scale * (c_log_probs - u_log_probs), dim=-1)
                else:
                    log_probs = torch.log_softmax(c_logits, dim=-1)
                log_probs[..., model.config.audio_mask_id] = -float("inf")
                pred_tokens = log_probs.argmax(dim=-1)
                scores = log_probs.max(dim=-1)[0]
                scores = scores - (layer_ids * gen_config.layer_penalty_factor)
                if gen_config.position_temperature > 0.0:
                    scores = _gumbel_sample(scores, gen_config.position_temperature)

                sample_tokens = tokens[i:i + 1, :, :t_len]
                scores.masked_fill_(sample_tokens != model.config.audio_mask_id, -float("inf"))
                _, topk_idx = torch.topk(scores.flatten(), k)
                flat_tokens = sample_tokens.flatten()
                flat_tokens[topk_idx] = pred_tokens.flatten()[topk_idx]
                sample_tokens.copy_(flat_tokens.view_as(sample_tokens))

                tokens[i:i + 1, :, :t_len] = sample_tokens
                in_ids[i:i + 1, :, c_len - t_len:c_len] = sample_tokens
                in_ids[B + i:B + i + 1, :, :t_len] = sample_tokens

        return [tokens[i, :, :t_lens[i]] for i in range(B)]

    @torch.inference_mode()
    def generate_batch(self, texts: list[str], voice_clone_prompt, language: str = "pt", speed: float = 1.0, num_step: int = 32, guidance_scale: float = 2.0, batch_size: int = 1, use_graph: bool = True):
        model = self.model
        gen_config = OmniVoiceGenerationConfig(num_step=num_step, guidance_scale=guidance_scale)
        prompt = voice_clone_prompt if isinstance(voice_clone_prompt, list) else [voice_clone_prompt] * len(texts)
        all_wavs = []
        for start in range(0, len(texts), batch_size):
            sub_t = texts[start:start + batch_size]
            sub_p = prompt[start:start + batch_size]
            task = model._preprocess_all(
                text=sub_t, language=language, voice_clone_prompt=sub_p,
                speed=[speed] * len(sub_t), preprocess_prompt=True,
            )
            t0 = time.perf_counter()
            tok_list = self._generate_group(task, gen_config, use_graph=use_graph)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for i, toks in enumerate(tok_list):
                wav = model._decode_and_post_process(toks, task.ref_rms[i], gen_config)
                all_wavs.append(np.asarray(wav, dtype=np.float32).reshape(-1))
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            self.tts_model_s += (t1 - t0)
            self.tts_post_s += (t2 - t1)
        return all_wavs
