"""CUDA Graph decoder for Chatterbox T3 (Turing sm_75 and newer).

Preserves the exact CFG formula, sampling processors and positions of T3.inference
while eliminating legacy tuple->Cache conversions and Python kernel-launch overhead.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache, StaticCache
from transformers.generation.logits_process import (
    MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor,
    TopPLogitsWarper,
)


@dataclass
class _GraphBundle:
    graph: torch.cuda.CUDAGraph
    cache: StaticCache
    in_token: torch.Tensor
    cpos: torch.Tensor
    pos_ids: torch.Tensor
    spk_idx: torch.Tensor
    mask: torch.Tensor
    logits: torch.Tensor
    dtype: torch.dtype


class FastT3Decoder:
    def __init__(
        self,
        t3_module,
        *,
        weight_dtype: torch.dtype = torch.float32,
        max_cache_len: int = 1536,
        enabled: bool = True,
    ):
        self.t3 = t3_module
        self.weight_dtype = weight_dtype
        self.max_cache_len = max_cache_len
        self.enabled = enabled
        self._bundle: _GraphBundle | None = None
        self._orig_inference = None

        self.t3.to(dtype=weight_dtype)
        self.t3.eval()

    def _build_bundle(self) -> _GraphBundle:
        t3 = self.t3
        device = t3.device
        dtype = self.weight_dtype
        max_cache = self.max_cache_len

        cache = StaticCache(
            config=t3.cfg,
            batch_size=2,
            max_cache_len=max_cache,
            device=device,
            dtype=dtype,
        )

        in_token = torch.full((1, 1), t3.hp.start_speech_token, dtype=torch.long, device=device)
        cpos = torch.zeros(1, dtype=torch.long, device=device)
        pos_ids = torch.zeros(1, 1, dtype=torch.long, device=device)
        spk_idx = torch.ones(1, 1, dtype=torch.long, device=device)
        mask = torch.full((1, 1, 1, max_cache), torch.finfo(dtype).min, device=device, dtype=dtype)

        def full_step():
            cpos.add_(1)
            pos_ids.add_(1)
            spk_idx.add_(1)
            mask.view(-1).index_fill_(0, cpos, 0.0)

            emb = t3.speech_emb(in_token)
            if t3.hp.input_pos_emb == "learned":
                emb = emb + t3.speech_pos_emb.get_fixed_embedding(spk_idx)
            emb = torch.cat([emb, emb], dim=0).to(dtype=dtype)

            out = t3.tfmr(
                inputs_embeds=emb,
                past_key_values=cache,
                use_cache=True,
                cache_position=cpos,
                position_ids=pos_ids,
                attention_mask=mask,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            return t3.speech_head(out.last_hidden_state)

        s = torch.cuda.Stream(device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                _ = full_step()
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.inference_mode():
            logits = full_step()

        return _GraphBundle(
            graph=graph,
            cache=cache,
            in_token=in_token,
            cpos=cpos,
            pos_ids=pos_ids,
            spk_idx=spk_idx,
            mask=mask,
            logits=logits,
            dtype=dtype,
        )

    def _prefill(self, cache, inputs_embeds):
        t3 = self.t3
        prompt_len = inputs_embeds.size(1)
        cpos = torch.arange(prompt_len, device=t3.device, dtype=torch.long)
        pos_ids = cpos.unsqueeze(0)
        amask = torch.ones(2, prompt_len, dtype=torch.long, device=t3.device)
        with torch.inference_mode():
            out = t3.tfmr(
                inputs_embeds=inputs_embeds,
                attention_mask=amask,
                past_key_values=cache,
                use_cache=True,
                cache_position=cpos,
                position_ids=pos_ids,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        return t3.speech_head(out.last_hidden_state), prompt_len

    def inference(
        self,
        *,
        t3_cond,
        text_tokens,
        initial_speech_tokens=None,
        max_new_tokens=None,
        stop_on_eos=True,
        temperature=0.8,
        top_p=0.95,
        min_p=0.05,
        repetition_penalty=1.2,
        cfg_weight=0.5,
        **_ignored,
    ):
        t3 = self.t3
        hp = t3.hp

        if not self.enabled:
            return self._orig_inference(
                t3_cond=t3_cond, text_tokens=text_tokens, initial_speech_tokens=initial_speech_tokens,
                max_new_tokens=max_new_tokens, stop_on_eos=stop_on_eos, temperature=temperature,
                top_p=top_p, min_p=min_p, repetition_penalty=repetition_penalty, cfg_weight=cfg_weight,
            )

        with torch.inference_mode():
            text_tokens = torch.atleast_2d(text_tokens).to(device=t3.device, dtype=torch.long)
            if int(text_tokens[0, 0].item()) != hp.start_text_token:
                text_tokens = torch.cat([torch.full_like(text_tokens[:, :1], hp.start_text_token), text_tokens], dim=1)
            if int(text_tokens[0, -1].item()) != hp.stop_text_token:
                text_tokens = torch.cat([text_tokens, torch.full_like(text_tokens[:, :1], hp.stop_text_token)], dim=1)

            cond_use = copy.copy(t3_cond)
            for k, v in list(t3_cond.__dict__.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    setattr(cond_use, k, v.to(dtype=self.weight_dtype))

            if initial_speech_tokens is None:
                initial_speech_tokens = hp.start_speech_token * torch.ones_like(text_tokens[:, :1])

            cond_emb = t3.prepare_conditioning(cond_use)
            text_emb = t3.text_emb(text_tokens)
            text_emb[1].zero_()
            speech_emb = t3.speech_emb(initial_speech_tokens)
            if hp.input_pos_emb == "learned":
                text_emb = text_emb + t3.text_pos_emb(text_tokens)
                speech_emb = speech_emb + t3.speech_pos_emb(initial_speech_tokens)
            if cond_emb.size(0) != text_emb.size(0):
                cond_emb = cond_emb.expand(text_emb.size(0), -1, -1)
            embeds = torch.cat([cond_emb, text_emb, speech_emb], dim=1).to(dtype=self.weight_dtype)

            bos_token = torch.tensor([[hp.start_speech_token]], dtype=torch.long, device=t3.device)
            bos_embed = t3.speech_emb(bos_token)
            if hp.input_pos_emb == "learned":
                bos_embed = bos_embed + t3.speech_pos_emb.get_fixed_embedding(0)
            bos_embed = torch.cat([bos_embed, bos_embed]).to(dtype=self.weight_dtype)
            inputs_embeds = torch.cat([embeds, bos_embed], dim=1)

            if self._bundle is None or self._bundle.dtype != self.weight_dtype:
                self._bundle = self._build_bundle()

            bundle = self._bundle
            req_max_new = min(int(max_new_tokens or hp.max_speech_tokens), self.max_cache_len - inputs_embeds.size(1) - 4)

            if inputs_embeds.size(1) + 32 < self.max_cache_len and req_max_new >= 16:
                logits, prompt_len = self._prefill(bundle.cache, inputs_embeds)

                bundle.cpos.fill_(prompt_len - 1)
                bundle.pos_ids.fill_(prompt_len - 1)
                bundle.spk_idx.fill_(0)
                bundle.mask.fill_(torch.finfo(self.weight_dtype).min)
                bundle.mask[..., :prompt_len].zero_()

                top_p_warper = TopPLogitsWarper(top_p=top_p)
                min_p_warper = MinPLogitsWarper(min_p=min_p)
                rep_pen = RepetitionPenaltyLogitsProcessor(penalty=repetition_penalty)

                predicted_buf = torch.empty((2, req_max_new), dtype=torch.long, device=t3.device)
                gen_buf = torch.full((1, req_max_new + 1), hp.start_speech_token, dtype=torch.long, device=t3.device)
                gen_buf[:, 0] = hp.start_speech_token
                cfg_scalar = torch.tensor(float(cfg_weight), device=t3.device, dtype=torch.float32)

                n_pred = 0
                for i in range(req_max_new):
                    step_logits = logits[:, -1, :].float()
                    cond = step_logits[0:1, :]
                    uncond = step_logits[1:2, :]
                    l = cond + cfg_scalar * (cond - uncond)
                    ids_for_proc = gen_buf[:, : i + 1]
                    l = rep_pen(ids_for_proc, l)
                    if temperature != 1.0:
                        l = l / temperature
                    l = min_p_warper(ids_for_proc, l)
                    l = top_p_warper(ids_for_proc, l)
                    next_token = torch.multinomial(torch.softmax(l, dim=-1), num_samples=1)[:, 0]

                    predicted_buf[:, i] = next_token
                    n_pred = i + 1
                    tok_val = int(next_token.view(-1).item())
                    if stop_on_eos and tok_val == hp.stop_speech_token:
                        break
                    gen_buf[:, i + 1] = next_token

                    bundle.in_token.copy_(next_token.view(1, 1))
                    bundle.graph.replay()
                    logits = bundle.logits

                return predicted_buf[:, :n_pred]

            return self._dynamic_loop(t3_cond=cond_use, inputs_embeds=inputs_embeds, max_new_tokens=req_max_new, stop_on_eos=stop_on_eos, temperature=temperature, top_p=top_p, min_p=min_p, repetition_penalty=repetition_penalty, cfg_weight=cfg_weight)

    def _dynamic_loop(self, t3_cond, inputs_embeds, max_new_tokens, stop_on_eos, temperature, top_p, min_p, repetition_penalty, cfg_weight):
        t3 = self.t3
        hp = t3.hp
        past = DynamicCache()
        logits = t3.speech_head(t3.tfmr(inputs_embeds=inputs_embeds, past_key_values=past, use_cache=True, return_dict=True).last_hidden_state)
        top_p_warper = TopPLogitsWarper(top_p=top_p)
        min_p_warper = MinPLogitsWarper(min_p=min_p)
        rep_pen = RepetitionPenaltyLogitsProcessor(penalty=repetition_penalty)
        predicted = []
        gen_buf = torch.full((1, max_new_tokens + 1), hp.start_speech_token, dtype=torch.long, device=t3.device)
        for i in range(max_new_tokens):
            step_logits = logits[:, -1, :].float()
            cond, uncond = step_logits[0:1, :], step_logits[1:2, :]
            l = cond + cfg_weight * (cond - uncond)
            ids_for_proc = gen_buf[:, : i + 1]
            l = rep_pen(ids_for_proc, l)
            if temperature != 1.0:
                l = l / temperature
            l = min_p_warper(ids_for_proc, l)
            l = top_p_warper(ids_for_proc, l)
            next_token = torch.multinomial(torch.softmax(l, dim=-1), num_samples=1)[:, 0]
            predicted.append(next_token.view(1, 1))
            gen_buf[:, i + 1] = next_token
            if stop_on_eos and int(next_token.item()) == hp.stop_speech_token:
                break
            emb = t3.speech_emb(next_token.view(1, 1))
            if hp.input_pos_emb == "learned":
                emb = emb + t3.speech_pos_emb.get_fixed_embedding(i + 1)
            emb = torch.cat([emb, emb], dim=0).to(dtype=self.weight_dtype)
            out = t3.tfmr(inputs_embeds=emb, past_key_values=past, use_cache=True, return_dict=True)
            logits = t3.speech_head(out.last_hidden_state)
        return torch.cat(predicted, dim=1) if predicted else torch.empty((2, 0), dtype=torch.long, device=t3.device)
