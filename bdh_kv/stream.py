"""Streaming runner: chunked prefill under a KV budget + instrumented decode.

Faithful streaming semantics: the stream is processed in chunks; after each
chunk the cache is cropped to the most recent `kv_budget` tokens, so every
token's K/V is computed with at most `kv_budget` tokens of visibility —
exactly a sliding-window deployment. Absolute RoPE positions are preserved
(position_ids are explicit; RoPE is baked into K before caching).

Writes into the reader happen only during the stream prefill phase, via the
lm_head pre-hook (cursor-aligned as in bdh-poc). The boost is applied only
during the phases where `beta` is set non-zero. model.generate() is never
used (bdh-poc erratum #10: logits_to_keep breaks write alignment there);
decoding is a manual greedy loop, which also gives us per-step base/boosted
logits for the instrument metrics.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .memory import HebbianMemory, NgramDict


class MemoryInjector:
    def __init__(self, model, reader, beta: float = 0.0, center: bool = True,
                 normalize_rows: bool = True, tail_skip_ids: set[int] | None = None):
        self.model = model
        self.reader = reader
        self.beta = beta
        self.center = center
        self.normalize_rows = normalize_rows
        # special/template tokens excluded from the dict's tail match
        self.tail_skip_ids = tail_skip_ids or set()
        # generation steps to leave un-boosted (amendment 6): the chat
        # model needs to commit to its answer format before the memory
        # speaks, or the boost fights the model's own formatting tokens
        self.boost_gate = 0
        self._decode_steps = 0
        self.enabled = True
        self.writing = False
        self._stream: torch.Tensor | None = None
        self._cursor = 0
        self._context_ids: list[int] = []
        self._boost: torch.Tensor | None = None
        self.last_boost: torch.Tensor | None = None
        self._pre = model.lm_head.register_forward_pre_hook(self._pre_hook)
        self._post = model.lm_head.register_forward_hook(self._post_hook)

    def remove(self) -> None:
        self._pre.remove()
        self._post.remove()

    # -- control ------------------------------------------------------------
    def set_stream(self, input_ids: torch.Tensor) -> None:
        self._stream = input_ids.view(-1)
        self._cursor = 0

    def set_context_ids(self, ids: list[int]) -> None:
        """Full id history consumed so far (for the dict's tail match)."""
        self._context_ids = ids

    def begin_decode(self) -> None:
        self._decode_steps = 0

    # -- hooks ---------------------------------------------------------------
    @torch.no_grad()
    def _pre_hook(self, module, args):
        if not self.enabled:
            return
        (hidden,) = args
        if hidden.dim() != 3:
            return
        hidden = hidden.detach()
        _, T, _ = hidden.shape

        if self.writing and self._stream is not None and isinstance(
                self.reader, HebbianMemory):
            stream = self._stream
            keys = self.reader.encode(hidden[0])
            for t in range(T):
                p = self._cursor + t
                if p + 1 >= len(stream):
                    break
                self.reader.write_one(keys[t], int(stream[p + 1]))
            self._cursor += T

        if self.beta != 0.0 and self._decode_steps >= self.boost_gate:
            if isinstance(self.reader, NgramDict):
                tail = [t for t in self._context_ids
                        if t not in self.tail_skip_ids]
                ids, scores = self.reader.read_window(tail)
                ids = ids.to(hidden.device)
                scores = scores.to(hidden.device)
            else:
                ids, scores = self.reader.read(
                    hidden[0, -1], normalize_rows=self.normalize_rows,
                    center=self.center)
                ids = ids.to(hidden.device)
                scores = scores.to(hidden.device)
            if ids.numel() > 0:
                boost = torch.zeros(module.out_features, device=hidden.device,
                                    dtype=torch.float32)
                boost.index_add_(0, ids, scores)
                self._boost = self.beta * boost
            else:
                self._boost = None
        if not self.writing and T == 1:
            self._decode_steps += 1
        return None

    @torch.no_grad()
    def _post_hook(self, module, args, output):
        self.last_boost = self._boost
        if self._boost is None or not self.enabled:
            return None
        out = output.clone()
        out[:, -1, :] += self._boost.to(out.dtype)
        self._boost = None
        return out


class StreamSession:
    """One model + one KV budget. Clones of the end-of-stream cache serve
    each query, so queries never see each other.

    Eviction is StreamingLLM-style: the first `sinks` tokens are never
    evicted (instrument validation 2026-08-14: naive tail-only eviction
    collapses Qwen3-0.6B into degenerate repetitions — the attention-sink
    phenomenon of Xiao et al. 2023; 4 kept sinks restore sane output).
    RoPE positions are baked into K at write time, so both kept spans carry
    their true absolute positions across the eviction gap."""

    def __init__(self, model, tokenizer, injector: MemoryInjector | None,
                 kv_budget: int | None, device: str = "cuda", chunk: int = 512,
                 sinks: int = 8):
        self.model = model
        self.tokenizer = tokenizer
        self.injector = injector
        self.kv_budget = kv_budget
        self.device = device
        self.chunk = chunk
        self.sinks = sinks
        self.reset()

    def reset(self) -> None:
        from transformers import DynamicCache
        self.cache = DynamicCache()
        self.pos = 0            # absolute position of next token
        self.ids: list[int] = []

    @staticmethod
    def _crop_to(cache, budget: int, sinks: int = 8) -> None:
        L = cache.get_seq_length()
        if L <= budget:
            return
        keep_tail = budget - sinks
        assert keep_tail > 0, "budget must exceed sink count"
        for layer in cache.layers:
            k, v = layer.keys, layer.values
            if sinks > 0:
                layer.keys = torch.cat(
                    [k[:, :, :sinks], k[:, :, L - keep_tail:]], dim=2).contiguous()
                layer.values = torch.cat(
                    [v[:, :, :sinks], v[:, :, L - keep_tail:]], dim=2).contiguous()
            else:
                layer.keys = k[:, :, L - keep_tail:].contiguous()
                layer.values = v[:, :, L - keep_tail:].contiguous()

    def _crop(self) -> None:
        if self.kv_budget is not None:
            self._crop_to(self.cache, self.kv_budget, self.sinks)

    @torch.no_grad()
    def forward_chunk(self, ids: list[int], writing: bool = False) -> None:
        self.pos = self.forward_chunk_into(self.cache, self.pos, self.ids,
                                           ids, writing=writing)
        self.ids.extend(ids)

    @torch.no_grad()
    def forward_chunk_into(self, cache, pos: int, context: list[int],
                           ids: list[int], writing: bool = False) -> int:
        """Forward `ids` into an arbitrary cache; returns new abs position.
        `context` is the full id history consumed so far (injector tail)."""
        t = torch.tensor([ids], device=self.device, dtype=torch.long)
        L = cache.get_seq_length()
        T = len(ids)
        if self.injector is not None:
            self.injector.writing = writing
            self.injector.set_context_ids(context)
        self.model(
            input_ids=t,
            position_ids=torch.arange(pos, pos + T,
                                      device=self.device).unsqueeze(0),
            cache_position=torch.arange(L, L + T, device=self.device),
            past_key_values=cache,
            use_cache=True,
        )
        return pos + T

    @torch.no_grad()
    def prefill_stream(self, stream_ids: list[int]) -> None:
        """Read the stream under the KV budget, writing to the reader."""
        if self.injector is not None:
            self.injector.set_stream(torch.tensor(stream_ids, dtype=torch.long))
            old_beta = self.injector.beta
            self.injector.beta = 0.0  # no boost during writes
        for i in range(0, len(stream_ids), self.chunk):
            self.forward_chunk(stream_ids[i:i + self.chunk], writing=True)
            self._crop()
        if self.injector is not None:
            self.injector.writing = False
            self.injector.beta = old_beta

    @torch.no_grad()
    def clone_cache(self):
        from transformers import DynamicCache
        new = DynamicCache()
        for i, layer in enumerate(self.cache.layers):
            new.update(layer.keys.clone(), layer.values.clone(), i)
        return new, self.pos, list(self.ids)

    @torch.no_grad()
    def decode_query(self, query_ids: list[int], max_new: int = 16,
                     target_first_id: int | None = None,
                     cache=None, pos: int | None = None,
                     ids: list[int] | None = None):
        """Greedy decode from a (possibly cloned) cache. Returns stats."""
        if cache is None:
            cache, pos, ids = self.cache, self.pos, list(self.ids)
        cache_len = cache.get_seq_length()
        context = list(ids)
        gen: list[int] = []
        steps = []
        cur = query_ids
        if self.injector is not None:
            self.injector.begin_decode()
        while len(gen) < max_new:
            t = torch.tensor([cur], device=self.device, dtype=torch.long)
            L = cache.get_seq_length()
            T = len(cur)
            if self.injector is not None:
                self.injector.writing = False
                self.injector.set_context_ids(context)
            out = self.model(
                input_ids=t,
                position_ids=torch.arange(pos, pos + T,
                                          device=self.device).unsqueeze(0),
                cache_position=torch.arange(L, L + T, device=self.device),
                past_key_values=cache,
                use_cache=True,
            )
            pos += T
            context.extend(cur)
            logits_boosted = out.logits[0, -1].float()
            boost = self.injector.last_boost if self.injector is not None else None
            if boost is not None:
                logits_base = logits_boosted - boost.float()
            else:
                logits_base = logits_boosted.clone()
            p_b = F.softmax(logits_base, dim=-1)
            p_g = F.softmax(logits_boosted, dim=-1)
            tok = int(logits_boosted.argmax())
            step = {
                "tok": tok,
                "base_argmax": int(logits_base.argmax()),
                "kl": float((p_g * (p_g.log() - p_b.log())).sum()),
                "boost_l2": float(boost.norm()) if boost is not None else 0.0,
            }
            if target_first_id is not None:
                rank = int((logits_boosted > logits_boosted[target_first_id])
                           .sum()) + 1
                step["tgt_rank"] = rank
                step["tgt_p_base"] = float(p_b[target_first_id])
                step["tgt_p_boost"] = float(p_g[target_first_id])
            steps.append(step)
            gen.append(tok)
            cur = [tok]
        return {"gen": gen, "steps": steps}
