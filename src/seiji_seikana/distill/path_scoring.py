"""Prefix-cached token-trie path scoring for autoregressive Qwen3/Swallow teachers.

Scores every Cartesian lattice path of a sentence in ONE batched forward pass:
  1. Re-tokenizes each complete path string (+ <|im_end|>) so BPE cross-span merges
     are 100% exact.
  2. Collapses shared prefixes into a token trie (`build_tree`).
  3. Packs multiple trees into rows of <= max_row_len tokens with a block-diagonal
     ancestor attention mask against a precomputed prefix KV cache.
  4. Extracts exact debiased span utilities via `main_effects()`.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from seiji_seikana.distill.fusion import main_effects
from seiji_seikana.models.constrained import PROMPT_PREFIX
from seiji_seikana.orthography.profile import OrthographyProfile
from seiji_seikana.orthography.symbolic import LatticeSpan


def build_tree(
    sentence_ids: list[int],
    path_ids: list[list[int]],
) -> tuple[list[int], list[int], list[int], np.ndarray, list[int], int]:
    """Build a token trie rooted at the end of `sentence_ids` over `path_ids`.

    Returns: (toks, parent, depth, anc_mask, leaf_nodes, root_idx).
    """
    toks = list(sentence_ids)
    parent = list(range(-1, len(sentence_ids) - 1))
    root = len(toks) - 1
    child: dict[tuple[int, int], int] = {}
    leaves: list[int] = []

    for p in path_ids:
        node = root
        for t in p:
            key = (node, t)
            if key not in child:
                toks.append(t)
                parent.append(node)
                child[key] = len(toks) - 1
            node = child[key]
        leaves.append(node)

    n = len(toks)
    depth: list[int] = []
    anc = np.zeros((n, n), dtype=bool)
    for i, par in enumerate(parent):
        depth.append(0 if par < 0 else depth[par] + 1)
        if par >= 0:
            anc[i] = anc[par]
        anc[i, i] = True

    return toks, parent, depth, anc, leaves, root


def _clone_cache_for_batch(prefix_cache: DynamicCache, batch_size: int) -> DynamicCache:
    """Repeat a batch-1 DynamicCache along dim 0 without mutating the source cache."""
    cloned = DynamicCache()
    if hasattr(prefix_cache, "layers"):
        for layer_idx, layer in enumerate(prefix_cache.layers):
            k = layer.keys.repeat(batch_size, 1, 1, 1)
            v = layer.values.repeat(batch_size, 1, 1, 1)
            cloned.update(k, v, layer_idx)
    else:
        for layer_idx, (k, v) in enumerate(
            zip(prefix_cache.key_cache, prefix_cache.value_cache, strict=True)
        ):
            cloned.update(
                k.repeat(batch_size, 1, 1, 1),
                v.repeat(batch_size, 1, 1, 1),
                layer_idx,
            )
    return cloned


class TeacherPathScorer:
    """Prefix-cached token-trie scorer for Qwen3 / Swallow causal LM teachers."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_row_len: int = 512,
        max_paths: int = 32,
        device: str | torch.device = "cuda",
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.max_row_len = max_row_len
        self.max_paths = max_paths
        self.device = torch.device(device)
        self._prefix_caches: dict[str, tuple[DynamicCache, int]] = {}
        self._im_end_id = self._resolve_im_end()

    def _resolve_im_end(self) -> int:
        eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(eos, int) and eos >= 0:
            return eos
        return int(self.tok.eos_token_id)

    def _get_prefix_cache(self, profile: OrthographyProfile) -> tuple[DynamicCache, int]:
        ctrl = profile.to_control_tokens()
        if ctrl in self._prefix_caches:
            return self._prefix_caches[ctrl]

        # Build exact completion prefix matching training & constrained.py:
        # "{PROMPT_PREFIX}{ctrl}\n"
        prefix_str = f"{PROMPT_PREFIX}{ctrl}\n"
        prefix_ids = self.tok(prefix_str, add_special_tokens=False)["input_ids"]
        inp = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(input_ids=inp, use_cache=True)
        cache = out.past_key_values
        self._prefix_caches[ctrl] = (cache, len(prefix_ids))
        return cache, len(prefix_ids)

    def _encode_sentence_and_paths(
        self,
        modern: str,
        spans: list[LatticeSpan],
        cand_lists: list[list[str]],
    ) -> tuple[list[int], list[list[int]], list[int]] | None:
        """Tokenize `{modern}<|im_end|>\n<|im_start|>assistant\n` and all full path strings."""
        sizes = [len(c) for c in cand_lists]
        total_paths = 1
        for sz in sizes:
            total_paths *= sz
        if total_paths == 0 or total_paths > self.max_paths:
            return None

        sent_str = f"{modern}\n→\n"
        sent_ids = self.tok(sent_str, add_special_tokens=False)["input_ids"]

        # Map ambiguous span indices into full span sequence
        amb_pos = [i for i, sp in enumerate(spans) if sp.is_ambiguous]
        if len(amb_pos) < len(cand_lists):
            return None
        amb_pos = amb_pos[: len(cand_lists)]

        base_parts = [sp.best for sp in spans]
        path_ids: list[list[int]] = []
        for combo in itertools.product(*cand_lists):
            parts = list(base_parts)
            for sp_i, form in zip(amb_pos, combo, strict=True):
                parts[sp_i] = form
            full_str = "".join(parts)
            ids = self.tok(full_str, add_special_tokens=False)["input_ids"] + [self._im_end_id]
            path_ids.append(ids)

        return sent_ids, path_ids, sizes

    @torch.no_grad()
    def score_batch(
        self,
        items: list[tuple[str, list[LatticeSpan], list[list[str]]]],
        profile: OrthographyProfile,
    ) -> list[tuple[np.ndarray, list[np.ndarray]] | None]:
        """Score a batch of (modern, spans, cand_lists) items.

        Returns a list aligned with `items`; each entry is `(path_ll, main_effect_list)`
        or `None` if skipped (> max_paths or > max_row_len).
        """
        prefix_cache, prefix_len = self._get_prefix_cache(profile)
        results: list[tuple[np.ndarray, list[np.ndarray]] | None] = [None] * len(items)

        # Build trees for valid items
        trees: list[tuple[int, list[int], list[int], list[int], np.ndarray, list[int], int, list[int]]] = []
        for idx, (modern, spans, cand_lists) in enumerate(items):
            enc = self._encode_sentence_and_paths(modern, spans, cand_lists)
            if enc is None:
                continue
            sent_ids, path_ids, sizes = enc
            toks, parent, depth, anc, leaves, root = build_tree(sent_ids, path_ids)
            if len(toks) > self.max_row_len:
                continue
            trees.append((idx, toks, parent, depth, anc, leaves, root, sizes))

        if not trees:
            return results

        # Greedy bin-pack trees into rows of <= max_row_len
        rows: list[list[tuple[int, list[int], list[int], list[int], np.ndarray, list[int], int, list[int]]]] = []
        cur_row: list = []
        cur_len = 0
        for tr in trees:
            tlen = len(tr[1])
            if cur_row and cur_len + tlen > self.max_row_len:
                rows.append(cur_row)
                cur_row = []
                cur_len = 0
            cur_row.append(tr)
            cur_len += tlen
        if cur_row:
            rows.append(cur_row)

        # Process packed rows in GPU mini-batches of 4 rows (keeps VRAM well under 11 GB)
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self._im_end_id
        unwrapped = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        lm_head = unwrapped.get_output_embeddings()
        base_model = getattr(unwrapped, "model", unwrapped)

        for r_start in range(0, len(rows), 4):
            chunk_rows = rows[r_start : r_start + 4]
            bsz = len(chunk_rows)
            max_l = max(sum(len(tr[1]) for tr in row) for row in chunk_rows)

            inp_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
            pos_ids = torch.zeros((bsz, max_l), dtype=torch.long)
            # Additive 4D float mask: 0.0 allowed, -inf masked; prefix columns ALWAYS allowed (even for pad -> no NaN!)
            mask = torch.full((bsz, 1, max_l, prefix_len + max_l), float("-inf"), dtype=torch.float32)
            mask[:, :, :, :prefix_len] = 0.0

            row_meta: list[list[tuple[int, int, list[int], list[int], int, list[int], list[int]]]] = []
            for r_i, row in enumerate(chunk_rows):
                off = 0
                meta_r = []
                for idx, toks, parent, depth, anc, leaves, root, sizes in row:
                    tlen = len(toks)
                    inp_ids[r_i, off : off + tlen] = torch.tensor(toks, dtype=torch.long)
                    pos_ids[r_i, off : off + tlen] = torch.tensor(
                        [prefix_len + d for d in depth], dtype=torch.long
                    )
                    anc_t = torch.from_numpy(anc)
                    block = torch.where(anc_t, 0.0, float("-inf"))
                    mask[r_i, 0, off : off + tlen, prefix_len + off : prefix_len + off + tlen] = block
                    meta_r.append((idx, off, toks, parent, root, leaves, sizes))
                    off += tlen
                row_meta.append(meta_r)

            cache_b = _clone_cache_for_batch(prefix_cache, bsz)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Call transformer backbone directly so we only run lm_head on completion parent tokens!
                out = base_model(
                    input_ids=inp_ids.to(self.device),
                    attention_mask=mask.to(self.device, dtype=torch.bfloat16),
                    position_ids=pos_ids.to(self.device),
                    past_key_values=cache_b,
                    use_cache=False,
                )
                hidden = out.last_hidden_state  # [B, max_l, D]

            # Gather ONLY unique completion-parent positions for chunked lm_head (zero VRAM spike!)
            parent_coords: list[tuple[int, int]] = []
            coord_to_idx: dict[tuple[int, int], int] = {}
            for r_i, meta_r in enumerate(row_meta):
                for _idx, off, toks, parent, root, _leaves, _sizes in meta_r:
                    for node in range(root + 1, len(toks)):
                        par_pos = off + parent[node]
                        key = (r_i, par_pos)
                        if key not in coord_to_idx:
                            coord_to_idx[key] = len(parent_coords)
                            parent_coords.append(key)

            if not parent_coords:
                continue

            # Collect edge lookups per parent row index
            edges_by_par: list[list[tuple[int, int, int]]] = [[] for _ in range(len(parent_coords))]
            flat_meta: list[tuple[int, int, list[int], list[int], int, list[int], list[int]]] = []
            for r_i, meta_r in enumerate(row_meta):
                for m_item in meta_r:
                    m_id = len(flat_meta)
                    flat_meta.append(m_item)
                    _idx, off, toks, parent, root, _leaves, _sizes = m_item
                    for node in range(root + 1, len(toks)):
                        par_pos = off + parent[node]
                        p_idx = coord_to_idx[(r_i, par_pos)]
                        edges_by_par[p_idx].append((m_id, node, toks[node]))

            node_edge_lp: list[dict[int, float]] = [{} for _ in flat_meta]
            chunk_m = 128
            for c_start in range(0, len(parent_coords), chunk_m):
                c_end = min(c_start + chunk_m, len(parent_coords))
                c_coords = parent_coords[c_start:c_end]
                b_idx = torch.tensor([c[0] for c in c_coords], dtype=torch.long, device=self.device)
                t_idx = torch.tensor([c[1] for c in c_coords], dtype=torch.long, device=self.device)
                par_h = hidden[b_idx, t_idx]  # [<=128, D]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    par_logits = lm_head(par_h).float()  # [<=128, V] (~75 MB)
                par_logp = F.log_softmax(par_logits, dim=-1)

                loc_rows: list[int] = []
                loc_toks: list[int] = []
                loc_refs: list[tuple[int, int]] = []
                for p_local, p_global in enumerate(range(c_start, c_end)):
                    for m_id, node, tok_id in edges_by_par[p_global]:
                        loc_rows.append(p_local)
                        loc_toks.append(tok_id)
                        loc_refs.append((m_id, node))
                if loc_rows:
                    er_t = torch.tensor(loc_rows, dtype=torch.long, device=self.device)
                    et_t = torch.tensor(loc_toks, dtype=torch.long, device=self.device)
                    vals = par_logp[er_t, et_t].cpu().numpy()
                    for (m_id, node), val in zip(loc_refs, vals, strict=True):
                        node_edge_lp[m_id][node] = float(val)
                del par_logits, par_logp

            for m_id, (idx, _off, toks, parent, root, leaves, sizes) in enumerate(flat_meta):
                cum = np.zeros(len(toks), dtype=np.float64)
                elps = node_edge_lp[m_id]
                for node in range(root + 1, len(toks)):
                    cum[node] = cum[parent[node]] + elps[node]
                path_ll = np.array([cum[lf] for lf in leaves], dtype=np.float64)
                results[idx] = (path_ll, main_effects(path_ll, sizes))

        return results
