"""Candidate store (corpus count prior + modern kanji glosses + profile gating)
and exact DP lattice alignment utilities.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from seiji_seikana.orthography.profile import (
    PROFILE_STANDARD,
    JionMode,
    KakikaeMode,
    OrthographyProfile,
)
from seiji_seikana.orthography.projections import apply_projections
from seiji_seikana.orthography.symbolic import (
    PROC_DIR,
    LatticeSpan,
    build_lattice,
)

DEFAULT_CANDIDATE_STORE = PROC_DIR / "candidate_store.sqlite"
NULL_FORM = "∅"


@dataclass(frozen=True)
class Candidate:
    """One scored candidate for an ambiguous lattice span."""

    form: str
    gloss: str
    log_prior: float
    allowed: bool


def align_lattice(spans: list[LatticeSpan], gold: str) -> list[int] | None:
    """Exact dynamic-programming alignment of `gold` target text against `spans`.

    Returns the list of chosen candidate indices (one per span) if `gold` is
    reachable in the lattice, else ``None``.
    """
    n_gold = len(gold)
    # dp maps current char offset in gold -> (prev_offset, cand_idx)
    layers: list[dict[int, tuple[int, int]]] = [{0: (-1, -1)}]
    for sp in spans:
        prev = layers[-1]
        if not prev:
            return None
        nxt: dict[int, tuple[int, int]] = {}
        for pos in prev:
            for ci, cand in enumerate(sp.candidates):
                clen = len(cand)
                end = pos + clen
                if (
                    end <= n_gold
                    and gold[pos:end] == cand
                    and (end not in nxt or ci < nxt[end][1])
                ):
                    nxt[end] = (pos, ci)
        layers.append(nxt)

    if n_gold not in layers[-1]:
        return None

    chosen = [0] * len(spans)
    cur = n_gold
    for i in range(len(spans), 0, -1):
        prev_pos, ci = layers[i][cur]
        chosen[i - 1] = ci
        cur = prev_pos
    return chosen


class CandidateStore:
    """Read-only SQLite store: cand(source, form, n_gold, n_lex, jion, kakikae_tier, gloss)."""

    def __init__(
        self,
        path: Path = DEFAULT_CANDIDATE_STORE,
        alpha: float = 4.0,
        null_logit: float = -4.0,
    ) -> None:
        self.path = Path(path)
        self._db: sqlite3.Connection | None = None
        if self.path.exists():
            self._db = sqlite3.connect(
                f"file:{self.path}?mode=ro", uri=True, check_same_thread=False
            )
        self._cache: dict[str, dict[str, tuple[int, int, int, str, str]]] = {}
        self.alpha = alpha
        self.null_logit = null_logit

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def _rows(self, source: str) -> dict[str, tuple[int, int, int, str, str]]:
        if source not in self._cache:
            if self._db is None:
                self._cache[source] = {}
            else:
                self._cache[source] = {
                    f: (int(n), int(m), int(j), t or "", g or "")
                    for f, n, m, j, t, g in self._db.execute(
                        "SELECT form, n_gold, n_lex, jion, kakikae_tier, gloss "
                        "FROM cand WHERE source = ?",
                        (source,),
                    )
                }
        return self._cache[source]

    def candidates(
        self,
        span: LatticeSpan,
        profile: OrthographyProfile = PROFILE_STANDARD,
    ) -> list[Candidate]:
        """Return profile-filtered candidates with Dirichlet-smoothed log priors + NULL_FORM."""
        rows = self._rows(span.source)
        forms = list(dict.fromkeys(span.candidates))
        blank = (0, 0, 0, "", "")

        # Smooth lexicon count gently with log1p and preserve lattice's POS-aware top candidate
        # when corpus n_gold counts are sparse/zero (prevents rare nikkoku2 counts hijacking よい/じゃ)
        lex = {
            f: 1.0 + 0.35 * math.log1p(rows.get(f, blank)[1]) + (1.5 if idx == 0 else 0.0)
            for idx, f in enumerate(forms)
        }
        # POS/reason-aware prior adjustment:
        # When Sudachi explicitly distinguishes noun 餘 (kanji_1toN_ambig, e.g. その余の)
        # from first-person pronoun 余 (pronoun_yo), don't let global pronoun counts drown the noun!
        use_global_counts = not (
            span.source in ("余", "予") and span.reason == "kanji_1toN_ambig"
        )
        n_tot = sum(rows.get(f, blank)[0] for f in forms) if use_global_counts else 0
        z = sum(lex.values())

        out: list[Candidate] = []
        for f in forms:
            n, _, jion, tier, gloss = rows.get(f, blank)
            if not use_global_counts:
                n = 0
            if not gloss:
                # Synthesize rich glosses for mixed-prefix compounds (e.g. ふじ棚 -> 藤・棚 vs 富士・棚)
                for pref in ("ふじ", "あい", "こい", "みず", "おり"):
                    if span.source.startswith(pref) and len(span.source) > len(pref):
                        rest = span.source[len(pref) :]
                        if f.endswith(rest) and len(f) > len(rest):
                            f_pref = f[: -len(rest)]
                            p_row = self._rows(pref).get(f_pref)
                            if p_row and p_row[4]:
                                gloss = f"{p_row[4]}・{rest}"
                                break
            p = (n + self.alpha * lex[f] / z) / (n_tot + self.alpha)
            log_p = max(math.log(max(p, 1e-12)), -3.0)
            ok = not (jion and profile.jion == JionMode.OFF and f != span.source)
            ok = ok and not (tier and profile.kakikae == KakikaeMode.OFF)
            ok = ok and not (tier == "strict" and profile.kakikae != KakikaeMode.STRICT)
            out.append(Candidate(f, gloss or span.source, log_p, ok))

        if not any(c.allowed for c in out):
            out = [replace(c, allowed=True) for c in out]
        return [*out, Candidate(NULL_FORM, "該当なし", self.null_logit, True)]

    def best_candidate(
        self,
        span: LatticeSpan,
        profile: OrthographyProfile = PROFILE_STANDARD,
    ) -> str:
        """Select highest-prior allowed candidate for `span`."""
        if not span.is_ambiguous:
            return span.best
        cands = [c for c in self.candidates(span, profile)[:-1] if c.allowed]
        if not cands:
            return span.best
        return max(cands, key=lambda c: c.log_prior).form


@lru_cache(maxsize=1)
def get_default_store() -> CandidateStore:
    return CandidateStore(DEFAULT_CANDIDATE_STORE)


def convert_with_prior(
    text: str,
    profile: OrthographyProfile = PROFILE_STANDARD,
    store: CandidateStore | None = None,
) -> str:
    """Convert modern Japanese using lattice + empirical corpus count prior."""
    st = store if store is not None else get_default_store()
    spans = build_lattice(text, profile)
    canonical = "".join(st.best_candidate(s, profile) for s in spans)
    return apply_projections(canonical, profile)
