"""Unit tests for token-trie path scoring and ANOVA main-effects debiasing."""

from __future__ import annotations

import numpy as np

from seiji_seikana.distill.fusion import (
    copy_index,
    disagreement_weight,
    fit_fusion_weights,
    jsd_bits,
    main_effects,
    softmax_np,
)
from seiji_seikana.distill.path_scoring import build_tree


def test_build_tree_prefix_sharing_and_ancestors() -> None:
    sent = [10, 11, 12]
    paths = [
        [20, 21, 99],
        [20, 22, 99],
        [30, 31, 99],
    ]
    toks, _parent, _depth, anc, leaves, root = build_tree(sent, paths)
    assert root == 2
    assert len(leaves) == 3
    # Shared prefix token `20` should be merged into a single node (3 + 1 + 2 + 2 + 3 = 11 nodes)
    assert len(toks) == 11
    # Every leaf must attend to the entire sentence chain [0, 1, 2]
    for lf in leaves:
        assert anc[lf, 0] and anc[lf, 1] and anc[lf, 2]
    # Disjoint branches must NEVER attend to each other
    assert not anc[leaves[0], leaves[1]]
    assert not anc[leaves[1], leaves[0]]
    assert not anc[leaves[0], leaves[2]]


def test_main_effects_removes_copying_bias() -> None:
    # True utilities for two binary spans: span 0 prefers cand 0 (+1.5 vs -1.5),
    # span 1 prefers cand 1 (-1.2 vs +1.2). Add massive copying interaction (+4.0 when c0 == c1)!
    u0_true = np.array([1.5, -1.5])
    u1_true = np.array([-1.2, 1.2])
    copy_bias = 4.0

    table = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            table[i, j] = u0_true[i] + u1_true[j] + (copy_bias if i == j else 0.0)

    # Confirm raw greedy / copy_index detects the copying bias!
    assert copy_index(table.ravel(), [2, 2], 0, 1) == copy_bias
    # Main effects MUST recover exact true centered utilities despite huge copy bias!
    eff0, eff1 = main_effects(table.ravel(), [2, 2])
    assert np.allclose(eff0, u0_true, atol=1e-12)
    assert np.allclose(eff1, u1_true, atol=1e-12)


def test_fusion_and_disagreement_weights() -> None:
    p = softmax_np(np.array([2.0, 0.0]))
    q_same = softmax_np(np.array([2.0, 0.0]))
    q_flip = softmax_np(np.array([0.0, 2.0]))
    assert jsd_bits(p, q_same) < 1e-9
    assert disagreement_weight(p, q_same) > 0.999
    assert disagreement_weight(p, q_flip) == 0.0

    # Fit fusion weights on synthetic spans where 8B is sharper than 4B
    rng = np.random.default_rng(0)
    u4s, u8s, prs, golds = [], [], [], []
    for _ in range(100):
        g = int(rng.integers(0, 2))
        u8 = np.array([1.5, -1.5]) if g == 0 else np.array([-1.5, 1.5])
        u4 = 0.2 * u8 + rng.normal(0, 0.5, size=2)
        pr = np.array([0.0, 0.0])
        u4s.append(u4)
        u8s.append(u8)
        prs.append(pr)
        golds.append(g)
    w = fit_fusion_weights(u4s, u8s, prs, golds)
    assert w.b_8b > w.a_4b
