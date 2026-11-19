"""Unit tests for the GAMformer model (binning, additive output) and the shape-function scores.

Run from the repo root:  PYTHONPATH=. pytest tests/test_gamformer.py
"""
import math

import pytest
import torch

from utils.fs.gam_importance import gam_importance
from utils.tfm.gamformer import GAMformerConfig, GAMformerModel, bin_features

torch.manual_seed(0)


def small_model(**kw):
    cfg = GAMformerConfig(embedding_size=32, num_attention_heads=4, mlp_hidden_size=64, num_layers=2,
                          n_bins=8, max_classes=4, decoder_hidden_size=32, **kw)
    torch.manual_seed(0)
    return GAMformerModel(cfg).eval()


def task(B=2, R=40, D=5, split=30, n_classes=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, R, D, generator=g)
    y = torch.randint(0, n_classes, (B, R), generator=g)
    return x, y, split


# ------------------------------------------------------------------------------- binning
def test_bins_onehot_and_monotone():
    x, _, split = task()
    oh, edges = bin_features(x, 8, split)
    assert oh.shape == (*x.shape, 8)
    assert torch.all(oh.sum(-1) == 1)
    idx = oh.argmax(-1)
    for b in range(x.shape[0]):
        for j in range(x.shape[2]):
            order = torch.argsort(x[b, :, j])
            assert torch.all(torch.diff(idx[b, order, j]) >= 0), "bin index must be monotone in x"
    assert torch.all(torch.diff(edges, dim=-1) >= 0)


def test_bins_use_train_rows_only():
    x, _, split = task()
    oh1, e1 = bin_features(x, 8, split)
    x2 = x.clone()
    r = torch.randn_like(x2[:, split:])
    x2[:, split:] = torch.sign(r) * (1000 + r.abs())             # change only test rows, far outside
    oh2, e2 = bin_features(x2, 8, split)
    assert torch.equal(e1, e2)
    assert torch.equal(oh1[:, :split], oh2[:, :split])
    # extreme test values land in the edge bins
    assert torch.all((oh2[:, split:].argmax(-1) == 0) | (oh2[:, split:].argmax(-1) == 7))


def test_bins_roughly_balanced_on_train():
    x = torch.randn(1, 800, 3)
    oh, _ = bin_features(x, 8, 800)
    frac = oh.sum(1) / 800
    assert torch.allclose(frac, torch.full_like(frac, 1 / 8), atol=0.01)


def test_bins_constant_and_nan_columns():
    x = torch.randn(1, 20, 3)
    x[..., 0] = 3.0                      # constant column
    x[0, :5, 1] = float("nan")           # some NaNs
    oh, edges = bin_features(x, 8, 15)
    assert torch.isfinite(edges).all()
    assert torch.all(oh.sum(-1) == 1)
    assert len(oh[0, :, 0].argmax(-1).unique()) == 1           # constant -> a single bin
    assert torch.all(oh[0, :5, 1].argmax(-1) == 0)             # NaN -> bin 0


def test_bins_respect_row_mask():
    x = torch.randn(1, 20, 2)
    x_pad = x.clone(); x_pad[0, 10:15] = 1e6
    rm = torch.ones(1, 20, dtype=torch.bool); rm[0, 10:15] = False
    _, e_masked = bin_features(x_pad, 4, 15, row_mask=rm)
    _, e_ref = bin_features(torch.cat([x[:, :10], x[:, 15:]], 1), 4, 10)
    assert torch.allclose(e_masked, e_ref)


# ------------------------------------------------------------------------------- additivity
def test_logits_equal_sum_of_shapes():
    m = small_model()
    x, y, split = task()
    with torch.no_grad():
        logits = m((x, y[:, :split]), train_test_split_index=split)
        g = m.shape_functions(x, y, split)
    S, b, cm = g["shapes"], g["intercept"], g["class_mask"]
    idx = g["onehot"].argmax(-1)                                   # (B, R, D)
    B, R, D = idx.shape
    for bi in range(B):
        for r in range(split, R):
            manual = b[bi].clone()
            for j in range(D):
                manual += S[bi, j, idx[bi, r, j]]
            manual = manual.masked_fill(~cm[bi], -1e9)
            assert torch.allclose(logits[bi, r - split], manual, atol=1e-5)


def test_perturbing_one_feature_changes_logits_by_its_shape_only():
    m = small_model()
    x, y, split = task(B=1)
    with torch.no_grad():
        g = m.shape_functions(x, y, split)
        l0 = m((x, y[:, :split]), split)
        x2 = x.clone()
        r, k = split + 2, 3
        old_bin = g["onehot"][0, r, k].argmax()
        new_bin = (old_bin + 4) % 8
        x2[0, r, k] = g["edges"][0, k, new_bin - 1] + 1e-4 if new_bin > 0 else g["edges"][0, k, 0] - 1.0
        l1 = m((x2, y[:, :split]), split)
    cm = g["class_mask"][0]
    delta = (l1 - l0)[0, r - split][cm]
    expected = (g["shapes"][0, k, new_bin] - g["shapes"][0, k, old_bin])[cm]
    assert torch.allclose(delta, expected, atol=1e-5)
    others = torch.ones(l0.shape[1], dtype=torch.bool); others[r - split] = False
    assert torch.equal(l0[0, others], l1[0, others])            # other rows untouched


def test_test_rows_do_not_influence_shapes():
    m = small_model()
    x, y, split = task()
    x2 = x.clone(); x2[:, split:] = torch.randn_like(x2[:, split:])
    with torch.no_grad():
        s1 = m.shape_functions(x, y, split)["shapes"]
        s2 = m.shape_functions(x2, y, split)["shapes"]
    assert torch.equal(s1, s2)


def test_centering_keeps_probabilities_and_zero_means():
    m = small_model()
    x, y, split = task()
    with torch.no_grad():
        gc = m.shape_functions(x, y, split, center=True)
        gr = m.shape_functions(x, y, split, center=False)
    oh = gc["onehot"][:, split:]
    pc = torch.softmax(m.additive_logits(oh, gc["shapes"], gc["intercept"], gc["class_mask"]), -1)
    pr = torch.softmax(m.additive_logits(oh, gr["shapes"], gr["intercept"], gr["class_mask"]), -1)
    assert torch.allclose(pc, pr, atol=1e-5)
    # each centered f_j has zero mean over the train rows, per class
    p = gc["onehot"][:, :split].mean(1)
    mean_f = torch.einsum("bdk,bdkc->bdc", p, gc["shapes"])
    assert mean_f.abs().max() < 1e-5


def test_absent_classes_and_feature_mask():
    m = small_model()
    x, y, split = task(n_classes=2)                       # classes 2,3 absent (max_classes=4)
    fmask = torch.tensor([[True, True, True, False, False]] * 2)
    with torch.no_grad():
        logits = m((x, y[:, :split]), split, feature_mask=fmask)
        g = m.shape_functions(x, y, split, feature_mask=fmask)
        imp = m((x, y[:, :split]), split, return_feature_importance=True, feature_mask=fmask)
    assert torch.all(logits[..., 2:] < -1e8)
    assert torch.all(g["shapes"][:, 3:] == 0)
    assert imp.shape == (2, 5) and torch.all(imp[:, 3:] == 0) and torch.all(imp[:, :3] > 0)


def test_ignored_tasks_and_backward():
    m = small_model().train()
    x, y, split = task()
    y[1] = -100                                            # invalid prior task
    logits = m((x, y[:, :split]), split)
    target = y[:, split:]
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 4), target.reshape(-1), ignore_index=-100)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_forward_signature_matches_nanotabpfn():
    m = small_model()
    x, y, _ = task(B=1, R=50)
    with torch.no_grad():
        imp = m((x, y.float()), train_test_split_index=50, return_feature_importance=True,
                row_mask=torch.ones(1, 50, dtype=torch.bool), feature_mask=torch.ones(1, 5, dtype=torch.bool))
    assert imp.shape == (1, 5) and torch.isfinite(imp).all()


def test_context_only_layer_matches_nanotabpfn_layer():
    from utils.tfm.gamformer import ContextOnlyEncoderLayer
    from utils.tfm.nanoTabPFN import TransformerEncoderLayer
    torch.manual_seed(0)
    ref = TransformerEncoderLayer(32, 4, 64).eval()
    ours = ContextOnlyEncoderLayer(32, 4, 64).eval()
    ours.load_state_dict(ref.state_dict())
    x = torch.randn(2, 12, 5, 32)
    with torch.no_grad():
        assert torch.allclose(ours(x, 12), ref(x, 12), atol=1e-6)


# ------------------------------------------------------------------------------- scores
def hand_case():
    # 1 task, 2 features, 3 bins, 2 classes; 4 train rows
    shapes = torch.zeros(1, 2, 3, 2)
    shapes[0, 0, :, 0] = torch.tensor([-1.0, 0.5, 2.0]); shapes[0, 0, :, 1] = torch.tensor([1.0, -0.5, -2.0])
    shapes[0, 1, :, 0] = torch.tensor([0.1, -0.1, 9.0]); shapes[0, 1, :, 1] = torch.tensor([0.3, 0.3, 0.3])
    bins = torch.tensor([[[0, 0], [1, 1], [1, 0], [2, 1]]])     # (1, 4 rows, 2 features); f1 never in bin 2
    onehot = torch.nn.functional.one_hot(bins, 3).float()
    return shapes, onehot


def test_mean_abs_by_hand():
    shapes, oh = hand_case()
    imp = gam_importance(shapes, oh, score="mean_abs", class_agg="mean")
    # f0: rows in bins 0,1,1,2 -> |.| class0 (1+.5+.5+2)/4=1.0, class1 same -> 1.0
    # f1: rows in bins 0,1,0,1 -> class0 (.1+.1+.1+.1)/4=.1, class1 .3 -> mean .2
    assert torch.allclose(imp, torch.tensor([[1.0, 0.2]]))
    imp_max = gam_importance(shapes, oh, score="mean_abs", class_agg="max")
    assert torch.allclose(imp_max, torch.tensor([[1.0, 0.3]]))


def test_range_uses_occupied_bins_only():
    shapes, oh = hand_case()
    imp = gam_importance(shapes, oh, score="range", class_agg="mean")
    # f0: class0 2-(-1)=3, class1 1-(-2)=3 -> 3 ; f1 (bin 2 unoccupied, 9.0 ignored): class0 .2, class1 0 -> .1
    assert torch.allclose(imp, torch.tensor([[3.0, 0.1]]))
    imp_max = gam_importance(shapes, oh, score="range", class_agg="max")
    assert torch.allclose(imp_max, torch.tensor([[3.0, 0.2]]))


def test_score_masks():
    shapes, oh = hand_case()
    imp = gam_importance(shapes, oh, class_mask=torch.tensor([[True, False]]),
                         feature_mask=torch.tensor([[False, True]]))
    assert torch.allclose(imp, torch.tensor([[0.0, 0.1]]))
    rm = torch.tensor([[True, True, False, False]])               # only rows 0,1
    imp = gam_importance(shapes, oh, row_mask=rm, class_agg="max")
    assert torch.allclose(imp, torch.tensor([[0.75, 0.3]]))
    with pytest.raises(ValueError):
        gam_importance(shapes, oh, score="nope")


def test_binary_class_agg_equivalent():
    m = small_model()
    x, y, split = task(n_classes=2)
    with torch.no_grad():
        g = m.shape_functions(x, y, split)
        a = m.feature_importance(g, split, class_agg="mean")
        b = m.feature_importance(g, split, class_agg="max")
    assert torch.allclose(a, b, atol=1e-6)
