import numpy as np
import pytest
import torch

from casanovo.config import Config
from casanovo.denovo.chimera import ChimeraTokenizer
from casanovo.denovo.model import Spec2Pep


def test_chimera_tokenizer_split_and_compliment():
    """The chimeric tokenizer splits on a top-level separator only."""
    tokenizer = ChimeraTokenizer(residues={"[Acetyl]-": 42.0})

    # A top-level separator splits two peptides; a '+' inside a modification
    # group (ProForma mass notation) does not.
    assert tokenizer._split_on_separator("PEPK+AAR") == ["PEPK", "AAR"]
    assert tokenizer._split_on_separator("[+15.99]-PEPK") == ["[+15.99]-PEPK"]
    assert tokenizer._split_on_separator("[+1.0]-AR+M[+2.0]K") == [
        "[+1.0]-AR",
        "M[+2.0]K",
    ]

    # split() inserts the stop token as the peptide boundary, and '+' is not
    # part of the vocabulary (it only joins the two peptides in the raw string).
    assert tokenizer.split("PEPK+AAR") == [
        "P",
        "E",
        "P",
        "K",
        tokenizer.stop_token,
        "A",
        "A",
        "R",
    ]
    assert "+" not in tokenizer.index
    # A chimera therefore carries two stops and a single carries one.
    assert (
        tokenizer.tokenize(["PEPK+AAR"], add_stop=True)[0]
        == tokenizer.stop_int
    ).sum() == 2
    assert (
        tokenizer.tokenize(["PEPK"], add_stop=True)[0] == tokenizer.stop_int
    ).sum() == 1

    # The complement swaps the peptide order.
    assert tokenizer.compliment(["PEPK+AAR"]) == ["AAR+PEPK"]
    assert tokenizer.compliment(["PEPK"]) == ["PEPK"]

    # At most one separator is permitted.
    with pytest.raises(ValueError):
        tokenizer.split("A+B+C")


def _chimera_model(tiny_config, **kwargs):
    config = Config(tiny_config)
    return Spec2Pep(
        tokenizer=ChimeraTokenizer(residues=config.residues),
        **kwargs,
    )


def test_chimeric_loss_min_selection(tiny_config):
    """The chimeric loss takes the minimum over the two peptide orderings."""
    model = _chimera_model(tiny_config)
    loss_fun = model.val_celoss  # no label smoothing, for exact comparisons

    batch, length, vocab = 2, 3, model.vocab_size
    truth = torch.tensor([[3, 4, 1], [5, 6, 1]])
    truth_comp = torch.tensor([[7, 8, 1], [9, 10, 1]])

    # Confident, correct logits for the primary ordering only.
    pred = torch.zeros(batch, length + 1, vocab)
    for b in range(batch):
        for t in range(length):
            pred[b, t, truth[b, t]] = 20.0
    pred_comp = torch.zeros(batch, length + 1, vocab)
    for b in range(batch):
        for t in range(length):
            pred_comp[b, t, truth_comp[b, t]] = 20.0

    # Primary ordering is (near-)perfect, complement ordering is wrong for
    # ``pred`` -> min should follow the primary ordering (small loss).
    loss = model._calc_chimeric_loss(
        loss_fun, pred, truth, pred_comp, truth_comp
    )
    assert loss.item() < 1e-2

    # Degenerate (non-chimeric) case: complement equals the primary ordering,
    # so the chimeric loss equals the plain token-mean cross-entropy.
    degenerate = model._calc_chimeric_loss(loss_fun, pred, truth, pred, truth)
    flat_pred = pred[:, :-1, :].reshape(-1, vocab)
    mask = (truth != 0).float()
    manual = (
        loss_fun(flat_pred, truth.flatten()).reshape(batch, length) * mask
    ).sum() / mask.sum()
    assert degenerate.item() == pytest.approx(manual.item(), abs=1e-5)


def test_finish_beams_chimeric_keeps_separators(tiny_config):
    """Chimeric beams are not discarded for containing multiple separators."""
    model = _chimera_model(tiny_config, n_beams=4, min_peptide_len=2)
    model.tokenizer.reverse = False
    sep = model.chimeric_separator_idx
    index = model.tokenizer.index

    length = model.max_peptide_len + 1
    step = 4
    device = model.device

    # Zero, one, or two separators -- none should be discarded during search;
    # multi-peptide handling is deferred to ``_split_prediction``.
    peptides = [
        ["P", "E", "P", "K", "R"],  # no separator
        ["P", "E", "+", "A", "R"],  # one separator
        ["P", "+", "E", "+", "R"],  # two separators
    ]
    expected = torch.tensor([False, False, False], device=device)

    tokens = torch.zeros(
        len(peptides), length, dtype=torch.int64, device=device
    )
    for i, pep in enumerate(peptides):
        tokens[i, : step + 1] = torch.tensor(
            [sep if aa == "+" else index[aa] for aa in pep], device=device
        )

    _, discarded = model._finish_beams(tokens, step)
    assert torch.equal(discarded, expected)


def test_split_chimeric_prediction(tiny_config):
    """A chimeric prediction is split into two single-peptide predictions."""
    model = _chimera_model(tiny_config, min_peptide_len=2)
    model.tokenizer.reverse = False

    tokens = model.tokenizer.tokenize(["PEPK+AAR"])[0]
    aa_scores = np.linspace(0.9, 0.5, len(tokens))

    preds = model._split_prediction(tokens, aa_scores, pep_score=0.7)
    assert len(preds) == 2
    sequences = {seq for _, _, seq in preds}
    assert sequences == {"PEPK", "AAR"}
    # No separator token leaks into the emitted sequences.
    assert all("+" not in seq for seq in sequences)

    # A non-chimeric prediction yields a single, unchanged prediction.
    tokens = model.tokenizer.tokenize(["PEPTIDEK"])[0]
    aa_scores = np.linspace(0.9, 0.5, len(tokens))
    single = model._split_prediction(tokens, aa_scores, pep_score=0.7)
    assert len(single) == 1
    assert single[0][2] == "PEPTIDEK"
    assert single[0][0] == 0.7


def test_split_chimeric_prediction_top2_and_filtering(tiny_config):
    """Splitting keeps the two highest-scoring valid peptides."""
    model = _chimera_model(tiny_config, min_peptide_len=3)
    model.tokenizer.reverse = False
    sep = model.chimeric_separator_idx
    index = model.tokenizer.index

    def make_tokens(peptides):
        # Build a multi-separator token tensor, as beam search would produce
        # it (the tokenizer itself forbids more than one separator).
        toks = []
        for i, pep in enumerate(peptides):
            if i > 0:
                toks.append(sep)
            toks += [index[aa] for aa in pep]
        return torch.tensor(toks)

    # Three peptides; the middle one is too short (2 < min_peptide_len=3) and
    # is dropped, leaving the two valid ones.
    tokens = make_tokens([["P", "E", "P", "K"], ["A", "A"], ["S", "A", "R"]])
    aa_scores = np.full(len(tokens), 0.9)
    preds = model._split_prediction(tokens, aa_scores, pep_score=0.7)
    sequences = {seq for _, _, seq in preds}
    assert sequences == {"PEPK", "SAR"}

    # Three valid peptides of differing length -> at most two are returned,
    # and (with equal per-residue scores) the shorter ones rank higher.
    tokens = make_tokens(
        [["A", "A", "R"], ["S", "A", "K"], list("PEPTANEK")]
    )
    aa_scores = np.full(len(tokens), 0.9)
    preds = model._split_prediction(tokens, aa_scores, pep_score=0.7)
    assert len(preds) == 2
    sequences = {seq for _, _, seq in preds}
    assert sequences == {"AAR", "SAK"}  # PEPTANEK (longest) scores lowest


def test_split_chimeric_prediction_drops_repeats(tiny_config):
    """A peptide written twice is returned once, with its higher score."""
    model = _chimera_model(tiny_config, min_peptide_len=3)
    model.tokenizer.reverse = False
    sep = model.chimeric_separator_idx
    index = model.tokenizer.index

    def make_tokens(peptides):
        toks = []
        for i, pep in enumerate(peptides):
            if i > 0:
                toks.append(sep)
            toks += [index[aa] for aa in pep]
        return torch.tensor(toks)

    # The same peptide in both slots: only the higher-scoring copy is kept.
    tokens = make_tokens([list("PEPK"), list("PEPK")])
    aa_scores = np.array([0.5] * 4 + [1.0] + [0.9] * 4)
    preds = model._split_prediction(tokens, aa_scores, pep_score=0.7)
    assert [seq for _, _, seq in preds] == ["PEPK"]
    assert preds[0][0] == pytest.approx(0.9**4)
    np.testing.assert_allclose(preds[0][1], [0.9] * 4)

    # A repeat does not take the place of a different peptide.
    tokens = make_tokens([list("PEPK"), list("PEPK"), list("PEPTANEK")])
    aa_scores = np.full(len(tokens), 0.9)
    preds = model._split_prediction(tokens, aa_scores, pep_score=0.7)
    assert [seq for _, _, seq in preds] == ["PEPK", "PEPTANEK"]

    # The same residues with another modification are a different peptide.
    tokens = make_tokens(
        [["P", "E", "M", "K"], ["P", "E", "M[Oxidation]", "K"]]
    )
    aa_scores = np.full(len(tokens), 0.9)
    preds = model._split_prediction(tokens, aa_scores, pep_score=0.7)
    assert {seq for _, _, seq in preds} == {"PEMK", "PEM[Oxidation]K"}
