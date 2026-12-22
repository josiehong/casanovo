import unittest.mock

import depthcharge.tokenizers.peptides
import numpy as np
import pytest
import torch

from casanovo.config import Config
from casanovo.data.psm import PepSpecMatch
from casanovo.denovo.chimera import ChimeraTokenizer
from casanovo.denovo.model import Spec2Pep
from casanovo.denovo.model_runner import ModelRunner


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


def test_finish_beams_chimeric_needs_two_stops(tiny_config):
    """A chimeric beam finishes on its second stop, a standard one on its
    first."""
    model = _chimera_model(tiny_config, n_beams=4, min_peptide_len=2)
    model.tokenizer.reverse = False
    stop = model.stop_token
    index = model.tokenizer.index

    length = model.max_peptide_len + 1
    beams = [
        ["P", "E", "P", "K", "$"],  # one stop: the peptide boundary
        ["P", "E", "$", "A", "$"],  # two stops: the terminator
        ["P", "E", "P", "K", "R"],  # no stop at all
    ]
    tokens = torch.zeros(
        len(beams), length, dtype=torch.int64, device=model.device
    )
    for i, beam in enumerate(beams):
        tokens[i, : len(beam)] = torch.tensor(
            [stop if aa == "$" else index[aa] for aa in beam],
            device=model.device,
        )

    finished, _ = model._finish_beams(tokens, step=4)
    assert finished.tolist() == [False, True, False]

    # The same beams in a non-chimeric model: the first stop finishes.
    model.tokenizer.chimeric_separator_token = None
    model.sync_tokenizer_attrs()
    finished, _ = model._finish_beams(tokens, step=4)
    assert finished.tolist() == [True, True, False]


def test_chimeric_decode_yields_two_peptides(tiny_config):
    """Every spectrum of a chimeric decode is sequenced as two peptides,
    without a `force_chimera` switch to set."""
    model = _chimera_model(tiny_config, min_peptide_len=2, n_beams=1)
    assert not hasattr(model, "force_chimera")
    model.tokenizer.reverse = False
    model.max_peptide_len = 12
    stop, index = model.stop_token, model.tokenizer.index
    # The tokens the decoder is made to emit: two peptides, each stopped.
    emitted = [index[aa] for aa in "PEPK"] + [stop]
    emitted += [index[aa] for aa in "AAR"] + [stop]

    class ScriptedDecoder(torch.nn.Module):
        """Emit `emitted` one token at a time, then repeat its last."""

        def forward(self, tokens, **kwargs):
            n_rows, step = tokens.shape[0], tokens.shape[1]
            probs = torch.zeros(n_rows, step + 1, model.vocab_size)
            for i in range(step + 1):
                probs[:, i, emitted[min(i, len(emitted) - 1)]] = 1.0
            return probs

    model.decoder = ScriptedDecoder()
    preds = model.beam_search_decode(
        torch.zeros(1, 4),
        torch.zeros(1, 4),
        torch.tensor([[500.0, 2.0, 251.0]]),
    )
    # Both peptides are returned: the beam ran past the first stop.
    assert {seq for _, _, seq in preds[0]} == {"PEPK", "AAR"}


def test_decode_steps_doubles_for_chimera(tiny_config):
    """`max_peptide_len` bounds one peptide, so a chimeric beam decodes for
    two peptides' worth of steps."""
    model = _chimera_model(tiny_config)
    model.max_peptide_len = 100
    assert model.is_chimeric
    assert model.decode_steps == 200

    # The same model with a standard tokenizer keeps the single budget.
    model.tokenizer.chimeric_separator_token = None
    model.sync_tokenizer_attrs()
    assert model.decode_steps == 100


@pytest.mark.parametrize("chimeric", [True, False])
def test_each_peptide_gets_the_single_peptide_length(tiny_config, chimeric):
    """A chimeric beam gives each of its peptides the room one peptide gets
    on its own: the same lengths decode in both modes."""
    max_len = 8

    def decoded(residues_each):
        """The peptides a decode returns when each is this long."""
        model = _chimera_model(tiny_config, min_peptide_len=2, n_beams=1)
        if not chimeric:
            model.tokenizer.chimeric_separator_token = None
            model.sync_tokenizer_attrs()
        model.tokenizer.reverse = False
        model.max_peptide_len = max_len
        stop, index = model.stop_token, model.tokenizer.index
        first, second = "PEPTAMEK"[:residues_each], "SAGVTTLK"[:residues_each]
        emitted = [index[aa] for aa in first] + [stop]
        if chimeric:
            emitted += [index[aa] for aa in second] + [stop]

        class ScriptedDecoder(torch.nn.Module):
            def forward(self, tokens, **kwargs):
                n_rows, step = tokens.shape[0], tokens.shape[1]
                probs = torch.zeros(n_rows, step + 1, model.vocab_size)
                for i in range(step + 1):
                    probs[:, i, emitted[min(i, len(emitted) - 1)]] = 1.0
                return probs

        model.decoder = ScriptedDecoder()
        preds = model.beam_search_decode(
            torch.zeros(1, 4),
            torch.zeros(1, 4),
            torch.tensor([[500.0, 2.0, 251.0]]),
        )
        expected = {first, second} if chimeric else {first}
        return {seq for _, _, seq in preds[0]}, expected

    # The longest peptide a beam can finish, in either mode. Chimerically
    # that is each peptide, not the two of them together, which a budget of
    # `max_peptide_len` steps could not have reached.
    got, expected = decoded(max_len - 1)
    assert got == expected

    # One residue more and the stop token falls outside the budget, so the
    # beam is never cached -- the same bound in both modes.
    got, _ = decoded(max_len)
    assert got == set()


def test_split_prediction_drops_peptide_past_max_len(tiny_config):
    """A chimeric beam can spend its doubled budget on one peptide; one
    past `max_peptide_len` is dropped, as a non-chimeric beam that never
    stops is never cached."""
    model = _chimera_model(tiny_config, min_peptide_len=3)
    model.tokenizer.reverse = False
    model.max_peptide_len = 6
    sep, index = model.chimeric_separator_idx, model.tokenizer.index

    long_pep, short_pep = "PEPTAMEK", "SAGK"  # 8 > 6, and 4 <= 6
    tokens = torch.tensor(
        [index[aa] for aa in long_pep]
        + [sep]
        + [index[aa] for aa in short_pep]
    )
    aa_scores = np.full(len(tokens), 0.9)
    preds = model._split_prediction(tokens, aa_scores, pep_score=0.7)
    assert [seq for _, _, seq in preds] == [short_pep]


@pytest.mark.parametrize("top_match,expected", [(1, 2), (2, 4)])
def test_top_match_counts_candidate_pairs(tiny_config, top_match, expected):
    """`top_match` is a number of candidate pairs: each contributes its own
    peptides, so a spectrum receives up to twice as many predictions."""
    model = _chimera_model(
        tiny_config, min_peptide_len=3, n_beams=2, top_match=top_match
    )
    model.tokenizer.reverse = False
    model.max_peptide_len = 12
    stop, index = model.stop_token, model.tokenizer.index
    length = model.max_peptide_len + 1

    def tokens_of(first, second):
        return (
            [index[aa] for aa in first]
            + [stop]
            + [index[aa] for aa in second]
            + [stop]
        )

    # Two finished beams, the better-scoring one first. A candidate is
    # cached at the step its final token sits on.
    candidates = [
        (tokens_of("PEPK", "AAND"), 0.9),
        (tokens_of("SAK", "TTND"), 0.5),
    ]
    cache_tokens = torch.zeros(1, 2, length, length, dtype=torch.int32)
    cache_scores = torch.zeros(1, 2, length, length)
    for beam, (tokens, prob) in enumerate(candidates):
        step = len(tokens) - 1
        cache_tokens[0, beam, step, : step + 1] = torch.tensor(tokens)
        cache_scores[0, beam, step, : step + 1] = prob

    preds = list(model._get_top_peptide(cache_tokens, cache_scores))[0]
    sequences = [seq for _, _, seq in preds]

    assert len(sequences) == expected
    # The best pair comes first, and the second pair is kept whole.
    assert set(sequences[:2]) == {"PEPK", "AAND"}
    if top_match > 1:
        assert set(sequences[2:]) == {"SAK", "TTND"}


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
    tokens = make_tokens([["A", "A", "R"], ["S", "A", "K"], list("PEPTANEK")])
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


def _fragment_mzs(residues, peptide, charges=(1,)):
    """b and y ion m/z of an unmodified peptide, as a zero-padded tensor."""
    masses = np.array([residues[aa] for aa in peptide])
    prefix = np.cumsum(masses)[:-1]
    neutral = np.concatenate((prefix, masses.sum() - prefix + 18.010565))
    mz = np.concatenate([(neutral + z * 1.007276) / z for z in charges])
    return torch.tensor(np.append(np.sort(mz), [0.0, 0.0]))


def _chimeric_beam(model, first, second):
    """The beam search cache of one spectrum with a single finished beam
    holding two peptides, ``first`` scoring higher."""
    model.tokenizer.reverse = False
    index = model.tokenizer.index
    tokens = [index[aa] for aa in first] + [model.chimeric_separator_idx]
    tokens += [index[aa] for aa in second] + [model.stop_token]
    scores = [0.9] * (len(first) + 1) + [0.5] * len(second) + [0.9]
    length = len(tokens)
    cache_tokens = torch.zeros(1, 1, length, length, dtype=torch.int32)
    cache_scores = torch.zeros(1, 1, length, length)
    cache_tokens[0, 0, -1] = torch.tensor(tokens)
    cache_scores[0, 0, -1] = torch.tensor(scores)
    return cache_tokens, cache_scores


def test_top_peptide_drops_peak_overlap_variant(tiny_config):
    """Two variants of one peptide match the same peaks: the spectrum
    reaches _split_prediction through _get_top_peptide, and the
    lower-scoring variant is dropped."""
    model = _chimera_model(tiny_config, chimera_max_peak_iou=0.2)
    mzs = _fragment_mzs(model.tokenizer.residues, "PEPTIDEK")[None]
    precursors = torch.tensor([[1000.0, 2.0, 501.0]])
    cache = _chimeric_beam(model, "PEPTIDEK", "PEPTIEDK")
    preds = next(model._get_top_peptide(*cache, mzs, precursors))
    assert [seq for _, _, seq in preds] == ["PEPTIDEK"]


def test_top_peptide_keeps_two_peptides_with_own_peaks(tiny_config):
    """The two peptides of a real chimera share few peaks: keep both."""
    model = _chimera_model(tiny_config, chimera_max_peak_iou=0.2)
    residues = model.tokenizer.residues
    mzs = torch.cat(
        (
            _fragment_mzs(residues, "PEPTIDEK"),
            _fragment_mzs(residues, "LLGGSSAAR"),
        )
    )[None]
    precursors = torch.tensor([[1000.0, 2.0, 501.0]])
    cache = _chimeric_beam(model, "PEPTIDEK", "LLGGSSAAR")
    preds = next(model._get_top_peptide(*cache, mzs, precursors))
    assert [seq for _, _, seq in preds] == ["PEPTIDEK", "LLGGSSAAR"]


def test_top_peptide_peak_overlap_off(tiny_config):
    """Without a threshold, an overlapping pair is kept."""
    model = _chimera_model(tiny_config, chimera_max_peak_iou=None)
    mzs = _fragment_mzs(model.tokenizer.residues, "PEPTIDEK")[None]
    precursors = torch.tensor([[1000.0, 2.0, 501.0]])
    cache = _chimeric_beam(model, "PEPTIDEK", "PEPTIEDK")
    assert len(next(model._get_top_peptide(*cache, mzs, precursors))) == 2


def test_peak_iou_fragment_charges_follow_precursor_charge(tiny_config):
    """Fragment charges go up to min(2, precursor charge - 1)."""
    model = _chimera_model(tiny_config)
    mz = _fragment_mzs(model.tokenizer.residues, "PEPTIDEK", charges=(2,))
    assert model._peak_iou("PEPTIDEK", "PEPTIEDK", mz, 2) == 0.0
    assert model._peak_iou("PEPTIDEK", "PEPTIEDK", mz, 3) > 0.5


def test_peak_iou_each_peptide_at_its_own_charge(tiny_config):
    """Each peptide's fragment charges follow its own precursor charge."""
    model = _chimera_model(tiny_config)
    mz = _fragment_mzs(model.tokenizer.residues, "PEPTIDEK", charges=(2,))
    assert model._peak_iou("PEPTIDEK", "PEPTIEDK", mz, 3, 3) > 0.5
    assert model._peak_iou("PEPTIDEK", "PEPTIEDK", mz, 3, 2) == 0.0


def test_assign_charge_closest_precursor_mz(tiny_config):
    """The charge (and isotope offset) whose m/z is closest to the recorded
    precursor m/z."""
    model = _chimera_model(
        tiny_config, max_charge=4, isotope_error_range=(0, 2)
    )
    residues = model.tokenizer.residues
    mass = sum(residues[aa] for aa in "PEPTIDEK") + 18.010565
    for z in (1, 2, 3, 4):
        for k in (0, 1, 2):
            mz = (mass + k * 1.00335) / z + 1.007276
            assert model._assign_charge("PEPTIDEK", mz) == z
    assert model._assign_charge("PEPTIDEK", 0.0) is None


def test_assign_charge_uses_configured_ranges(tiny_config):
    """Charges run 1 to max_charge and isotope offsets over the inclusive
    isotope_error_range, both taken from the config."""
    config = Config(tiny_config)
    model = _chimera_model(
        tiny_config,
        max_charge=config.max_charge,
        isotope_error_range=config.isotope_error_range,
    )
    assert model.max_charge == config.max_charge
    assert model.isotope_error_range == tuple(config.isotope_error_range)

    residues = model.tokenizer.residues
    mass = sum(residues[aa] for aa in "PEPTIDEK") + 18.010565

    # A charge above max_charge is never assigned.
    model = _chimera_model(tiny_config, max_charge=2)
    assert model._assign_charge("PEPTIDEK", mass / 3 + 1.007276) == 2
    model = _chimera_model(tiny_config, max_charge=3)
    assert model._assign_charge("PEPTIDEK", mass / 3 + 1.007276) == 3

    # Both isotope bounds are inclusive: a single-offset range is
    # enumerated (an exclusive bound would leave nothing to choose from),
    # negative offsets included.
    for k in (-1, 1, 3):
        model = _chimera_model(tiny_config, isotope_error_range=(k, k))
        mz = (mass + k * 1.00335) / 2 + 1.007276
        assert model._assign_charge("PEPTIDEK", mz) == 2


def test_top_peptide_peak_overlap_at_assigned_charges(tiny_config):
    """The overlap is measured at each peptide's assigned charge, not the
    spectrum's: with doubly charged ions only and a precursor m/z that
    makes both variants 3+, the pair overlaps although the spectrum is
    annotated 2+."""
    model = _chimera_model(tiny_config, chimera_max_peak_iou=0.2)
    residues = model.tokenizer.residues
    mzs = _fragment_mzs(residues, "PEPTIDEK", charges=(2,))[None]
    mass = sum(residues[aa] for aa in "PEPTIDEK") + 18.010565
    precursors = torch.tensor([[1000.0, 2.0, mass / 3 + 1.007276]])
    cache = _chimeric_beam(model, "PEPTIDEK", "PEPTIEDK")
    preds = next(model._get_top_peptide(*cache, mzs, precursors))
    assert [seq for _, _, seq in preds] == ["PEPTIDEK"]


@pytest.mark.parametrize("reverse", [True, False])
def test_residue_masses_nterm_first_with_mods(tiny_config, reverse):
    """N-terminus first in either tokenizer order; an N-terminal
    modification is carried by the first residue."""
    model = _chimera_model(tiny_config)
    model.tokenizer.reverse = reverse
    residues = model.tokenizer.residues
    masses = model._residue_masses("[Acetyl]-PEM[Oxidation]K")
    expected = [
        residues["P"] + residues["[Acetyl]-"],
        residues["E"],
        residues["M[Oxidation]"],
        residues["K"],
    ]
    np.testing.assert_allclose(masses, expected)


def test_config_chimera_max_peak_iou_optional(tmp_path):
    """A user config may omit chimera_max_peak_iou (the default 0.2) or
    set it to 1 (off)."""
    import yaml

    default = yaml.safe_load(Config._default_config.read_text())
    assert default["chimera_max_peak_iou"] == 0.2
    path = tmp_path / "user.yaml"
    del default["chimera_max_peak_iou"]
    path.write_text(yaml.safe_dump(default))
    assert Config(str(path)).chimera_max_peak_iou == 0.2
    default["chimera_max_peak_iou"] = 1
    path.write_text(yaml.safe_dump(default))
    assert Config(str(path)).chimera_max_peak_iou == 1.0


def test_config_chimera_optional(tmp_path):
    """A user config may omit `chimera`, which is on by default."""
    import yaml

    default = yaml.safe_load(Config._default_config.read_text())
    assert default["chimera"] is True
    path = tmp_path / "user.yaml"
    del default["chimera"]
    path.write_text(yaml.safe_dump(default))
    assert Config(str(path)).chimera is True
    default["chimera"] = False
    path.write_text(yaml.safe_dump(default))
    assert Config(str(path)).chimera is False


def test_chimera_off_is_standard_casanovo(tiny_config):
    """With `chimera` off the tokenizer and the model are the standard ones."""
    config = Config(tiny_config)
    config.chimera = False

    runner = ModelRunner(config=config)
    runner.initialize_tokenizer()
    assert not isinstance(runner.tokenizer, ChimeraTokenizer)
    assert isinstance(
        runner.tokenizer, depthcharge.tokenizers.peptides.PeptideTokenizer
    )

    runner.initialize_model(train=True)
    assert runner.model.is_chimeric is False
    assert runner.model.chimeric_separator_idx is None

    # A prediction is never split: a sequence is returned whole, with the
    # beam's own peptide score.
    tokens = runner.tokenizer.tokenize(["PEPTLDEK"])[0]
    aa_scores = np.linspace(0.9, 0.5, len(tokens))
    preds = runner.model._split_prediction(tokens, aa_scores, pep_score=0.7)
    assert len(preds) == 1
    assert preds[0][2] == "PEPTLDEK"
    assert preds[0][0] == 0.7


@pytest.mark.parametrize("chimera", [True, False])
def test_several_matches_allowed(tiny_config, chimera):
    """`top_match` above 1 is accepted in either mode and reaches the
    model."""
    config = Config(tiny_config)
    config.chimera = chimera
    config.top_match = 3

    runner = ModelRunner(config=config)
    runner.initialize_tokenizer()
    runner.initialize_model(train=True)
    assert runner.model.top_match == 3


def test_chimera_off_trains_and_sequences(tmp_path, mgf_small, tiny_config):
    """A full train and sequence run with `chimera` off, on single-peptide
    annotations and the standard (non-chimeric) dataset."""
    config = Config(tiny_config)
    config.chimera = False
    config.max_epochs = 1
    config.n_layers = 1
    ckpt = tmp_path / "epoch=0-step=1.ckpt"
    mztab = tmp_path / "test.mztab"

    with ModelRunner(config=config, output_dir=tmp_path) as runner:
        runner.train([mgf_small], [mgf_small])
        # The standard dataset emits no complement sequence, so the loss
        # reduces to the standard cross-entropy.
        assert "seq_compliment" not in next(
            iter(runner.loaders.train_dataloader())
        )

    with ModelRunner(
        config, model_filename=str(ckpt), overwrite_ckpt_check=False
    ) as runner:
        runner.predict([mgf_small], str(mztab))
        # The checkpoint is loaded as a non-chimeric model: one peptide per
        # spectrum, and a beam finishing on its first stop.
        assert runner.model.is_chimeric is False

    assert mztab.is_file()


def test_chimera_max_peak_iou_one_keeps_both(tiny_config):
    """At chimera_max_peak_iou = 1 no pair of peptides is dropped, even
    when they share every peak (IoU 1)."""
    model = _chimera_model(tiny_config, chimera_max_peak_iou=1.0)
    mz = _fragment_mzs(model.tokenizer.residues, "PEPTIDEK")
    assert model._peak_iou("PEPTIDEK", "PEPTIDEK", mz, 2) == 1.0
    assert not model._peak_iou("PEPTIDEK", "PEPTIDEK", mz, 2) > 1.0


def test_config_empty_option_keeps_default(tmp_path):
    """An option left empty keeps the packaged default, as in Casanovo
    v5.2 (an empty max_mods must not reach DB search as None)."""
    import yaml

    default = yaml.safe_load(Config._default_config.read_text())
    packaged_max_mods = default["max_mods"]
    assert packaged_max_mods is not None
    default["max_mods"] = None
    path = tmp_path / "user.yaml"
    path.write_text(yaml.safe_dump(default))
    assert Config(str(path)).max_mods == packaged_max_mods


def test_beam_search_decode_spectrum_level_precursors(
    tiny_config, monkeypatch
):
    """_get_top_peptide gets the (B, 3) precursors, not the beam copy."""
    config = Config(tiny_config)
    model = Spec2Pep(
        n_beams=3,
        tokenizer=depthcharge.tokenizers.peptides.PeptideTokenizer(
            residues=config.residues
        ),
    )
    model.max_peptide_len = 3

    batch = 2
    mzs = torch.tensor(
        [[100.0, 200.0, 300.0], [150.0, 250.0, 350.0]], device=model.device
    )
    ints = torch.ones(batch, 3, device=model.device)
    # Distinct charges, so a beam-expanded tensor indexed by spectrum
    # gives spectrum 1 the charge of spectrum 0.
    precursors = torch.tensor(
        [[469.25364, 2.0, 235.63410], [703.38, 3.0, 235.47]],
        device=model.device,
    )

    seen = {}
    orig_get_top_peptide = model._get_top_peptide

    def spy(cache_tokens, cache_scores, mzs_arg=None, precursors_arg=None):
        seen["precursors"] = precursors_arg
        return orig_get_top_peptide(
            cache_tokens, cache_scores, mzs_arg, precursors_arg
        )

    monkeypatch.setattr(model, "_get_top_peptide", spy)

    preds = model.beam_search_decode(mzs, ints, precursors)

    assert len(preds) == batch
    assert seen["precursors"].shape == (batch, 3)
    assert torch.equal(seen["precursors"], precursors)


def _log_metrics(tiny_config, true, pred):
    """Evaluate PSMs given as (spectrum index, sequence, score)."""
    tokenizer = ChimeraTokenizer(reverse=True)
    psms = [
        PepSpecMatch(
            sequence=sequence,
            spectrum_id=("foo", f"index={idx}"),
            peptide_score=score,
            charge=2,
            calc_mz=0.0,
            exp_mz=0.0,
            aa_scores=[],
        )
        for idx, sequence, score in pred
    ]
    loader = [
        {
            "peak_file": ["foo"] * len(true),
            "scan_id": [f"index={idx}" for idx in range(len(true))],
            "seq": tokenizer.tokenize(true, add_stop=True),
        }
    ]
    with (
        unittest.mock.patch("casanovo.denovo.model_runner.logger") as logger,
        ModelRunner(Config(tiny_config)) as runner,
    ):
        runner.writer = unittest.mock.MagicMock()
        runner.writer.psms = psms
        runner.tokenizer = tokenizer
        runner.log_metrics(loader)
    pep, aa_prec, aa_rec = [c[0][1] for c in logger.info.call_args_list[-3:]]
    return psms, runner.average_precision, pep, aa_prec, aa_rec


def test_log_metrics_chimeric(tiny_config):
    """Both peptides of a chimera are evaluated in either order, and the
    spectra after a chimera stay aligned with their predictions."""
    psms, avg_precision, *metrics = _log_metrics(
        tiny_config,
        ["PEPK+GASR", "PEPR"],
        [(0, "GASR", 0.9), (0, "PEPK", 0.8), (1, "PEPR", 0.7)],
    )
    assert metrics == pytest.approx([100, 100, 100])
    assert [p.ground_truth_sequence for p in psms] == ["GASR", "PEPK", "PEPR"]
    assert [p.precision for p in psms] == pytest.approx([1, 1, 1])
    # Coverage is relative to the two spectra, so it exceeds 1.
    assert [p.coverage for p in psms] == pytest.approx([0.5, 1, 1.5])
    # The average precision stops at a coverage of 1.
    assert avg_precision == pytest.approx(1)


def test_log_metrics_chimeric_extra_and_missing(tiny_config):
    """An excess prediction is incorrect and a missing one is not found."""
    psms, avg_precision, *metrics = _log_metrics(
        tiny_config,
        ["PEPK", "PEPK+GASR"],
        [(0, "WWWW", 0.9), (0, "PEPK", 0.8), (1, "GASR", 0.7)],
    )
    # Two correct; one excess and one missing peptide.
    assert metrics == pytest.approx([50, 100 * 8 / 12, 100 * 8 / 12])
    assert [p.ground_truth_sequence for p in psms] == ["PEPK", "PEPK", "GASR"]
    assert [p.precision for p in psms] == pytest.approx([0, 1 / 2, 2 / 3])
    # Only the first two of three PSMs are within a coverage of 1.
    assert avg_precision == pytest.approx((0 + 1 / 2) / 2)


def test_validation_precision_chimeric(tiny_config):
    """Validation precision pairs predictions with their own spectrum."""
    model = _chimera_model(tiny_config, calculate_precision=True)
    batch = {
        "seq": model.tokenizer.tokenize(["PEPK+GASR", "PEPR"], add_stop=True)
    }
    preds = [[(1.0, None, "GASR"), (1.0, None, "PEPK")], [(1.0, None, "PEPR")]]
    model.forward = lambda _: preds
    model._forward_step = lambda b: (None, b["seq"], None, None)
    model._calc_chimeric_loss = lambda *_: torch.tensor(0.0)
    logged = {}
    model.log = lambda name, value, **_: logged.update({name: value})
    model.validation_step(batch, 0)
    assert logged["pep_precision"] == pytest.approx(1)
    assert logged["aa_precision"] == pytest.approx(1)
