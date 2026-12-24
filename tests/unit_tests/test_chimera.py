"""Unit tests for chimeric two-peptide sequencing."""

import collections
import pickle

import numpy as np
import pytest
import torch

from depthcharge.tokenizers import PeptideTokenizer

from casanovo.config import Config
from casanovo.data import ms_io, psm
from casanovo.denovo.chimera import ChimeraTokenizer, MskbChimeraTokenizer
from casanovo.denovo.model import (
    CHIMERA_REPEL_MARGIN,
    H2O_MASS,
    PROTON_MASS,
    Spec2Pep,
)
from casanovo.denovo.model_runner import ModelRunner


def _tokenizer():
    """A chimera tokenizer over the default residue alphabet."""
    return ChimeraTokenizer(
        residues=Config().residues,
        reverse=True,
        start_token=None,
        stop_token="$",
    )


def _model(**kwargs):
    """A small chimeric model."""
    params = dict(
        dim_model=8,
        n_head=2,
        dim_feedforward=8,
        n_layers=1,
        decoder_frames=40,
        tokenizer=_tokenizer(),
        chimera=True,
    )
    params.update(kwargs)
    return Spec2Pep(**params)


def _tokens(tokenizer, peptide):
    """The token indices of a peptide, without padding."""
    return [
        int(t) for t in tokenizer.tokenize([peptide], add_stop=False)[0] if t
    ]


def _neutral_mass(tokenizer, peptide):
    """The neutral mass of a peptide."""
    return (
        sum(tokenizer.residues[aa] for aa in tokenizer.split(peptide))
        + H2O_MASS
    )


def test_split_annotation():
    """A chimeric annotation splits into its two peptides."""
    tokenizer = _tokenizer()
    assert tokenizer.split_annotation("PEPTIDEK:LLGGSSAAR") == (
        "PEPTIDEK",
        "LLGGSSAAR",
    )
    # A single peptide leaves the second slot empty.
    assert tokenizer.split_annotation("PEPTIDEK") == ("PEPTIDEK", "")


def test_split_annotation_ignores_modifications():
    """A separator inside a modification is not a separator.

    The same character names a controlled-vocabulary modification inside
    brackets, so the split has to ignore those.
    """
    tokenizer = _tokenizer()
    assert tokenizer.split_annotation(
        "[+25.980265]-PEPTIDEK:M[Oxidation]LLR"
    ) == ("[+25.980265]-PEPTIDEK", "M[Oxidation]LLR")
    assert tokenizer.split_annotation("M[UNIMOD:35]PEPTIDEK:LLGGSSAAR") == (
        "M[UNIMOD:35]PEPTIDEK",
        "LLGGSSAAR",
    )
    assert tokenizer.split_annotation("M[UNIMOD:35]PEPTIDEK") == (
        "M[UNIMOD:35]PEPTIDEK",
        "",
    )


def test_split_annotation_rejects_three_peptides():
    """Only two peptides fit in the two slots."""
    with pytest.raises(ValueError, match="at most one"):
        _tokenizer().split_annotation("PEPTIDEK:LLGGSSAAR:AAAAAAK")


def test_chimera_adds_no_residue():
    """The separator is not a residue, so the alphabet is unchanged.

    This is what lets the mass search run over a chimeric model untouched,
    and what keeps a plain checkpoint loadable as a warm start.
    """
    residues = Config().residues
    kwargs = dict(reverse=True, start_token=None, stop_token="$")
    chimeric = ChimeraTokenizer(residues=residues, **kwargs)
    plain = PeptideTokenizer(residues=residues, **kwargs)

    assert ":" not in chimeric.index
    assert chimeric.index == plain.index
    assert chimeric.residues == plain.residues


@pytest.mark.parametrize(
    "tokenizer_class", [ChimeraTokenizer, MskbChimeraTokenizer]
)
def test_tokenizer_is_picklable(tokenizer_class):
    """The tokenizer survives being written into a checkpoint.

    Lightning pickles it into the hyperparameters and drops what it cannot
    pickle without failing, which would silently remove the tokenizer from
    the checkpoint.
    """
    tokenizer = tokenizer_class(
        residues=Config().residues,
        reverse=True,
        start_token=None,
        stop_token="$",
    )
    assert pickle.loads(pickle.dumps(tokenizer)).index == tokenizer.index


def test_terminal_modification_repair():
    """An absent terminal modification produces no token.

    Pyteomics returns an empty list rather than None, which depthcharge
    turns into a spurious "[+0.000000]-" token outside the alphabet.
    """
    assert "[+0.000000]-" not in _tokenizer().split("PEPTIDEK")


def test_plain_checkpoint_loads_into_chimeric():
    """A single-peptide model's weights load into a chimeric one.

    This is what makes warm-starting chimeric training from a plain NAR
    checkpoint possible. It holds because chimeric mode changes an
    activation shape and not a parameter shape: the positional encoding is
    sinusoidal and computed per forward pass, there is no learned
    per-position query, and `chimera`, `decoder_frames` and
    `chimera_split` are plain ints set after the encoder and decoder are
    built. `decoder_frames` is deliberately changed here too, since the
    pretrained single-peptide runs used a different frame budget.

    Guarded by a test rather than left to the training job, which would
    otherwise report it as "Weights file incompatible" after claiming a GPU.
    """
    single = _model(chimera=False, decoder_frames=100)
    chimeric = _model(chimera=True, decoder_frames=120)
    assert single.decoder_frames != chimeric.decoder_frames

    state = single.state_dict()
    # strict=True is what Lightning's load_from_checkpoint uses.
    chimeric.load_state_dict(state, strict=True)
    assert torch.equal(
        chimeric.state_dict()["decoder.token_encoder.weight"],
        state["decoder.token_encoder.weight"],
    )


def _spectrum_batch(n_spectra=2, n_peaks=12):
    """A minimal batch with real peaks, for a forward pass."""
    torch.manual_seed(0)
    return {
        "mz_array": torch.linspace(100.0, 1000.0, n_peaks).repeat(
            n_spectra, 1
        ),
        "intensity_array": torch.rand(n_spectra, n_peaks),
        "precursor_mz": torch.full((n_spectra,), 600.0),
        "precursor_charge": torch.full((n_spectra,), 2.0),
        "peak_file": ["one.mgf"] * n_spectra,
        "scan_id": list(range(n_spectra)),
    }


@pytest.mark.parametrize("inter_ctc_layers", [(), (1,)])
def test_frames_attend_to_each_other(inter_ctc_layers):
    """Adding decoder frames changes the logits of the earlier ones.

    The decoder is non-autoregressive, so its frames are meant to attend
    to one another. They did not. ``AnalyteTransformerDecoder.embed``
    infers its key padding mask from the input values, and this decoder
    feeds token id 0 at every frame, which is ``padding_idx`` and embeds
    to zero, so every frame was marked padding and only the global
    precursor token stayed visible.

    Nothing about that is visible in the output: the frames still produce
    logits and the model still trains. The symptom is here instead. If no
    frame reads any other, a position's logits cannot depend on how many
    frames follow it, so lengthening the budget leaves the earlier
    positions bit-identical. That is what
    ``2026-09-08nar_chim_free_slot_warmstart`` measured on a trained
    checkpoint, over 101 shared positions, at a maximum absolute
    difference of exactly zero.

    Both decode paths are covered, since ``forward_with_intermediates``
    repeats the input preparation instead of calling ``embed``.
    """
    model = _model(
        chimera=False,
        decoder_frames=8,
        n_layers=2,
        inter_ctc_layers=inter_ctc_layers,
    ).eval()
    batch = _spectrum_batch()

    with torch.no_grad():
        short, _ = model._forward_step(batch)
        model.decoder_frames = 2 * model.decoder_frames
        long, _ = model._forward_step(batch)

    shared = short.shape[1]
    assert long.shape[1] > shared, "the second run must be longer"
    assert not torch.allclose(long[:, :shared], short), (
        "the added frames left the earlier positions untouched, so the "
        "decoder frames are not attending to one another"
    )


def test_decoder_frames_carry_no_token():
    """Every decoder frame is fed token id 0, whose row stays zero.

    The blank is an output class only; it gets no embedding row, which is
    what keeps this decoder the same shape as the non-chimeric NAR arm's.
    A row of its own would add one learned vector shared by every frame,
    and a vector identical at every position cannot say anything
    frame-specific -- position alone tells the frames apart.
    """
    model = _model(decoder_frames=8, n_layers=2).eval()
    token_encoder = model.decoder.token_encoder
    # One output class beyond the embeddings: the blank.
    assert model.decoder.final.out_features == token_encoder.num_embeddings + 1
    assert model.decoder.final.out_features == model.vocab_size
    assert model.blank_token == token_encoder.num_embeddings

    fed = []
    token_encoder.register_forward_hook(
        lambda module, args, output: fed.append(args[0])
    )
    with torch.no_grad():
        model._forward_step(_spectrum_batch())

    assert fed[0].shape[1] == model.decoder_frames
    assert (fed[0] == 0).all()
    # padding_idx holds it there, so the frames carry no information and
    # nothing about them trains.
    assert token_encoder.padding_idx == 0
    assert token_encoder.weight[0].abs().sum() == 0


def test_the_two_slots_split_the_frames_evenly():
    """Each slot gets half the frames, so neither peptide has more room.

    The loss scores both ways of assigning the two peptides to the slots
    and keeps the cheaper one. An uneven split would let the frame count
    decide that, rather than the peptides.
    """
    single = _model(chimera=False, decoder_frames=40)
    assert single.decoder_frames == 40

    chimeric = _model(chimera=True, decoder_frames=40)
    assert chimeric.decoder_frames == 40
    # The decoder prepends a global precursor token, so it runs one
    # position wider and slot A carries that position.
    frames = chimeric.decoder_frames + 1
    assert chimeric.chimera_split == 21
    assert frames - chimeric.chimera_split == 20


def test_single_loss_matches_builtin_reduction():
    """Non-chimeric training is unchanged by the chimera code."""
    model = _model(chimera=False)
    tokenizer = model.tokenizer
    truth = tokenizer.tokenize(
        ["PEPTIDEK", "LLGGSSAAR", "AAAAAAK"], add_stop=True
    )
    torch.manual_seed(0)
    pred = torch.randn(
        truth.shape[0], model.decoder_frames + 1, model.vocab_size
    )

    ours, aux, _ = model._single_loss(pred, [], truth)
    assert aux is None

    target_lengths = (truth != 0).sum(dim=1)
    builtin = model.ctc_loss(
        pred.log_softmax(-1).transpose(0, 1),
        truth,
        torch.full((truth.shape[0],), pred.shape[1], dtype=torch.long),
        target_lengths,
    )
    assert torch.allclose(ours, builtin)


def test_chimera_loss_takes_the_better_assignment():
    """Nothing ties a peptide to a slot, so both orders are scored."""
    model = _model()
    tokenizer = model.tokenizer
    truth_a = tokenizer.tokenize(["PEPTIDEK", "LLGGSSAAR"], add_stop=True)
    truth_b = tokenizer.tokenize(["LLGGSSAAR", "PEPTIDEK"], add_stop=True)
    torch.manual_seed(0)
    pred = torch.randn(2, model.decoder_frames + 1, model.vocab_size)

    loss, _, _, _ = model._chimera_loss(
        pred, [], {"seq": truth_a, "seq_2": truth_b}
    )

    slot_a = pred[:, : model.chimera_split]
    slot_b = pred[:, model.chimera_split :]
    len_a = (truth_a != 0).sum(dim=1)
    len_b = (truth_b != 0).sum(dim=1)
    direct = model._ctc_per_spectrum(
        slot_a, truth_a, len_a
    ) + model._ctc_per_spectrum(slot_b, truth_b, len_b)
    swapped = model._ctc_per_spectrum(
        slot_a, truth_b, len_b
    ) + model._ctc_per_spectrum(slot_b, truth_a, len_a)
    denominator = (len_a + len_b).clamp(min=1)

    assert torch.allclose(
        loss, (torch.minimum(direct, swapped) / denominator).mean()
    )
    assert loss <= (direct / denominator).mean()
    assert loss <= (swapped / denominator).mean()


def _one_labelled_peptide(model):
    """A batch of one spectrum whose annotation names a single peptide."""
    torch.manual_seed(0)
    return (
        model.tokenizer.tokenize(["PEPTIDEK"], add_stop=True),
        torch.zeros((1, 1), dtype=torch.long),
        torch.randn(1, model.decoder_frames + 1, model.vocab_size),
    )


def test_an_unlabelled_slot_is_free():
    """A slot the annotation leaves empty costs nothing.

    An annotation naming one peptide is not evidence that the spectrum
    held one, so charging the model for speaking in the other slot would
    train it to suppress the second peptides this model exists to find.
    """
    model = _model()
    peptide, empty, pred = _one_labelled_peptide(model)

    loss, _, _, _ = model._chimera_loss(
        pred, [], {"seq": peptide, "seq_2": empty}
    )

    # The loss is the labelled peptide alone, in whichever slot fits it
    # better; the empty slot adds nothing.
    length = (peptide != 0).sum(dim=1)
    slots = [
        model._ctc_per_spectrum(pred[:, sl], peptide, length) / length
        for sl in (
            slice(None, model.chimera_split),
            slice(model.chimera_split, None),
        )
    ]
    assert torch.allclose(loss, torch.minimum(*slots).mean())


def test_the_free_slot_gets_no_gradient():
    """Nothing propagates back through the unlabelled slot."""
    model = _model()
    peptide, empty, pred = _one_labelled_peptide(model)
    pred.requires_grad_(True)

    loss, _, _, _ = model._chimera_loss(
        pred, [], {"seq": peptide, "seq_2": empty}
    )
    loss.backward()

    frames = (
        pred.grad[:, : model.chimera_split],
        pred.grad[:, model.chimera_split :],
    )
    # One slot carries the labelled peptide, the other is free.
    assert sum(g.abs().sum().item() == 0 for g in frames) == 1


def test_an_unlabelled_slot_keeps_the_loss_symmetric():
    """Either slot may hold the labelled peptide.

    Leaving the empty terms in would let them tip that choice, and they
    are not symmetric: slot A carries the extra global precursor frame.
    """
    model = _model()
    peptide, empty, pred = _one_labelled_peptide(model)

    first, _, _, _ = model._chimera_loss(
        pred, [], {"seq": peptide, "seq_2": empty}
    )
    second, _, _, _ = model._chimera_loss(
        pred, [], {"seq": empty, "seq_2": peptide}
    )

    assert torch.allclose(first, second)


def test_intermediates_reuse_the_final_assignment():
    """Every intermediate CTC layer scores the same slot assignment.

    Letting each layer choose its own would feed a prediction forward
    under one assignment and read it back under another.
    """
    model = _model()
    tokenizer = model.tokenizer
    batch = {
        "seq": tokenizer.tokenize(["PEPTIDEK"], add_stop=True),
        "seq_2": tokenizer.tokenize(["LLGGSSAAR"], add_stop=True),
    }
    torch.manual_seed(0)
    pred = torch.randn(1, model.decoder_frames + 1, model.vocab_size)
    intermediates = [
        torch.randn(1, model.decoder_frames + 1, model.vocab_size)
        for _ in range(2)
    ]

    alone, no_aux, _, _ = model._chimera_loss(pred, [], batch)
    combined, aux, _, _ = model._chimera_loss(pred, intermediates, batch)

    assert no_aux is None
    assert aux is not None
    # The final layer's loss is what gets logged, so it must not shift
    # when intermediate CTC is switched on.
    assert torch.allclose(alone, combined)


def test_best_effort_charge_needs_a_charge_range():
    """Without a charge range the annotated charge is the only candidate."""
    model = _model(charge_range=None)
    tokens = _tokens(model.tokenizer, "PEPTIDEK")
    mass = _neutral_mass(model.tokenizer, "PEPTIDEK")
    assert (
        model._best_effort_charge(tokens, mass, mass / 2 + PROTON_MASS, 2) == 2
    )


def test_best_effort_charge_finds_another_charge():
    """A sub-peptide gets the charge it comes nearest to matching.

    The annotated charge belongs to whichever precursor the instrument
    picked; the other co-isolated peptide generally has a different one.
    """
    model = _model(charge_range=(1, 4))
    tokenizer = model.tokenizer
    # An observed m/z that the annotated peptide explains at charge 2.
    annotated_mass = _neutral_mass(tokenizer, "PEPTIDEK")
    observed_mz = annotated_mass / 2 + PROTON_MASS
    # A heavier peptide at the same m/z has to be more highly charged.
    heavy = "LLGGSSAARLLGGSSAARLLGG"
    charge = model._best_effort_charge(
        _tokens(tokenizer, heavy), annotated_mass, observed_mz, 2
    )
    assert charge > 2


def test_matching_window_accepts_slots_at_different_charges():
    """One spectrum, two peptides, two charges.

    This is what a chimeric spectrum needs: the annotated charge belongs
    to whichever precursor the instrument picked, and the co-isolated
    peptide generally carries a different one at the same observed m/z.
    """
    tokenizer = _tokenizer()
    light = "PEPTIDEK"
    annotated_mass = _neutral_mass(tokenizer, light)
    observed_mz = annotated_mass / 2 + PROTON_MASS

    # The residue mass that same m/z implies at charge 3, approached with
    # glycines so the leftover is known exactly.
    glycine = tokenizer.residues["G"]
    target = (observed_mz - PROTON_MASS) * 3 - H2O_MASS
    n_glycine = round(target / glycine)
    heavy = [tokenizer.index["G"]] * n_glycine
    leftover = abs(target - n_glycine * glycine)
    # Wide enough to absorb that leftover, and far narrower than the
    # several hundred Da between one candidate charge and the next.
    tolerance = 1.5 * leftover / target * 1e6

    model = _model(
        charge_range=(1, 4),
        precursor_mass_tol=tolerance,
        isotope_error_range=(0, 0),
    )
    light_window = model._matching_window(
        _tokens(tokenizer, light), annotated_mass, observed_mz, 2
    )
    heavy_window = model._matching_window(
        heavy, annotated_mass, observed_mz, 2
    )

    assert light_window is not None and light_window[0] == 2
    assert heavy_window is not None and heavy_window[0] == 3


def _match(sequence, score, charge=2):
    """A PSM with the given sequence, score and precursor charge."""
    return psm.PepSpecMatch(
        sequence=sequence,
        spectrum_id=("file", "1"),
        peptide_score=score,
        charge=charge,
        calc_mz=np.nan,
        exp_mz=500.0,
        aa_scores=np.array([score]),
    )


def test_select_chimera_keeps_both_slots():
    """Two different peptides are both reported for the spectrum."""
    model = _model()
    kept = model._select_chimera(
        [_match("PEPTIDEK", 0.9), _match("LLGGSSAAR", 0.8)]
    )
    assert [m.sequence for m in kept] == ["PEPTIDEK", "LLGGSSAAR"]
    assert all(m.spectrum_id == ("file", "1") for m in kept)


def test_select_chimera_deduplicates():
    """Both slots can converge; keep the higher-scoring copy."""
    model = _model()
    kept = model._select_chimera(
        [_match("PEPTIDEK", 0.4), _match("PEPTIDEK", 0.9)]
    )
    assert len(kept) == 1
    assert kept[0].peptide_score == 0.9


def test_select_chimera_drops_short_peptides():
    """A slot below min_peptide_len is not reported."""
    model = _model(min_peptide_len=6)
    kept = model._select_chimera([_match("PEPTIDEK", 0.9), _match("AAK", 0.8)])
    assert [m.sequence for m in kept] == ["PEPTIDEK"]


def test_select_chimera_drops_internal_nterm_mods():
    """An N-terminal modification past the start is not valid ProForma."""
    model = _model()
    kept = model._select_chimera(
        [_match("PEPTIDEK", 0.9), _match("PEP[Acetyl]-TIDEK", 0.8)]
    )
    assert [m.sequence for m in kept] == ["PEPTIDEK"]


def _fragment_mzs(peptide, charges=(1,)):
    """b and y ion m/z of an unmodified peptide, computed independently of
    the model, as a zero-padded m/z tensor."""
    masses = np.array([Config().residues[aa] for aa in peptide])
    prefix = np.cumsum(masses)[:-1]
    neutral = np.concatenate((prefix, masses.sum() - prefix + H2O_MASS))
    mz = np.concatenate([(neutral + z * PROTON_MASS) / z for z in charges])
    return torch.tensor(np.append(np.sort(mz), [0.0, 0.0]))


def test_select_chimera_drops_peak_overlap_variant():
    """Two variants of one peptide match the same peaks: keep the
    higher-scoring one."""
    model = _model(chimera_max_peak_iou=0.2)
    mz = _fragment_mzs("PEPTIDEK")
    # Swapping two residues keeps every ion but the ones between them.
    kept = model._select_chimera(
        [_match("PEPTIEDK", 0.4), _match("PEPTIDEK", 0.9)], mz, 2
    )
    assert [m.sequence for m in kept] == ["PEPTIDEK"]


def test_select_chimera_keeps_two_peptides_with_own_peaks():
    """The two peptides of a real chimera share few peaks: keep both."""
    model = _model(chimera_max_peak_iou=0.2)
    mz = torch.cat((_fragment_mzs("PEPTIDEK"), _fragment_mzs("LLGGSSAAR")))
    kept = model._select_chimera(
        [_match("PEPTIDEK", 0.9), _match("LLGGSSAAR", 0.8)], mz, 2
    )
    assert [m.sequence for m in kept] == ["PEPTIDEK", "LLGGSSAAR"]


def test_select_chimera_peak_overlap_off():
    """Without a threshold, an overlapping pair is kept."""
    model = _model(chimera_max_peak_iou=None)
    kept = model._select_chimera(
        [_match("PEPTIDEK", 0.9), _match("PEPTIEDK", 0.4)],
        _fragment_mzs("PEPTIDEK"),
        2,
    )
    assert len(kept) == 2


def test_peak_iou_fragment_charges_follow_precursor_charge():
    """Fragment charges go up to min(2, precursor charge - 1)."""
    model = _model()
    mz = _fragment_mzs("PEPTIDEK", charges=(2,))  # doubly charged ions only
    assert model._peak_iou("PEPTIDEK", "PEPTIEDK", mz, 2) == 0.0
    assert model._peak_iou("PEPTIDEK", "PEPTIEDK", mz, 3) > 0.5


def test_peak_iou_each_peptide_at_its_own_charge():
    """Each peptide's fragment charges follow its own precursor charge: a
    2+ peptide is not matched to doubly charged ions."""
    model = _model()
    mz = _fragment_mzs("PEPTIDEK", charges=(2,))  # doubly charged ions only
    assert model._peak_iou("PEPTIDEK", "PEPTIEDK", mz, 3, 3) > 0.5
    assert model._peak_iou("PEPTIDEK", "PEPTIEDK", mz, 3, 2) == 0.0
    assert model._peak_iou("PEPTIDEK", "PEPTIEDK", mz, 2, 3) == 0.0


def test_select_chimera_uses_each_match_charge():
    """The overlap is measured at the decoded charges, not the spectrum's:
    with doubly charged ions only, a 3+ pair overlaps and loses its second
    peptide even when the spectrum is annotated 2+, and a 3+/2+ pair does
    not overlap even when it is annotated 3+."""
    model = _model(chimera_max_peak_iou=0.2)
    mz = _fragment_mzs("PEPTIDEK", charges=(2,))
    kept = model._select_chimera(
        [_match("PEPTIDEK", 0.9, 3), _match("PEPTIEDK", 0.4, 3)], mz, 2
    )
    assert [m.sequence for m in kept] == ["PEPTIDEK"]
    kept = model._select_chimera(
        [_match("PEPTIDEK", 0.9, 3), _match("PEPTIEDK", 0.4, 2)], mz, 3
    )
    assert [m.sequence for m in kept] == ["PEPTIDEK", "PEPTIEDK"]


def test_residue_masses_nterm_first_with_mods():
    """N-terminus first despite the reversed tokenizer; an N-terminal
    modification is carried by the first residue."""
    model = _model()
    residues = Config().residues
    masses = model._residue_masses("[Acetyl]-PEM[Oxidation]K")
    expected = [
        residues["P"] + residues["[Acetyl]-"],
        residues["E"],
        residues["M[Oxidation]"],
        residues["K"],
    ]
    np.testing.assert_allclose(masses, expected)


def test_config_empty_value_turns_option_off(tmp_path):
    """An option a user config leaves empty is off, not the default."""
    import yaml

    default = yaml.safe_load(Config._default_config.read_text())
    assert default["chimera_max_peak_iou"] == 0.2
    assert Config().chimera_max_peak_iou == 0.2
    default["chimera_max_peak_iou"] = None
    default["isolation_window_width"] = None
    path = tmp_path / "user.yaml"
    path.write_text(yaml.safe_dump(default))
    config = Config(str(path))
    assert config.chimera_max_peak_iou is None
    assert config.isolation_window_width is None


def test_build_psm_returns_none_when_nothing_decoded():
    """An empty slot produces no PSM."""
    model = _model()
    assert model._build_psm([], [], 2, ("file", "1"), 500.0) is None


def test_chimeric_data_and_prediction(
    tmp_path, mgf_chimera, tiny_config_chimera
):
    """The whole chimeric path, from annotation file to PSMs.

    Covers what the unit tests above cannot: that the dataset splits the
    annotation into two targets, that a single-peptide spectrum leaves the
    second empty, and that prediction reports one PSM per slot under one
    spectrum identifier.
    """
    config = Config(tiny_config_chimera)
    config.max_epochs = 1
    config.n_layers = 1
    config.dim_model = 32
    config.dim_feedforward = 32
    config.lance_dir = str(tmp_path / "lance")

    runner = ModelRunner(config=config, output_dir=tmp_path)
    runner.initialize_trainer(train=True)
    runner.initialize_tokenizer()
    runner.initialize_model(train=True)
    runner.initialize_data_module([str(mgf_chimera)], [str(mgf_chimera)])
    runner.loaders.setup()
    batch = next(iter(runner.loaders.train_dataloader()))

    # Both targets reach the model.
    assert "seq_2" in batch
    truths_b = runner.model._detokenize_targets(batch["seq_2"])
    # The fixture's last spectrum names one peptide, so its second slot is
    # empty; the other two name two.
    assert truths_b[-1] == ""
    assert all(truths_b[i] for i in range(len(truths_b) - 1))

    assert torch.isfinite(runner.model.training_step(batch))

    psms = runner.model.predict_step(batch)
    n_spectra = batch["seq"].shape[0]
    # At most one PSM per slot, and the pair shares a spectrum id.
    assert 0 < len(psms) <= 2 * n_spectra
    by_spectrum = collections.Counter(p.spectrum_id for p in psms)
    assert all(count <= 2 for count in by_spectrum.values())
    for spectrum_id, count in by_spectrum.items():
        sequences = {p.sequence for p in psms if p.spectrum_id == spectrum_id}
        assert len(sequences) == count  # deduplicated

    # The reported charge has to yield a calculated m/z downstream.
    runner.model.out_writer = ms_io.MztabWriter(str(tmp_path / "out.mztab"))
    runner.model.on_predict_batch_end(psms)
    assert len(runner.model.out_writer.psms) == len(psms)
    assert all(np.isfinite(p.calc_mz) for p in runner.model.out_writer.psms)


def _mixed_batch(model):
    """One chimeric and one single-peptide spectrum, with their scores."""
    torch.manual_seed(0)
    truth_a = model.tokenizer.tokenize(["PEPTIDEK", "LESLIEK"], add_stop=True)
    # The second peptide pads to its own length; only the first spectrum
    # has one.
    second = model.tokenizer.tokenize(["EDITHR"], add_stop=True)
    truth_b = torch.zeros((2, second.shape[1]), dtype=truth_a.dtype)
    truth_b[0] = second[0]
    batch = {"seq": truth_a, "seq_2": truth_b}
    pred = torch.randn(2, model.decoder_frames + 1, model.vocab_size)
    return batch, pred


def test_per_spectrum_loss_averages_to_the_logged_loss():
    """The split is a partition of the loss, so it has to sum back to it."""
    model = _model()
    batch, pred = _mixed_batch(model)

    loss, _, per_spectrum, _ = model._chimera_loss(pred, [], batch)

    assert per_spectrum.shape == (2,)
    assert torch.allclose(per_spectrum.mean(), loss)


def test_the_validation_split_separates_the_two_kinds(monkeypatch):
    """Each kind is logged with its own mean and its own count."""
    model = _model()
    batch, pred = _mixed_batch(model)
    _, _, per_spectrum, _ = model._chimera_loss(pred, [], batch)

    logged = {}

    def fake_log(name, value, **kwargs):
        logged[name] = (float(value), kwargs["batch_size"])

    monkeypatch.setattr(model, "log", fake_log)
    model._log_chimeric_split("valid", per_spectrum, batch)

    assert logged["valid_CTCLoss_chimeric"] == (
        pytest.approx(float(per_spectrum[0])),
        1,
    )
    assert logged["valid_CTCLoss_single"] == (
        pytest.approx(float(per_spectrum[1])),
        1,
    )


def test_a_batch_of_one_kind_logs_only_that_kind(monkeypatch):
    """An empty group would otherwise log a nan into the epoch average."""
    model = _model()
    peptide, empty, pred = _one_labelled_peptide(model)
    batch = {"seq": peptide, "seq_2": empty}
    _, _, per_spectrum, _ = model._chimera_loss(pred, [], batch)

    logged = []
    monkeypatch.setattr(
        model, "log", lambda name, value, **kwargs: logged.append(name)
    )
    model._log_chimeric_split("valid", per_spectrum, batch)

    assert logged == ["valid_CTCLoss_single"]


def test_the_isolation_window_spans_every_charge():
    """One interval per charge, covering every m/z the window could hold."""
    model = _model(
        chimera=True, charge_range=(1, 4), isolation_window_width=1.6
    )
    mz = 600.0
    windows = model._isolation_windows(mz)
    assert [z for z, _, _ in windows] == [1, 2, 3, 4]
    for z, lo, hi in windows:
        assert lo == pytest.approx((mz - 0.8 - PROTON_MASS) * z - H2O_MASS)
        assert hi == pytest.approx((mz + 0.8 - PROTON_MASS) * z - H2O_MASS)
        # Wide enough to subsume the isotope errors it replaces.
        assert hi - lo == pytest.approx(1.6 * z)


def test_a_peptide_above_the_recorded_precursor_is_accepted():
    """The case the old windows could never reach.

    The isotope centers are always ``mass - iso * spacing``, so a peptide
    isolated ABOVE the recorded m/z is unreachable however many isotopes
    are allowed. About half of the co-isolated ones sit there.
    """
    model = _model(
        chimera=True, charge_range=(1, 4), isolation_window_width=1.6
    )
    mz, z = 600.0, 2
    residue_mass = (mz + 0.45 - PROTON_MASS) * z - H2O_MASS
    assert any(
        lo <= residue_mass <= hi for _, lo, hi in model._isolation_windows(mz)
    )
    old = model._residue_mass_windows(
        model._precursor_candidates((mz - PROTON_MASS) * z, mz, z)
    )
    assert not any(lo <= residue_mass <= hi for _, lo, hi in old)


def test_a_mass_outside_every_interval_is_still_rejected():
    """The constraint is looser, not absent."""
    model = _model(
        chimera=True, charge_range=(1, 4), isolation_window_width=1.6
    )
    windows = model._isolation_windows(600.0)
    beyond = max(hi for _, _, hi in windows) + 10.0
    assert not any(lo <= beyond <= hi for _, lo, hi in windows)


def test_without_a_width_every_window_is_unchanged():
    """The regression guard: an unconfigured run decodes exactly as before."""
    model = _model(chimera=True, charge_range=(1, 4))
    mass, mz, z = 1198.0, 600.0, 2
    old = model._residue_mass_windows(model._precursor_candidates(mass, mz, z))
    assert model._slot_windows(mass, mz, z) == old


def test_a_chimeric_model_holds_every_slot_to_the_isolation_window():
    """Neither peptide is held to the recorded precursor: the selected ion
    is often a third species, and both labels are co-isolated neighbours.
    A single-peptide model keeps the precursor windows."""
    mass, mz, z = 1198.0, 600.0, 2
    model = _model(
        chimera=True, charge_range=(1, 4), isolation_window_width=1.6
    )
    assert model._slot_windows(mass, mz, z) == model._isolation_windows(mz)
    single = _model(
        chimera=False, charge_range=(1, 4), isolation_window_width=1.6
    )
    assert single._slot_windows(mass, mz, z) == single._residue_mass_windows(
        single._precursor_candidates(mass, mz, z)
    )


def test_database_padding_does_not_change_a_candidate_score():
    """A padded candidate scores as it does alone.

    `embed` cannot infer which positions are padding: de novo frames and
    database candidates both use token 0, and only the caller knows which
    it means. When it guessed, real positions attended to padding and a
    candidate's score depended on what it happened to be batched with.
    """
    from casanovo.denovo.model import DbSpec2Pep

    tokenizer = _tokenizer()
    model = DbSpec2Pep(
        dim_model=8,
        n_head=2,
        dim_feedforward=8,
        n_layers=1,
        max_peptide_len=20,
        tokenizer=tokenizer,
    ).eval()

    short = tokenizer.tokenize(["PEPTIDEK"], add_stop=True)
    # The same peptide, padded as a longer candidate would pad it.
    padded = torch.zeros((1, short.shape[1] + 6), dtype=short.dtype)
    padded[:, : short.shape[1]] = short

    batch = _spectrum_batch(n_spectra=1)
    mzs, ints, precursors, _ = model._process_batch(batch)
    memory, mem_masks = model.encoder(mzs, ints)

    def score(tokens):
        with torch.no_grad():
            probs, _ = model(
                {
                    "memory": memory,
                    "mem_masks": mem_masks,
                    "precursors": precursors,
                    "seq": tokens,
                }
            )
        # Only the real positions, and the precursor column `embed` adds.
        return probs[:, : short.shape[1] + 1]

    assert torch.allclose(score(short), score(padded), atol=1e-6)


def test_peptide_score_is_the_product_of_the_residue_scores():
    """Upstream's aggregation, not the mean the CTC arm had.

    It also has to survive `on_predict_batch_end`, which merges an
    N-terminal modification's score into the residue that follows it
    (`aa_scores[1] *= aa_scores[0]`, element 0 dropped). A product is
    unchanged by that; a mean is not, so a mean would stop being the
    aggregate of the very scores reported beside it.
    """
    model = _model()
    confs = [0.9, 0.8, 0.5]
    match = model._build_psm(
        _tokens(model.tokenizer, "PEK"), confs, 2, ("file", "1"), 400.0
    )
    assert match.peptide_score == pytest.approx(0.9 * 0.8 * 0.5)
    # Not the mean, which this deliberately replaces.
    assert match.peptide_score != pytest.approx(np.mean(confs))


def test_the_ctc_posterior_replaces_the_product_when_there_is_one():
    """The peptide score is P(y|x), not the product of residue maxima.

    The product stands only where the target cannot be aligned to the
    frames, which is the fallback `_build_psm` keeps.
    """
    model = _model()
    confs = [0.9, 0.8, 0.5]
    tokens = _tokens(model.tokenizer, "PEK")
    args = (tokens, confs, 2, ("file", "1"), 400.0)

    fallback = model._build_psm(*args)
    scored = model._build_psm(*args, None, 0.25)

    assert fallback.peptide_score == pytest.approx(0.9 * 0.8 * 0.5)
    assert scored.peptide_score == pytest.approx(0.25)
    # The residues reported beside it are the same either way.
    assert np.allclose(scored.aa_scores, fallback.aa_scores)


def test_residue_confidence_is_a_weighted_mean_of_its_own_frames():
    """The marginal is an average over frames, so it cannot leave their range.

    The rule it replaces took a maximum, which sits at the top of that
    range by construction and is pushed there further the more frames a
    residue happens to occupy. An average cannot be outside it, whatever
    the alignment posterior does, so this catches a sign or index error
    in the forward-backward that still produced finite numbers.
    """
    model = _model()
    torch.manual_seed(0)
    target = _tokens(model.tokenizer, "PEK") + [model.stop_token]
    log_probs = torch.randn(12, model.vocab_size).log_softmax(-1)

    (got,) = model._ctc_marginals(log_probs.unsqueeze(0), [target])

    assert len(got) == len(target)
    probs = log_probs.exp()
    for confidence, token in zip(got, target):
        frames = probs[:, token]
        assert float(frames.min()) <= confidence <= float(frames.max())


def test_a_peptide_that_misses_every_window_keeps_its_score(monkeypatch):
    """PMC may give up, and what it leaves behind is scored like the rest.

    Earlier runs subtracted one from its score. That marked down the
    labels whose peptides sit off the recorded precursor along with the
    wrong peptides, so the greedy peptide now keeps its plain score, as
    the AR decoder's fallback does.
    """
    model = _model(decoder_frames=8, min_peptide_len=0).eval()
    batch = _spectrum_batch(n_spectra=1)
    _, _, precursors, _ = model._process_batch(batch)

    # A precursor mass no path can reach, so no window accepts anything
    # and PMC gives up, leaving the greedy peptide behind.
    precursors = precursors.clone()
    precursors[:, 0] = 50_000.0
    logits = torch.zeros(1, model.decoder_frames + 1, model.vocab_size)
    idx = model.tokenizer.index
    for frame, token in enumerate([idx["K"], idx["A"], idx["E"]]):
        logits[:, frame, token] = 5.0

    (decoded,) = model._decode_frames(logits, precursors)
    assert (
        model._matching_window(
            decoded.tokens, 50_000.0, precursors[0, 2].item(), 2
        )
        is None
    ), "an unreachable precursor cannot be matched"

    monkeypatch.setattr(model, "_forward_step", lambda b: (logits, None))
    monkeypatch.setattr(
        model, "_process_batch", lambda b: (None, None, precursors, None)
    )
    psms = model.predict_step(batch)

    assert psms, "the greedy peptide should still be reported"
    assert all(p.peptide_score > 0 for p in psms)


def test_the_stop_is_scored_with_the_peptide_not_among_the_residues():
    """CTC supervises the stop, so upstream's score counts it.

    It must not reach `aa_scores`, which is reported per residue and has
    to stay one entry per residue of the sequence; putting it there would
    shift every residue's score by one in the mzTab.
    """
    model = _model()
    confs = [0.9, 0.8, 0.5]
    tokens = _tokens(model.tokenizer, "PEK")
    args = (tokens, confs, 2, ("file", "1"), 400.0)

    without = model._build_psm(*args)
    with_stop = model._build_psm(*args, 0.5)

    # Reported residues are unchanged; only the score sees the stop.
    assert len(with_stop.aa_scores) == len(without.aa_scores) == len(tokens)
    assert np.allclose(with_stop.aa_scores, without.aa_scores)
    assert with_stop.peptide_score == pytest.approx(
        without.peptide_score * 0.5
    )
    assert with_stop.peptide_score < float(np.prod(with_stop.aa_scores))


def test_the_mass_search_may_emit_one_stop_and_only_one():
    """The stop carries no mass, so its own pin would re-admit it.

    Pinned tokens may only be emitted from the zero-mass bin. A stop of
    zero mass would leave the state on that bin, where a blank could
    return and emit a second, counting its log-probability twice in a
    score that reports one stop. Stepping it a bin moves the state out of
    reach of its own pin.

    The decoded peptide cannot show this, since the stops are stripped
    either way, so assert the rule: the stop has one legal target and it
    is not where it starts.
    """
    model = _model()
    stop = model.stop_token
    assert (
        model.token_masses[stop].item() == 0.0
    ), "the stop must carry no mass"

    resolution, n_bins, zero_bin = 0.01, 64, 8
    device = model.token_masses.device
    (
        emit_idx,
        delta_idx,
        _,
        emit_pinned,
        emit_is_stop,
        deltas,
    ) = model._pmc_alphabet(model.vocab_size, 5_000.0, resolution, device)
    emit_tokens = [int(c) for c in emit_idx]

    assert stop in deltas, "the stop must be emittable"
    assert deltas[stop] == 1, "the stop must still move the state"
    assert emit_pinned[emit_tokens.index(stop)], "and it must be pinned"
    bins = torch.arange(n_bins, device=device)
    raw_src = bins.unsqueeze(0) - delta_idx.unsqueeze(1)
    valid = (raw_src >= 0) & (raw_src < n_bins)
    src_bins = raw_src.clamp(0, n_bins - 1)
    pinned_only = torch.tensor(emit_pinned, device=device).unsqueeze(1)
    valid &= ~pinned_only | (
        bins.unsqueeze(0) == zero_bin + delta_idx.unsqueeze(1)
    )

    row = emit_tokens.index(stop)
    targets = [int(b) for b in bins[valid[row]]]
    assert targets == [
        zero_bin + 1
    ], "the stop must have exactly one legal target, one bin along"
    assert (
        int(src_bins[row, zero_bin + 1]) == zero_bin
    ), "and it must be reachable only from the zero-mass bin"


def test_the_mass_search_needs_a_reversed_tokenizer(caplog):
    """The stop's pin only lands where the frame flip puts it.

    PMC pins the stop to the zero-mass bin, which is the opening of its
    own order after the frames are flipped. A reversed tokenizer closes
    the peptide with the stop, so flipping opens with it. Without the
    flip the stop closes the frames instead, at full residue mass, where
    the pin cannot place it, and the search would return peptides the
    caller could not trust. Decline it instead.

    `model_runner` always builds a reversed tokenizer, so this guards a
    directly constructed model.
    """
    forward = ChimeraTokenizer(
        residues=Config().residues,
        reverse=False,
        start_token=None,
        stop_token="$",
    )
    model = _model(tokenizer=forward)
    assert not model.tokenizer.reverse

    logits = torch.zeros(model.decoder_frames + 1, model.vocab_size)
    with caplog.at_level("WARNING"):
        assert model._pmc_decode(logits, 500.0) is None
    assert "reversed tokenizer" in caplog.text

    # Warned once, not once per spectrum.
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert model._pmc_decode(logits, 500.0) is None
    assert "reversed tokenizer" not in caplog.text


def test_pmc_decode_recovers_a_wrong_annotated_charge():
    """A wrong annotated charge is recoverable via ``charge_range``.

    Ported from the unit tests upstream split up: the mass search runs
    per slot, so this holds for a single-peptide model too, and that is
    the simpler case to state it in.
    """
    model = _model(chimera=False)
    tokenizer = model.tokenizer
    idx = tokenizer.index
    aa_k, aa_g, aa_a, aa_e = idx["K"], idx["G"], idx["A"], idx["E"]

    logits = torch.full((4, model.vocab_size), -10.0)
    logits[0, aa_k] = 5.0
    logits[1, aa_g] = 5.0
    logits[1, aa_a] = 4.9
    logits[2, aa_e] = 5.0
    logits[3, model.blank_token] = 5.0

    masses = model.token_masses
    true_mass = (masses[aa_k] + masses[aa_a] + masses[aa_e]).item() + H2O_MASS
    # The spectrum is really 2+, but is annotated 3+. The m/z is the one
    # the instrument observed; the neutral mass implied by the wrong
    # charge is not the peptide's.
    true_charge, annotated_charge = 2, 3
    precursor_mz = true_mass / true_charge + PROTON_MASS
    wrong_mass = (precursor_mz - PROTON_MASS) * annotated_charge
    assert not model._fits_precursor_mass([aa_k, aa_a, aa_e], wrong_mass)

    # Trusting the annotation (the default), the peptide is unreachable.
    assert model.charge_range is None
    assert (
        model._pmc_decode(logits, wrong_mass, precursor_mz, annotated_charge)
        is None
    )

    # Allowing 2-6 recovers it, and reports the charge it matched under
    # rather than the annotated one.
    model.charge_range = (2, 6)
    decoded = model._pmc_decode(
        logits, wrong_mass, precursor_mz, annotated_charge
    )
    assert decoded.tokens == [aa_k, aa_a, aa_e]
    assert len(decoded.scores) == len(decoded.tokens)
    assert decoded.charge == true_charge

    # A range that excludes the true charge does not.
    model.charge_range = (4, 6)
    assert (
        model._pmc_decode(logits, wrong_mass, precursor_mz, annotated_charge)
        is None
    )

    # Without an m/z there is nothing to recompute the mass from, so the
    # range is inert and the annotated charge stands.
    model.charge_range = (2, 6)
    assert model._pmc_decode(logits, wrong_mass) is None


# --- the duplication penalty (CHIMERA_REPEL_MARGIN) --------------------


def _single_batch(model, peptide="PEPTIDEK"):
    """One spectrum, one annotated peptide, so one slot is left free."""
    truth_a = model.tokenizer.tokenize([peptide], add_stop=True)
    return {"seq": truth_a, "seq_2": torch.zeros_like(truth_a)}, truth_a


def _emitting(model, tokens, n_frames, confidence=12.0):
    """Logits for one slot that emit ``tokens`` and then blanks."""
    scores = torch.zeros(n_frames, model.vocab_size)
    scores[:, model.blank_token] = confidence
    for frame, token in enumerate(tokens):
        scores[frame, model.blank_token] = 0.0
        scores[frame, token] = confidence
    return scores


def _slots(model, slot_a, slot_b):
    """One spectrum's prediction, built from its two slots."""
    return torch.cat([slot_a, slot_b]).unsqueeze(0)


def _repel(model, slot_a, slot_b, batch):
    return model._chimera_loss(_slots(model, slot_a, slot_b), [], batch)[3]


def test_a_duplicated_free_slot_pays_the_penalty():
    """Both slots emitting the annotated peptide is the case this targets."""
    model = _model()
    batch, truth = _single_batch(model)
    tokens = [int(t) for t in truth[0] if t]
    width_a = model.chimera_split
    width_b = model.decoder_frames + 1 - width_a

    duplicate = _repel(
        model,
        _emitting(model, tokens, width_a),
        _emitting(model, tokens, width_b),
        batch,
    )
    # Both slots explain the peptide equally well, so the gap is ~0 and the
    # hinge pays out in full.
    assert float(duplicate.gap) == pytest.approx(0.0, abs=1e-3)
    assert float(duplicate.penalty) == pytest.approx(
        CHIMERA_REPEL_MARGIN, abs=1e-3
    )


def test_a_free_slot_doing_something_else_pays_nothing():
    """The term penalises duplication, not the presence of a prediction."""
    model = _model()
    batch, truth = _single_batch(model)
    tokens = [int(t) for t in truth[0] if t]
    other = [t for t in range(1, model.vocab_size - 1) if t not in tokens][:4]
    width_a = model.chimera_split
    width_b = model.decoder_frames + 1 - width_a

    distinct = _repel(
        model,
        _emitting(model, tokens, width_a),
        _emitting(model, other, width_b),
        batch,
    )
    assert float(distinct.gap) > CHIMERA_REPEL_MARGIN
    assert float(distinct.penalty) == pytest.approx(0.0)


def test_two_annotated_peptides_are_left_alone():
    """A spectrum naming both peptides has no free slot to push."""
    model = _model()
    batch, pred = _mixed_batch(model)
    chimeric = {k: v[:1] for k, v in batch.items()}

    repel = model._chimera_loss(pred[:1], [], chimeric)[3]

    assert float(repel.penalty) == pytest.approx(0.0)


def test_the_penalty_stays_out_of_the_reported_loss():
    """`valid_CTCLoss` has to remain the quantity earlier runs reported."""
    model = _model()
    batch, truth = _single_batch(model)
    tokens = [int(t) for t in truth[0] if t]
    width_a = model.chimera_split
    width_b = model.decoder_frames + 1 - width_a
    pred = _slots(
        model,
        _emitting(model, tokens, width_a),
        _emitting(model, tokens, width_b),
    )

    loss, _, per_spectrum, repel = model._chimera_loss(pred, [], batch)

    assert float(repel.penalty) > 0.0
    assert torch.allclose(loss, per_spectrum.mean())


def test_the_penalty_does_not_push_the_assigned_slot():
    """`assigned` is detached, so only the free slot feels this gradient."""
    model = _model()
    batch, truth = _single_batch(model)
    tokens = [int(t) for t in truth[0] if t]
    width_a = model.chimera_split
    width_b = model.decoder_frames + 1 - width_a
    slot_a = _emitting(model, tokens, width_a).requires_grad_(True)
    slot_b = _emitting(model, tokens, width_b).requires_grad_(True)

    repel = _repel(model, slot_a, slot_b, batch)
    repel.penalty.backward()

    # The assigned slot is whichever explains the peptide better; the other
    # is the one this term is for. Exactly one of them carries gradient.
    carried = [
        slot is not None and bool(slot.abs().sum() > 0)
        for slot in (slot_a.grad, slot_b.grad)
    ]
    assert carried.count(True) == 1, carried
