"""Unit tests for the conditional peptide chain.

Chain mode decodes two co-fragmented peptides by running one decoder
twice, the second pass conditioned on the first pass's peptide through
the frames' own token inputs, rather than in two parallel slots of one
pass (``test_chimera.py``). Both passes share every parameter.

Only the two-peptide spectra train the model, and each contributes both
passes. Keeping the first pass's loss is what makes that objective
well-posed rather than merely safe: with the gate shut the two passes
compute the same function, so a second-pass-only objective would be
asking the unconditioned decoder to emit the second peptide. Several
tests below pin that structure down.
"""

import collections
import re

import numpy as np
import pytest
import torch

from casanovo.config import Config
from casanovo.data import ms_io
from casanovo.denovo.chimera import ChimeraTokenizer
from casanovo.denovo.model import Spec2Pep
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
    """A small chain model."""
    params = dict(
        dim_model=8,
        n_head=2,
        dim_feedforward=8,
        n_layers=1,
        decoder_frames=20,
        tokenizer=_tokenizer(),
        chimera=False,
        chain=True,
    )
    params.update(kwargs)
    return Spec2Pep(**params)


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


def _annotated_batch(model, peptides):
    """A batch annotated with one or two peptides per spectrum.

    ``peptides`` is one ``(first, second)`` pair per spectrum; an empty
    second peptide is a single-peptide annotation.
    """
    batch = _spectrum_batch(n_spectra=len(peptides))
    tokenizer = model.tokenizer
    first = tokenizer.tokenize([pair[0] for pair in peptides], add_stop=True)

    # As `ChimeraAnnotatedSpectrumDataset` builds it: an unannotated
    # second peptide is a row of padding, which depthcharge cannot
    # tokenize, so those rows are left empty.
    filled = [i for i, pair in enumerate(peptides) if pair[1]]
    if filled:
        tokens = tokenizer.tokenize(
            [peptides[i][1] for i in filled], add_stop=True
        )
        second = torch.zeros(
            (len(peptides), tokens.shape[1]), dtype=tokens.dtype
        )
        second[torch.tensor(filled)] = tokens
    else:
        second = torch.zeros((len(peptides), 1), dtype=first.dtype)

    batch["seq"] = first
    batch["seq_2"] = second
    return batch


def _value(extra, name):
    """A diagnostic's value, asserting the batch had something to measure.

    ``extra`` carries ``(value, count)`` per key so that `_log_extra` can
    weight the epoch mean and withhold what a batch says nothing about.
    """
    value, count = extra[name]
    assert value is not None, f"{name} was not measured"
    assert count > 0, f"{name} has a value but covers nothing"
    return float(value)


def test_chimera_and_chain_are_exclusive():
    """The two two-peptide modes cannot both be on."""
    with pytest.raises(ValueError, match="at most one"):
        _model(chimera=True, chain=True)


# --- One decoder, shared --------------------------------------------


def test_the_chain_adds_no_parameters_but_the_gate():
    """Both passes run the same decoder.

    A second decoder would be a few hundred million parameters answering
    to the two-peptide spectra alone -- far more freedom than that many
    examples can constrain -- and would stop inheriting what the
    pretrained model knows. The gate is the only weight the mode adds.
    """
    chain = _model()
    single = _model(chain=False, decoder_frames=20)
    assert not hasattr(chain, "decoder_2")
    added = set(chain.state_dict()) - set(single.state_dict())
    assert added == set()
    assert "decoder.conditioning_gate" in chain.state_dict()


def test_both_passes_train_the_shared_trunk():
    """Gradients reach the encoder and the decoder from both passes.

    The counterpart of the sharing: this is a finetune, so there is
    nothing frozen, and the price of that is what the first pass's
    diagnostics are there to measure.
    """
    model = _model()
    batch = _annotated_batch(
        model, [("PEPTIDEK", "LESLIEK"), ("PEPTIDEK", "")]
    )
    loss, _, _, _ = model._chain_losses(batch)
    loss.backward()

    assert any(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0
        for p in model.encoder.parameters()
    )
    assert any(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0
        for p in model.decoder.parameters()
    )


# --- The conditioning gate ------------------------------------------


def test_gate_starts_closed_and_the_second_pass_matches_the_first():
    """At initialization the conditioned pass predicts what pass 1 does.

    The whole point of the zero-initialized gate. The decoder's token
    embedding rows are still at their pretrained values -- de novo
    decoding only ever looks up ``padding_idx``, whose row is held at
    zero, so rows 1 and up were never trained -- and without the gate a
    conditioning peptide would arrive as noise at every frame and move
    the first pass through the shared trunk from step one. ``dropout``
    is 0, so the equality is exact rather than approximate.

    This is also why the first pass's loss has to stay in the objective:
    at initialization the two passes are the same function of the same
    weights, so nothing distinguishes "train the conditioned pass toward
    B" from "retrain the decoder to emit B".
    """
    model = _model().eval()
    assert float(model.decoder.conditioning_gate) == 0.0

    batch = _spectrum_batch()
    # Both passes in the same grad context: the transformer takes a
    # different kernel path with autograd enabled, so comparing across
    # that boundary would differ in the last bits for no useful reason.
    with torch.no_grad():
        memories, mem_masks, precursors, unconditioned, _ = (
            model._chain_first_pass(batch)
        )
        # A real peptide at every frame, which a trained gate would act on.
        cond = model.tokenizer.tokenize(["PEPTIDEK"] * 2, add_stop=True)
        conditioned, _ = model._decode_pass(
            memories,
            mem_masks,
            precursors,
            cond_tokens=model._conditioning_tokens(cond),
            second=True,
        )
    assert torch.equal(conditioned, unconditioned)


def test_open_gate_changes_the_conditioned_pass():
    """With the gate open the conditioning peptide reaches the frames.

    The complement of the test above: a gate that never opened would pass
    it and mean the conditioning is wired to nothing.
    """
    model = _model().eval()
    with torch.no_grad():
        model.decoder.conditioning_gate.fill_(1.0)

    batch = _spectrum_batch()
    with torch.no_grad():
        memories, mem_masks, precursors, unconditioned, _ = (
            model._chain_first_pass(batch)
        )
        cond = model.tokenizer.tokenize(["PEPTIDEK"] * 2, add_stop=True)
        conditioned, _ = model._decode_pass(
            memories,
            mem_masks,
            precursors,
            cond_tokens=model._conditioning_tokens(cond),
            second=True,
        )
    assert not torch.allclose(conditioned, unconditioned)


def test_gate_receives_gradient():
    """The gate trains: a two-peptide batch puts gradient on it.

    A gate stuck at zero would make the second pass a copy of the first
    forever, and nothing else in the model would say so.
    """
    model = _model()
    batch = _annotated_batch(
        model, [("PEPTIDEK", "LESLIEK"), ("PEPTIDEK", "LESLIEK")]
    )
    loss, _, _, _ = model._chain_losses(batch)
    loss.backward()
    gradient = model.decoder.conditioning_gate.grad
    assert gradient is not None
    assert float(gradient.abs().sum()) > 0.0


def test_an_unconditioned_pass_refuses_a_conditioning_peptide():
    """Conditioning the first pass is a bug, not an option.

    It is the same decoder, but an unconditioned call leaves the gate
    out, so the peptide would arrive ungated, at full strength, through
    embedding rows the pretrained model never trained -- and would
    silently change the predictions the first pass is measured on.
    """
    model = _model().eval()
    batch = _spectrum_batch()
    mzs, ints, precursors, _ = model._process_batch(batch)
    with torch.no_grad():
        memories, mem_masks = model.encoder(mzs, ints)
        cond = model.tokenizer.tokenize(["PEPTIDEK"] * 2, add_stop=True)
        with pytest.raises(ValueError, match="second=True"):
            model._decode_pass(
                memories,
                mem_masks,
                precursors,
                cond_tokens=model._conditioning_tokens(cond),
            )


def test_the_first_pass_logits_do_not_depend_on_the_gate():
    """However far the gate opens, pass 1 is unchanged by it.

    The passes share the gate, so this is what keeps `CTCLoss_pass1` a
    measurement of the trunk rather than of the gate: a drift in it means
    the weights moved, which is the thing worth knowing.
    """
    model = _model().eval()
    batch = _spectrum_batch()
    with torch.no_grad():
        *_, before, _ = model._chain_first_pass(batch)
        model.decoder.conditioning_gate.fill_(5.0)
        *_, after, _ = model._chain_first_pass(batch)
    assert torch.equal(before, after)


# --- Targets, assignment and the objective --------------------------


def test_single_label_contributes_nothing_to_the_objective():
    """A single-peptide annotation trains nothing.

    This is a finetune on the chimeric spectra: a single-peptide
    annotation has nothing to condition the second pass on and no target
    for it to reach, and training it toward silence would suppress the
    second peptides this model exists to find. Its second pass is not
    even run, and its first pass is reported but not optimized.
    """
    model = _model()
    batch = _annotated_batch(model, [("PEPTIDEK", ""), ("LESLIEK", "")])

    calls = []
    real = model._decode_pass

    def counted(*args, **kwargs):
        calls.append(kwargs.get("cond_tokens"))
        return real(*args, **kwargs)

    model._decode_pass = counted
    loss, _, per_spectrum, extra = model._chain_losses(batch)

    assert len(calls) == 1, "a single-peptide batch needs one pass"
    assert calls[0] is None, "the only pass must be unconditioned"
    assert per_spectrum.numel() == 0
    assert _value(extra, "chain_n_double") == 0.0
    # A zero that still carries a graph, so the training step is a no-op
    # rather than an error about a loss with no gradient.
    assert float(loss) == 0.0
    assert loss.requires_grad
    # The first pass is still measured, which is the whole point of
    # keeping single-peptide spectra in a validation file.
    assert _value(extra, "CTCLoss_pass1_all") > 0.0
    assert _value(extra, "CTCLoss_pass1_single") > 0.0
    # And the absent class is withheld rather than reported as zero.
    assert extra["CTCLoss_pass1_chimeric"] == (None, 0)
    assert extra["CTCLoss_pass2"] == (None, 0)


def test_a_single_label_batch_moves_nothing():
    """And the no-op is real: no parameter takes a gradient from it."""
    model = _model()
    batch = _annotated_batch(model, [("PEPTIDEK", ""), ("LESLIEK", "")])
    loss, _, _, _ = model._chain_losses(batch)
    loss.backward()
    assert all(
        p.grad is None or float(p.grad.abs().sum()) == 0.0
        for p in model.parameters()
    )


def test_the_objective_is_both_passes_over_two_peptide_spectra():
    """Per chimeric spectrum: the mean of the two passes' losses.

    ``L = sum[l1(A) + l2(B)] / (2 * n_chimeric)``. Both terms are in, so
    the conflict between them is what opens the gate; dividing by
    peptides rather than spectra keeps the number on the same scale as a
    single-peptide run's CTC loss.
    """
    model = _model()
    batch = _annotated_batch(
        model, [("PEPTIDEK", ""), ("PEPTIDEK", "LESLIEK")]
    )
    loss, _, per_spectrum, extra = model._chain_losses(batch)

    assert _value(extra, "chain_n_double") == 1.0
    assert per_spectrum.shape == (1,)
    assert torch.allclose(loss, per_spectrum.mean())
    # The two passes average to the objective, over the chimeric spectra.
    assert torch.allclose(
        loss,
        (extra["CTCLoss_pass1"][0] + extra["CTCLoss_pass2"][0]) / 2,
    )
    # And pass 1 is reported for both label classes besides.
    assert _value(extra, "CTCLoss_pass1_single") > 0.0
    assert _value(extra, "CTCLoss_pass1_chimeric") > 0.0
    # Each carries the count it averages over, so the epoch mean weights
    # the batches rather than treating one spectrum like thirty.
    assert extra["CTCLoss_pass1_single"][1] == 1
    assert extra["CTCLoss_pass1_chimeric"][1] == 1
    assert extra["CTCLoss_pass1_all"][1] == 2


def test_the_first_pass_loss_is_in_the_objective():
    """Not just logged: it must carry gradient.

    The anchor is what makes the objective well-posed, so a refactor that
    detached it -- leaving the diagnostic intact and the training broken
    -- has to fail here.
    """
    model = _model()
    batch = _annotated_batch(model, [("PEPTIDEK", "LESLIEK")])

    # With the conditioned pass's contribution removed, a gradient can
    # only have come through the first pass's loss.
    real = model._decode_pass
    calls = {"n": 0}

    def detach_second(*args, **kwargs):
        scores, intermediates = real(*args, **kwargs)
        if kwargs.get("second"):
            calls["n"] += 1
            scores = scores.detach()
            intermediates = [one.detach() for one in intermediates]
        return scores, intermediates

    model._decode_pass = detach_second
    loss, _, _, _ = model._chain_losses(batch)
    loss.backward()
    assert calls["n"] == 1
    assert any(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0
        for p in model.decoder.parameters()
    )


def test_an_absent_class_is_withheld_rather_than_logged_as_zero():
    """The failure this guards against is silent and favourable.

    ``pass1_single`` is the number that decides whether the finetune cost
    the pretrained model anything. A batch holding no single-peptide
    spectrum has nothing to say about it, and logging a zero would fold
    into the epoch mean and make an unmeasured class look like a perfect
    one -- pulling the very metric the safety argument rests on toward
    "no loss at all", in the favourable direction, with no error anywhere.
    """
    model = _model()
    batch = _annotated_batch(model, [("PEPTIDEK", "LESLIEK")])
    _, _, _, extra = model._chain_losses(batch)

    # No single-peptide spectrum here, so that key is withheld.
    assert extra["CTCLoss_pass1_single"] == (None, 0)

    logged = {}
    model.log = lambda name, value, **kwargs: logged.__setitem__(
        name, (float(value), kwargs.get("batch_size"))
    )
    model._log_extra("valid", extra, batch_size=99)

    assert "valid_CTCLoss_pass1_single" not in logged
    assert "valid_CTCLoss_pass1_chimeric" in logged
    # And each key is weighted by what it covers, not by the batch: the
    # caller's batch_size is deliberately discarded.
    assert logged["valid_CTCLoss_pass1_chimeric"][1] == 1
    assert logged["valid_CTCLoss_pass1_all"][1] == 1
    assert all(size != 99 for _, size in logged.values())


def test_a_batch_with_nothing_to_measure_logs_no_loss():
    """And the placeholder zero never reaches ``valid_CTCLoss``.

    That key drives best-checkpoint selection. A chain batch holding no
    two-peptide spectrum has a zero loss only so the step can backward;
    logging it would fold a zero into the epoch mean and bias which
    checkpoint is kept -- in the favourable direction, and by an amount
    that depends on how the shuffle happened to distribute the
    two-peptide spectra across batches.
    """
    model = _model()
    logged = []
    model.log = lambda name, *a, **k: logged.append(name)

    empty = _annotated_batch(model, [("PEPTIDEK", ""), ("LESLIEK", "")])
    model.validation_step(empty, 0)
    assert "valid_CTCLoss" not in logged
    # The first pass is still measured on those spectra, which is the
    # point of keeping them in the validation file at all.
    assert "valid_CTCLoss_pass1_single" in logged

    logged.clear()
    mixed = _annotated_batch(model, [("PEPTIDEK", "LESLIEK"), ("EDITHR", "")])
    model.validation_step(mixed, 0)
    assert "valid_CTCLoss" in logged


def test_assignment_follows_the_first_pass():
    """The first pass picks which annotated peptide it accounts for.

    Not the order the annotation was written in: the remaining one is
    what the second decoder is trained toward. The logits here are built
    to prefer the annotation's *second* peptide, so the assignment has to
    swap.
    """
    model = _model().eval()
    first_pep, second_pep = "PEPTIDEK", "LESLIEK"
    batch = _annotated_batch(model, [(first_pep, second_pep)])

    # Frames that spell the second peptide outright, so pass 1 explains
    # it far better than the first.
    target = model.tokenizer.tokenize([second_pep], add_stop=True)[0]
    logits = torch.full((1, model.decoder_frames + 1, model.vocab_size), -10.0)
    logits[:, :, model.blank_token] = 0.0
    for frame, token in enumerate(target):
        logits[0, frame, int(token)] = 10.0
        logits[0, frame, model.blank_token] = -10.0

    def fixed(*args, **kwargs):
        return logits, []

    model._decode_pass = fixed
    _, _, _, extra = model._chain_losses(batch)
    assert _value(extra, "chain_assign_second_first") == 1.0


def test_the_second_pass_is_conditioned_on_the_assigned_peptide():
    """Teacher forcing: on the annotation, not on what pass 1 emitted.

    Training never conditions on an error, so the second decoder learns
    the conditional under a clean signal. Inference conditions on the
    prediction instead, and the gap between the two is what the
    experiment's oracle comparison measures.
    """
    model = _model().eval()
    batch = _annotated_batch(model, [("PEPTIDEK", "LESLIEK")])

    seen = []
    real = model._decode_pass

    def counted(*args, **kwargs):
        seen.append(kwargs.get("cond_tokens"))
        return real(*args, **kwargs)

    model._decode_pass = counted
    model._chain_losses(batch)

    assert len(seen) == 2
    assert seen[0] is None
    # Whichever peptide the first pass accounts for, laid out over the
    # frames exactly as the target carries it.
    assigned = {tuple(int(t) for t in row if t) for row in batch["seq"]} | {
        tuple(int(t) for t in row if t) for row in batch["seq_2"]
    }
    conditioned_on = tuple(int(t) for t in seen[1][0] if t)
    assert conditioned_on in assigned


def test_predict_step_conditions_on_the_reported_peptide():
    """Inference conditions the second pass on the first pass's peptide.

    Training conditions on the annotation; the decode has none, so it
    conditions on what it predicted, mass correction included. The second
    pass must therefore receive conditioning tokens, and they must be the
    first pass's decoded tokens.
    """
    model = _model().eval()
    batch = _spectrum_batch(n_spectra=1)

    seen = []
    real = model._decode_pass

    def counted(*args, **kwargs):
        seen.append(kwargs.get("cond_tokens"))
        return real(*args, **kwargs)

    model._decode_pass = counted
    with torch.no_grad():
        model.predict_step(batch)

    assert len(seen) == 2, "the chain decodes in two passes"
    assert seen[0] is None, "the first pass is unconditioned"
    assert seen[1] is not None, "the second pass must be conditioned"
    assert seen[1].shape == (1, model.decoder_frames)


def test_conditioning_tokens_are_padded_and_truncated():
    """Conditioning lays one token per frame, padded with token 0."""
    model = _model(decoder_frames=4)
    short = torch.tensor([[5, 6, 0, 0, 0]])
    assert torch.equal(
        model._conditioning_tokens(short), torch.tensor([[5, 6, 0, 0]])
    )

    # Longer than the frames: truncated, with a warning the first time.
    long = torch.tensor([[5, 6, 7, 8, 9, 10]])
    assert torch.equal(
        model._conditioning_tokens(long), torch.tensor([[5, 6, 7, 8]])
    )
    assert model._chain_truncation_warned


# --- The rest of the branch, left alone ------------------------------


def test_database_search_tokens_are_not_gated():
    """The gate must not reach a database search's candidate peptides.

    There the tokens are the question being asked, not a conditioning
    signal, so scaling them by a gate that starts at zero would erase the
    candidate and score every peptide alike. ``_prepare_frames`` defaults
    to leaving them alone, and only a caller that asks is gated.
    """
    model = _model().eval()
    tokens = model.tokenizer.tokenize(["PEPTIDEK"], add_stop=True)
    precursors = torch.tensor([[1000.0, 2.0, 501.0]])

    with torch.no_grad():
        ungated, _ = model.decoder._prepare_frames(
            tokens, precursors=precursors
        )
        gated, _ = model.decoder._prepare_frames(
            tokens, precursors=precursors, gate_tokens=True
        )
    assert not torch.allclose(ungated, gated), (
        "with the gate at zero a gated pass loses the tokens, so the two "
        "must differ -- otherwise the gate is reaching the database search"
    )


@pytest.mark.parametrize("chimera", [True, False])
def test_other_modes_ignore_the_gate(chimera):
    """The gate cannot touch the parallel or single-peptide models.

    Both are controls for the chain and are trained from this branch, so
    their predictions have to be the ones the branch made before the gate
    existed. The gate is built on every decoder, but only a caller that
    asks for it is gated, and neither of those modes asks: setting it to
    anything at all must leave their logits untouched.
    """
    model = _model(chimera=chimera, chain=False, decoder_frames=40).eval()
    batch = _spectrum_batch()

    with torch.no_grad():
        before, _ = model._forward_step(batch)
        model.decoder.conditioning_gate.fill_(5.0)
        after, _ = model._forward_step(batch)
    assert torch.equal(before, after)


def test_single_peptide_checkpoint_loads_into_the_chain():
    """A checkpoint from before the gate loads, with the gate at zero.

    The chain is warm-started from the pretrained non-chimeric NAR, whose
    checkpoint was written on a branch with no conditioning gate.
    ``load_from_checkpoint`` loads strictly, so without
    ``on_load_checkpoint`` that warm start fails outright rather than
    defaulting the parameter. Nothing else may differ: the gate is the
    only weight the chain adds.
    """
    chain = _model(decoder_frames=20)
    # The pretrained checkpoint as it exists: every weight but the gate.
    state = {
        key: value
        for key, value in chain.state_dict().items()
        if key != "decoder.conditioning_gate"
    }
    missing, unexpected = chain.load_state_dict(state, strict=False)
    assert list(missing) == ["decoder.conditioning_gate"]
    assert not list(unexpected)

    # And the hook fills it in, so a strict load succeeds and the gate
    # arrives closed -- the loaded model predicts as it was saved.
    checkpoint = {"state_dict": dict(state)}
    chain.on_load_checkpoint(checkpoint)
    assert float(checkpoint["state_dict"]["decoder.conditioning_gate"]) == 0.0
    chain.load_state_dict(checkpoint["state_dict"], strict=True)


def test_a_trained_gate_is_loaded_as_written():
    """The hook fills a gap; it must not reset a gate that was trained.

    Otherwise the chain could never be resumed or evaluated: every load
    would shut the conditioning off again.
    """
    chain = _model(decoder_frames=20)
    with torch.no_grad():
        chain.decoder.conditioning_gate.fill_(0.75)

    checkpoint = {"state_dict": dict(chain.state_dict())}
    chain.on_load_checkpoint(checkpoint)
    assert float(checkpoint["state_dict"]["decoder.conditioning_gate"]) == 0.75


def test_chain_data_and_prediction(tmp_path, mgf_chimera, tiny_config_chain):
    """The whole chain path, from annotation file to PSMs.

    The counterpart of ``test_chimera.py``'s end-to-end test: that the
    dataset splits the annotation into two targets for chain mode too,
    that a training step over a mixed batch is finite, and that the two
    passes report at most one PSM each under one spectrum identifier.
    """
    config = Config(tiny_config_chain)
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

    # The chain reads the chimeric annotations, so both targets arrive.
    assert "seq_2" in batch
    truths_b = runner.model._detokenize_targets(batch["seq_2"])
    # The fixture's last spectrum names one peptide; the others name two.
    assert truths_b[-1] == ""
    assert all(truths_b[i] for i in range(len(truths_b) - 1))

    assert torch.isfinite(runner.model.training_step(batch))

    psms = runner.model.predict_step(batch)
    n_spectra = batch["seq"].shape[0]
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


# -- the control arm: the same chain with the conditioned pass unweighted --


def test_the_control_arm_is_the_first_pass_alone():
    """At weight 0 the objective is pass 1 over the chimeric spectra.

    The FT control finetunes on the same spectra, through the same code,
    with the conditioning earning nothing. A plain non-chimeric finetune
    cannot even read a "PEP1:PEP2" annotation, so it would train on
    different data and control for nothing.
    """
    model = _model(chain_second_weight=0.0)
    batch = _annotated_batch(
        model, [("PEPTIDEK", ""), ("PEPTIDEK", "LESLIEK")]
    )
    loss, _, per_spectrum, extra = model._chain_losses(batch)

    assert _value(extra, "chain_second_weight") == 0.0
    assert per_spectrum.shape == (1,)
    # Pass 1 alone, not the two passes' mean.
    assert torch.allclose(loss, extra["CTCLoss_pass1"][0])
    assert not torch.allclose(
        loss, (extra["CTCLoss_pass1"][0] + extra["CTCLoss_pass2"][0]) / 2
    )


def test_the_control_still_reports_the_conditioned_pass():
    """Pass 2 is measured at weight 0, which is the control's whole point.

    What the conditioned pass does while only pass 1 trains is the curve
    the control exists to draw, and an unmeasured curve cannot draw it.
    """
    model = _model(chain_second_weight=0.0)
    batch = _annotated_batch(model, [("PEPTIDEK", "LESLIEK")])
    _, _, _, extra = model._chain_losses(batch)

    assert _value(extra, "CTCLoss_pass2") > 0.0
    assert extra["CTCLoss_pass2"][1] == 1


def test_the_control_puts_no_gradient_on_the_gate():
    """With pass 2 unweighted the gate cannot move, so it stays shut.

    That is what keeps the control unconditional: a gate that never opens
    keeps pass 2 equal to pass 1 for the whole run.
    """
    model = _model(chain_second_weight=0.0)
    batch = _annotated_batch(model, [("PEPTIDEK", "LESLIEK")])
    loss, _, _, _ = model._chain_losses(batch)
    loss.backward()

    gate = model.decoder.conditioning_gate
    assert gate.grad is None or float(gate.grad.abs().sum()) == 0.0
    # The trunk still trains: the control is a finetune, not a freeze.
    assert any(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0
        for p in model.encoder.parameters()
    )


def test_the_weighted_objective_stays_on_one_scale():
    """Dividing by (1 + w) keeps the arms' valid_CTCLoss comparable."""
    batch_peptides = [("PEPTIDEK", "LESLIEK")]
    losses = {}
    for weight in (0.0, 1.0):
        model = _model(chain_second_weight=weight)
        torch.manual_seed(0)
        batch = _annotated_batch(model, batch_peptides)
        loss, _, _, extra = model._chain_losses(batch)
        first = float(extra["CTCLoss_pass1"][0])
        second = float(extra["CTCLoss_pass2"][0])
        losses[weight] = (float(loss), first, second)

    loss0, first0, second0 = losses[0.0]
    loss1, first1, second1 = losses[1.0]
    assert loss0 == pytest.approx(first0, rel=1e-5)
    assert loss1 == pytest.approx((first1 + second1) / 2, rel=1e-5)


def test_the_weight_is_refused_without_the_chain():
    """It weighs the chain's conditioned pass and means nothing else."""
    with pytest.raises(ValueError, match="only weighs the chain"):
        Spec2Pep(
            dim_model=8,
            n_head=2,
            dim_feedforward=8,
            n_layers=1,
            decoder_frames=20,
            tokenizer=_tokenizer(),
            chimera=False,
            chain=False,
            chain_second_weight=0.0,
        )


def test_a_negative_weight_is_refused():
    """A negative weight would reward getting the second peptide wrong."""
    with pytest.raises(ValueError, match="cannot be negative"):
        _model(chain_second_weight=-1.0)


def test_the_control_config_round_trips(tmp_path):
    """`chain: true` with weight 0 is a valid config; weight 0 alone is not.

    The config is validated in ``Config.__init__``, so each case is a
    file, not a mutated object.
    """
    assert Config().chain_second_weight == 1.0

    # A user config has to list every non-optional key, so each case
    # starts from the packaged one and rewrites the keys under test.
    def _written(name, **keys):
        path = tmp_path / name
        Config.copy_default(str(path))
        text = path.read_text()
        for key, value in keys.items():
            text = re.sub(
                rf"^{key}:.*$", f"{key}: {value}", text, flags=re.MULTILINE
            )
        path.write_text(text)
        return str(path)

    config = Config(
        _written(
            "control.yaml",
            chimera="false",
            chain="true",
            chain_second_weight="0.0",
            decoder_frames="100",
        )
    )
    assert config.chain is True
    assert config.chain_second_weight == 0.0

    orphan = _written("orphan.yaml", chain="false", chain_second_weight="0.0")
    with pytest.raises(ValueError, match="only weighs the chain"):
        Config(orphan)
