"""Unit tests for the conditional peptide chain.

Chain mode decodes two co-fragmented peptides in two decoder passes
rather than in two parallel slots of one pass (``test_chimera.py``). The
first pass is the pretrained non-chimeric model, frozen; a second
decoder, initialized from it, learns the second peptide conditioned on
the first through the frames' own token inputs.

Most of what is tested here is that the freeze holds: the experiment's
premise is that the pretrained model's predictions are untouched, so a
gradient reaching them is not a regression in a metric but a refutation
of the design.
"""

import collections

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


def test_chimera_and_chain_are_exclusive():
    """The two two-peptide modes cannot both be on."""
    with pytest.raises(ValueError, match="at most one"):
        _model(chimera=True, chain=True)


# --- The freeze -----------------------------------------------------


def test_pretrained_modules_are_frozen():
    """Only the second decoder trains.

    The encoder and the first decoder are the pretrained model this
    experiment adds to, so no gradient may be collected for them at all.
    """
    model = _model()
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert not any(p.requires_grad for p in model.decoder.parameters())
    assert all(p.requires_grad for p in model.decoder_2.parameters())


def test_frozen_modules_stay_in_eval_mode():
    """``train()`` must not switch the frozen modules back on.

    Dropout survives ``requires_grad_(False)``: left in training mode the
    frozen pass would predict something different every step, so the
    assignment the second pass trains under would wander and would differ
    from what the same weights predict at inference.
    """
    model = _model(dropout=0.1)
    model.train()
    assert not model.encoder.training
    assert not model.decoder.training
    assert model.decoder_2.training


def test_only_the_second_decoder_is_optimized():
    """The optimizer is given the trainable parameters and no others."""
    model = _model()
    (optimizer,), _ = model.configure_optimizers()
    optimized = {
        id(p) for group in optimizer.param_groups for p in group["params"]
    }
    assert optimized == {id(p) for p in model.decoder_2.parameters()}


def test_gradients_reach_only_the_second_decoder():
    """A backward pass leaves the pretrained weights without gradients.

    The strongest statement the test suite can make about the design:
    whatever the second decoder learns, nothing of it arrives at the
    model it was started from.
    """
    model = _model()
    batch = _annotated_batch(
        model, [("PEPTIDEK", "LESLIEK"), ("PEPTIDEK", "")]
    )
    loss, _, _, _ = model._chain_losses(batch)
    loss.backward()

    for name, parameter in model.encoder.named_parameters():
        assert parameter.grad is None, f"encoder.{name} took a gradient"
    for name, parameter in model.decoder.named_parameters():
        assert parameter.grad is None, f"decoder.{name} took a gradient"
    assert any(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0
        for p in model.decoder_2.parameters()
    )


def test_first_pass_logits_survive_a_training_step():
    """Training does not move the first pass's predictions.

    What the experiment promises: the pretrained model performs exactly
    as its checkpoint does, before and after. Checked on the logits
    rather than on a loss, since a loss could be unchanged by chance.
    """
    model = _model()
    batch = _annotated_batch(
        model, [("PEPTIDEK", "LESLIEK"), ("LESLIEK", "PEPTIDEK")]
    )
    mzs, ints, precursors, _ = model._process_batch(batch)

    model.eval()
    before, _, logits_before = model._frozen_first_pass(mzs, ints, precursors)

    # One real optimizer step on the second decoder.
    model.train()
    (optimizer,), _ = model.configure_optimizers()
    loss, _, _, _ = model._chain_losses(batch)
    loss.backward()
    optimizer.step()

    model.eval()
    after, _, logits_after = model._frozen_first_pass(mzs, ints, precursors)
    assert torch.equal(before, after), "the encoder's output moved"
    assert torch.equal(logits_before, logits_after)


def test_the_second_decoder_starts_as_a_copy_of_the_first():
    """Its weights come from the pretrained decoder, not from scratch.

    The two-peptide spectra are a small minority of the data; a decoder
    initialized from nothing would have no chance on them.
    """
    model = _model()
    first = dict(model.decoder.named_parameters())
    for name, parameter in model.decoder_2.named_parameters():
        assert torch.equal(parameter, first[name]), name
    # Copies, not the same tensors: the point is that they can diverge.
    assert all(
        parameter is not first[name]
        for name, parameter in model.decoder_2.named_parameters()
    )


# --- The conditioning gate ------------------------------------------


def test_gate_starts_closed_and_the_second_pass_matches_the_first():
    """At initialization the conditioned pass predicts what pass 1 does.

    The whole point of the zero-initialized gate. The decoder's token
    embedding rows are still at their pretrained values -- de novo
    decoding only ever looks up ``padding_idx``, whose row is held at
    zero, so rows 1 and up were never trained -- and without the gate a
    conditioning peptide would arrive as noise at every frame. With it
    closed, and the second decoder a copy of the first, the second pass
    starts out reproducing the pretrained logits.

    Asserted in two parts, because only the first is exact. Conditioning
    a closed gate changes the second decoder's own logits by nothing at
    all: ``dropout`` is 0 and a zero gate zeroes the embeddings the
    frames would otherwise carry, which is the claim the gate makes.
    Agreement between the *two* decoders is float32-close rather than
    bit-identical even though their weights are bit-identical -- the
    transformer kernels are not deterministic across two separately
    allocated copies of the same weights -- so the second pass starts
    where the pretrained model is to within round-off, not on top of it.
    """
    model = _model().eval()
    assert float(model.decoder_2.conditioning_gate) == 0.0

    batch = _spectrum_batch()
    mzs, ints, precursors, _ = model._process_batch(batch)
    with torch.no_grad():
        memories, mem_masks, pretrained = model._frozen_first_pass(
            mzs, ints, precursors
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
        unconditioned, _ = model._decode_pass(
            memories, mem_masks, precursors, second=True
        )
    assert torch.equal(conditioned, unconditioned)
    assert torch.allclose(conditioned, pretrained, atol=1e-6)


def test_open_gate_changes_the_conditioned_pass():
    """With the gate open the conditioning peptide reaches the frames.

    The complement of the test above: a gate that never opened would pass
    it and mean the conditioning is wired to nothing.
    """
    model = _model().eval()
    with torch.no_grad():
        model.decoder_2.conditioning_gate.fill_(1.0)

    batch = _spectrum_batch()
    mzs, ints, precursors, _ = model._process_batch(batch)
    with torch.no_grad():
        memories, mem_masks, unconditioned = model._frozen_first_pass(
            mzs, ints, precursors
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
    gradient = model.decoder_2.conditioning_gate.grad
    assert gradient is not None
    assert float(gradient.abs().sum()) > 0.0
    # And the frozen decoder's own gate, which nothing reads, stays put.
    assert model.decoder.conditioning_gate.grad is None


def test_the_frozen_decoder_refuses_a_conditioning_peptide():
    """Conditioning the first pass is a bug, not an option.

    Its gate is never applied, so the peptide would arrive ungated, at
    full strength, through weights that have never seen one -- and would
    silently change the predictions the whole design rests on.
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


# --- Targets, assignment and the objective --------------------------


def test_single_label_contributes_nothing_to_the_objective():
    """A single-peptide annotation trains nothing.

    It has nothing to condition the second pass on and no target for it
    to reach, and training it toward silence would suppress the second
    peptides this model exists to find. The first pass is frozen, so
    there is nothing else such a spectrum could contribute: its second
    pass is not even run.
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
    assert float(extra["chain_n_double"]) == 0.0
    # A zero that still carries a graph, so the training step is a no-op
    # rather than an error about a loss with no gradient.
    assert float(loss) == 0.0
    assert loss.requires_grad
    # The frozen pass is still reported, on every spectrum.
    assert float(extra["CTCLoss_pass1"]) > 0.0
    assert float(extra["CTCLoss_pass1_single"]) > 0.0
    assert float(extra["CTCLoss_pass1_chimeric"]) == 0.0


def test_the_objective_is_the_second_pass_over_two_peptide_spectra():
    """The loss is the second pass's, on the double labels alone.

    The first pass's loss is reported but not optimized: including it
    would be asking the frozen model to improve, which it cannot, and
    would hide the second pass's progress behind a constant.
    """
    model = _model()
    batch = _annotated_batch(
        model, [("PEPTIDEK", ""), ("PEPTIDEK", "LESLIEK")]
    )
    loss, _, per_spectrum, extra = model._chain_losses(batch)

    assert float(extra["chain_n_double"]) == 1.0
    assert per_spectrum.shape == (1,)
    assert torch.allclose(loss, per_spectrum.mean())
    # Reported for both label classes, and over the batch as a whole.
    assert float(extra["CTCLoss_pass1_single"]) > 0.0
    assert float(extra["CTCLoss_pass1_chimeric"]) > 0.0


def test_assignment_follows_the_frozen_first_pass():
    """The frozen pass picks which annotated peptide it accounts for.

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
    assert float(extra["chain_assign_second_first"]) == 1.0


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
    # Whichever peptide the frozen pass did not account for, laid out
    # over the frames exactly as the target carries it.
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
    assert model.decoder_2 is None
    batch = _spectrum_batch()

    with torch.no_grad():
        before, _ = model._forward_step(batch)
        model.decoder.conditioning_gate.fill_(5.0)
        after, _ = model._forward_step(batch)
    assert torch.equal(before, after)


def test_single_peptide_checkpoint_loads_into_the_chain():
    """The warm start: one pretrained decoder becomes two.

    The chain starts from the pretrained non-chimeric NAR, whose
    checkpoint holds one decoder and no conditioning gate.
    ``load_from_checkpoint`` loads strictly, so without
    ``on_load_checkpoint`` that warm start fails outright rather than
    defaulting the new parameters. The hook has to supply exactly two
    things: the second decoder, copied from the first, and a closed gate.
    """
    chain = _model(decoder_frames=20)
    # The pretrained checkpoint as it exists: one decoder, no gate.
    state = {
        key: value
        for key, value in chain.state_dict().items()
        if not key.startswith("decoder_2.")
        and key != "decoder.conditioning_gate"
    }
    missing, unexpected = chain.load_state_dict(state, strict=False)
    assert not list(unexpected)
    assert set(missing) == {
        key
        for key in chain.state_dict()
        if key.startswith("decoder_2.") or key == "decoder.conditioning_gate"
    }

    # And the hook fills them in, so a strict load succeeds.
    checkpoint = {"state_dict": dict(state)}
    chain.on_load_checkpoint(checkpoint)
    filled = checkpoint["state_dict"]
    chain.load_state_dict(filled, strict=True)

    # Both gates arrive closed: the loaded model predicts as it was saved.
    assert float(filled["decoder.conditioning_gate"]) == 0.0
    assert float(filled["decoder_2.conditioning_gate"]) == 0.0
    # And the second decoder is the checkpoint's own decoder.
    for key, value in state.items():
        if key.startswith("decoder."):
            mirror = f"decoder_2.{key[len('decoder.'):]}"
            assert torch.equal(filled[mirror], value), mirror


def test_a_chain_checkpoint_round_trips():
    """A checkpoint that already has both decoders is loaded as written.

    The hook fills gaps; it must not overwrite a second decoder that was
    trained, or the chain could never be resumed or evaluated.
    """
    chain = _model(decoder_frames=20)
    with torch.no_grad():
        chain.decoder_2.conditioning_gate.fill_(0.75)
        for parameter in chain.decoder_2.parameters():
            parameter.add_(0.1)

    checkpoint = {"state_dict": dict(chain.state_dict())}
    trained = {
        key: value.clone()
        for key, value in checkpoint["state_dict"].items()
        if key.startswith("decoder_2.")
    }
    chain.on_load_checkpoint(checkpoint)
    for key, value in trained.items():
        assert torch.equal(checkpoint["state_dict"][key], value), key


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
