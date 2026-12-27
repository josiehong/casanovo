"""A de novo peptide sequencing model."""

import collections
import contextlib
import inspect
import itertools
import logging
import warnings
from typing import (
    Any,
    Dict,
    Generator,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import depthcharge.constants
import einops
import lightning.pytorch as pl
import numpy as np
import torch
import tqdm
from depthcharge.tokenizers import PeptideTokenizer

from .. import config
from ..data import ms_io, psm
from ..data.db_utils import PROTON
from ..denovo.transformers import PeptideDecoder, SpectrumEncoder
from . import evaluate
from .muon import MuonWithAuxAdamW

logger = logging.getLogger("casanovo")

H2O_MASS = depthcharge.constants.H2O
ISOTOPE_SPACING = depthcharge.constants.C13
PROTON_MASS = 1.007276
# How the peak overlap of a chimeric prediction's two peptides is measured
# (`_select_chimera`, `chimera_max_peak_iou`): b and y ions at fragment charges
# 1 to min(OVERLAP_MAX_FRAG_CHARGE, z - 1), z the precursor charge decoded for
# that peptide (each peptide its own), a peak matched within
# OVERLAP_TOL_PPM of an ion. Fixed rather than configurable, as the 0.2 IoU
# threshold was chosen with exactly these (results/yuhhong/2026-10-23error_catalog,
# plot_peak_iou.py).
OVERLAP_TOL_PPM = 20.0
OVERLAP_MAX_FRAG_CHARGE = 2
# Precise mass control (PMC) decoding settings: the mass discretization
# step, the headroom added to the mass axis so that rounding cannot carry
# a valid path off the end of it, a cap on the backtracking table size,
# and the minimum frame probability for a token to take part in a frame
# at all (see `_pmc_decode`: it buys roughly 11x, since CTC output is
# blank-dominated and only a handful of frames per spectrum carry a
# plausible residue).
PMC_RESOLUTION = 0.01
PMC_MASS_GUARD = 0.1
PMC_MAX_POINTER_BYTES = 1_000_000_000
PMC_MIN_EMIT_PROB = 1e-4
# Alignment cells (spectra x frames x extended target width) that residue
# scoring holds at once, in several float64 arrays of 32 MB each.
MARGINALS_MAX_CELLS = 4_000_000


class Decoded(NamedTuple):
    """One spectrum's peptide, as a decoder returns it.

    Named rather than a plain tuple because several fields are optional
    and of compatible types, so transposing two would not fail loudly. A
    charge appended to the residue scores clips to 1.0, for instance, so
    the stop factor would silently become a no-op and the peptide score
    would come out quietly wrong.
    """

    tokens: List[int]
    scores: List[float]
    stop: Optional[float] = None
    charge: Optional[int] = None
    posterior: Optional[float] = None


class Spec2Pep(pl.LightningModule):
    """
    A Transformer model for de novo peptide sequencing.

    Use this model in conjunction with a pytorch-lightning Trainer.

    Parameters
    ----------
    dim_model : int
        The latent dimensionality used by the transformer model.
    n_head : int
        The number of attention heads in each layer. ``dim_model`` must
        be divisible by ``n_head``.
    dim_feedforward : int
        The dimensionality of the fully connected layers in the
        transformer model.
    n_layers : int
        The number of transformer layers.
    dropout : float
        The dropout probability for all layers.
    dim_intensity : Optional[int]
        The number of features to use for encoding peak intensity. The
        remaining (``dim_model - dim_intensity``) are reserved for
        encoding the m/z value. If ``None``, the intensity will be
        projected up to ``dim_model`` using a linear layer, then summed
        with the m/z encoding for each peak.
    max_peptide_len : int
        The maximum peptide length to decode.
    decoder_frames : int
        The CTC frames the decoder emits, not counting the precursor token
        it prepends, so it runs one position wider than this. A compute
        budget rather than a length limit: CTC needs a frame per residue
        and one more per repeated residue. Chimeric mode splits the frames
        into two equal slots.
    residues : str | Dict[str, float]
        The amino acid dictionary and their masses. By default
        ("canonical") this is only the 20 canonical amino acids, with
        cysteine carbamidomethylated. If "massivekb", this dictionary
        will include the modifications found in MassIVE-KB.
        Additionally, a dictionary can be used to specify a custom
        collection of amino acids and masses.
    max_charge : int
        The maximum precursor charge to consider.
    precursor_mass_tol : float
        The maximum allowable precursor mass tolerance (in ppm) for
        correct predictions.
    isotope_error_range : Tuple[int, int]
        Take into account the error introduced by choosing a
        non-monoisotopic peak for fragmentation by not penalizing
        predicted precursor m/z's that fit the specified isotope error:
        `abs(calc_mz - (precursor_mz - isotope * 1.00335 / precursor_charge))
        < precursor_mass_tol`
    charge_range : Optional[Tuple[int, int]]
        Precursor charges to consider during precise mass control
        decoding, as an inclusive `(min, max)` pair. `None` (the
        default) trusts the charge annotated on the spectrum and is
        exactly the previous behaviour. A range instead treats the
        annotation as possibly wrong: the neutral mass is recomputed
        from the observed m/z at every charge in the range, a peptide is
        accepted if it matches under any of them, and the charge that
        matched is the one reported for the PSM. Widening the range
        widens the mass axis the DP has to span, which can force a
        coarser discretization for heavy precursors (see `_pmc_decode`).
    min_peptide_len : int
        The minimum length of predicted peptides.
    top_match : int
        Number of PSMs to return for each spectrum. Used by database
        search only: CTC decoding returns at most one.
    n_log : int
        The number of epochs to wait between logging messages.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning
        rate.
    cosine_schedule_period_iters : int
        The number of iterations for the cosine half period of the
        learning rate.
    inter_ctc_layers : Sequence[int]
        Decoder layers (1-based) that also score their hidden states for
        an auxiliary CTC loss. Scoring reuses the output layer, so this
        adds no parameters and changes nothing at inference. Layers
        outside the stack are dropped with a warning.
    inter_ctc_weight : float
        Share of the training loss carried by those auxiliary
        predictions; the final layer carries the rest.
    muon_lr : float
        Learning rate for the Muon parameter group, the hidden weight
        matrices. Muon updates have unit RMS, so this is on a different
        scale than the auxiliary group's.
    muon_momentum : float
        Momentum for the Muon parameter group.
    out_writer : ms_io.MztabWriter | None
        The output writer for the prediction results.
    calculate_precision : bool
        Calculate the validation set precision during training.
        This is expensive.
    tokenizer: PeptideTokenizer | None
        Tokenizer object to process peptide sequences.
    chimera : bool
        Sequence two co-fragmented peptides per spectrum, one in each half
        of the decoder frames, instead of a single peptide across all of
        them.
    chimera_max_peak_iou : Optional[float]
        Chimeric mode only. When the IoU of the fragment peaks the two
        peptides of a spectrum match exceeds this, the lower-scoring one
        is dropped as a variant of the other (`_select_chimera`). `None`
        keeps both whatever their overlap.
    chain : bool
        Sequence two co-fragmented peptides per spectrum by running one
        decoder twice, the second pass conditioned on the first pass's
        peptide, instead of in two parallel slots of one pass. Both
        passes share every parameter. Mutually exclusive with
        ``chimera``. The frames are not split, so ``decoder_frames``
        need only cover one peptide.
    **kwargs : Dict
        Additional keyword arguments for the auxiliary AdamW group. Only
        valid Adam parameters are retained; any other values are ignored.
    """

    def __init__(
        self,
        dim_model: int = 512,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 9,
        dropout: float = 0.0,
        max_peptide_len: int = 100,
        decoder_frames: int = 120,
        residues: str | Dict[str, float] = "canonical",
        max_charge: int = 5,
        precursor_mass_tol: float = 50,
        isotope_error_range: Tuple[int, int] = (0, 3),
        charge_range: Optional[Tuple[int, int]] = None,
        isolation_window_width: Optional[float] = None,
        isolation_window_offset: float = 0.0,
        min_peptide_len: int = 6,
        top_match: int = 1,
        n_log: int = 10,
        warmup_iters: int = 100_000,
        cosine_schedule_period_iters: int = 600_000,
        inter_ctc_layers: Sequence[int] = (),
        inter_ctc_weight: float = 0.5,
        muon_lr: float = 0.002,
        muon_momentum: float = 0.95,
        out_writer: Optional[ms_io.MztabWriter] = None,
        calculate_precision: bool = False,
        tokenizer: PeptideTokenizer | None = None,
        chimera: bool = False,
        chimera_max_peak_iou: Optional[float] = None,
        chain: bool = False,
        chain_second_weight: float = 1.0,
        **kwargs: Dict,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Reversed, as `model_runner` builds it. depthcharge defaults to
        # the other direction, and the two are not interchangeable here:
        # the reversed order is what `_ctc_decode` reads the N-terminus
        # from and what precise mass control flips its frames against.
        self.tokenizer = tokenizer or PeptideTokenizer(reverse=True)
        # Vocabulary: tokenizer tokens incl. padding (0), plus a
        # dedicated CTC blank class as the last index.
        self.vocab_size = len(self.tokenizer) + 2
        self.blank_token = self.vocab_size - 1
        # Build the model.
        self.encoder = SpectrumEncoder(
            d_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
        )
        # Intermediate CTC: which decoder layers score their own hidden
        # states for an auxiliary loss, and how much of the loss those
        # auxiliary predictions carry. Empty list disables it, and the
        # model is then identical to the plain CTC decoder.
        self.inter_ctc_layers = tuple(inter_ctc_layers or ())
        self.inter_ctc_weight = float(inter_ctc_weight)
        # Outside [0, 1] the mix rewards a worse final prediction; NaN
        # fails the comparison too.
        if not 0.0 <= self.inter_ctc_weight <= 1.0:
            raise ValueError(
                f"inter_ctc_weight ({inter_ctc_weight}) must be between 0 "
                "and 1"
            )
        self.decoder = PeptideDecoder(
            n_tokens=self.tokenizer,
            d_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
            max_charge=max_charge,
            inter_ctc_layers=self.inter_ctc_layers,
        )
        # The decoder keeps only the layers it has, so take its list back as
        # the effective one. Holding the raw request here would let the gate
        # in _forward_step ask for intermediates from a decoder that scores
        # nothing, and the auxiliary loss would be skipped without a word.
        self.inter_ctc_layers = self.decoder.inter_ctc_layers
        self.softmax = torch.nn.Softmax(2)
        self.ctc_loss = torch.nn.CTCLoss(
            blank=self.blank_token, zero_infinity=True
        )
        # Chimeric training needs the loss of each spectrum on its own, to
        # pick the better of the two ways to assign the peptides to the
        # slots before reducing over the batch.
        self.ctc_loss_per_seq = torch.nn.CTCLoss(
            blank=self.blank_token, zero_infinity=True, reduction="none"
        )
        self._ctc_infeasible_warned = False
        self._pmc_size_warned = False
        self._pmc_vocab_warned = False
        self._pmc_reverse_warned = False
        # Optimizer settings.
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters
        self.muon_lr = muon_lr
        self.muon_momentum = muon_momentum
        # `kwargs` will contain additional arguments as well as
        # unrecognized arguments, including deprecated ones. Remove the
        # deprecated ones.
        for k in config._config_deprecated:
            kwargs.pop(k, None)
            warnings.warn(
                f"Deprecated hyperparameter '{k}' removed from the model.",
                DeprecationWarning,
            )
        # Keep only valid Adam arguments; other configuration values
        # (e.g. loaded from a checkpoint) must not reach the optimizer.
        adam_kwargs = set(inspect.signature(torch.optim.Adam).parameters)
        self.opt_kwargs = {k: v for k, v in kwargs.items() if k in adam_kwargs}

        # Data properties.
        self.decoder_frames = decoder_frames
        self.residues = residues
        self.precursor_mass_tol = precursor_mass_tol
        if isotope_error_range[0] > isotope_error_range[1]:
            raise ValueError(
                f"isotope_error_range {tuple(isotope_error_range)} must run "
                "from low to high"
            )
        self.isotope_error_range = isotope_error_range
        self.charge_range = (
            None if charge_range is None else tuple(charge_range)
        )
        self.isolation_window_width = isolation_window_width
        self.isolation_window_offset = isolation_window_offset
        self.min_peptide_len = min_peptide_len
        self.top_match = top_match

        # Chimeric sequencing: the decoder frames are split into two slots,
        # one peptide each, instead of carrying a single peptide. Each slot
        # gets half of them, so a peptide has the same room whichever slot
        # it lands in; the permutation-invariant loss scores both
        # assignments, and an uneven split would let the frame count decide
        # which one wins. The decoder prepends a global precursor token, so
        # slot A is everything before `chimera_split`, one position longer
        # than slot B, which is everything from it on.
        #
        # Splitting the frames rather than marking the boundary with a
        # separator residue keeps the alphabet, and so the mass axis PMC
        # searches, identical to single-peptide sequencing, and lets PMC run
        # per slot with no changes.
        self.chimera = chimera
        self.chimera_max_peak_iou = chimera_max_peak_iou
        self.chimera_split = 1 + decoder_frames // 2

        # Conditional chain sequencing: one peptide per decoder pass, the
        # second conditioned on the first through the frames' own token
        # inputs, rather than two peptides in parallel slots of one pass.
        # The frames are not split, so a peptide gets all of them in either
        # pass, and `decoder_frames` need only cover one peptide.
        #
        # The two modes are alternatives, not layers: `chimera` splits the
        # frames and scores both slot assignments, `chain` runs the decoder
        # twice. They share the two-peptide data path -- the tokenizer that
        # splits "PEP1:PEP2" and the `seq_2` target -- and nothing else.
        self.chain = chain
        if chimera and chain:
            raise ValueError(
                "chimera and chain are alternative ways to sequence two "
                "peptides from one spectrum; enable at most one"
            )
        # How much of the objective the conditioned pass carries. One is
        # the chain; zero is the control that finetunes on the same
        # spectra, through the same code, with the conditioning earning
        # nothing -- so the two arms differ in this number and nothing
        # else. The second pass still runs at zero, detached, because the
        # control's whole job is to say what pass 2 does when only pass 1
        # trains, and that curve is unreadable if it is never measured.
        self.chain_second_weight = float(chain_second_weight)
        if self.chain_second_weight < 0:
            raise ValueError(
                "chain_second_weight scales the conditioned pass's share "
                f"of the objective and cannot be negative, got "
                f"{chain_second_weight}"
            )
        if not chain and self.chain_second_weight != 1.0:
            raise ValueError(
                "chain_second_weight only weighs the chain's conditioned "
                "pass; it means nothing with chain disabled"
            )
        # Conditioning a pass on a peptide longer than the frames would
        # silently drop its tail, so say so once if the data holds any.
        self._chain_truncation_warned = False

        # Logging.
        self.calculate_precision = calculate_precision
        self.n_log = n_log
        self._history = []
        # Count of spectra for which decoding returned no valid peptide.
        self.n_missing_predictions = 0
        # Per-file validation metadata; set by ModelRunner.train() before fit.
        self.val_stems: list = []
        self.n_main_loaders: int = 0

        # Output writer during predicting.
        self.out_writer = out_writer

        self._init_tokenizer_state()

    def _init_tokenizer_state(self) -> None:
        """
        Derive the decoding tables from the current tokenizer.

        Called again by ``ModelRunner`` after it swaps in a tokenizer
        with a different vocabulary, so that the stop token, the
        N-terminal and negative-mass token indices, and the token masses
        follow the new token ids.
        """
        # On a rebuild the buffers already sit on the model's device.
        device = (
            self.nterm_idx.device
            if "nterm_idx" in self._buffers
            else torch.device("cpu")
        )
        self.stop_token = self.tokenizer.stop_int
        # Get n-term mod tokens
        self.n_term = [
            aa
            for aa in self.tokenizer.index
            if aa.startswith("[") and aa.endswith("]-")
        ]
        # Register tensor buffers for negative mass amino acid indices
        self.register_buffer(
            "neg_mass_idx",
            torch.tensor(
                [
                    self.tokenizer.index[aa]  # all negative‑mass AAs
                    for aa, mass in self.tokenizer.residues.items()
                    if mass < 0
                ],
                dtype=torch.int,
                device=device,
            ),
            persistent=False,
        )

        # Register tensor buffer for N-terminal modification indices
        self.register_buffer(
            "nterm_idx",
            torch.tensor(
                [self.tokenizer.index[aa] for aa in self.n_term],
                dtype=torch.int,
                device=device,
            ),
            persistent=False,
        )

        # Amino acid token masses, in float64 for precise mass control.
        # A plain CPU tensor rather than a buffer: MPS has no float64, so
        # moving it with the model would fail there.
        self.token_masses = torch.zeros(self.vocab_size, dtype=torch.float64)
        # Populate token masses from tokenizer residues
        for aa, mass in self.tokenizer.residues.items():
            idx = self.tokenizer.index.get(aa)
            if idx is not None:
                self.token_masses[idx] = mass

    @property
    def device(self) -> torch.device:
        """
        The device on which the model is currently running.

        Returns
        -------
        torch.device
            The device on which the model is currently running.
        """
        return next(self.parameters()).device

    def _process_batch(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert a SpectrumDataset batch to tensors.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch from the SpectrumDataset, which contains keys:
            ``mz_array``, ``intensity_array``, ``precursor_mz``, and
            ``precursor_charge``, each pointing to tensors with the
            corresponding data. The ``seq`` key is optional and
            contains the peptide sequences for training.

        Returns
        -------
        mzs : torch.Tensor of shape (batch_size, max_peaks)
            The m/z values for each spectrum.
        intensities : torch.Tensor of shape (batch_size, max_peaks)
            The intensity values for each spectrum.
        precursors : torch.Tensor of shape (batch_size, 3)
            A tensor with the precursor neutral mass, precursor charge,
            and precursor m/z.
        seqs : np.ndarray
            The spectrum identifiers (during de novo sequencing) or
            peptide sequences (during training).
        """
        precursor_mzs = batch["precursor_mz"].squeeze(0)
        precursor_charges = batch["precursor_charge"].squeeze(0)
        precursor_masses = (precursor_mzs - PROTON_MASS) * precursor_charges
        precursors = torch.vstack(
            [precursor_masses, precursor_charges, precursor_mzs]
        ).T

        mzs = batch["mz_array"]
        intensities = batch["intensity_array"]
        seqs = batch.get("seq")

        return mzs, intensities, precursors, seqs

    def forward(self, batch):
        return self._forward_step(batch)

    def _forward_step(
        self,
        batch: Dict[str, torch.Tensor],
        return_intermediates: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """
        The forward learning step for non-autoregressive decoding.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch from the SpectrumDataset.

        Returns
        -------
        scores : torch.Tensor of shape
                (n_spectra, decoder_frames + 1, n_amino_acids)
            The frame-level amino acid scores for each prediction. The
            extra frame is the precursor token, which the decoder puts
            at position 0 and the output layer scores like any other.
        seqs : torch.Tensor of shape (n_spectra, length) or None
            The ground truth tokens for training, or None for inference.
        intermediates : list of torch.Tensor
            Only when ``return_intermediates``: the scores from each
            layer in ``inter_ctc_layers``, for the auxiliary CTC losses.
            Empty when that list is.
        """
        mzs, ints, precursors, seqs = self._process_batch(batch)
        memories, mem_masks = self.encoder(mzs, ints)
        scores, intermediates = self._decode_pass(
            memories,
            mem_masks,
            precursors,
            return_intermediates=return_intermediates,
        )
        if return_intermediates:
            return scores, seqs, intermediates
        return scores, seqs

    def _decode_pass(
        self,
        memories: torch.Tensor,
        mem_masks: torch.Tensor,
        precursors: torch.Tensor,
        cond_tokens: Optional[torch.Tensor] = None,
        second: bool = False,
        return_intermediates: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Score one pass of decoder frames against an encoded spectrum.

        Split out of ``_forward_step`` so that a chain pass can reuse the
        spectrum embeddings the first pass was decoded from: the encoder
        runs once per batch however many peptides come out of it.

        Parameters
        ----------
        memories : torch.Tensor of shape (n_spectra, n_peaks + 1, d_model)
            The encoded spectra.
        mem_masks : torch.Tensor of shape (n_spectra, n_peaks + 1)
            Which memory positions are padding.
        precursors : torch.Tensor of shape (n_spectra, 3)
            The precursor neutral mass, charge, and m/z.
        cond_tokens : Optional[torch.Tensor] of shape
                (n_spectra, decoder_frames)
            A conditioning peptide per spectrum, padded with token 0, fed
            through the frames' own token inputs and scaled by the
            decoder's ``conditioning_gate``. ``None`` decodes
            unconditionally, which is what every non-chain caller wants
            and what the first chain pass does.
        second : bool
            This is the chain's conditioned pass. The decoder is the same
            either way -- both passes share every parameter -- but only a
            conditioned pass gates its token inputs, so this decides
            whether ``cond_tokens`` arrive scaled or at full strength.
        return_intermediates : bool
            Also return the intermediate CTC layers' scores.

        Returns
        -------
        Tuple[torch.Tensor, List[torch.Tensor]]
            The final layer's frame-level scores, and the intermediate
            layers' scores (empty unless asked for and configured).
        """
        # Decode a fixed number of frames; the CTC loss aligns them to the
        # (shorter) ground truth peptide. The decoder prepends the precursor
        # token, so it runs one position wider than this, as the
        # non-chimeric arm's does.
        #
        # Unconditioned, every frame is fed token id 0, whose embedding row
        # `padding_idx` holds frozen at zero, so no frame carries token
        # information and position alone distinguishes them. `embed` is
        # told explicitly that none of this is padding; it cannot be
        # inferred, since a database search pads with token 0 too.
        if cond_tokens is None:
            tokens = torch.zeros(
                (memories.shape[0], self.decoder_frames),
                dtype=torch.long,
                device=self.device,
            )
        else:
            tokens = cond_tokens
        # The gate belongs to the conditioned pass alone. An unconditioned
        # pass is never gated: its frames carry token id 0, whose
        # embedding row is held at zero, so there is nothing to scale, and
        # leaving the gate out of those calls is what keeps the first
        # pass's logits independent of its value -- the chain's two passes
        # share every parameter, the gate included.
        #
        # Ungated conditioning would send the peptide in at full strength
        # through embedding rows the pretrained model never trained, so
        # refuse it rather than decode it.
        if cond_tokens is not None and not second:
            raise ValueError(
                "a conditioning peptide belongs to the chain's conditioned "
                "pass; pass second=True"
            )
        gate_tokens = second
        if self.inter_ctc_layers or return_intermediates:
            scores, intermediates = self.decoder.forward_with_intermediates(
                tokens=tokens,
                memory=memories,
                memory_key_padding_mask=mem_masks,
                precursors=precursors,
                gate_tokens=gate_tokens,
            )
        else:
            scores = self.decoder(
                tokens=tokens,
                memory=memories,
                memory_key_padding_mask=mem_masks,
                precursors=precursors,
                gate_tokens=gate_tokens,
            )
            intermediates = []
        return scores, intermediates

    def _chain_first_pass(
        self,
        batch: Dict[str, torch.Tensor],
        return_intermediates: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        List[torch.Tensor],
    ]:
        """
        Encode a batch and decode its first, unconditioned peptide.

        The encoder output comes back with it, so the conditioned pass
        can be decoded from the same spectrum embeddings: the encoder
        runs once per batch however many peptides come out of it.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch from the SpectrumDataset.
        return_intermediates : bool
            Also return the intermediate CTC layers' scores.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
              List[torch.Tensor]]
            The encoded spectra, their padding mask, the precursors, the
            first pass's frame-level scores, and the intermediate layers'
            scores (empty unless asked for and configured).
        """
        mzs, ints, precursors, _ = self._process_batch(batch)
        memories, mem_masks = self.encoder(mzs, ints)
        scores, intermediates = self._decode_pass(
            memories,
            mem_masks,
            precursors,
            return_intermediates=return_intermediates,
        )
        return memories, mem_masks, precursors, scores, intermediates

    def _ctc_losses(self, batch: Dict[str, torch.Tensor]) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        torch.Tensor,
        Optional[Dict[str, torch.Tensor]],
    ]:
        """
        Compute the CTC losses for a batch.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch from the SpectrumDataset, which contains keys:
            ``mz_array``, ``intensity_array``, ``precursor_mz``, and
            ``precursor_charge``, each pointing to tensors with the
            corresponding data. The peptide sequences are under ``seq``,
            and in chimeric mode the second ones under ``seq_2``.

        Returns
        -------
        loss : torch.Tensor
            The final layer's CTC loss.
        total : torch.Tensor
            The objective the optimizer sees: ``loss`` mixed with the
            intermediate CTC loss when ``inter_ctc_layers`` is set, else
            ``loss`` itself.
        aux : Optional[torch.Tensor]
            The mean intermediate CTC loss, or ``None`` without
            intermediate layers.
        per_spectrum : torch.Tensor of shape (n_spectra,)
            The final layer's loss of each spectrum, which averages to
            ``loss``. In chain mode only the two-peptide spectra have a
            loss, so it is shorter than the batch and carries the second
            pass's loss alone.
        extra : Optional[Dict[str, Tuple[Optional[torch.Tensor], int]]]
            Mode-specific diagnostics to log, each with the number of
            items it averages over, or ``None`` when the mode has none. A
            diagnostic whose value is ``None`` is one this batch held
            nothing to measure.
        """
        if self.chain:
            # The chain runs two decoders and needs the encoder output
            # between the passes, so it does its own forward step.
            loss, aux, per_spectrum, extra = self._chain_losses(batch)
        else:
            extra = None
            pred, truth, intermediates = self._forward_step(
                batch, return_intermediates=True
            )
            if self.chimera:
                loss, aux, per_spectrum = self._chimera_loss(
                    pred, intermediates, batch
                )
            else:
                loss, aux, per_spectrum = self._single_loss(
                    pred, intermediates, truth
                )
        if aux is None:
            return loss, loss, None, per_spectrum, extra
        total = (1 - self.inter_ctc_weight) * loss + (
            self.inter_ctc_weight * aux
        )
        return loss, total, aux, per_spectrum, extra

    def _log_ctc_losses(
        self,
        prefix: str,
        loss: torch.Tensor,
        total: torch.Tensor,
        aux: Optional[torch.Tensor],
        **log_kwargs,
    ) -> None:
        """
        Log the CTC losses under ``prefix``.

        The final layer's CTC loss is what gets logged as
        ``{prefix}_CTCLoss``, so it stays comparable with runs that
        predate intermediate CTC and keeps driving best-checkpoint
        selection. The combined objective is what the optimizer sees;
        logging that instead would mix in the shallower layers' worse
        predictions and both compare wrongly against earlier curves and
        pick checkpoints on the wrong quantity.

        Parameters
        ----------
        prefix : str
            Logging key to describe the current stage.
        loss, total, aux
            The losses returned by ``_ctc_losses``.
        **log_kwargs
            Keyword arguments passed on to ``self.log``.
        """
        self.log(f"{prefix}_CTCLoss", loss.detach(), **log_kwargs)
        if aux is not None:
            self.log(
                f"{prefix}_CTCLoss_intermediate", aux.detach(), **log_kwargs
            )
            self.log(f"{prefix}_CTCLoss_total", total.detach(), **log_kwargs)

    def _log_extra(
        self,
        prefix: str,
        extra: Optional[Dict[str, Tuple[Optional[torch.Tensor], int]]],
        **log_kwargs,
    ) -> None:
        """
        Log a mode's own diagnostics under ``prefix``.

        Chain mode logs the two passes separately, because the combined
        objective cannot say which of them moved, and logs the first pass
        over every spectrum and by label class besides. The passes share
        every parameter, so the second one's gradients do reach the
        first; `pass1_single` is what says whether they cost anything,
        and only a validation file holding single-peptide spectra
        populates it, the finetune's own data having none.

        Each diagnostic arrives with the number of items it averages
        over. That count is the logged ``batch_size``, so the epoch mean
        weights each batch by its share, and a value of ``None`` -- a
        batch that held none of what the diagnostic measures -- is not
        logged at all. Logging it as zero would be the worse failure:
        these quantities decide whether the finetune cost anything, and
        a zero folded into the average makes an unmeasured class look
        like a perfect one.

        Parameters
        ----------
        prefix : str
            Logging key to describe the current stage.
        extra : Optional[Dict[str, Tuple[Optional[torch.Tensor], int]]]
            Each diagnostic's value and the number of items it covers, or
            ``None`` when the mode has no diagnostics.
        **log_kwargs
            Keyword arguments passed on to ``self.log``, less
            ``batch_size``, which each diagnostic brings its own.
        """
        if not extra:
            return
        log_kwargs.pop("batch_size", None)
        for name, (value, count) in extra.items():
            if value is None or count <= 0:
                continue
            self.log(f"{prefix}_{name}", value, batch_size=count, **log_kwargs)

    def training_step(
        self,
        batch: Dict[str, torch.Tensor],
        *args,
    ) -> torch.Tensor:
        """
        A single training step.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch from the SpectrumDataset, which contains keys:
            ``mz_array``, ``intensity_array``, ``precursor_mz``, and
            ``precursor_charge``, each pointing to tensors with the
            corresponding data. The ``seq`` key is optional and
            contains the peptide sequences for training.

        Returns
        -------
        torch.Tensor
            The loss of the training step.
        """
        loss, total, aux, per_spectrum, extra = self._ctc_losses(batch)
        # add_dataloader_idx=False: with several validation files (upstream
        # v5.2's per-file validation) Lightning would otherwise append
        # "/dataloader_idx_N" to every key, and the checkpoint monitor would
        # no longer find `valid_CTCLoss`.
        log_kwargs = dict(
            add_dataloader_idx=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            # How many items the loss averages over, so that the epoch
            # mean weights each batch by its share of them. In chain mode
            # that is the batch's two-peptide spectra.
            batch_size=max(per_spectrum.shape[0], 1),
        )
        if self._loss_was_measured(per_spectrum):
            self._log_ctc_losses("train", loss, total, aux, **log_kwargs)
        self._log_chimeric_split("train", per_spectrum, batch)
        self._log_extra("train", extra, **log_kwargs)
        return total

    def _loss_was_measured(self, per_spectrum: torch.Tensor) -> bool:
        """Whether this batch's loss is a measurement or a placeholder.

        A chain batch holding no two-peptide spectrum has nothing to
        train on, and its loss is a zero tied to a parameter so the step
        can backward at all. Logging that zero would fold it into the
        epoch mean -- and ``valid_CTCLoss`` drives best-checkpoint
        selection, so the bias would land on which checkpoint is kept,
        in the favourable direction, varying with however the shuffle
        happened to distribute the two-peptide spectra across batches.

        Every other mode has a loss for every batch, so this is only
        ever False for the chain.
        """
        return not self.chain or per_spectrum.numel() > 0

    def _log_chimeric_split(
        self,
        mode: str,
        per_spectrum: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        suffix: str = "",
    ) -> None:
        """
        Log the loss of chimeric and single-peptide spectra separately.

        Both kinds sit in every batch, in whatever proportion the data
        holds, and the single-peptide majority dilutes anything that
        happens only to chimeric spectra.

        The two are told apart by the second annotation: ``seq_2`` is all
        padding when only one peptide is named. An empty group is not
        logged, so a batch of one kind cannot pull the epoch average
        toward a value it never measured.

        Chimeric mode only. The chain has no single-peptide loss to
        separate out -- it trains on two-peptide spectra alone -- and
        logs the frozen first pass by label class in ``extra`` instead.

        Parameters
        ----------
        mode : str
            Logging key to describe the current stage.
        per_spectrum : torch.Tensor of shape (n_spectra,)
            The final layer's loss of each spectrum.
        batch : Dict[str, torch.Tensor]
            The batch, holding the second target under ``seq_2``.
        suffix : str
            Appended to every logged key.
        """
        if not self.chimera or "seq_2" not in batch:
            return
        chimeric = (batch["seq_2"].to(per_spectrum.device) != 0).any(dim=1)
        for name, mask in (("chimeric", chimeric), ("single", ~chimeric)):
            count = int(mask.sum())
            if not count:
                continue
            self.log(
                f"{mode}_CTCLoss_{name}{suffix}",
                per_spectrum[mask].mean().detach(),
                add_dataloader_idx=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=count,
            )

    def _ctc_per_spectrum(
        self,
        scores: torch.Tensor,
        truth: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        The unnormalized CTC loss of each spectrum.

        Parameters
        ----------
        scores : torch.Tensor of shape (n_spectra, n_frames, n_tokens)
            The frame-level scores to align against the targets.
        truth : torch.Tensor of shape (n_spectra, max_len)
            The padded target token indices.
        target_lengths : torch.Tensor of shape (n_spectra,)
            The number of real tokens in each target.

        Returns
        -------
        torch.Tensor of shape (n_spectra,)
            The loss of each spectrum, not divided by its target length.
        """
        log_probs = _ctc_log_probs(scores)  # (T, B, V)
        input_lengths = torch.full(
            (truth.shape[0],),
            log_probs.shape[0],
            dtype=torch.long,
            device=truth.device,
        )
        # PyTorch has no MPS kernel for the CTC loss. Moving its inputs to
        # the CPU keeps the rest of training on MPS, and the move is
        # differentiable, so gradients still reach the model.
        device = log_probs.device
        if device.type != "mps":
            return self.ctc_loss_per_seq(
                log_probs, truth, input_lengths, target_lengths
            )
        return self.ctc_loss_per_seq(
            log_probs.cpu(),
            truth.cpu(),
            input_lengths.cpu(),
            target_lengths.cpu(),
        ).to(device)

    def _frames_needed(self, target: List[int]) -> int:
        """Frames an alignment of ``target`` needs at a minimum.

        One per token, plus a blank between each pair of repeated tokens,
        which CTC requires or the pair collapses to one.
        """
        repeats = sum(1 for a, b in zip(target, target[1:]) if a == b)
        return len(target) + repeats

    def _ctc_posteriors(
        self,
        logits: torch.Tensor,
        sequences: List[List[int]],
        stops: List[Optional[float]],
    ) -> List[Optional[float]]:
        """
        ``P(peptide | spectrum)`` for each decoded peptide, summed over
        every frame alignment that collapses to it.

        This is ``exp(-loss)`` of the CTC loss the model is trained on,
        not divided by target length: the CTC forward algorithm's sum over
        alignments, the quantity pi-PrimeNovo's beam score approximates.
        It replaces the product of per-residue confidences, where each
        residue's confidence is the largest probability among the frames
        merged into it. A maximum over a run is biased upward by how many
        frames the run holds, so that product is neither the probability
        of the greedy path nor that of the peptide. Decoding is untouched:
        the same peptides come out, and a PMC path is scored like a greedy
        one.

        The target is the decoded tokens plus the stop where one was
        emitted, as the training targets carry it (``add_stop``).

        Parameters
        ----------
        logits : torch.Tensor of shape (n_spectra, n_frames, n_tokens)
            The frames the peptides were decoded from.
        sequences : List[List[int]]
            The decoded tokens per spectrum, in tokenizer order.
        stops : List[Optional[float]]
            The stop's confidence, where one was emitted. Only whether it
            exists matters here, not its value.

        Returns
        -------
        List[Optional[float]]
            The posterior per spectrum, or None where there is nothing to
            score or the target cannot be aligned to the frames at all.
        """
        targets = [
            list(tokens) + ([self.stop_token] if stop is not None else [])
            for tokens, stop in zip(sequences, stops)
        ]
        width = max((len(t) for t in targets), default=0)
        if not width:
            return [None] * len(sequences)

        # Float64: near a score of 1, float32 resolves only ~6e-8 and
        # ties distinct peptides; one CTC pass a batch costs little.
        # MPS has no float64, and no CTC kernel either (see `_ctc`).
        if logits.device.type == "mps":
            logits = logits.cpu()
        log_probs = _ctc_log_probs(logits.double())  # (T, B, V)
        n_frames = log_probs.shape[0]
        truth = torch.zeros((len(targets), width), dtype=torch.long)
        for i, target in enumerate(targets):
            if target:
                truth[i, : len(target)] = torch.tensor(
                    target, dtype=torch.long
                )
        target_lengths = torch.tensor([len(t) for t in targets])
        input_lengths = torch.full((len(targets),), n_frames, dtype=torch.long)
        device = log_probs.device
        loss = self.ctc_loss_per_seq(
            log_probs.to(device),
            truth.to(device),
            input_lengths.to(device),
            target_lengths.to(device),
        )

        # One transfer for the batch rather than one per spectrum.
        probabilities = torch.exp(-loss).tolist()
        posteriors = []
        for target, probability in zip(targets, probabilities):
            # `zero_infinity` turns an unalignable target's infinite loss
            # into zero, which would come back as a probability of one.
            # Those are refused here rather than reported.
            if not target or self._frames_needed(target) > n_frames:
                posteriors.append(None)
            else:
                posteriors.append(probability)
        return posteriors

    def _ctc_marginals(
        self,
        logits: torch.Tensor,
        targets: List[List[int]],
    ) -> List[Optional[List[float]]]:
        """
        Per-token confidence from the CTC alignment posterior.

        ``gamma(t, i)`` is the probability that an alignment of the target
        places token i at frame t, over every alignment that collapses to
        it. A token's confidence is the model's probability of that token
        at each frame, averaged with weights ``gamma(t, i)``. It replaces
        the largest probability among the frames a greedy collapse merged
        into the token: a maximum over a run is biased upward by how many
        frames the run holds, so two tokens the model was equally sure of
        could be reported differently. An average is not, and it does not
        depend on the greedy path, so a PMC peptide is scored like a
        greedy one.

        Blank frames enter only through ``gamma``, which decides where each
        token sits; their own probabilities belong to the peptide score
        (`_ctc_posteriors`), not to any token. So the confidences do not
        multiply to the peptide score.

        This is not the probability that a token is correct, which would
        need a sum over the other tokens it could have been. It is the
        model's confidence in the token it chose, where the alignment
        puts it.

        Standard forward-backward over the extended targets
        ``[blank, y0, blank, y1, ..., blank]`` in log space, batched
        across spectra and extended positions and looped over frames.
        Spectra are taken in order of target length, in chunks of at most
        ``MARGINALS_MAX_CELLS`` alignment cells, so that one long peptide
        does not set the width, and the memory, for the whole batch.

        Parameters
        ----------
        logits : torch.Tensor of shape (n_spectra, n_frames, n_tokens)
            The frames the peptides were decoded from.
        targets : List[List[int]]
            The tokens to score per spectrum, in tokenizer order, the stop
            included where one was emitted.

        Returns
        -------
        List[Optional[List[float]]]
            One confidence per entry of each target, or None where the
            target is empty or cannot be aligned to the frames.
        """
        n_frames = logits.shape[1]
        rows = [
            i
            for i, target in enumerate(targets)
            if target and self._frames_needed(target) <= n_frames
        ]
        out: List[Optional[List[float]]] = [None] * len(targets)
        # Float64, and on the CPU under MPS, as in `_ctc_posteriors`.
        if logits.device.type == "mps":
            logits = logits.cpu()
        # Longest first, so a chunk's first target sets its width.
        rows.sort(key=lambda i: len(targets[i]), reverse=True)
        while rows:
            width = 2 * len(targets[rows[0]]) + 1
            size = max(1, MARGINALS_MAX_CELLS // (n_frames * width))
            chunk, rows = rows[:size], rows[size:]
            confidences = self._ctc_marginals_chunk(
                logits[chunk].double().log_softmax(-1),
                [targets[i] for i in chunk],
            )
            for i, confidence in zip(chunk, confidences):
                out[i] = confidence
        return out

    def _ctc_marginals_chunk(
        self, log_probs: torch.Tensor, targets: List[List[int]]
    ) -> List[Optional[List[float]]]:
        """
        The forward-backward of `_ctc_marginals` for one chunk of spectra.

        Parameters
        ----------
        log_probs : torch.Tensor of shape (n_spectra, n_frames, n_tokens)
            The frame log-probabilities, in float64.
        targets : List[List[int]]
            The tokens to score per spectrum: non-empty, and alignable to
            the frames.

        Returns
        -------
        List[Optional[List[float]]]
            One confidence per entry of each target, or None where no
            alignment has a finite probability.
        """
        device, blank = log_probs.device, self.blank_token
        n_rows, n_frames, _ = log_probs.shape
        lengths = torch.tensor(
            [2 * len(target) + 1 for target in targets], device=device
        )
        width = max(2 * len(target) + 1 for target in targets)
        extended = torch.tensor(
            [
                [blank]
                + [s for token in target for s in (token, blank)]
                + [blank] * (width - 2 * len(target) - 1)
                for target in targets
            ],
            device=device,
        )
        position = torch.arange(width, device=device)
        valid = position < lengths[:, None]
        # A move s-2 -> s skips the blank between: legal onto a token that
        # differs from the token before the blank. Onto a repeat, the
        # blank between them is required, or the two collapse to one.
        can_skip = torch.zeros_like(valid)
        can_skip[:, 2:] = (extended[:, 2:] != blank) & (
            extended[:, 2:] != extended[:, :-2]
        )

        neg = float("-inf")
        emit = log_probs.gather(
            2, extended[:, None, :].expand(-1, n_frames, -1)
        )  # (B, T, width)
        emit = emit.masked_fill(~valid[:, None, :], neg)

        def shift(x: torch.Tensor, by: int) -> torch.Tensor:
            """Move values `by` positions right (left if negative)."""
            pad = x.new_full((n_rows, abs(by)), neg)
            if by > 0:
                return torch.cat([pad, x[:, :-by]], dim=1)
            return torch.cat([x[:, -by:], pad], dim=1)

        alpha = torch.full_like(emit, neg)
        alpha[:, 0, :2] = emit[:, 0, :2]
        for t in range(1, n_frames):
            prev = alpha[:, t - 1]
            jump = shift(prev, 2).masked_fill(~can_skip, neg)
            alpha[:, t] = (
                torch.logsumexp(
                    torch.stack([prev, shift(prev, 1), jump]), dim=0
                )
                + emit[:, t]
            )

        # The backward recursion runs from the last two valid positions,
        # which differ per spectrum. A move s -> s+2 is legal where the
        # forward move s -> s+2 is.
        beta = torch.full_like(emit, neg)
        last = torch.arange(n_rows, device=device)
        beta[last, -1, lengths - 1] = emit[last, -1, lengths - 1]
        beta[last, -1, lengths - 2] = emit[last, -1, lengths - 2]
        skip_back = torch.zeros_like(can_skip)
        skip_back[:, :-2] = can_skip[:, 2:]
        for t in range(n_frames - 2, -1, -1):
            nxt = beta[:, t + 1]
            jump = shift(nxt, -2).masked_fill(~skip_back, neg)
            beta[:, t] = (
                torch.logsumexp(
                    torch.stack([nxt, shift(nxt, -1), jump]), dim=0
                )
                + emit[:, t]
            )

        # Both recursions include frame t's own emission; take one back
        # out. The total is the same at every frame, so frame 0 serves.
        # Padding past a target's end is -inf in all three, which would
        # come out NaN.
        gamma = (alpha + beta - emit).masked_fill(~valid[:, None, :], neg)
        total = torch.logsumexp(gamma[:, 0], dim=1)  # (B,)
        weight = (gamma - total[:, None, None]).exp()
        # Each token's probability at each frame, averaged over the frames
        # the alignments place it at. Odd positions hold the tokens.
        token_probs = emit.exp()
        confidence = (weight * token_probs).sum(1) / weight.sum(1)
        # One transfer for the chunk rather than one per spectrum.
        finite = torch.isfinite(total).tolist()
        return [
            row[: len(target)] if ok else None
            for row, ok, target in zip(
                confidence[:, 1::2].tolist(), finite, targets
            )
        ]

    def _warn_if_infeasible(
        self,
        truth: torch.Tensor,
        target_lengths: torch.Tensor,
        n_frames: int,
    ) -> None:
        """
        Warn once if any target needs more frames than it is given.

        CTC needs one frame per token plus a blank between repeated tokens.
        A longer peptide is unalignable and gets zero loss (``zero_infinity``),
        so it silently drops out of training.

        Parameters
        ----------
        truth : torch.Tensor of shape (n_spectra, max_len)
            The padded target token indices.
        target_lengths : torch.Tensor of shape (n_spectra,)
            The number of real tokens in each target.
        n_frames : int
            The frames available to align them to.
        """
        if self._ctc_infeasible_warned or truth.shape[1] < 2:
            return
        repeats = ((truth[:, 1:] == truth[:, :-1]) & (truth[:, 1:] != 0)).sum(
            dim=1
        )
        infeasible = target_lengths + repeats > n_frames
        if infeasible.any():
            self._ctc_infeasible_warned = True
            logger.warning(
                "%d peptide(s) in this batch need more CTC frames than the "
                "%d available and will contribute zero loss. Increase "
                "decoder_frames to include them in training.",
                infeasible.sum().item(),
                n_frames,
            )

    def _single_loss(
        self,
        pred: torch.Tensor,
        intermediates: List[torch.Tensor],
        truth: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        The CTC loss of one peptide spanning all of the decoder frames.

        Parameters
        ----------
        pred : torch.Tensor of shape (n_spectra, n_frames, n_tokens)
            The final layer's frame-level scores.
        intermediates : List[torch.Tensor]
            The intermediate CTC layers' own scores, if any.
        truth : torch.Tensor of shape (n_spectra, max_len)
            The padded target token indices.

        Returns
        -------
        Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]
            The final layer's loss, the mean loss over the
            intermediate CTC layers or None when there are none, and the
            final layer's loss per spectrum, which averages to the first.
        """
        target_lengths = (truth != 0).sum(dim=1)
        self._warn_if_infeasible(truth, target_lengths, pred.shape[1])

        def reduce(scores):
            per_spectrum = self._ctc_per_spectrum(
                scores, truth, target_lengths
            )
            # Reproduces CTCLoss(reduction="mean"), which divides each
            # spectrum by its target length before averaging.
            return per_spectrum / target_lengths.clamp(min=1)

        per_spectrum = reduce(pred)
        loss = per_spectrum.mean()
        if not intermediates:
            return loss, None, per_spectrum
        # Intermediate CTC: the same objective on each scored layer's own
        # prediction, so those layers are supervised directly rather than
        # only through the layers above them.
        aux = torch.stack(
            [reduce(scores).mean() for scores in intermediates]
        ).mean()
        return loss, aux, per_spectrum

    def _chimera_loss(
        self,
        pred: torch.Tensor,
        intermediates: List[torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        The CTC loss of two peptides, one per slot of decoder frames.

        Nothing says which peptide belongs in which slot, so both
        assignments are scored and the cheaper one is kept. Only that
        assignment contributes gradient. The choice is made once, from the
        final layer, and reused for every intermediate CTC layer: letting
        each layer pick its own would point the auxiliary losses at a
        different slot assignment from the one the final loss is training
        toward, so the two would pull the stack apart.

        A slot the annotation leaves empty contributes nothing, so the
        model is never trained to stay silent in it. See the comment on
        ``present_a`` below for why.

        Parameters
        ----------
        pred : torch.Tensor of shape (n_spectra, n_frames, n_tokens)
            The final layer's frame-level scores.
        intermediates : List[torch.Tensor]
            The intermediate CTC layers' own scores, if any.
        batch : Dict[str, torch.Tensor]
            The batch, holding both targets under ``seq`` and ``seq_2``.

        Returns
        -------
        Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]
            The final layer's loss, the mean loss over the
            intermediate CTC layers or None when there are none, and the
            final layer's loss per spectrum, which averages to the first.
        """
        truth_a = batch["seq"]
        truth_b = batch["seq_2"].to(truth_a.device)
        len_a = (truth_a != 0).sum(dim=1)
        len_b = (truth_b != 0).sum(dim=1)

        slots = (
            slice(None, self.chimera_split),
            slice(self.chimera_split, None),
        )
        # Either peptide may land in either slot, so both have to fit the
        # smaller one. Slot A is the longer, by the global precursor frame.
        narrowest = pred.shape[1] - self.chimera_split
        for truth, lengths in ((truth_a, len_a), (truth_b, len_b)):
            self._warn_if_infeasible(truth, lengths, narrowest)

        # Both assignments share the same two targets, so they share this
        # denominator and it cannot affect which one wins.
        total_len = (len_a + len_b).clamp(min=1)

        # A slot whose target is empty contributes nothing. CTC scores an
        # empty target as the cost of emitting blanks across that slot,
        # which trains it silent, and an annotation naming one peptide is
        # not evidence that the spectrum held one: co-isolation is common
        # and the annotation records only what was identified. Penalising
        # the slot teaches the model to suppress the second peptides this
        # branch exists to find. Zeroing the term zeroes its gradient too,
        # so the slot is simply free.
        #
        # The minimum stays permutation-invariant. A single-peptide
        # spectrum scores min(ctc(slot A, pep), ctc(slot B, pep)), so the
        # labelled peptide goes to whichever slot explains it better and
        # the free prediction takes the other; neither slot is privileged.
        # Leaving the empty terms in would let them tip that choice, and
        # they are not even symmetric, since slot A carries one more frame.
        present_a = (len_a > 0).to(pred.dtype)
        present_b = (len_b > 0).to(pred.dtype)

        def assignments(scores):
            slot_a, slot_b = (scores[:, frames] for frames in slots)
            direct = (
                self._ctc_per_spectrum(slot_a, truth_a, len_a) * present_a
                + self._ctc_per_spectrum(slot_b, truth_b, len_b) * present_b
            )
            swapped = (
                self._ctc_per_spectrum(slot_a, truth_b, len_b) * present_b
                + self._ctc_per_spectrum(slot_b, truth_a, len_a) * present_a
            )
            return direct, swapped

        direct, swapped = assignments(pred)
        swap = swapped < direct
        per_spectrum = torch.where(swap, swapped, direct) / total_len
        loss = per_spectrum.mean()
        if not intermediates:
            return loss, None, per_spectrum

        aux = []
        for scores in intermediates:
            direct, swapped = assignments(scores)
            aux.append((torch.where(swap, swapped, direct) / total_len).mean())
        return loss, torch.stack(aux).mean(), per_spectrum

    @staticmethod
    def _pad_to_common_width(
        truth_a: torch.Tensor, truth_b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pad two target tensors with token 0 to a common width.

        The two annotated peptides are tokenized separately, so they
        arrive padded to their own lengths. Choosing between them with
        ``torch.where`` needs them the same shape.
        """
        width = max(truth_a.shape[1], truth_b.shape[1])

        def pad(truth: torch.Tensor) -> torch.Tensor:
            if truth.shape[1] == width:
                return truth
            padded = torch.zeros(
                (truth.shape[0], width),
                dtype=truth.dtype,
                device=truth.device,
            )
            padded[:, : truth.shape[1]] = truth
            return padded

        return pad(truth_a), pad(truth_b)

    def _conditioning_tokens(self, targets: torch.Tensor) -> torch.Tensor:
        """
        Lay a conditioning peptide out over the decoder's token inputs.

        One token per frame, padded with token 0, which is the input an
        unconditioned pass gets at every frame. The peptide keeps the
        tokenizer's own order, reversed included, and its stop token,
        exactly as the targets carry it: the conditioning signal is the
        target the other pass was trained toward, not a re-rendering of
        it.

        Parameters
        ----------
        targets : torch.Tensor of shape (n_spectra, max_len)
            The padded token indices of the conditioning peptides.

        Returns
        -------
        torch.Tensor of shape (n_spectra, decoder_frames)
            The conditioning tokens, padded or truncated to the frames.
        """
        n_frames = self.decoder_frames
        keep = min(targets.shape[1], n_frames)
        tokens = torch.zeros(
            (targets.shape[0], n_frames),
            dtype=torch.long,
            device=targets.device,
        )
        tokens[:, :keep] = targets[:, :keep]
        if (
            targets.shape[1] > n_frames
            and not self._chain_truncation_warned
            and bool((targets[:, n_frames:] != 0).any())
        ):
            self._chain_truncation_warned = True
            logger.warning(
                "A conditioning peptide is longer than the %d decoder "
                "frames and was truncated; the second pass sees only its "
                "first %d tokens.",
                n_frames,
                n_frames,
            )
        return tokens

    def _decoded_conditioning(
        self,
        sequences: List[List[int]],
        stops: List[Optional[float]],
    ) -> torch.Tensor:
        """
        Lay decoded peptides out as conditioning tokens for a chain pass.

        The stop token is appended where the decode emitted one, so that
        inference conditions on the same shape of target training
        conditioned on: the training targets carry a stop
        (``add_stop``), and a peptide the decoder ran out of frames for
        has none.

        Parameters
        ----------
        sequences : List[List[int]]
            The first pass's decoded tokens, one list per spectrum.
        stops : List[Optional[float]]
            The stop's confidence where one was emitted. Only whether it
            exists matters here, not its value.

        Returns
        -------
        torch.Tensor of shape (n_spectra, decoder_frames)
            The conditioning tokens.
        """
        targets = [
            list(tokens) + ([self.stop_token] if stop is not None else [])
            for tokens, stop in zip(sequences, stops)
        ]
        width = max(max((len(t) for t in targets), default=0), 1)
        truth = torch.zeros(
            (len(targets), width), dtype=torch.long, device=self.device
        )
        for i, target in enumerate(targets):
            if target:
                truth[i, : len(target)] = torch.tensor(
                    target, dtype=torch.long, device=self.device
                )
        return self._conditioning_tokens(truth)

    def _chain_losses(self, batch: Dict[str, torch.Tensor]) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        """
        Both chain passes' CTC losses, over the two-peptide spectra.

        One decoder, run twice. The first pass decodes unconditionally;
        the second is conditioned on the first pass's peptide through the
        frames' own token inputs. Every parameter is shared, the gate
        included, so there is no second decoder to overfit a few thousand
        spectra and the conditioned pass inherits everything the
        pretrained model knows about peptides.

        Only the spectra whose annotation names two peptides train the
        model, and each of them contributes *both* passes::

            L = sum over chimeric of [l1(A) + l2(B)] / (2 * n_chimeric)

        Dropping the single-peptide spectra is what makes this a finetune
        on the chimeric data rather than another pass over the corpus:
        they have no second target, and training the conditioned pass
        toward silence would suppress the second peptides this mode
        exists to find.

        Keeping the first pass's loss is what makes the objective
        well-posed, and it is not merely a guardrail. At initialization
        the gate is shut, so both passes produce *identical* logits from
        identical weights. A second-pass-only objective would then be
        asking, at step one, for the unconditioned decoder to emit the
        second peptide -- the first direction gradient descent sees would
        be a first-pass regression, and nothing in the objective would
        prefer learning a conditional over simply relearning the
        unconditioned output. With both losses in, the same set of logits
        is asked to be A and to be B at once, a conflict that cannot be
        resolved by moving the shared trunk: the only way out is to open
        the gate and let the conditioned pass separate from the
        unconditioned one. The anchor is what creates the pressure on the
        conditioning.

        ``CTCLoss_pass1`` stays the quantity to watch even so, since the
        trunk is shared and the finetune sees chimeric spectra only. It
        is reported by label class, and the single-peptide class is only
        populated by a validation set that holds such spectra -- which is
        the only place a drift toward always finding two peptides can
        show up, the training data having none.

        Which annotated peptide is "first" is decided by the first pass
        itself: the one it explains better, by length-normalized CTC
        loss. The assignment is therefore permutation-invariant like the
        parallel model's, costs two CTC calls on logits that already
        exist, and needs no decode in the training loop -- a rule that
        decoded the first pass and matched strings would have no answer
        when neither annotated peptide is what came out.

        Teacher forcing: the second pass is conditioned on the annotated
        first peptide, not on what the first pass actually predicted, so
        training never conditions on an error. Inference does, which is
        what the oracle-against-predicted conditioning comparison
        measures.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            The batch, holding both targets under ``seq`` and ``seq_2``.

        Returns
        -------
        Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor,
              Dict[str, torch.Tensor]]
            The mean per-peptide loss over the batch's two-peptide
            spectra, the mean loss over the intermediate CTC layers or
            None when there are none, that loss per two-peptide spectrum,
            and the diagnostics the training and validation steps log.
        """
        memories, mem_masks, precursors, pred, intermediates = (
            self._chain_first_pass(batch, return_intermediates=True)
        )

        truth_a, truth_b = self._pad_to_common_width(
            batch["seq"], batch["seq_2"].to(self.device)
        )
        len_a = (truth_a != 0).sum(dim=1)
        len_b = (truth_b != 0).sum(dim=1)
        for truth, lengths in ((truth_a, len_a), (truth_b, len_b)):
            self._warn_if_infeasible(truth, lengths, pred.shape[1])
        double = len_b > 0

        def normalized(
            scores: torch.Tensor,
            truth: torch.Tensor,
            lengths: torch.Tensor,
        ) -> torch.Tensor:
            """Per-spectrum CTC loss per target token."""
            return self._ctc_per_spectrum(
                scores, truth, lengths
            ) / lengths.clamp(min=1)

        # Scored against both annotated peptides, but only the double
        # labels get to choose: with one peptide named, `seq_2` is all
        # padding and its "loss" is the cost of emitting blanks, which
        # says nothing about an assignment. The comparison itself is not
        # differentiable, and the losses it picks between keep their
        # graph -- the chosen one is half the objective.
        first_a = normalized(pred, truth_a, len_a)
        first_b = normalized(pred, truth_b, len_b)
        take_b = double & (first_b < first_a).detach()

        choose = take_b[:, None]
        first = torch.where(choose, truth_b, truth_a)
        second = torch.where(choose, truth_a, truth_b)
        len_second = torch.where(take_b, len_a, len_b)
        first_loss = torch.where(take_b, first_b, first_a)

        # The conditioned pass, on the two-peptide spectra alone. Their
        # rows are gathered rather than masked: a single-peptide spectrum
        # has no target here, and decoding it would spend the memory and
        # the time of the batch's majority on logits nothing reads.
        rows = double.nonzero(as_tuple=True)[0]
        second_intermediates: List[torch.Tensor] = []
        weight = self.chain_second_weight
        if rows.numel():
            # At weight zero the conditioned pass is a diagnostic rather
            # than a term, so it runs without building a graph: the
            # control trains pass 1 alone, and the gate, having no
            # gradient, stays shut and keeps pass 2 equal to pass 1.
            with torch.no_grad() if weight == 0 else contextlib.nullcontext():
                pred_2, second_intermediates = self._decode_pass(
                    memories[rows],
                    mem_masks[rows],
                    precursors[rows],
                    cond_tokens=self._conditioning_tokens(first[rows]),
                    second=True,
                    return_intermediates=True,
                )
                second_loss = normalized(
                    pred_2, second[rows], len_second[rows]
                )
            # A weighted mean over the two passes, so the number stays on
            # the scale of a single-peptide run's CTC loss at any weight
            # and the arms' `valid_CTCLoss` can be read side by side.
            per_spectrum = (first_loss[rows] + weight * second_loss) / (
                1 + weight
            )
            loss = per_spectrum.mean()
        else:
            # No second peptide in this batch, so nothing to learn from
            # it: a finetune on the chimeric spectra has no business
            # training on a batch that holds none. A plain `0.0` would be
            # a loss with no graph, which the training step cannot
            # backward; tying the zero to the first pass makes the step a
            # genuine no-op instead.
            second_loss = pred.new_zeros(0)
            per_spectrum = pred.new_zeros(0)
            loss = first_loss.sum() * 0.0

        # Each diagnostic with the number of items it averages over, so
        # that `_log_extra` can weight the epoch mean by it and drop the
        # ones a batch says nothing about. A class that is absent from a
        # batch must not be logged as zero: these are the quantities the
        # finetune is judged on, and a zero folded into the average would
        # make an unmeasured class look like a perfect one.
        n_double = int(double.sum())
        n_single = int(len(double) - n_double)
        n_all = int(len(double))
        extra = {
            # The two passes separately: `loss` is their mean, so on its
            # own it cannot say which of them moved.
            "CTCLoss_pass1": (
                first_loss[rows].mean().detach() if n_double else None,
                n_double,
            ),
            "CTCLoss_pass2": (
                second_loss.mean().detach() if n_double else None,
                n_double,
            ),
            # The first pass over the whole batch and by label class,
            # whether or not those spectra are in the objective. This is
            # the instrument the finetune is watched with: the trunk is
            # shared, and the single-peptide class is the one the
            # training data cannot speak for, so a validation file that
            # holds such spectra is where a drift toward always finding
            # two peptides would show up.
            "CTCLoss_pass1_all": (first_loss.mean().detach(), n_all),
            "CTCLoss_pass1_chimeric": (
                first_loss[double].mean().detach() if n_double else None,
                n_double,
            ),
            "CTCLoss_pass1_single": (
                first_loss[~double].mean().detach() if n_single else None,
                n_single,
            ),
            # How often the first pass preferred the annotation's second
            # peptide: 0.5 means the written order carries no information,
            # and a drift toward 0 or 1 means the pass has settled on one.
            "chain_assign_second_first": (
                (
                    (take_b.sum() / max(n_double, 1)).to(loss.dtype).detach()
                    if n_double
                    else None
                ),
                n_double,
            ),
            "chain_gate": (
                self.decoder.conditioning_gate.detach().reshape(()),
                n_all,
            ),
            # How much of each batch the objective is computed on. Logged
            # for every batch, zero included: a run whose validation file
            # lost its two-peptide spectra has to be visible, not silent.
            "chain_n_double": (
                double.sum().to(loss.dtype).detach(),
                n_all,
            ),
            # Which arm wrote this row. A constant, logged so that two
            # runs' metrics.csv can be told apart without their configs.
            "chain_second_weight": (
                torch.as_tensor(weight, dtype=loss.dtype, device=loss.device),
                n_all,
            ),
        }

        if not second_intermediates:
            return loss, None, per_spectrum, extra

        # The same objective on each scored layer, under the final layer's
        # assignment: letting a layer pick its own would point the
        # auxiliary losses at a different peptide from the one the final
        # loss is training toward.
        aux = []
        for depth, scores in enumerate(second_intermediates):
            layer_first = torch.where(
                take_b[rows],
                normalized(intermediates[depth], truth_b, len_b)[rows],
                normalized(intermediates[depth], truth_a, len_a)[rows],
            )
            if weight == 0:
                # The control's auxiliary losses train pass 1 alone, to
                # match its objective at every scored depth.
                aux.append(layer_first.mean())
                continue
            layer_second = normalized(scores, second[rows], len_second[rows])
            aux.append(
                ((layer_first + weight * layer_second) / (1 + weight)).mean()
            )
        return loss, torch.stack(aux).mean(), per_spectrum, extra

    def validation_step(
        self,
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> torch.Tensor:
        """
        A single validation step.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch from the SpectrumDataset, which contains keys:
            ``mz_array``, ``intensity_array``, ``precursor_mz``, and
            ``precursor_charge``, each pointing to tensors with the
            corresponding data. The ``seq`` key is optional and
            contains the peptide sequences for training.
        batch_idx : int
            Index of the current batch within its dataloader.
        dataloader_idx : int
            Index of the dataloader this batch comes from. Dataloaders
            0..n_main_loaders-1 are "main" validation files that contribute
            to the aggregate ``valid_CTCLoss`` used for checkpoint selection.
            Higher indices are "tracking" files logged per-file only.

        Returns
        -------
        torch.Tensor
            The loss of the validation step.
        """
        loss, total, aux, per_spectrum, extra = self._ctc_losses(batch)
        log_kwargs = dict(
            add_dataloader_idx=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            # How many items the loss averages over, so that the epoch
            # mean weights each batch by its share of them. In chain mode
            # that is the batch's two-peptide spectra.
            batch_size=max(per_spectrum.shape[0], 1),
        )
        measured = self._loss_was_measured(per_spectrum)

        # Every file is logged under its own name. Main files
        # (0..n_main_loaders-1) also go into the aggregate `valid_CTCLoss`
        # keys, which drive best-checkpoint selection, as before v5.2.
        # Tracking-only files (--tracking_peak_path) never reach it.
        n_main = self.n_main_loaders if self.n_main_loaders > 0 else 1
        is_main = dataloader_idx < n_main
        if self.val_stems and dataloader_idx < len(self.val_stems):
            stem = self.val_stems[dataloader_idx]
            if measured:
                self.log(f"valid_CTCLoss/{stem}", loss.detach(), **log_kwargs)
            self._log_chimeric_split("valid", per_spectrum, batch, f"/{stem}")
        if is_main:
            if measured:
                self._log_ctc_losses("valid", loss, total, aux, **log_kwargs)
            self._log_chimeric_split("valid", per_spectrum, batch)
            self._log_extra("valid", extra, **log_kwargs)

        if not self.calculate_precision or not is_main:
            return total

        # Calculate and log amino acid and peptide match evaluation
        # metrics from the predicted peptides.
        # FIXME: Remove work around when depthcharge reverse detokenization
        # bug is fixed.
        # peptides_true = self.tokenizer.detokenize(batch["seq"])
        # A chimeric spectrum contributes two pairs, so weight the logged
        # metrics by the number of spectra rather than the number of pairs.
        batch_size = batch["seq"].shape[0]
        if self.chain:
            # Conditioned on the first pass's own greedy peptide, not on
            # the annotation: this metric is read as an estimate of what
            # the decode will do, and the decode has no annotation. Greedy
            # throughout, as the other modes' validation metrics are --
            # precise mass control belongs to `predict_step`.
            peptides_true, peptides_pred = self._two_peptide_eval_pairs(
                batch, self._chain_eval_logits(batch)
            )
        elif self.chimera:
            logits, _ = self.forward(batch)
            peptides_true, peptides_pred = self._chimera_eval_pairs(
                batch, logits
            )
        else:
            logits, _ = self.forward(batch)
            peptides_true = self._detokenize_targets(batch["seq"])
            peptides_pred = self._detokenize_decoded(logits)
        aa_precision, _, pep_precision = evaluate.aa_match_metrics(
            *evaluate.aa_match_batch(
                peptides_true, peptides_pred, self.tokenizer.residues
            )
        )

        log_args = dict(
            add_dataloader_idx=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "pep_precision", pep_precision, **log_args, batch_size=batch_size
        )
        self.log(
            "aa_precision", aa_precision, **log_args, batch_size=batch_size
        )
        return total

    def _pmc_grid(
        self,
        precursor_mass: float,
        precursor_mz: Optional[float],
        precursor_charge: Optional[int],
        n_frames: int,
        vocab: int,
    ) -> Optional[
        Tuple[float, int, int, float, List[Tuple[Optional[int], float, float]]]
    ]:
        """
        Size the mass axis the PMC search runs over.

        One axis spans every window the slot is held to, so a wide
        ``charge_range``, or an isolation window, stretches it in
        proportion and can coarsen the grid on spectra where the
        annotated charge alone would not have.

        Returns ``(resolution, zero_bin, n_bins, hi_max, accept_windows)``,
        or None when no finite window bounds the search.
        """
        # Mass discretization. The pointer table is the memory
        # bottleneck, so pick the finest resolution whose table fits in
        # PMC_MAX_POINTER_BYTES rather than giving up on mass control
        # for heavy precursors. Acceptance tests the exact mass.
        axis_windows = self._slot_windows(
            precursor_mass, precursor_mz, precursor_charge, PMC_MASS_GUARD
        )
        hi_max = max((hi for _, _, hi in axis_windows), default=0.0)
        if hi_max <= 0:
            return None
        # An unbounded window constrains nothing: precursor_mass_tol is
        # "inf", which is how PMC is turned off. Bail out rather than build
        # a mass axis of infinite extent, whose resolution would come out
        # inf and whose bin count would be NaN. Only an empty greedy
        # peptide reaches here under an infinite tolerance, since a
        # non-empty one already "fits" and predict_step skips the search.
        if not np.isfinite(hi_max):
            return None
        max_bins = max(4, PMC_MAX_POINTER_BYTES // (n_frames * vocab))
        resolution = max(PMC_RESOLUTION, hi_max / (max_bins - 2))
        # Each emission rounds by up to half a bin, and a repeated residue
        # rounds the same way every time, so the errors add up rather than
        # cancel: reserve half a bin per frame, plus three for the stop's
        # step and the rounding of the axis itself.
        headroom = (n_frames + 1) // 2 + 3
        # What the readout accepts: the true windows, unguarded. The
        # states carry exact masses, so this is the same predicate
        # `_matching_window` applies to the finished peptide.
        accept_windows = self._slot_windows(
            precursor_mass, precursor_mz, precursor_charge
        )
        # Negative-mass tokens (the ammonia-loss N-terminal modification)
        # push the running total below zero, so the axis starts below it.
        # Only N-terminal modifications may be negative and only one may be
        # emitted, so one token's worth of headroom is enough.
        neg_mass = min(
            (self.token_masses[c].item() for c in self.neg_mass_idx.tolist()),
            default=0.0,
        )
        # One bin above that for the stop, which carries no mass but moves
        # the state anyway so that it cannot be emitted twice. A path that
        # emitted one runs one bin above a path of the same mass that did
        # not, so the axis needs the room.
        zero_bin = int(np.ceil(max(0.0, -neg_mass) / resolution)) + 1
        n_bins = zero_bin + int(hi_max / resolution) + headroom
        if n_bins > max_bins:
            # The offset and headroom bins have to come out of the budget
            # too, so solve for the resolution with them already reserved.
            resolution = hi_max / max(1, max_bins - zero_bin - headroom)
            zero_bin = int(np.ceil(max(0.0, -neg_mass) / resolution)) + 1
            n_bins = zero_bin + int(hi_max / resolution) + headroom
        # The floor of four bins above can still leave the table over
        # budget for very long frame counts. Decline the search then;
        # the caller keeps the greedy peptide.
        if n_frames * n_bins * vocab > PMC_MAX_POINTER_BYTES:
            return None
        if resolution > PMC_RESOLUTION and not self._pmc_size_warned:
            self._pmc_size_warned = True
            logger.warning(
                "Coarsening precise mass control decoding to %.4f Da for "
                "large precursor masses to keep the DP table under %d "
                "bytes.",
                resolution,
                PMC_MAX_POINTER_BYTES,
            )
        return resolution, zero_bin, n_bins, hi_max, accept_windows

    def _pmc_alphabet(
        self, vocab: int, hi_max: float, resolution: float, device
    ) -> Optional[
        Tuple[Any, Any, Any, List[bool], List[bool], Dict[int, int]]
    ]:
        """
        Which tokens the PMC search may emit, and by how much mass.

        Returns ``(emit_idx, delta_idx, emit_exact, emit_pinned,
        emit_is_stop, deltas)``, or None when nothing is emittable within
        the mass axis.
        """
        # Emittable tokens and their discretized masses. Only padding and
        # the blank never emit; the blank stays traversable, as CTC needs.
        excluded = {0, self.blank_token}
        # Pinned tokens may only be emitted at one point on the mass
        # axis, which is what lets a token of zero or negative mass in at
        # all: it cannot then repeat without bound. An N-terminal
        # modification opens the peptide, and the stop opens PMC's own
        # order, since the reversed tokenizer puts it last and the frames
        # are flipped. Both are therefore emitted from the zero-mass bin.
        pinned = set(self.nterm_idx.tolist()) | {self.stop_token}
        # A negative N-terminal modification lowers the running total
        # before any residue lands, so a residue may weigh up to its
        # magnitude more than the axis top: [Ammonia-loss]-W totals
        # about 169 Da although W alone is about 186 Da.
        neg_mass = min(
            (self.token_masses[c].item() for c in self.neg_mass_idx.tolist()),
            default=0.0,
        )
        mass_cap = hi_max - min(0.0, neg_mass)
        emit_tokens, emit_deltas, emit_pinned, emit_is_stop = [], [], [], []
        for c in range(min(vocab, self.token_masses.shape[0])):
            mass = self.token_masses[c].item()
            if c in excluded or mass > mass_cap:
                continue
            if mass <= 0 and c not in pinned:
                # A non-terminal residue of zero or negative mass could
                # repeat without bound, which the fixed axis cannot hold.
                continue
            emit_tokens.append(c)
            # The stop carries no mass, so pinning it to the zero-mass bin
            # leaves that bin still satisfying the pin: a blank could
            # return there and emit another. Step it one bin instead. The
            # bin is not the mass, which `state_mass` carries exactly and
            # the readout tests, so this only moves the state out of reach
            # of its own pin. One stop per path, without a state bit.
            emit_deltas.append(
                1 if c == self.stop_token else round(mass / resolution)
            )
            emit_pinned.append(c in pinned)
            emit_is_stop.append(c == self.stop_token)
        if not emit_tokens:
            return None
        deltas = dict(zip(emit_tokens, emit_deltas))
        emit_idx = torch.tensor(emit_tokens, device=device)
        delta_idx = torch.tensor(emit_deltas, device=device)
        # The unrounded masses, added to the running total alongside the
        # rounded ones that move the state along the axis.
        emit_exact = self.token_masses.to(device)[emit_idx]
        return (
            emit_idx,
            delta_idx,
            emit_exact,
            emit_pinned,
            emit_is_stop,
            deltas,
        )

    def _pmc_transitions(
        self,
        delta_idx,
        emit_pinned: List[bool],
        emit_is_stop: List[bool],
        n_bins: int,
        zero_bin: int,
        device,
    ) -> Tuple[Any, Any]:
        """
        Where each emission comes from on the mass axis, and whether it may.

        Returns ``(src_bins, valid)``, both of shape (emissions, bins).
        """
        # Per-token mass shifts as gather indices over the mass axis:
        # src_bins[e, m] = m - delta_e. A negative delta moves the source
        # ABOVE the target, so both ends of the axis have to be checked.
        bins = torch.arange(n_bins, device=device)
        raw_src = bins.unsqueeze(0) - delta_idx.unsqueeze(1)
        valid = (raw_src >= 0) & (raw_src < n_bins)
        src_bins = raw_src.clamp(0, n_bins - 1)
        # A pinned token may only be emitted before any residue mass has
        # accumulated. "Nothing emitted yet" is the zero-mass bin, so
        # requiring the source to be `zero_bin` means requiring the
        # target to be zero_bin + delta.
        pinned_only = torch.tensor(emit_pinned, device=device).unsqueeze(1)
        is_stop = torch.tensor(emit_is_stop, device=device).unsqueeze(1)
        from_open = bins.unsqueeze(0) == zero_bin + delta_idx.unsqueeze(1)
        # The stop steps one bin without carrying mass, so a path that
        # emitted one sits at zero_bin + 1 with nothing emitted yet. An
        # N-terminal modification opens the peptide after it, since the
        # frame flip puts the stop first, so it may start from either.
        # The stop itself may not: leaving it with the single source is
        # what stops a second one. Only a modification of exactly minus
        # one bin could step back and re-open that door, and the real
        # ones are +25.98, +42.01, -17.03 and +43.01 Da, thousands away.
        from_stopped = bins.unsqueeze(0) == zero_bin + 1 + delta_idx.unsqueeze(
            1
        )
        valid &= ~pinned_only | torch.where(
            is_stop, from_open, from_open | from_stopped
        )
        return src_bins, valid

    def _detokenize_targets(self, truth: torch.Tensor) -> List[str]:
        """
        Turn padded target tokens back into peptide strings.

        Parameters
        ----------
        truth : torch.Tensor of shape (n_spectra, max_len)
            The padded target token indices. An all-padding row, which is
            how an absent second peptide is stored, gives ``""``.

        Returns
        -------
        List[str]
            One peptide string per spectrum.
        """
        # An all-padding row has to be held out: depthcharge cannot
        # detokenize one, just as it cannot tokenize an empty sequence.
        filled = [i for i, row in enumerate(truth) if (row != 0).any()]
        peptides = [""] * truth.shape[0]
        if not filled:
            return peptides
        decoded = self.tokenizer.detokenize(truth[filled], join=False)
        for i, peptide in zip(filled, decoded):
            peptides[i] = "".join(peptide)
        return peptides

    def _detokenize_decoded(self, logits: torch.Tensor) -> List[Optional[str]]:
        """
        Greedily decode frames into peptide strings.

        Parameters
        ----------
        logits : torch.Tensor of shape (n_spectra, n_frames, n_tokens)
            The frame-level scores to decode.

        Returns
        -------
        List[Optional[str]]
            One peptide string per spectrum, or None where nothing long
            enough to report was decoded, as ``predict_step`` withholds
            those. None is what the evaluator counts as missing.
        """
        return [
            (
                "".join(
                    self.tokenizer.detokenize(
                        torch.tensor([tokens]), join=False
                    )[0]
                )
                if tokens and len(tokens) >= self.min_peptide_len
                else None
            )
            for tokens in self._ctc_decode(logits)[0]
        ]

    def _chimera_eval_pairs(
        self, batch: Dict[str, torch.Tensor], logits: torch.Tensor
    ) -> Tuple[List[str], List[str]]:
        """
        Pair each spectrum's two truths with its two decoded slots.

        Nothing ties a slot to a particular peptide, so a spectrum whose
        slots came out in the other order is still correct. Both pairings
        are tried and the one matching more peptides exactly is kept.

        A spectrum annotated with one peptide has an empty second truth.
        Those pairs are left out rather than scored against the empty
        string, which is not a peptide and which the matcher cannot parse.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            The batch, holding both targets under ``seq`` and ``seq_2``.
        logits : torch.Tensor of shape (n_spectra, n_frames, n_tokens)
            The frame-level scores for every slot.

        Returns
        -------
        Tuple[List[str], List[str]]
            The true and predicted peptides, aligned pairwise.
        """
        return self._two_peptide_eval_pairs(
            batch,
            [
                logits[:, : self.chimera_split],
                logits[:, self.chimera_split :],
            ],
        )

    def _chain_eval_logits(
        self, batch: Dict[str, torch.Tensor]
    ) -> List[torch.Tensor]:
        """
        Both chain passes' frame scores, the second conditioned on the
        first pass's own greedy peptide.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch from the SpectrumDataset.

        Returns
        -------
        List[torch.Tensor]
            The first and second passes' frame-level scores.
        """
        memories, mem_masks, precursors, logits, _ = self._chain_first_pass(
            batch
        )
        sequences, _, stops = self._ctc_decode(logits)
        logits_2, _ = self._decode_pass(
            memories,
            mem_masks,
            precursors,
            cond_tokens=self._decoded_conditioning(sequences, stops),
            second=True,
        )
        return [logits, logits_2]

    def _two_peptide_eval_pairs(
        self,
        batch: Dict[str, torch.Tensor],
        preds: List[torch.Tensor],
    ) -> Tuple[List[str], List[str]]:
        """
        Pair each spectrum's two truths with its two predictions.

        The predictions are two slots of one pass in chimeric mode and two
        conditioned passes in chain mode; the pairing is the same either
        way, since neither ties a prediction to a particular peptide.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            The batch, holding both targets under ``seq`` and ``seq_2``.
        preds : List[torch.Tensor]
            The two predictions' frame-level scores.

        Returns
        -------
        Tuple[List[str], List[str]]
            The true and predicted peptides, aligned pairwise.
        """
        truths = [
            self._detokenize_targets(batch["seq"]),
            self._detokenize_targets(batch["seq_2"]),
        ]
        preds = [self._detokenize_decoded(logits) for logits in preds]

        peptides_true, peptides_pred = [], []
        for i in range(len(truths[0])):
            true_pair = [truths[0][i], truths[1][i]]
            pred_pair = [preds[0][i], preds[1][i]]
            direct = sum(t == p for t, p in zip(true_pair, pred_pair))
            swapped = sum(t == p for t, p in zip(true_pair, pred_pair[::-1]))
            if swapped > direct:
                pred_pair = pred_pair[::-1]
            for true_pep, pred_pep in zip(true_pair, pred_pair):
                if true_pep:
                    peptides_true.append(true_pep)
                    peptides_pred.append(pred_pep)
        return peptides_true, peptides_pred

    def _ctc_decode(
        self, logits: torch.Tensor
    ) -> Tuple[List[List[int]], List[List[float]], List[Optional[float]]]:
        """
        Greedy CTC decoding of frame-level logits.

        Collapse repeated frame predictions, remove blanks, and truncate
        at the stop token. N-terminal modification tokens are only
        valid at the peptide's N-terminus; elsewhere they are re-decided
        from their frame with all N-terminal tokens masked out, and
        dropped if the re-decision yields a blank or stop token.

        Parameters
        ----------
        logits : torch.Tensor of shape (n_spectra, n_frames, n_tokens)
            The frame-level amino acid scores.

        Returns
        -------
        sequences : List[List[int]]
            The decoded token indices for each spectrum.
        scores : List[List[float]]
            The confidence for each decoded token, taken as the maximum
            probability over the frames merged into that token.
        stop_scores : List[Optional[float]]
            The stop's own confidence, where one was emitted. It is
            scored with the peptide but is not part of it, so it is
            returned apart from the tokens rather than among them.
        """
        probs = torch.softmax(logits, dim=-1)
        frame_confs, frame_tokens = probs.max(dim=-1)
        nterm_idx = set(self.nterm_idx.tolist())
        # Padding (0) is treated as non-emitting, like the blank.
        silent = (0, self.blank_token)

        sequences, scores, stop_scores = [], [], []
        for b, (tokens, confs) in enumerate(
            zip(frame_tokens.tolist(), frame_confs.tolist())
        ):
            seq, conf, frames, prev = [], [], [], self.blank_token
            for j, (token, prob) in enumerate(zip(tokens, confs)):
                if token not in silent:
                    if token != prev:
                        seq.append(token)
                        conf.append(prob)
                        frames.append(j)
                    elif prob > conf[-1]:
                        conf[-1] = prob
                        frames[-1] = j
                prev = token
            # The stop ends the peptide but is scored with it, the way
            # upstream's peptide score counts it, so its confidence is
            # kept aside rather than dropped with the frames after it.
            stop_conf = None
            if self.stop_token in seq:
                stop = seq.index(self.stop_token)
                stop_conf = conf[stop]
                seq, conf, frames = seq[:stop], conf[:stop], frames[:stop]
            # With a reversed tokenizer the N-terminus is the last token.
            nterm_pos = len(seq) - 1 if self.tokenizer.reverse else 0
            fixed_seq, fixed_conf = [], []
            for i, (token, prob, frame) in enumerate(zip(seq, conf, frames)):
                if i != nterm_pos and token in nterm_idx:
                    masked = logits[b, frame].clone()
                    masked[self.nterm_idx] = -float("inf")
                    token = int(masked.argmax())
                    if token in silent or token == self.stop_token:
                        continue
                    prob = torch.softmax(masked, dim=0)[token].item()
                fixed_seq.append(token)
                fixed_conf.append(prob)
            sequences.append(fixed_seq)
            scores.append(fixed_conf)
            stop_scores.append(stop_conf)
        return sequences, scores, stop_scores

    def _precursor_candidates(
        self,
        precursor_mass: float,
        precursor_mz: Optional[float] = None,
        precursor_charge: Optional[int] = None,
    ) -> List[Tuple[Optional[int], float]]:
        """
        The (charge, neutral mass) pairs to accept for one spectrum.

        With ``charge_range`` unset this is the annotated charge alone,
        and ``precursor_mass`` is used as given. With a range set, the
        annotated charge is treated as a guess: the neutral mass is
        recomputed from the observed m/z at each charge in the range.

        Parameters
        ----------
        precursor_mass : float
            The neutral mass implied by the annotated charge.
        precursor_mz : Optional[float]
            The observed precursor m/z. Required to consider charges
            other than the annotated one; without it the annotated
            charge is the only candidate whatever ``charge_range`` says.
        precursor_charge : Optional[int]
            The annotated precursor charge, reported back for the
            no-range case so callers need no special case for it.

        Returns
        -------
        List[Tuple[Optional[int], float]]
            One (charge, neutral mass) pair per candidate charge.
        """
        if self.charge_range is None or precursor_mz is None:
            return [(precursor_charge, precursor_mass)]
        lo, hi = self.charge_range
        return [
            (z, (precursor_mz - PROTON_MASS) * z) for z in range(lo, hi + 1)
        ]

    def _residue_mass_windows(
        self,
        candidates: Sequence[Tuple[Optional[int], float]],
        guard: float = 0.0,
    ) -> List[Tuple[Optional[int], float, float]]:
        """
        Acceptable total residue mass windows for a precursor.

        One window per (candidate charge, isotope error) pair, each
        spanning the precursor mass tolerance (in ppm), expressed in
        residue-sum space (i.e. with the water mass removed).

        Parameters
        ----------
        candidates : Sequence[Tuple[Optional[int], float]]
            The (charge, neutral mass) pairs to accept, as returned by
            ``_precursor_candidates``.
        guard : float
            Extra widening (in Da) applied to both window edges.

        Returns
        -------
        List[Tuple[Optional[int], float, float]]
            The charge and the (lower, upper) bounds of each window.
        """
        return [
            (charge, center - tol - guard, center + tol + guard)
            for charge, precursor_mass in candidates
            for tol in [self.precursor_mass_tol * precursor_mass / 1e6]
            for iso in range(
                self.isotope_error_range[0], self.isotope_error_range[1] + 1
            )
            for center in [precursor_mass - iso * ISOTOPE_SPACING - H2O_MASS]
        ]

    def _isolation_windows(
        self, precursor_mz: float, guard: float = 0.0
    ) -> List[Tuple[Optional[int], float, float]]:
        """
        Acceptable residue mass windows for a chimeric model's peptide.

        Both peptides were co-isolated somewhere in the window, and the
        recorded m/z is held to neither: the selected ion is often a
        third species, so a peptide's mass need not be among the
        ``_precursor_candidates`` built from that m/z. Each peptide
        spans the window instead, widened by the charge.

        One window per charge and no isotope loop: an interval this wide
        subsumes the isotope spacing, and unlike the isotope offsets it
        reaches both sides of the recorded m/z.

        Parameters
        ----------
        precursor_mz : float
            The observed precursor m/z, the window center up to
            ``isolation_window_offset``.
        guard : float
            Extra widening (in Da) applied to both window edges.

        Returns
        -------
        List[Tuple[Optional[int], float, float]]
            The charge and (lower, upper) bounds of each window, in
            residue-sum space. Empty without ``charge_range``.
        """
        if self.charge_range is None:
            return []
        half = self.isolation_window_width / 2
        center = precursor_mz + self.isolation_window_offset
        lo_z, hi_z = self.charge_range
        return [
            (
                z,
                (center - half - PROTON_MASS) * z - H2O_MASS - guard,
                (center + half - PROTON_MASS) * z - H2O_MASS + guard,
            )
            for z in range(lo_z, hi_z + 1)
        ]

    def _isolation_held(self, precursor_mz: Optional[float]) -> bool:
        """Whether a peptide is held to the isolation window rather
        than the recorded precursor."""
        return bool(
            self.chimera
            and self.isolation_window_width
            and precursor_mz is not None
        )

    def _slot_windows(
        self,
        precursor_mass: float,
        precursor_mz: Optional[float] = None,
        precursor_charge: Optional[int] = None,
        guard: float = 0.0,
    ) -> List[Tuple[Optional[int], float, float]]:
        """
        The mass windows one slot of a spectrum is held to.

        A chimeric model's slots are held to the isolation window when
        ``isolation_window_width`` is set. Otherwise, and for a
        single-peptide model, a slot is held to the recorded precursor.

        Parameters
        ----------
        precursor_mass : float
            The neutral mass implied by the annotated charge.
        precursor_mz : Optional[float]
            The observed precursor m/z.
        precursor_charge : Optional[int]
            The annotated precursor charge.
        guard : float
            Extra widening (in Da) applied to both window edges.

        Returns
        -------
        List[Tuple[Optional[int], float, float]]
            The charge and bounds of each acceptable window.
        """
        if self._isolation_held(precursor_mz):
            return self._isolation_windows(precursor_mz, guard)
        return self._residue_mass_windows(
            self._precursor_candidates(
                precursor_mass, precursor_mz, precursor_charge
            ),
            guard,
        )

    def _matching_window(
        self,
        tokens: List[int],
        precursor_mass: float,
        precursor_mz: Optional[float] = None,
        precursor_charge: Optional[int] = None,
    ) -> Optional[Tuple[Optional[int], float, float]]:
        """
        The mass window a peptide falls in, if it falls in any.

        Returned rather than a bare charge because the charge is itself
        None when ``charge_range`` is unset and no annotated charge was
        supplied, which a caller must not confuse with "no match".

        Parameters
        ----------
        tokens : List[int]
            The decoded token indices.
        precursor_mass : float
            The neutral mass implied by the annotated charge.
        precursor_mz : Optional[float]
            The observed precursor m/z, needed to consider charges
            other than the annotated one.
        precursor_charge : Optional[int]
            The annotated precursor charge.

        Returns
        -------
        Optional[Tuple[Optional[int], float, float]]
            The charge and bounds of the first window the peptide's
            residue mass falls in, or None if it falls in none. Windows
            are tried in ascending charge order, so a peptide that fits
            at more than one charge is assigned the lowest.
        """
        mass = (
            self.token_masses[torch.tensor(tokens, dtype=torch.long)]
            .sum()
            .item()
        )
        for window in self._slot_windows(
            precursor_mass, precursor_mz, precursor_charge
        ):
            if window[1] <= mass <= window[2]:
                return window
        return None

    def _fits_precursor_mass(
        self,
        tokens: List[int],
        precursor_mass: float,
        precursor_mz: Optional[float] = None,
        precursor_charge: Optional[int] = None,
    ) -> bool:
        """
        Check whether a peptide matches the precursor mass.

        Parameters
        ----------
        tokens : List[int]
            The decoded token indices.
        precursor_mass : float
            The neutral mass implied by the annotated charge.
        precursor_mz : Optional[float]
            The observed precursor m/z, needed to consider charges
            other than the annotated one.
        precursor_charge : Optional[int]
            The annotated precursor charge.

        Returns
        -------
        bool
            True if the total residue mass falls within the precursor
            mass tolerance for any allowed isotope error, at any
            allowed charge.
        """
        return (
            self._matching_window(
                tokens, precursor_mass, precursor_mz, precursor_charge
            )
            is not None
        )

    def _pmc_decode(
        self,
        logits: torch.Tensor,
        precursor_mass: float,
        precursor_mz: Optional[float] = None,
        precursor_charge: Optional[int] = None,
    ) -> Optional[Decoded]:
        """
        Precise mass control (PMC) decoding for a single spectrum.

        Knapsack-like dynamic programming over the CTC lattice (after
        PrimeNovo): find the highest-probability CTC path whose
        collapsed peptide's total residue mass matches the precursor
        mass within tolerance, considering all allowed isotope errors
        and, when ``charge_range`` is set, all allowed charges.
        The DP state is (discretized emitted mass, last path symbol);
        the last symbol is needed to apply the CTC collapse rules
        (a repeated symbol without an intervening blank does not emit).

        Each state also carries the EXACT residue mass of the best path
        reaching it, and that is what the readout tests. The bins only
        partition the states. Rounding each residue onto the grid and
        testing the bin instead would let error accumulate over the
        emissions until the path the search commits to is one the exact
        check at the end rejects, losing the spectrum even though a
        slightly less probable path would have matched. Carrying the
        mass makes the search and the acceptance the same predicate, so
        that cannot happen (PrimeNovo's `mass_con.py` does the same).

        Padding is excluded from the search, as is any residue of zero
        or negative mass that is not pinned (it could repeat without
        bound, which a fixed axis cannot hold). A pinned token may only
        be emitted before any residue mass has accumulated, which is
        also what bounds the axis below zero: only pinned tokens may
        carry a negative mass, so at most one such step is ever taken.
        N-terminal modifications are pinned because they open the
        peptide, and the stop because the frame flip puts it at the
        opening of this search's order; it is returned separately, since
        it is scored with the peptide but is not part of it. As an approximation for speed, a token takes part in a
        frame only where its probability exceeds ``PMC_MIN_EMIT_PROB``:
        it cannot be emitted there, and a run of it cannot span that
        frame either, since the state is dropped rather than carried.
        Frames with no such token reduce to a blank-only update, which
        is most of them.

        The mass grid is discretized at ``PMC_RESOLUTION``, coarsened
        for heavy precursors so that the backtracking table stays under
        ``PMC_MAX_POINTER_BYTES``. Since the bins only separate states, a
        coarser grid costs recall rather than correctness: near-equal
        masses come to share a state, and only the more probable of them
        survives. Bin ``zero_bin`` holds zero mass, with the bins below
        it reserved for the negative excursion. One axis spans every
        candidate window, so a ``charge_range`` whose upper end is well
        above the annotated charge stretches the axis in proportion and
        can trip that coarsening on spectra where the annotated charge
        alone would not have.

        Parameters
        ----------
        logits : torch.Tensor of shape (n_frames, n_tokens)
            The frame-level amino acid scores for one spectrum.
        precursor_mass : float
            The neutral mass implied by the annotated charge.
        precursor_mz : Optional[float]
            The observed precursor m/z, needed to consider charges
            other than the annotated one.
        precursor_charge : Optional[int]
            The annotated precursor charge.

        Returns
        -------
        Optional[Decoded]
            The decoded token indices, the per-token confidences, the
            stop's confidence if the path emitted one, and the charge
            whose window the peptide matched. None if no mass-matching
            path exists, or the search was skipped because the DP table
            would be too large.
        """
        # MPS has no float64, which the exact masses need, so PMC runs
        # on the CPU there.
        if logits.device.type == "mps":
            logits = logits.cpu()
        device = logits.device
        n_frames, vocab = logits.shape
        # The stop is pinned to the zero-mass bin, which is where the frame
        # flip puts it for a reversed tokenizer: it closes that tokenizer's
        # order, so flipping opens this search's. Without the flip the stop
        # closes the frames instead, at full residue mass, and the pin
        # cannot place it there. `model_runner` always builds a reversed
        # tokenizer, so this only guards a directly constructed model.
        if not self.tokenizer.reverse:
            if not self._pmc_reverse_warned:
                self._pmc_reverse_warned = True
                logger.warning(
                    "Skipping precise mass control: it places the stop token "
                    "by flipping the frames, which needs a reversed "
                    "tokenizer."
                )
            return None
        # A reversed tokenizer emits the peptide C-terminus first, which
        # would put an N-terminal modification last. Decoding the frames
        # back to front puts it first, so the "N-terminal tokens open the
        # peptide" rule below is the only one needed; the emitted tokens
        # are flipped back before returning.
        logits = logits.flip(0)

        grid = self._pmc_grid(
            precursor_mass, precursor_mz, precursor_charge, n_frames, vocab
        )
        if grid is None:
            return None
        resolution, zero_bin, n_bins, hi_max, accept_windows = grid

        alphabet = self._pmc_alphabet(vocab, hi_max, resolution, device)
        if alphabet is None:
            return None
        (
            emit_idx,
            delta_idx,
            emit_exact,
            emit_pinned,
            emit_is_stop,
            deltas,
        ) = alphabet
        emit_i8 = emit_idx.unsqueeze(1).to(torch.int8)

        src_bins, valid = self._pmc_transitions(
            delta_idx, emit_pinned, emit_is_stop, n_bins, zero_bin, device
        )

        log_probs = logits.log_softmax(-1)
        neg_inf = float("-inf")
        blank = self.blank_token
        # score[m, c]: best log-probability of any path prefix with
        # discretized emitted mass m and last symbol c.
        score = torch.full((n_bins, vocab), neg_inf, device=device)
        score[zero_bin, blank] = 0.0
        # state_mass[m, c]: the exact residue mass of that same best
        # prefix, accumulated from the unrounded token masses. NaN marks
        # a state no path has reached; it compares false against every
        # window, so an unreachable state can never be read out.
        state_mass = torch.full(
            (n_bins, vocab), float("nan"), dtype=torch.float64, device=device
        )
        state_mass[zero_bin, blank] = 0.0
        # pointers[t, m, c]: last symbol of the predecessor state; a
        # pointer equal to c itself encodes a repeat (no new emission).
        # Kept on the model device; backtracking reads single entries.
        # int8 holds the symbol index, so the alphabet has to fit in it:
        # above 127 the cast would wrap and backtracking would follow the
        # wrong symbols without any error. Nothing checks the residue
        # dictionary against this bound, so a model trains normally and
        # only reaches it here. Decline the search rather than raise; the
        # caller then keeps the greedy peptide, as it does whenever no
        # mass-matching path exists.
        if vocab > 127:
            if not self._pmc_vocab_warned:
                self._pmc_vocab_warned = True
                logger.warning(
                    "Skipping precise mass control: it holds at most 127 "
                    "tokens, and this vocabulary has %d.",
                    vocab,
                )
            return None
        pointers = torch.empty(
            (n_frames, n_bins, vocab), dtype=torch.int8, device=device
        )
        # Tokens below PMC_MIN_EMIT_PROB at a frame drop out of that
        # frame entirely: they cannot be emitted, and an ongoing run of
        # one cannot continue through it, because the state is left at
        # -inf rather than carried forward. Frames with no candidate at
        # all reduce to a blank-only update, which is the usual case and
        # the reason this is affordable: measured 7 of 101 frames doing
        # emission work on a typical spectrum, 120 ms against 1,378 ms
        # with the threshold removed.
        min_lp = float(np.log(PMC_MIN_EMIT_PROB))
        candidates = log_probs[:, emit_idx] > min_lp  # (n_frames, E)
        for t in range(n_frames):
            lp = log_probs[t]
            sel = candidates[t].nonzero(as_tuple=True)[0]
            new_score = torch.full_like(score, neg_inf)
            new_ptr = torch.full(
                (n_bins, vocab), -1, dtype=torch.int8, device=device
            )
            new_mass = torch.full_like(state_mass, float("nan"))
            if sel.numel() == 0:
                # Blank-only frame: every state transitions to blank.
                best, best_arg = score.max(dim=1)
                new_score[:, blank] = best + lp[blank]
                new_ptr[:, blank] = best_arg.to(torch.int8)
                # A blank emits nothing, so the mass rides along.
                new_mass[:, blank] = state_mass.gather(
                    1, best_arg.unsqueeze(1)
                ).squeeze(1)
                score = new_score
                state_mass = new_mass
                pointers[t] = new_ptr
                continue
            # Best and second-best per bin. `topk(2)` sorts, and over
            # 30 tokens that costs 2.5x a max, a mask and a second max
            # at the real lattice size -- 19% of a PMC call against 8%.
            #
            # TIE-BREAKING NEED NOT MATCH topk's. Where two tokens hold
            # the same score in one bin, which is called best and which
            # second can differ, and that changes the predecessor the
            # pointer table records even though both paths carry the
            # same probability. The equivalence check over 200 calls is
            # what says it does not happen here.
            best, best_arg = score.max(dim=1)
            second, second_arg = score.scatter(
                1, best_arg.unsqueeze(1), neg_inf
            ).max(dim=1)
            # The blank column's predecessor mass; the emission columns
            # read theirs off `emit_arg` below, which already names the
            # predecessor the score chose.
            mass_best = state_mass.gather(1, best_arg.unsqueeze(1)).squeeze(1)
            sel_tokens = emit_idx[sel]
            # Hoisted out of the three uses below. This is (|sel|,
            # n_bins) of int64 -- 45 MB on a typical lattice, as much as
            # the float64 mass plane and twice the float32 score plane --
            # and it was being rebuilt identically for each, 90 MB a
            # frame of pure duplication.
            src_sel = src_bins[sel]
            # Best predecessor excluding each candidate token itself,
            # shifted by that token's mass: a new emission of token e at
            # mass m extends the best path at mass m - delta_e whose
            # last symbol differs from e.
            is_self = best_arg.unsqueeze(0) == sel_tokens.unsqueeze(1)
            excl_val = torch.where(
                is_self, second.unsqueeze(0), best.unsqueeze(0)
            )
            excl_arg = torch.where(
                is_self, second_arg.unsqueeze(0), best_arg.unsqueeze(0)
            )
            emit_val = excl_val.gather(1, src_sel) + lp[sel_tokens].unsqueeze(
                1
            )
            emit_val = emit_val.masked_fill(~valid[sel], neg_inf)
            emit_arg = excl_arg.gather(1, src_sel)
            # The exact mass follows the same predecessor the score does
            # -- state (src_bins, emit_arg) -- gaining the unrounded
            # residue mass rather than its bin.
            #
            # Indexed on both axes at once rather than through a flat
            # index into `view(-1)`: `src_sel * vocab + emit_arg` built a
            # further 45 MB of int64 to say what the two index tensors
            # already say. `state_mass` is contiguous, so the flat and
            # the two-axis forms address the same elements in the same
            # order by definition.
            emit_mass = state_mass[src_sel, emit_arg] + emit_exact[
                sel
            ].unsqueeze(1)
            # Continue the current run: no new emission.
            repeat = score[:, sel_tokens].T + lp[sel_tokens].unsqueeze(1)
            repeat_mass = state_mass[:, sel_tokens].T
            use_emit = emit_val > repeat
            emit_score = torch.where(use_emit, emit_val, repeat)
            emit_state_mass = torch.where(use_emit, emit_mass, repeat_mass)
            emit_ptr = torch.where(
                use_emit,
                emit_arg.to(torch.int8),
                emit_i8[sel].expand_as(use_emit),
            )
            # Blank keeps the mass and may follow any symbol.
            new_score[:, blank] = best + lp[blank]
            new_ptr[:, blank] = best_arg.to(torch.int8)
            new_mass[:, blank] = mass_best
            # `.T` of a (|sel|, n_bins) result is a strided view, and
            # writing one into scattered columns reads it uncoalesced:
            # 0.174 ms against 0.033 ms for a contiguous source at the
            # median lattice. Materialising the transpose first pays for
            # one copy to avoid that, and changes layout only.
            new_score[:, sel_tokens] = emit_score.T.contiguous()
            new_ptr[:, sel_tokens] = emit_ptr.T.contiguous()
            new_mass[:, sel_tokens] = emit_state_mass.T.contiguous()
            score = new_score
            state_mass = new_mass
            pointers[t] = new_ptr

        # Read out the best final state whose EXACT mass is in tolerance.
        # Testing the carried mass rather than the bin the state sits in
        # is what keeps accumulated rounding out of the decision: a state
        # is a candidate only if the peptide it stands for really does
        # match the precursor. The search can no longer commit to a path
        # that the check below then throws away, which used to lose the
        # spectrum outright even when a slightly less probable path in a
        # neighbouring bin would have matched.
        allowed = torch.zeros_like(score, dtype=torch.bool)
        for _, lo, hi in accept_windows:
            allowed |= (state_mass >= lo) & (state_mass <= hi)
        score = score.masked_fill(~allowed, neg_inf)
        best_val, flat_idx = score.flatten().max(dim=0)
        if not torch.isfinite(best_val):
            return None
        m = int(flat_idx.item()) // vocab
        c = int(flat_idx.item()) % vocab

        # Backtrack, aggregating each emission's confidence as the
        # maximum probability over its merged frames.
        probs = log_probs.exp().cpu()
        emissions = []
        run_conf = None
        for t in reversed(range(n_frames)):
            prev = int(pointers[t, m, c])
            if c != blank:
                prob = probs[t, c].item()
                run_conf = prob if run_conf is None else max(run_conf, prob)
                if prev != c:
                    # Frame t started this emission of c.
                    emissions.append((c, run_conf))
                    run_conf = None
                    m -= deltas[c]
            c = prev

        tokens = [c for c, _ in reversed(emissions)]
        confs = [s for _, s in reversed(emissions)]
        # Undo the frame flip so the caller still receives the tokens in
        # the tokenizer's own order.
        tokens.reverse()
        confs.reverse()
        # The stop is scored like the peptide's other emissions but is
        # not part of it, so it leaves here on its own, as it does from
        # `_ctc_decode`. The pin allows only one, and taking the best
        # keeps the readout total if that ever stops holding.
        stop_conf = max(
            (s for c, s in zip(tokens, confs) if c == self.stop_token),
            default=None,
        )
        if stop_conf is not None:
            keep = [c != self.stop_token for c in tokens]
            tokens = [c for c, k in zip(tokens, keep) if k]
            confs = [s for s, k in zip(confs, keep) if k]
        # Which charge the path matched. The DP ran on one axis covering
        # every candidate window, so the window has to be recovered here.
        # This re-checks the mass, but on a path already selected for
        # having an exact mass in tolerance it now agrees by
        # construction, up to the last bit of the summation order.
        if not tokens:
            return None
        window = self._matching_window(
            tokens, precursor_mass, precursor_mz, precursor_charge
        )
        if window is None:
            return None
        return Decoded(tokens, confs, stop_conf, window[0])

    def predict_step(
        self, batch: Dict[str, torch.Tensor], *args
    ) -> List[psm.PepSpecMatch]:
        """
        A single prediction step: greedy CTC decoding, then precise mass
        control when the greedy peptide misses the precursor window.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch from the SpectrumDataset, containing keys:
            ``mz_array``, ``intensity_array``, ``precursor_mz``,
            ``precursor_charge``, plus metadata like ``peak_file`` and
            ``scan_id``.

        Returns
        -------
        predictions : List[psm.PepSpecMatch]
            Predicted PSMs for the given batch of spectra.
        """
        mzs, ints, precursors, _ = self._process_batch(batch)
        if self.chain:
            # Encoded here rather than in `_forward_step`, so that the
            # second pass can be decoded from the same spectrum embeddings:
            # the encoder runs once however many peptides come out.
            memories, mem_masks, _, logits, _ = self._chain_first_pass(batch)
        else:
            logits, _ = self._forward_step(batch)

        if self.chain:
            # One peptide per pass. The second is conditioned on the first
            # pass's reported peptide -- what the model actually predicted,
            # mass correction included, not the annotation training
            # conditioned on -- so the conditioning at inference is the
            # chain's own output, as it has to be.
            first = self._decode_frames(logits, precursors, partner_slot=False)
            logits_2, _ = self._decode_pass(
                memories,
                mem_masks,
                precursors,
                cond_tokens=self._decoded_conditioning(
                    [one.tokens for one in first],
                    [one.stop for one in first],
                ),
                second=True,
            )
            slots = [
                first,
                self._decode_frames(logits_2, precursors, partner_slot=True),
            ]
        elif self.chimera:
            # One peptide per slot of frames. Each slot is a self-contained
            # single-peptide problem over its own frames, so the mass
            # constraint applies to it unchanged, and each slot finds its
            # own charge: two co-isolated precursors rarely share one.
            frames = [
                logits[:, : self.chimera_split],
                logits[:, self.chimera_split :],
            ]
            slots = [self._decode_frames(slot, precursors) for slot in frames]
        else:
            slots = [self._decode_frames(logits, precursors)]

        predictions = []
        for i, prec_mz in enumerate(batch["precursor_mz"]):
            spectrum_id = (batch["peak_file"][i], batch["scan_id"][i])
            exp_mz = float(prec_mz.item())
            matches = []
            for slot in slots:
                decoded = slot[i]
                match = self._build_psm(
                    decoded.tokens,
                    decoded.scores,
                    decoded.charge,
                    spectrum_id,
                    exp_mz,
                    decoded.stop,
                    decoded.posterior,
                )
                if match is not None:
                    matches.append(match)
            # Withholds peptides too short to report and those whose
            # N-terminal modification sits past the start, in both modes:
            # beam search withheld the short ones and CTC decoding
            # replaced it without replacing the rule.
            matches = self._select_chimera(
                matches,
                None if mzs is None else mzs[i],
                int(precursors[i, 1].item()),
            )
            if not matches:
                self.n_missing_predictions += 1
            predictions.extend(matches)

        return predictions

    def _decode_frames(
        self,
        logits: torch.Tensor,
        precursors: torch.Tensor,
        partner_slot: Optional[bool] = None,
    ) -> List[Decoded]:
        """
        Decode one peptide per spectrum from a range of frames.

        Greedy CTC decoding, then precise mass control: when the greedy
        peptide lands in none of its ``_slot_windows``, search for the
        best CTC path that does. When there is none either, the greedy
        peptide stands, scored like any other.

        Parameters
        ----------
        logits : torch.Tensor of shape (n_spectra, n_frames, n_tokens)
            The frame-level scores to decode. This is every frame for
            single-peptide sequencing, and one slot's frames for chimeric.
        precursors : torch.Tensor of shape (n_spectra, 3)
            The precursor neutral mass, charge, and m/z.
        partner_slot : Optional[bool]
            Whether these frames may hold the co-isolated partner rather
            than the peptide the instrument selected. Two things follow
            from it. The frames may report nothing, so a mass correction
            shorter than ``min_peptide_len`` is taken and the peptide
            dropped with it, where a spectrum's only prediction keeps its
            greedy peptide instead rather than be left with nothing. And a
            peptide no precursor window accepted gets a best-effort charge
            instead of the annotated one, which belongs to whichever
            precursor was selected and is likely the other peptide's.
            ``None`` follows ``chimera``, which is right for both of the
            modes that do not pass it: either chimeric slot may hold the
            partner, a single-peptide model's frames hold the selected
            peptide. The chain passes it, its two passes differing in
            exactly this.

        Returns
        -------
        List[Decoded]
            One per spectrum. ``charge`` is the charge the peptide was
            accepted under: with ``charge_range`` unset always the
            annotated one, and with a range set the charge whose window
            the peptide matched, which is what ``calc_mz`` has to be
            computed from downstream.
        """
        if partner_slot is None:
            partner_slot = self.chimera
        sequences, scores, stops = self._ctc_decode(logits)
        charges = [int(z) for z in precursors[:, 1].tolist()]
        for i, tokens in enumerate(sequences):
            precursor_mass = precursors[i, 0].item()
            precursor_mz = precursors[i, 2].item()
            annotated = charges[i]
            if tokens:
                window = self._matching_window(
                    tokens, precursor_mass, precursor_mz, annotated
                )
                if window is not None:
                    charges[i] = window[0]
                    continue
            pmc = self._pmc_decode(
                logits[i], precursor_mass, precursor_mz, annotated
            )
            if (
                pmc is not None
                and not partner_slot
                and len(pmc.tokens) < self.min_peptide_len
            ):
                # A correction too short to report would leave the
                # spectrum with nothing, so the greedy peptide stands. A
                # chimeric slot takes the correction and is dropped with
                # it: it held no reportable peptide of the right mass.
                pmc = None
            if pmc is not None:
                # PMC only returns mass-matching paths.
                sequences[i], scores[i] = pmc.tokens, pmc.scores
                stops[i], charges[i] = pmc.stop, pmc.charge
            elif partner_slot and tokens:
                # No window accepted this peptide, so no charge was chosen
                # for it. Reporting the annotated charge would be wrong
                # more often than not: it belongs to whichever precursor
                # the instrument picked, and this may be the other one.
                charges[i] = self._best_effort_charge(
                    tokens, precursor_mass, precursor_mz, annotated
                )
        posteriors = self._ctc_posteriors(logits, sequences, stops)

        # The reported residue scores come from the alignment posterior
        # rather than off the greedy path. Computed after the loop, so a
        # PMC peptide gets the same treatment as a greedy one, and after
        # `_ctc_posteriors`, which reads `stops` as a presence flag before
        # the stop's own confidence is replaced below. An unalignable
        # target keeps its greedy confidences, and a peptide too short to
        # be reported is not scored at all.
        targets = [
            (
                list(tokens) + ([self.stop_token] if stop is not None else [])
                if len(tokens) >= self.min_peptide_len
                else []
            )
            for tokens, stop in zip(sequences, stops)
        ]
        for i, marginal in enumerate(self._ctc_marginals(logits, targets)):
            if marginal is None:
                continue
            if stops[i] is not None:
                scores[i], stops[i] = marginal[:-1], marginal[-1]
            else:
                scores[i] = marginal

        return [
            Decoded(*fields)
            for fields in zip(sequences, scores, stops, charges, posteriors)
        ]

    def _best_effort_charge(
        self,
        tokens: List[int],
        precursor_mass: float,
        precursor_mz: Optional[float],
        precursor_charge: Optional[int],
    ) -> int:
        """
        The charge that comes closest to explaining a peptide's mass.

        Used only when no candidate window accepted the peptide, so that a
        chimeric sub-peptide still gets the most plausible charge rather
        than the annotated one. Unlike ``_matching_window`` this always
        returns a charge, however poor the match.

        The candidates and the mass centers are the same ones
        ``_matching_window`` tests, so this picks the window the peptide
        came nearest to missing. With ``charge_range`` unset there is only
        one candidate and the annotated charge comes straight back.

        Parameters
        ----------
        tokens : List[int]
            The decoded token indices.
        precursor_mass : float
            The neutral mass implied by the annotated charge.
        precursor_mz : Optional[float]
            The observed precursor m/z, needed to consider other charges.
        precursor_charge : Optional[int]
            The annotated precursor charge, returned when there is nothing
            to choose between.

        Returns
        -------
        int
            The best-matching charge.
        """
        residue_mass = (
            self.token_masses[torch.tensor(tokens, dtype=torch.long)]
            .sum()
            .item()
        )
        if self._isolation_held(precursor_mz):
            # At most one charge can put a peptide inside the isolation
            # window, so containment decides it outright; failing that,
            # the nearest edge.
            best_charge, best_error = precursor_charge, float("inf")
            for charge, lo, hi in self._isolation_windows(precursor_mz):
                if lo <= residue_mass <= hi:
                    return int(charge)
                error = min(abs(residue_mass - lo), abs(residue_mass - hi))
                if error < best_error:
                    best_charge, best_error = charge, error
            return int(best_charge if best_charge is not None else 1)
        best_charge, best_error = precursor_charge, float("inf")
        for charge, mass in self._precursor_candidates(
            precursor_mass, precursor_mz, precursor_charge
        ):
            for iso in range(
                self.isotope_error_range[0], self.isotope_error_range[1] + 1
            ):
                center = mass - iso * ISOTOPE_SPACING - H2O_MASS
                # Relative to the candidate's own mass, which is how
                # `_residue_mass_windows` scales its ppm tolerance.
                error = abs(residue_mass - center) / max(abs(mass), 1e-9)
                if error < best_error:
                    best_charge, best_error = charge, error
        return int(best_charge if best_charge is not None else 1)

    def _build_psm(
        self,
        tokens: List[int],
        confs: List[float],
        charge: int,
        spectrum_id: Tuple[str, str],
        exp_mz: float,
        stop: Optional[float] = None,
        posterior: Optional[float] = None,
    ) -> Optional[psm.PepSpecMatch]:
        """
        Assemble one PSM from decoded tokens.

        Parameters
        ----------
        tokens : List[int]
            The decoded token indices.
        confs : List[float]
            The confidence of each decoded token.
        charge : int
            The charge the peptide was accepted under.
        spectrum_id : Tuple[str, str]
            The peak file and scan identifier.
        exp_mz : float
            The observed precursor m/z.
        stop : Optional[float]
            The stop token's confidence, where the decoder emitted one.
            CTC supervises the stop, so upstream's peptide score counts
            it; it is not reported among the residues.

        Returns
        -------
        Optional[psm.PepSpecMatch]
            The PSM, or None if nothing was decoded.
        """
        if not tokens:
            return None

        peptide = "".join(
            self.tokenizer.detokenize(torch.tensor([tokens]), join=False)[0]
        )
        aa_scores = np.array(confs)
        if self.tokenizer.reverse:
            aa_scores = aa_scores[::-1]

        # Upstream's aggregation: the product of the residue scores. A
        # peptide outside its mass windows is not marked down. The product also
        # survives the N-terminal score merge in `on_predict_batch_end`,
        # where `aa_scores[1] *= aa_scores[0]` and element 0 is dropped; a
        # mean does not, so it would stop being the aggregate of the very
        # scores reported beside it.
        #
        # The stop is scored with the peptide, as upstream counts it, but
        # is not reported among the residues, so `aa_scores` stays one per
        # residue and only the score sees it.
        scored = aa_scores if stop is None else np.append(aa_scores, stop)
        # The CTC posterior where there is one, and the old product where
        # the target could not be aligned to the frames at all. Both count
        # the stop: the posterior has it in the target, the product
        # appends it above, as the AR decoder's score does.
        #
        # `aa_scores` stays the per-token confidences `_ctc_decode` found,
        # so the reported residues still say which positions the decoder
        # was unsure of. They no longer multiply to the peptide score, and
        # are not meant to: that product is the quantity this replaces.
        score = _peptide_score(scored) if posterior is None else posterior
        return psm.PepSpecMatch(
            sequence=peptide,
            spectrum_id=spectrum_id,
            peptide_score=float(score),
            charge=int(charge),
            calc_mz=np.nan,
            exp_mz=exp_mz,
            aa_scores=aa_scores,
        )

    def _select_chimera(
        self,
        matches: List[psm.PepSpecMatch],
        mz: Optional[torch.Tensor] = None,
        precursor_charge: Optional[int] = None,
    ) -> List[psm.PepSpecMatch]:
        """
        Choose which of a spectrum's slots to report.

        A slot that decoded nothing has already been dropped. Of the rest,
        discard peptides too short to report and those whose N-terminal
        modification sits past the start, which is not valid ProForma.
        Both slots can converge on the same peptide, so keep the
        higher-scoring copy of any duplicate.

        They can also converge on two variants of one peptide (an isobaric
        swap, a moved modification), which explain nearly the same fragment
        peaks; the two peptides of a real chimeric spectrum share few. So
        when ``chimera_max_peak_iou`` is set and the spectrum is given, the
        lower-scoring of two peptides is dropped when the IoU of the peaks
        they match exceeds it (``_peak_iou``).

        Parameters
        ----------
        matches : List[psm.PepSpecMatch]
            The PSMs decoded from one spectrum, at most one per slot.
        mz : Optional[torch.Tensor]
            The spectrum's m/z values as the model sees them (preprocessed,
            zero-padded). Without it the peak overlap is not checked.
        precursor_charge : Optional[int]
            The spectrum's annotated precursor charge, used for the peak
            overlap only for a PSM without a charge of its own; each
            peptide's fragment charges follow its own decoded charge.

        Returns
        -------
        List[psm.PepSpecMatch]
            The PSMs to report, at most one per slot.
        """
        kept, seen = [], set()
        for match in sorted(
            matches, key=lambda m: m.peptide_score, reverse=True
        ):
            # Checked before the length, which parses the sequence: a
            # misplaced N-terminal modification is not valid ProForma and
            # the parser raises on it.
            if self._has_internal_nterm_mod(match.sequence):
                continue
            if self._residue_len(match.sequence) < self.min_peptide_len:
                continue
            if match.sequence in seen:
                continue
            seen.add(match.sequence)
            kept.append(match)
        charges = [m.charge or precursor_charge for m in kept]
        if (
            len(kept) == 2
            and self.chimera_max_peak_iou is not None
            and mz is not None
            and all(charges)
        ):
            iou = self._peak_iou(
                kept[0].sequence, kept[1].sequence, mz, *charges
            )
            if iou > self.chimera_max_peak_iou:
                # `kept` is in descending score order: drop the second.
                kept = kept[:1]
        return kept

    def _peak_iou(
        self,
        sequence_a: str,
        sequence_b: str,
        mz: torch.Tensor,
        charge_a: int,
        charge_b: Optional[int] = None,
    ) -> float:
        """
        The IoU of the fragment peaks two peptides match in one spectrum.

        Peaks matched by both, over peaks matched by either, counting each
        peak once whatever its intensity, and whichever ion of each peptide
        it matched (a b ion of one may be a y ion of the other). Each
        peptide's b and y ions are taken at fragment charges 1 to
        min(OVERLAP_MAX_FRAG_CHARGE, z - 1), z that peptide's own precursor
        charge, and a peak is matched within OVERLAP_TOL_PPM of an ion. 0
        when no peak is matched by either, or when a peptide has a token
        without a mass, so the pair is kept.

        Parameters
        ----------
        sequence_a, sequence_b : str
            The two peptides, as reported (ProForma).
        mz : torch.Tensor
            The spectrum's m/z values, zero-padded.
        charge_a : int
            The precursor charge of ``sequence_a``.
        charge_b : Optional[int]
            The precursor charge of ``sequence_b``; ``charge_a`` if not
            given.

        Returns
        -------
        float
            The IoU, in [0, 1].
        """
        peaks = mz.detach().cpu().double().numpy()
        peaks = np.sort(peaks[peaks > 0])
        if charge_b is None:
            charge_b = charge_a
        matched = []
        for sequence, precursor_charge in (
            (sequence_a, charge_a),
            (sequence_b, charge_b),
        ):
            masses = self._residue_masses(sequence)
            if masses is None:
                return 0.0
            charges = range(
                1,
                min(OVERLAP_MAX_FRAG_CHARGE, max(precursor_charge - 1, 1)) + 1,
            )
            prefix = np.cumsum(masses)[:-1]
            neutral = np.concatenate(
                (prefix, masses.sum() - prefix + H2O_MASS)
            )
            ions = np.concatenate(
                [(neutral + z * PROTON_MASS) / z for z in charges]
            )
            tol = OVERLAP_TOL_PPM * 1e-6
            lo = np.searchsorted(peaks, ions * (1 - tol))
            hi = np.searchsorted(peaks, ions * (1 + tol), side="right")
            matched.append({k for a, b in zip(lo, hi) for k in range(a, b)})
        union = len(matched[0] | matched[1])
        return len(matched[0] & matched[1]) / union if union else 0.0

    def _residue_masses(self, sequence: str) -> Optional[np.ndarray]:
        """
        Per-residue masses of a ProForma peptide, N-terminus first.

        An N-terminal modification is added to the first residue, so the
        b ions carry it. None when a token has no mass in the tokenizer.

        Parameters
        ----------
        sequence : str
            The peptide sequence.

        Returns
        -------
        Optional[np.ndarray]
            The masses, one per residue.
        """
        tokens = self.tokenizer.split(sequence)
        if self.tokenizer.reverse:
            # `split` returns the tokens in the tokenizer's order.
            tokens = tokens[::-1]
        masses, carry = [], 0.0
        for token in tokens:
            mass = self.tokenizer.residues.get(token)
            if mass is None:
                return None
            if token.endswith("-"):
                carry += mass
                continue
            masses.append(mass + carry)
            carry = 0.0
        return np.array(masses) if masses else None

    def _residue_len(self, sequence: str) -> int:
        """
        The number of amino acid residues in a ProForma sequence.

        Counts residue tokens only; N-terminal modification tokens, which
        end in ``-``, are excluded.

        Parameters
        ----------
        sequence : str
            The peptide sequence.

        Returns
        -------
        int
            The residue count.
        """
        return sum(
            1
            for tok in self.tokenizer.split(sequence)
            if not tok.endswith("-")
        )

    def _has_internal_nterm_mod(self, sequence: str) -> bool:
        """
        Whether an N-terminal modification appears past the start.

        A single leading N-terminal modification is valid; any further
        occurrence makes the ProForma invalid, as in ``PEP[Acetyl]-TIDE``.

        Parameters
        ----------
        sequence : str
            The peptide sequence.

        Returns
        -------
        bool
            True if a modification sits somewhere it cannot be.
        """
        rest = sequence
        for mod in self.n_term:
            if rest.startswith(mod):
                rest = rest[len(mod) :]
                break
        return any(mod in rest for mod in self.n_term)

    def on_train_epoch_end(self) -> None:
        """
        Log the training loss at the end of each epoch.
        """
        if "train_CTCLoss" in self.trainer.callback_metrics:
            train_loss = (
                self.trainer.callback_metrics["train_CTCLoss"].detach().item()
            )
        else:
            train_loss = np.nan
        metrics = {"step": self.trainer.global_step, "train": train_loss}
        self._history.append(metrics)
        self._log_history()

    def on_validation_epoch_end(self) -> None:
        """
        Log the validation metrics at the end of each epoch.
        """
        callback_metrics = self.trainer.callback_metrics
        metrics = {"step": self.trainer.global_step}
        # Absent when only tracking files were validated, which never
        # contribute to the aggregate.
        if "valid_CTCLoss" in callback_metrics:
            metrics["valid"] = (
                callback_metrics["valid_CTCLoss"].detach().item()
            )
        # Chimeric runs also record the two kinds of spectrum on their own,
        # since the pooled loss is mostly single-peptide spectra.
        for kind in ("single", "chimeric"):
            key = f"valid_CTCLoss_{kind}"
            if key in callback_metrics:
                metrics[key] = callback_metrics[key].detach().item()
        # Tracking-only validation files, one entry each (see
        # validation_step).
        for stem in self.val_stems:
            key = f"valid_CTCLoss/{stem}"
            if key in callback_metrics:
                metrics[f"valid/{stem}"] = (
                    callback_metrics[key].detach().item()
                )

        if self.calculate_precision:
            if "aa_precision" in callback_metrics:
                metrics["valid_aa_precision"] = (
                    callback_metrics["aa_precision"].detach().item()
                )
            if "pep_precision" in callback_metrics:
                metrics["valid_pep_precision"] = (
                    callback_metrics["pep_precision"].detach().item()
                )
        self._history.append(metrics)
        self._log_history()

    def on_predict_start(self) -> None:
        """Reset the count of spectra without a prediction."""
        self.n_missing_predictions = 0

    def on_predict_epoch_end(self) -> None:
        """Aggregate the missing-prediction count across devices."""
        self.n_missing_predictions = int(
            self.all_gather(
                torch.tensor(self.n_missing_predictions, device=self.device)
            ).sum()
        )

    def on_predict_batch_end(
        self, outputs: List[psm.PepSpecMatch], *args
    ) -> None:
        """
        Write the predicted PSMs to the output file.

        Parameters
        ----------
        outputs : List[psm.PepSpecMatch]
            The predicted PSMs for the processed batch.
        """
        if self.out_writer is None:
            return

        for spec_match in outputs:
            if not spec_match.sequence:
                continue

            # N terminal scores should be combined with first token
            if len(spec_match.aa_scores) >= 2 and any(
                spec_match.sequence.startswith(mod) for mod in self.n_term
            ):
                spec_match.aa_scores[1] *= spec_match.aa_scores[0]
                spec_match.aa_scores = spec_match.aa_scores[1:]

            # Compute the precursor m/z if not already set (e.g. from the
            # peptide database in DB search mode).
            if np.isnan(spec_match.calc_mz):
                spec_match.calc_mz = self.tokenizer.calculate_precursor_ions(
                    spec_match.sequence,
                    torch.tensor(spec_match.charge),
                ).item()

            self.out_writer.psms.append(spec_match)

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """
        Fill in weights a checkpoint predates.

        ``load_from_checkpoint`` loads strictly, so a checkpoint written
        before a parameter existed is rejected outright rather than having
        the parameter default. The conditioning gate is exactly that case:
        the chain is warm-started from a single-peptide checkpoint trained
        without one, and a zero gate is what it should arrive with anyway,
        since that reproduces the predictions the checkpoint was saved
        for. Inserting it here, before the state dict is loaded, keeps the
        strict check in place for every other key.

        Parameters
        ----------
        checkpoint : Dict[str, Any]
            The checkpoint being loaded.
        """
        state = checkpoint.get("state_dict")
        if state is None:
            return
        gate = "decoder.conditioning_gate"
        if gate not in state:
            state[gate] = torch.zeros_like(self.decoder.conditioning_gate)
            logger.info(
                "Checkpoint predates the conditioning gate; starting it at "
                "zero, so the loaded model predicts as it was saved."
            )

    def on_train_start(self):
        """Log optimizer settings."""
        self.log("hp/optimizer_warmup_iters", self.warmup_iters)
        self.log(
            "hp/optimizer_cosine_schedule_period_iters",
            self.cosine_schedule_period_iters,
        )

    def _log_history(self) -> None:
        """
        Write log to console, if requested.
        """
        # Log only if all output for the current epoch is recorded.
        if len(self._history) == 0:
            return
        if len(self._history) == 1:
            header = "Step\tTrain loss\tValid loss\t"
            if self.chimera:
                header += "Valid single loss\tValid chimeric loss\t"
            if self.calculate_precision:
                header += "Peptide precision\tAA precision"

            logger.info(header)
        metrics = self._history[-1]
        if metrics["step"] % self.n_log == 0:
            msg = "%i\t%.6f\t%.6f"
            vals = [
                metrics["step"],
                metrics.get("train", np.nan),
                metrics.get("valid", np.nan),
            ]

            # The columns stay in place on training rows, which have no
            # validation loss to split, so every row has the same shape.
            if self.chimera:
                msg += "\t%.6f\t%.6f"
                vals += [
                    metrics.get("valid_CTCLoss_single", np.nan),
                    metrics.get("valid_CTCLoss_chimeric", np.nan),
                ]

            if self.calculate_precision:
                msg += "\t%.6f\t%.6f"
                vals += [
                    metrics.get("valid_pep_precision", np.nan),
                    metrics.get("valid_aa_precision", np.nan),
                ]

            logger.info(msg, *vals)

    def configure_optimizers(
        self,
    ) -> Tuple[List[torch.optim.Optimizer], Dict[str, Any]]:
        """
        Initialize the optimizer.

        Hidden weight matrices are optimized with Muon; embeddings, the
        output head, and all vector/scalar parameters use an auxiliary
        AdamW group, per the Muon usage guidance. A single cosine
        learning rate scheduler rescales both groups' base learning
        rates by the same warmup/decay factor.

        Returns
        -------
        Tuple[List[torch.optim.Optimizer], Dict[str, Any]]
            The initialized optimizer and its learning rate scheduler.
        """
        aux_ids = set()
        for module in self.modules():
            if isinstance(module, torch.nn.Embedding):
                aux_ids.update(id(p) for p in module.parameters())
        aux_ids.update(id(p) for p in self.decoder.final.parameters())
        muon_params, aux_params = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            # Squeeze first: ndim alone calls the encoder's spectrum
            # token, shaped (1, 1, d_model), a matrix, and Muon would
            # normalize its update to a size the gradient cannot affect.
            if p.squeeze().ndim >= 2 and id(p) not in aux_ids:
                muon_params.append(p)
            else:
                aux_params.append(p)
        optimizer = MuonWithAuxAdamW(
            [
                dict(
                    params=muon_params,
                    use_muon=True,
                    lr=self.muon_lr,
                    momentum=self.muon_momentum,
                    weight_decay=self.opt_kwargs.get("weight_decay", 0.0),
                ),
                dict(params=aux_params, use_muon=False, **self.opt_kwargs),
            ]
        )
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(
            optimizer, self.warmup_iters, self.cosine_schedule_period_iters
        )
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}


class DbSpec2Pep(Spec2Pep):
    """
    Subclass of Spec2Pep for the use of Casanovo as an MS/MS database
    search score function.

    Uses teacher forcing to 'query' Casanovo to score a peptide-spectrum
    pair. Note that this does *not* involve training, but rather that
    teacher forcing is used for predicting.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, batch: Dict[str, torch.Tensor]):
        """
        The forward step.

        Score candidate peptides against an encoder output the batch
        already carries. Each spectrum is encoded once and all of its
        candidates are scored against that, so nothing here encodes.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A candidate batch from ``_psm_batches``, carrying the
            candidate tokens in ``seq`` and the encoder outputs
            ``memory``, ``mem_masks``, and ``precursors``.

        Returns
        -------
        scores : torch.Tensor of shape (B, length, n_amino_acids)
            The individual amino acid scores for each prediction,
            converted to probabilities using a softmax.
        tokens : torch.Tensor of shape (B, length)
            The ground truth tokens for each spectrum.

        Notes
        -----
        Here ``B`` denotes the number of peptide–spectrum pairs in the
        current candidate batch (or the number of spectra for a plain
        forward pass).
        """
        if (
            "memory" in batch
            and "mem_masks" in batch
            and "precursors" in batch
        ):
            memories, mem_masks = batch["memory"], batch["mem_masks"]
            precursors = batch["precursors"]
            tokens = batch["seq"]
            # These are real peptides padded to the longest candidate in
            # the batch, unlike the de novo frames, so the padding has to
            # be masked or a candidate's score depends on what it was
            # batched with.
            logits = self.decoder(
                tokens=tokens,
                memory=memories,
                memory_key_padding_mask=mem_masks,
                precursors=precursors,
                tgt_key_padding_mask=tokens
                == self.decoder.token_encoder.padding_idx,
            )
            probs = self.softmax(logits)
            return probs, tokens
        # Upstream fell back to `_forward_step` here, which was equivalent
        # because it fed the candidate to the decoder and differed only in
        # encoding the spectrum again. This decoder takes no peptide: it
        # decodes blank frames that CTC aligns to the target afterwards, so
        # `_forward_step` returns frame logits that say nothing about the
        # candidate, and the same ones for every candidate of a spectrum.
        # There is no scoring this way, so say so rather than return them.
        raise ValueError(
            "Database search scores candidates against a cached encoder "
            "output; this batch carries none. `_psm_batches` attaches it."
        )

    def predict_step(
        self,
        batch: Dict[str, torch.Tensor],
        *args,
    ) -> List[ms_io.PepSpecMatch]:
        """
        A single prediction step.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch from the SpectrumDataset, which contains keys:
            ``mz_array``, ``intensity_array``, ``precursor_mz``, and
            ``precursor_charge``, each pointing to tensors with the
            corresponding data.

        Returns
        -------
        predictions: List[ms_io.PepSpecMatch]
            The predicted PSMs for the processed batch.
        """
        predictions = collections.defaultdict(list)

        with torch.inference_mode():
            # Pre-compute encoder outputs for the entire batch.
            mzs, intensities, precursors_all, _ = self._process_batch(batch)
            memories, mem_masks = self.encoder(mzs, intensities)
            enc_cache = {
                "memory": memories,
                "mem_masks": mem_masks,
                "precursors_all": precursors_all,
            }

            for psm_batch in self._psm_batches(batch, enc_cache=enc_cache):
                pred_logits, truth = self.forward(psm_batch)
                peptide_scores, aa_scores_all = _calc_match_score(
                    pred_logits, truth
                )

                for (
                    filename,
                    scan,
                    precursor_charge,
                    precursor_mz,
                    peptide,
                    peptide_score,
                    curr_aa_scores,
                ) in zip(
                    psm_batch["peak_file"],
                    psm_batch["scan_id"],
                    psm_batch["precursor_charge"],
                    psm_batch["precursor_mz"],
                    psm_batch["original_seq_str"],
                    peptide_scores,
                    aa_scores_all,
                ):
                    # Omit stop token from reported AA scores.
                    curr_aa_scores = curr_aa_scores[:-1]
                    if self.tokenizer.reverse:
                        curr_aa_scores = curr_aa_scores[::-1]

                    spectrum_id = (filename, scan)
                    predictions[spectrum_id].append(
                        psm.PepSpecMatch(
                            sequence=peptide,
                            spectrum_id=spectrum_id,
                            peptide_score=peptide_score,
                            charge=int(precursor_charge),
                            calc_mz=np.nan,
                            exp_mz=precursor_mz.item(),
                            aa_scores=curr_aa_scores,
                        )
                    )

        # Filter the top-scoring prediction for each spectrum.
        predictions = list(
            itertools.chain.from_iterable(
                sorted(
                    spectrum_predictions,
                    key=lambda p: p.peptide_score,
                    reverse=True,
                )[: self.top_match]
                for spectrum_predictions in predictions.values()
            )
        )

        # Determine the parent proteins and calc_mz only for the retained PSMs.
        for pred in predictions:
            pred.protein = self.protein_database.get_associated_protein(
                pred.sequence
            )
            calc_mass = self.protein_database.db_peptides.loc[
                pred.sequence, "calc_mass"
            ]
            pred.calc_mz = float(calc_mass) / pred.charge + PROTON

        return predictions

    def _psm_batches(
        self,
        batch: Dict[str, torch.Tensor],
        enc_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """
        Generates batches of candidate database PSMs.

        PSM batches consist of repeated spectrum information for each
        candidate peptide to be scored against each spectrum.
        This method ensures that the batches provided to the model
        are of a consistent size.

        FIXME: Move this logic to a subclassed DataLoader.
         This would also allow correctly setting the batch size (now the
         final batch will be (much) smaller depending on how many
         spectra remain).

        TODO: The batch creation and generation could potentially be
         improved using a producer-consumer pattern.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch from the SpectrumDataset, which contains keys:
            ``mz_array``, ``intensity_array``, ``precursor_mz``, and
            ``precursor_charge``, each pointing to tensors with the
            corresponding data.
        enc_cache : Optional[Dict[str, torch.Tensor]]
            Optional cache of encoder outputs (``memory``, ``mem_masks``,
            and ``precursors_all``) to avoid re-computation.

        Yields
        ------
        Dict[str, torch.Tensor]
            Batches of candidate database PSMs ready for scoring. Each batch
            contains repeated spectrum information for each candidate peptide
            to be scored against each spectrum.
        """
        device = self.decoder.device
        batch_size = batch["precursor_charge"].shape[0]

        # Iterate precursor charges and m/z values per spectrum.
        charge_iter = batch["precursor_charge"].detach().cpu().tolist()
        mz_iter = batch["precursor_mz"].detach().cpu().tolist()

        # Use pre-computed encoder outputs if available; otherwise compute once here.
        if enc_cache is None:
            mzs, ints, precursors_all, _ = self._process_batch(batch)
            memories, mem_masks = self.encoder(mzs, ints)
        else:
            memories, mem_masks = enc_cache["memory"], enc_cache["mem_masks"]
            precursors_all = enc_cache["precursors_all"]

        # Determine the candidates to score for each spectrum and
        # compile them into new batches with the same size as the original batch.
        candidates = []
        for i, (precursor_charge, precursor_mz) in enumerate(
            zip(charge_iter, mz_iter)
        ):
            spec_cands = self.protein_database.get_candidates(
                precursor_mz, precursor_charge
            )
            candidates.extend((i, cand) for cand in spec_cands)

        if len(candidates) == 0:
            return

        # Yield PSM sub-batches with a progress bar.
        progress = tqdm.tqdm(
            total=len(candidates),
            desc="Scoring candidates",
            unit="PSM",
            leave=False,
        )
        try:
            for start in range(0, len(candidates), batch_size):
                batch_candidates = candidates[start : start + batch_size]

                # Repeat the spectrum information for each candidate to be matched.
                psm_batch = {key: [] for key in [*batch.keys(), "seq"]}
                for spec_i, cand in batch_candidates:
                    for key in batch:
                        psm_batch[key].append(batch[key][spec_i])
                    psm_batch["seq"].append(cand)

                # Convert tensor items to batched tensors on the correct device.
                for key in psm_batch:
                    if isinstance(psm_batch[key][0], torch.Tensor):
                        psm_batch[key] = torch.stack(psm_batch[key]).to(
                            self.decoder.device
                        )

                # Keep the original sequence string for downstream database lookup
                # (e.g., isoleucine ↔ leucine handling) and tokenize for scoring.
                psm_batch["original_seq_str"] = psm_batch["seq"]
                psm_batch["seq"] = self.tokenizer.tokenize(
                    psm_batch["seq"], add_stop=True
                ).to(self.decoder.device)

                # Attach the corresponding (pre)computed encoder outputs for these spectra.
                spec_idx = torch.tensor(
                    [i for i, _ in batch_candidates],
                    dtype=torch.long,
                    device=device,
                )
                psm_batch["memory"] = memories.index_select(0, spec_idx)
                psm_batch["mem_masks"] = mem_masks.index_select(0, spec_idx)
                psm_batch["precursors"] = precursors_all.index_select(
                    0, spec_idx
                )
                # Yield the PSM batch for processing.
                yield psm_batch

                progress.update(len(batch_candidates))
        finally:
            progress.close()


def _ctc_log_probs(scores: torch.Tensor) -> torch.Tensor:
    """
    Frame log-probabilities in the layout the CTC loss takes.

    Half-precision scores are promoted to float32 first: the CTC loss
    kernels take float32 or float64 only, and a log-softmax in half
    precision loses the small probabilities CTC sums over.

    Parameters
    ----------
    scores : torch.Tensor of shape (batch, n_frames, n_tokens)
        The frame-level scores.

    Returns
    -------
    torch.Tensor of shape (n_frames, batch, n_tokens)
        The log-probabilities, in float32 or float64.
    """
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    return scores.log_softmax(-1).transpose(0, 1)


def _calc_match_score(
    batch_all_aa_scores: torch.Tensor,
    truth_aa_indices: torch.Tensor,
) -> Tuple[List[float], List[np.ndarray]]:
    """
    Calculate the score between the input spectra and associated
    peptide.

    This function now acts as a wrapper that prepares data for the unified
    _peptide_score function.

    Parameters
    ----------
    batch_all_aa_scores : torch.Tensor
        Amino acid scores for all amino acids in the vocabulary for
        every prediction made to generate the associated peptide (for an
        entire batch).
    truth_aa_indices : torch.Tensor
        Indices of the score for each actual amino acid in the peptide
        (for an entire batch).

    Returns
    -------
    peptide_scores: List[float]
        The peptide score for each PSM in the batch.
    aa_scores : List[np.ndarray]
        The amino acid scores for each PSM in the batch.
    """
    # Remove trailing token.
    batch_all_aa_scores = batch_all_aa_scores[:, :-1]

    # Get aa scores corresponding with true aas.
    per_aa_scores = torch.gather(
        batch_all_aa_scores, 2, truth_aa_indices.unsqueeze(-1)
    ).squeeze(-1)

    # Calculate peptide lengths.
    lengths = (truth_aa_indices != 0).sum(dim=1)

    # Fuse scores and lengths for a single GPU->CPU transfer.
    fused = torch.cat(
        [per_aa_scores, lengths.to(per_aa_scores.dtype).unsqueeze(1)], dim=1
    )
    fused_np = fused.detach().cpu().numpy()

    # Unpack scores and lengths on the CPU.
    per_aa_np = fused_np[:, :-1]
    lengths_np = fused_np[:, -1].astype(np.int32, copy=False)

    # Call the single, unified scoring function for batch calculation.
    peptide_scores = _peptide_score(per_aa_np, lengths=lengths_np).tolist()

    # Extract AA scores for each peptide based on its length.
    B = per_aa_np.shape[0]
    aa_scores = [per_aa_np[i, : lengths_np[i]] for i in range(B)]

    return peptide_scores, aa_scores


class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Learning rate scheduler with linear warm-up followed by cosine
    shaped decay.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer object.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning
        rate.
    cosine_schedule_period_iters : int
        The number of iterations for the cosine half period of the
        learning rate.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_iters: int,
        cosine_schedule_period_iters: int,
    ):
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (
            1 + np.cos(np.pi * epoch / self.cosine_schedule_period_iters)
        )
        if epoch <= self.warmup_iters:
            lr_factor *= epoch / self.warmup_iters
        return lr_factor


def _peptide_score(
    aa_scores: Union[np.ndarray, torch.Tensor],
    lengths: Optional[Union[np.ndarray, torch.Tensor]] = None,
) -> Union[float, np.ndarray, torch.Tensor]:
    """
    Calculate the peptide-level confidence score from the raw
    amino acid scores.

    The peptide score is the product of the raw amino acid scores.
    This function accepts both NumPy arrays and PyTorch tensors.
    NumPy inputs are converted to tensors for computation (zero-copy
    for contiguous CPU arrays) and the result is returned in the
    original type.

    Parameters
    ----------
    aa_scores : np.ndarray or torch.Tensor
        A 1D array of amino acid scores for a single peptide, or a 2D
        padded array for a batch of peptides.
    lengths : Optional[np.ndarray or torch.Tensor]
        An array of peptide lengths, required when `aa_scores` is a 2D
        (batched) array.

    Returns
    -------
    peptide_score : float, np.ndarray, or torch.Tensor
        The calculated peptide score or an array of scores for the batch.
    """
    # Track whether the input was numpy to return the appropriate type.
    return_numpy = isinstance(aa_scores, np.ndarray)

    # Convert numpy arrays to tensors without copying data (zero-copy for
    # contiguous CPU arrays), enabling a single unified computation path.
    if return_numpy:
        # Reversed views (negative strides) cannot be wrapped as tensors;
        # ascontiguousarray copies only those.
        aa_scores = torch.as_tensor(np.ascontiguousarray(aa_scores))

    eps = torch.finfo(torch.float64).eps
    log_scores = torch.log(torch.clamp(aa_scores, eps, 1))

    if aa_scores.ndim == 1:
        # FAST PATH: de novo inference — single peptide.
        peptide_score = torch.exp(torch.sum(log_scores))
        return peptide_score.item() if return_numpy else peptide_score

    # BATCH PATH: database search — padded batch of peptides.
    if lengths is None:
        raise ValueError("`lengths` must be provided for batched input.")
    if not isinstance(lengths, torch.Tensor):
        lengths = torch.tensor(
            lengths, dtype=torch.long, device=aa_scores.device
        )
    else:
        lengths = lengths.to(dtype=torch.long, device=aa_scores.device)
    cumsum = torch.cumsum(log_scores, dim=1)
    batch_size = aa_scores.shape[0]
    idx = torch.arange(batch_size, device=aa_scores.device)
    peptide_scores = torch.exp(cumsum[idx, torch.clamp(lengths - 1, min=0)])
    return peptide_scores.numpy() if return_numpy else peptide_scores
