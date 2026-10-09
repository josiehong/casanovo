"""Transformer encoder and decoder for the de novo sequencing task."""

import warnings
from collections.abc import Callable, Sequence

import torch
from depthcharge.encoders import FloatEncoder, PeakEncoder, PositionalEncoder
from depthcharge.tokenizers import Tokenizer
from depthcharge.transformers import (
    AnalyteTransformerDecoder,
    SpectrumTransformerEncoder,
)


class CrossSlotDecoderLayer(torch.nn.Module):
    """
    One layer of a chimeric slot's own branch, reading the other slot.

    A decoder layer with one more attention block: after attending to its
    own frames, the slot attends to the other slot's frames. The two
    slots' CTC alignments are independent, so frame t of one says nothing
    about frame t of the other; attention lets each frame find the
    positions it needs instead of pairing them by index.

    The blocks are run one at a time by ``PeptideDecoder._run_branches``,
    which steps the two branches in lock step so that each reads the
    other's state from the same depth.

    The layer is pre-norm with every block's output projection at zero,
    so a new layer passes its input through unchanged and stacking it on
    a trained decoder starts from that decoder's predictions. The trained
    layers are post-norm, but a post-norm layer cannot start as the
    identity: it renormalises its input, undoing the scale and shift the
    layer below learned.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()

        def attention():
            return torch.nn.MultiheadAttention(
                d_model, n_head, dropout=dropout, batch_first=True
            )

        self.self_attn = attention()
        self.cross_slot_attn = attention()
        self.spectrum_attn = attention()
        self.linear1 = torch.nn.Linear(d_model, dim_feedforward)
        self.linear2 = torch.nn.Linear(dim_feedforward, d_model)
        self.norm_self = torch.nn.LayerNorm(d_model)
        self.norm_slot = torch.nn.LayerNorm(d_model)
        self.norm_spectrum = torch.nn.LayerNorm(d_model)
        self.norm_ff = torch.nn.LayerNorm(d_model)
        self.dropout = torch.nn.Dropout(dropout)

        for out in (
            self.self_attn.out_proj,
            self.cross_slot_attn.out_proj,
            self.spectrum_attn.out_proj,
            self.linear2,
        ):
            torch.nn.init.zeros_(out.weight)
            torch.nn.init.zeros_(out.bias)

    def attend_self(self, x: torch.Tensor) -> torch.Tensor:
        """Attend to this slot's own frames."""
        h = self.norm_self(x)
        return x + self.dropout(self.self_attn(h, h, h, need_weights=False)[0])

    def attend_slot(self, x: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        """Attend to the other slot's frames."""
        h = self.norm_slot(x)
        kv = self.norm_slot(other)
        return x + self.dropout(
            self.cross_slot_attn(h, kv, kv, need_weights=False)[0]
        )

    def attend_spectrum(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None,
        memory_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Attend to the spectrum, then apply the feedforward block."""
        h = self.norm_spectrum(x)
        x = x + self.dropout(
            self.spectrum_attn(
                h,
                memory,
                memory,
                key_padding_mask=memory_key_padding_mask,
                attn_mask=memory_mask,
                need_weights=False,
            )[0]
        )
        h = self.norm_ff(x)
        return x + self.dropout(
            self.linear2(self.dropout(torch.relu(self.linear1(h))))
        )


class PeptideDecoder(AnalyteTransformerDecoder):
    """
    A transformer decoder for peptide sequences.

    Parameters
    ----------
    n_tokens : int
        The number of tokens used to tokenize peptide sequences.
    d_model : int, optional
        The latent dimensionality to represent peaks in the mass
        spectrum.
    n_head : int, optional
        The number of attention heads in each layer. ``d_model`` must be
        divisible by ``nhead``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the
        Transformer layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    dropout : float, optional
        The dropout probability for all layers.
    positional_encoder : PositionalEncoder or bool, optional
        The positional encodings to use for the amino acid sequence. If
        ``True``, the default positional encoder is used. ``False``
        disables positional encodings, typically only for ablation
        tests.
    padding_int : int or None, optional
        The index that represents padding in the input sequence.
        Required only if ``n_tokens`` was provided as an ``int``.
    max_charge : int, optional
        The maximum charge state for peptide sequences.
    inter_ctc_layers : Sequence[int], optional
        The layers whose hidden states are also scored, for intermediate
        CTC.
    branch_layers : int, optional
        Chimeric only: how many ``CrossSlotDecoderLayer`` to stack per
        slot after the shared layers. Zero keeps the plain decoder.
    slot_split : int or None, optional
        Chimeric only: the position where slot B's frames begin, counting
        the precursor token. Required when ``branch_layers`` is set.
    """

    def __init__(
        self,
        n_tokens: int | Tokenizer,
        d_model: int = 128,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        dropout: float = 0,
        positional_encoder: PositionalEncoder | bool = True,
        padding_int: int | None = None,
        max_charge: int = 4,
        inter_ctc_layers: Sequence[int] = (),
        branch_layers: int = 0,
        slot_split: int | None = None,
    ) -> None:
        """Initialize a PeptideDecoder."""

        super().__init__(
            n_tokens=n_tokens,
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
            positional_encoder=positional_encoder,
            padding_int=padding_int,
        )

        self.charge_encoder = torch.nn.Embedding(max_charge, d_model)
        self.mass_encoder = FloatEncoder(d_model)

        # Override the output layer with one class beyond the token
        # embeddings (which include padding at index 0): the last index
        # serves as the dedicated CTC blank class.
        #
        # The blank gets no embedding row of its own. Every frame is fed
        # token id 0, whose row `padding_idx` holds frozen at zero, so the
        # frames carry no token information and position alone tells them
        # apart. A trainable row here would add one vector shared by every
        # frame, which cannot say anything frame-specific.
        self.final = torch.nn.Linear(
            d_model, self.token_encoder.num_embeddings + 1
        )

        # The layers after which this decoder also scores its own hidden
        # states, for an auxiliary CTC loss each. Scoring reuses the output
        # layer, so no layer here grows the model, and a checkpoint trained
        # without them still loads.
        requested = tuple(sorted(set(inter_ctc_layers)))
        self.inter_ctc_layers = tuple(
            k for k in requested if 1 <= k < n_layers
        )
        dropped = [k for k in requested if k not in self.inter_ctc_layers]
        if dropped:
            warnings.warn(
                f"Ignoring inter_ctc_layers {dropped}: a decoder of "
                f"{n_layers} layers can score layers 1 to {n_layers - 1}. "
                f"Scoring {list(self.inter_ctc_layers)}.",
                stacklevel=2,
            )

        # Chimeric slot branches: after the shared layers, each slot gets
        # its own layers, and each of those reads the other slot's frames.
        # The shared layers already let every frame attend to every other,
        # but with one set of weights for both slots; the branches give
        # each slot weights of its own, and a block whose only input is
        # the other slot.
        if branch_layers and slot_split is None:
            raise ValueError("branch_layers needs the slot_split position")
        self.slot_split = slot_split

        def branch():
            return torch.nn.ModuleList(
                CrossSlotDecoderLayer(d_model, n_head, dim_feedforward, dropout)
                for _ in range(branch_layers)
            )

        self.branch_a = branch()
        self.branch_b = branch()

    def _run_branches(
        self,
        encoded: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None,
        memory_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Run the slot branches over the shared layers' output.

        Slot A is the precursor token plus its own frames. Slot B gets a
        copy of the precursor token, so both branches see the precursor
        through self-attention as the shared layers do; the copy's output
        is dropped. The branches step together: both attend to themselves,
        then each attends to the other's state from that same point, so
        neither reads a state the other has already updated.

        Returns the frames in the shared layers' layout, slot A then slot
        B, so everything downstream splits them as before.
        """
        if not self.branch_a:
            return encoded

        a = encoded[:, : self.slot_split]
        b = torch.cat([encoded[:, :1], encoded[:, self.slot_split :]], dim=1)
        for layer_a, layer_b in zip(self.branch_a, self.branch_b):
            a, b = layer_a.attend_self(a), layer_b.attend_self(b)
            a, b = layer_a.attend_slot(a, b), layer_b.attend_slot(b, a)
            a = layer_a.attend_spectrum(
                a, memory, memory_key_padding_mask, memory_mask
            )
            b = layer_b.attend_spectrum(
                b, memory, memory_key_padding_mask, memory_mask
            )
        return torch.cat([a, b[:, 1:]], dim=1)

    def forward_with_intermediates(
        self,
        tokens: torch.Tensor | None,
        *args: torch.Tensor,
        memory: torch.Tensor | None,
        memory_key_padding_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        **kwargs: dict,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Decode, scoring the stack's own hidden states along the way.

        Intermediate CTC (Lee and Watanabe, ICASSP 2021): after each layer
        in ``inter_ctc_layers`` the hidden states are scored with the same
        output layer the model already has, and that prediction carries an
        auxiliary CTC loss during training. The score is not fed back into
        the stack, so the layers below are supervised without changing what
        the layers above receive, and inference is unaffected.

        This has to open up the layer stack rather than call
        ``transformer_decoder`` in one shot, so it prepares its input with
        ``_prepare_frames`` as ``embed`` does. No key padding mask goes
        with it: this path decodes de novo, where every frame is a real
        slot. A database search, whose tokens are padded sequences, goes
        through ``embed`` instead.

        Returns
        -------
        scores : torch.Tensor of shape (batch, len_seq, n_tokens)
            The final-layer scores, identical in meaning to ``forward``.
        intermediates : list of torch.Tensor
            One score tensor per scored layer, for the auxiliary CTC
            losses. Empty when intermediate CTC is off, in which case
            the scores match ``forward`` exactly.
        """
        encoded, tgt_mask = self._prepare_frames(tokens, *args, **kwargs)

        intermediates = []
        for depth, layer in enumerate(self.transformer_decoder.layers, 1):
            encoded = layer(
                encoded,
                memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=None,
                memory_mask=memory_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
            if depth in self.inter_ctc_layers:
                intermediates.append(self.final(encoded))

        if self.transformer_decoder.norm is not None:
            encoded = self.transformer_decoder.norm(encoded)
        encoded = self._run_branches(
            encoded, memory, memory_key_padding_mask, memory_mask
        )
        return self.final(encoded), intermediates

    def global_token_hook(
        self,
        tokens: torch.Tensor,
        precursors: torch.Tensor,
        **kwargs: dict,
    ) -> torch.Tensor:
        """
        Override global_token_hook to include precursor information.

        Parameters
        ----------
        *args :
        tokens : list of str, torch.Tensor, or None
            The partial molecular sequences for which to predict the
            next token. Optionally, these may be the token indices
            instead of a string.
        precursors : torch.Tensor
            Precursor information.
        *args : torch.Tensor
            Additional data passed with the batch.
        **kwargs : dict
            Additional data passed with the batch.

        Returns
        -------
        torch.Tensor of shape (batch_size, d_model)
            The global token representations.
        """
        masses = self.mass_encoder(precursors[:, None, 0]).squeeze(1)
        charges = self.charge_encoder(precursors[:, 1].int() - 1)
        precursors = masses + charges
        return precursors

    def _prepare_frames(
        self,
        tokens: torch.Tensor | None,
        *args: torch.Tensor,
        **kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode the decoder frames and build the all-False target mask.

        The mask lets every frame see every other frame. It is built here,
        in one place, because ``embed`` and ``forward_with_intermediates``
        both need it and a second copy could drift from the first.
        """
        if tokens is None:
            tokens = torch.tensor([[]]).to(self.device)

        encoded = self.token_encoder(tokens)
        global_token = self.global_token_hook(tokens, *args, **kwargs)
        encoded = torch.cat([global_token[:, None, :], encoded], dim=1)
        encoded = self.positional_encoder(encoded)

        length = encoded.shape[1]
        tgt_mask = torch.zeros(
            (length, length), dtype=torch.bool, device=encoded.device
        )
        return encoded, tgt_mask

    def embed(
        self,
        tokens: torch.Tensor | None,
        *args: torch.Tensor,
        memory: torch.Tensor | None,
        memory_key_padding_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
        **kwargs: dict,
    ) -> torch.Tensor:
        """
        Embed the decoder frames with full, non-causal attention.

        Reimplements the superclass rather than delegating to it, so that
        no key padding mask reaches the layers unless a caller asks for
        one. The superclass infers padding as ``encoded.sum(axis=2) == 0``,
        which marks every de novo frame as padding, since all of them are
        fed token id 0 and that row embeds to zero. No frame there is
        padding, and nothing in the values can say so: a database search
        pads with token 0 as well. Only the caller knows which case it is.

        ``tgt_key_padding_mask`` marks padding in ``tokens``, and the
        precursor token's column is prepended here so callers need not.
        Leave it None to decode de novo; pass ``tokens == padding_idx``
        when the tokens are real sequences padded to a common length.
        """
        encoded, full_mask = self._prepare_frames(tokens, *args, **kwargs)
        if tgt_key_padding_mask is not None and self.branch_a:
            raise ValueError(
                "The chimeric slot branches decode de novo frames and "
                "cannot score padded sequences"
            )
        if tgt_key_padding_mask is not None:
            # Position 0 holds the precursor token, never padding.
            tgt_key_padding_mask = torch.cat(
                [
                    torch.zeros(
                        (tgt_key_padding_mask.shape[0], 1),
                        dtype=torch.bool,
                        device=tgt_key_padding_mask.device,
                    ),
                    tgt_key_padding_mask,
                ],
                dim=1,
            )

        encoded = self.transformer_decoder(
            tgt=encoded,
            memory=memory,
            tgt_mask=full_mask if tgt_mask is None else tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            memory_mask=memory_mask,
        )
        return self._run_branches(
            encoded, memory, memory_key_padding_mask, memory_mask
        )


class SpectrumEncoder(SpectrumTransformerEncoder):
    """
    A Transformer encoder for input mass spectra.

    Parameters
    ----------
    d_model : int, optional
        The latent dimensionality to represent peaks in the mass
        spectrum.
    n_head : int, optional
        The number of attention heads in each layer. ``d_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the
        Transformer layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    dropout : float, optional
        The dropout probability for all layers.
    peak_encoder : PeakEncoder or bool, optional
        The function to encode the (m/z, intensity) tuples of each mass
        spectrum. `True` uses the default sinusoidal encoding and `False`
        instead performs a 1 to `d_model` learned linear projection.
    """

    def __init__(
        self,
        d_model: int = 128,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        dropout: float = 0,
        peak_encoder: PeakEncoder | Callable | bool = True,
    ):
        """Initialize a SpectrumEncoder."""
        super().__init__(
            d_model, n_head, dim_feedforward, n_layers, dropout, peak_encoder
        )

        self.latent_spectrum = torch.nn.Parameter(torch.randn(1, 1, d_model))

    def global_token_hook(
        self,
        mz_array: torch.Tensor,
        intensity_array: torch.Tensor,
        *args: torch.Tensor,
        **kwargs: dict,
    ) -> torch.Tensor:
        """
        Override global_token_hook to include latent_spectrum parameter.

        Parameters
        ----------
        mz_array : torch.Tensor of shape (n_spectra, max_peaks)
            The zero-padded m/z dimension for a batch of mass spectra.
        intensity_array : torch.Tensor of shape (n_spectra, max_peaks)
            The zero-padded intensity dimension for a batch of mass
            spectra.
        *args : torch.Tensor
            Additional data passed with the batch.
        **kwargs : dict
            Additional data passed with the batch.

        Returns
        -------
        torch.Tensor of shape (batch_size, d_model)
            The precursor representations.

        """
        return self.latent_spectrum.squeeze(0).expand(mz_array.shape[0], -1)
