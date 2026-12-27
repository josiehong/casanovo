"""Parse the YAML configuration."""

import logging
import shutil
import warnings
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

import yaml

from . import utils

logger = logging.getLogger("casanovo")


# FIXME: This contains deprecated config options to be removed in the next
#  major version update.
_config_deprecated = dict(
    n_peaks="max_peaks",
    every_n_train_steps="val_check_interval",
    max_iters="cosine_schedule_period_iters",
    max_length="max_peptide_len",
    save_top_k=None,
    model_save_folder_path=None,
    reverse_peptides=None,
    train_label_smoothing=None,
    n_beams=None,
)

# Options added after existing config files were written. They default from
# the packaged config.yaml when a user config omits them, so adding an option
# does not invalidate every config in the wild (casanovo otherwise requires a
# user config to list every key).
_config_optional = frozenset(
    {
        "chain",
        "chain_second_weight",
        "charge_range",
        "chimera",
        "chimera_max_peak_iou",
        "decoder_frames",
        "isolation_window_offset",
        "isolation_window_width",
        "muon_lr",
        "muon_momentum",
        "resume_training",
        "inter_ctc_layers",
        "inter_ctc_weight",
    }
)


def _int_or_float(value: Union[int, float]) -> Union[int, float]:
    """Cast the validation interval to an int (steps) or float in [0, 1]."""
    if isinstance(value, bool):
        msg = (
            "val_check_interval must be a positive integer number of "
            "training steps or a float in [0, 1] giving a fraction of an "
            "epoch, not a bool"
        )
        logger.error(msg)
        raise TypeError(msg)
    if isinstance(value, int):
        if value < 1:
            msg = (
                "val_check_interval as a number of training steps must be "
                "a positive integer"
            )
            logger.error(msg)
            raise ValueError(msg)
        return value
    value = float(value)
    if not 0.0 <= value <= 1.0:
        msg = (
            "val_check_interval as a fraction of an epoch must be a float "
            "in [0, 1]"
        )
        logger.error(msg)
        raise ValueError(msg)
    return value


class Config:
    """
    The Casanovo configuration options.

    If a parameter is missing from a user's configuration file, the
    default value is assumed.

    Parameters
    ----------
    config_file : str, optional
        The provided user configuration file.

    Examples
    --------
    ```
    config = Config("casanovo.yaml")
    config.max_peaks    # the max_peaks parameter
    config["max_peaks"] # also the max_peaks parameter
    ```
    """

    _default_config = Path(__file__).parent / "config.yaml"
    _config_types = dict(
        precursor_mass_tol=float,
        isotope_error_range=lambda min_max: (int(min_max[0]), int(min_max[1])),
        charge_range=lambda min_max: (int(min_max[0]), int(min_max[1])),
        isolation_window_width=float,
        isolation_window_offset=float,
        min_peptide_len=int,
        max_peptide_len=int,
        decoder_frames=int,
        chimera=bool,
        chimera_max_peak_iou=float,
        chain=bool,
        chain_second_weight=float,
        predict_batch_size=int,
        top_match=int,
        accelerator=str,
        devices=int,
        enzyme=str,
        digestion=str,
        missed_cleavages=int,
        max_mods=int,
        allowed_fixed_mods=str,
        allowed_var_mods=str,
        random_seed=int,
        n_log=int,
        tb_summarywriter=bool,
        log_metrics=bool,
        log_every_n_steps=int,
        lance_dir=str,
        val_check_interval=_int_or_float,
        min_peaks=int,
        max_peaks=int,
        min_mz=float,
        max_mz=float,
        min_intensity=float,
        remove_precursor_tol=float,
        max_charge=int,
        dim_model=int,
        n_head=int,
        dim_feedforward=int,
        n_layers=int,
        dropout=float,
        dim_intensity=int,
        warmup_iters=int,
        cosine_schedule_period_iters=int,
        learning_rate=float,
        weight_decay=float,
        muon_lr=float,
        muon_momentum=float,
        inter_ctc_layers=list,
        inter_ctc_weight=float,
        train_batch_size=int,
        max_epochs=int,
        resume_training=bool,
        shuffle=bool,
        shuffle_buffer_size=int,
        num_sanity_val_steps=int,
        calculate_precision=bool,
        accumulate_grad_batches=int,
        gradient_clip_val=float,
        gradient_clip_algorithm=str,
        precision=str,
        replace_isoleucine_with_leucine=bool,
        replace_n_and_q_deamidated_with_d_and_e=bool,
        massivekb_tokenizer=bool,
        residues=dict,
        new_token_init=dict,
    )

    def __init__(self, config_file: Optional[str] = None):
        """Initialize a Config object."""
        self.file = str(config_file) if config_file is not None else "default"
        with self._default_config.open(encoding="utf-8") as f_in:
            self._params = yaml.safe_load(f_in)

        if config_file is None:
            self._user_config = {}
        else:
            with Path(config_file).open(encoding="utf-8") as f_in:
                self._user_config = yaml.safe_load(f_in)
                if self._user_config is None:
                    self._user_config = {}
                elif not isinstance(self._user_config, dict):
                    raise TypeError(
                        "Configuration file must define a mapping of options"
                    )
                # Remap deprecated config entries.
                for old, new in _config_deprecated.items():
                    if old in self._user_config:
                        if new is not None:
                            self._user_config[new] = self._user_config.pop(old)
                            warning_msg = (
                                f"Deprecated config option '{old}' "
                                f"remapped to '{new}'"
                            )
                        else:
                            del self._user_config[old]
                            warning_msg = (
                                f"Deprecated config option '{old}' "
                                "is no longer in use"
                            )

                        warnings.warn(warning_msg, DeprecationWarning)
                # Check for missing entries in config file.
                config_missing = (
                    self._params.keys()
                    - self._user_config.keys()
                    - _config_optional
                )
                if len(config_missing) > 0:
                    raise KeyError(
                        "Missing expected config option(s): "
                        f"{', '.join(config_missing)}"
                    )
                # Check for unrecognized config file entries.
                config_unknown = self._user_config.keys() - self._params.keys()
                if len(config_unknown) > 0:
                    raise KeyError(
                        "Unrecognized config option(s): "
                        f"{', '.join(config_unknown)}"
                    )
        # Validate.
        for key, val in self._config_types.items():
            self.validate_param(key, val)

        low, high = self._params["isotope_error_range"]
        if low > high:
            raise ValueError(
                f"isotope_error_range ({low}, {high}) must run from low to "
                "high"
            )
        weight = self._params["inter_ctc_weight"]
        if not 0.0 <= weight <= 1.0:
            raise ValueError(
                f"inter_ctc_weight ({weight}) must be between 0 and 1"
            )
        if self._params["decoder_frames"] < 1:
            raise ValueError(
                f"decoder_frames ({self._params['decoder_frames']}) must be "
                "positive"
            )
        # CTC needs a frame per residue, so the budget has to cover the
        # longest peptide considered. Repeats need one more each, which
        # only the data knows; training warns about those. Chimeric mode
        # splits the frames into two slots, so each peptide gets half.
        # Chain mode does not split them: it decodes one peptide per pass,
        # over all of the frames, so one peptide's worth is enough.
        if self._params["chimera"] and self._params["chain"]:
            raise ValueError(
                "chimera and chain are alternative ways to sequence two "
                "peptides from one spectrum -- two slots of one decoder "
                "pass, or two conditioned passes -- so enable at most one"
            )
        weight = self._params["chain_second_weight"]
        if weight < 0:
            raise ValueError(
                "chain_second_weight scales the conditioned pass's share of "
                f"the objective and cannot be negative, got {weight}"
            )
        if not self._params["chain"] and weight != 1.0:
            raise ValueError(
                "chain_second_weight only weighs the chain's conditioned "
                f"pass, but chain is false and the weight is {weight}; the "
                "control arm sets chain true and the weight to 0"
            )
        frames = self._params["decoder_frames"]
        needed = self._params["max_peptide_len"]
        if self._params["chimera"]:
            if frames % 2:
                raise ValueError(
                    f"decoder_frames ({frames}) must be even in chimeric "
                    "mode, which splits the frames into two equal slots"
                )
            needed *= 2
        if frames < needed:
            raise ValueError(
                f"decoder_frames ({frames}) is below {needed}; peptides of "
                f"max_peptide_len ({self._params['max_peptide_len']}) could "
                "not be decoded"
                + (" in both slots" if self._params["chimera"] else "")
            )

        self._params["n_workers"] = utils.n_workers()

    def __getitem__(self, param: str) -> Union[int, bool, str, Tuple, Dict]:
        """Retrieve a parameter."""
        return self._params[param]

    def __getattr__(self, param: str) -> Union[int, bool, str, Tuple, Dict]:
        """Retrieve a parameter."""
        return self._params[param]

    def validate_param(self, param: str, param_type: Callable) -> None:
        """
        Verify that a parameter is the correct type.

        Parameters
        ----------
        param : str
            The Casanovo parameter.
        param_type : Callable
            The expected callable type of the parameter.

        Raises
        ------
        TypeError
            If the parameter is not the correct type.
        """
        try:
            param_val = self._user_config.get(param, self._params[param])
            if param == "residues":
                residues = {
                    str(aa): float(mass) for aa, mass in param_val.items()
                }
                self._params["residues"] = residues
            elif param_val is not None:
                self._params[param] = param_type(param_val)
            else:
                # An option the user config leaves empty means "off", even
                # where the packaged default is set (e.g. chimera_max_peak_iou,
                # isolation_window_width); without this the default won.
                self._params[param] = None
        except (TypeError, ValueError) as err:
            logger.error(
                "Incorrect type for configuration value %s: %s", param, err
            )
            raise TypeError(
                f"Incorrect type for configuration value {param}: {err}"
            )

    def items(self) -> Tuple[str, ...]:
        """Return the parameters."""
        return self._params.items()

    @classmethod
    def copy_default(cls, output: str) -> None:
        """
        Copy the default YAML configuration.

        Parameters
        ----------
        output : str
            The output file.
        """
        shutil.copyfile(cls._default_config, output)
