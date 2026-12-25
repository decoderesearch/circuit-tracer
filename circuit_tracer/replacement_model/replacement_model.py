"""
Unified ReplacementModel interface that supports both nnsight and transformerlens backends.
"""

from typing import Literal
import torch

from circuit_tracer.transcoder import TranscoderSet
from circuit_tracer.transcoder.cross_layer_transcoder import CrossLayerTranscoder
from circuit_tracer.utils import get_default_device
from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

Backend = Literal["nnsight", "transformerlens"]


def _zero_special_and_pad_positions(
    activations: torch.Tensor,
    zero_positions: slice,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero special-token positions (shifted past leading padding) and pad positions.

    Works for both unbatched ``(pos, d_transcoder)`` and batched
    ``(batch, pos, d_transcoder)`` activation tensors without indexing the batch axis.
    """
    if activations.ndim < 2:
        raise ValueError(
            f"Expected activations with at least 2 dimensions, got shape {tuple(activations.shape)}"
        )

    if attention_mask is None:
        if activations.ndim == 2:
            activations[zero_positions, :] = 0
        else:
            activations[:, zero_positions, :] = 0
        return activations

    mask = attention_mask.to(device=activations.device, dtype=torch.bool)
    if activations.ndim == 2:
        if mask.ndim == 2 and mask.shape[0] == 1:
            mask = mask.squeeze(0)
        if mask.ndim != 1 or mask.shape[0] != activations.shape[0]:
            raise ValueError(
                f"attention_mask shape {tuple(attention_mask.shape)} does not match "
                f"activations shape {tuple(activations.shape)}"
            )
    else:
        if mask.ndim == 1 and activations.shape[0] == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != activations.shape[:2]:
            raise ValueError(
                f"attention_mask shape {tuple(attention_mask.shape)} does not match "
                f"activations batch/pos shape {tuple(activations.shape[:2])}"
            )

    valid_pos = mask.to(dtype=torch.long).cumsum(dim=-1) - 1
    start = 0 if zero_positions.start is None else zero_positions.start
    stop = zero_positions.stop
    step = 1 if zero_positions.step is None else zero_positions.step
    if start < 0 or (stop is not None and stop < 0) or step <= 0:
        raise ValueError(
            f"Unsupported zero_positions slice for masked activations: {zero_positions}"
        )

    special_mask = mask & (valid_pos >= start)
    if stop is not None:
        special_mask = special_mask & (valid_pos < stop)
    if step != 1:
        special_mask = special_mask & (((valid_pos - start) % step) == 0)

    to_zero = (~mask) | special_mask
    return activations.masked_fill(to_zero.unsqueeze(-1), 0)


class ReplacementModel:
    """
    Unified ReplacementModel interface that supports both nnsight and transformerlens backends.

    This class acts as a factory that creates the appropriate backend-specific ReplacementModel
    based on the backend parameter.
    """

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        transcoder_set: str,
        backend: Backend = "transformerlens",
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        lazy_encoder: bool = False,
        lazy_decoder: bool = True,
        **kwargs,
    ):
        """Create a ReplacementModel from model name and transcoder config.

        Args:
            model_name (str): The name of the pretrained transformer model
            transcoder_set (str): Either a predefined transcoder set name, or a config file
            backend (Backend): Which backend to use - "nnsight" or "transformerlens"
            device (Optional[torch.device]): Device to load the model on
            dtype (Optional[torch.dtype]): Data type for the model
            lazy_encoder (bool): Whether to lazily load encoder weights (default: False)
            lazy_decoder (bool): Whether to lazily load decoder weights (default: True)
            **kwargs: Additional arguments passed to the backend-specific implementation

        Returns:
            ReplacementModel: The loaded ReplacementModel using the specified backend
        """
        if device is None:
            device = get_default_device()

        transcoders, _ = load_transcoder_from_hub(  # type:ignore
            transcoder_set,
            device=device,
            dtype=dtype,
            lazy_encoder=lazy_encoder,
            lazy_decoder=lazy_decoder,
        )

        return cls.from_pretrained_and_transcoders(
            model_name=model_name,
            transcoders=transcoders,
            backend=backend,
            device=device,
            dtype=dtype,
            **kwargs,
        )

    @classmethod
    def from_pretrained_and_transcoders(
        cls,
        model_name: str,
        transcoders: TranscoderSet | CrossLayerTranscoder,
        backend: Backend = "transformerlens",
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        **kwargs,
    ):
        """Create a ReplacementModel from model name and transcoder objects.

        Args:
            model_name (str): The name of the pretrained transformer model
            transcoders (Union[TranscoderSet, CrossLayerTranscoder]): The transcoder set or
                cross-layer transcoder
            backend (Backend): Which backend to use - "nnsight" or "transformerlens"
            device (Optional[torch.device]): Device to load the model on
            dtype (Optional[torch.dtype]): Data type for the model
            **kwargs: Additional arguments passed to the backend-specific implementation

        Returns:
            ReplacementModel: The loaded ReplacementModel using the specified backend
        """
        if device is None:
            device = get_default_device()

        if backend == "nnsight":
            # Import backend-specific implementations
            from .replacement_model_nnsight import NNSightReplacementModel

            return NNSightReplacementModel.from_pretrained_and_transcoders(
                model_name=model_name,
                transcoders=transcoders,
                device=device,
                dtype=dtype,
                **kwargs,
            )
        elif backend == "transformerlens":
            from .replacement_model_transformerlens import (
                TransformerLensReplacementModel,
            )

            return TransformerLensReplacementModel.from_pretrained_and_transcoders(
                model_name=model_name,
                transcoders=transcoders,
                device=device,
                dtype=dtype,
                **kwargs,
            )
        else:
            raise ValueError(f"Unknown backend: {backend}. Must be 'nnsight' or 'transformerlens'")

    @classmethod
    def from_config(
        cls,
        config,
        transcoders: TranscoderSet | CrossLayerTranscoder,
        backend: Backend = "transformerlens",
        **kwargs,
    ):
        """Create a ReplacementModel from a config and transcoder objects.

        Args:
            config: Model configuration (AutoConfig for nnsight, HookedTransformerConfig
                for transformerlens)
            transcoders (Union[TranscoderSet, CrossLayerTranscoder]): The transcoder set or
                cross-layer transcoder
            backend (Backend): Which backend to use - "nnsight" or "transformerlens"
            **kwargs: Additional arguments passed to the backend-specific implementation

        Returns:
            ReplacementModel: The loaded ReplacementModel using the specified backend
        """
        if backend == "nnsight":
            from .replacement_model_nnsight import NNSightReplacementModel

            return NNSightReplacementModel.from_config(
                config=config,
                transcoders=transcoders,
                **kwargs,
            )
        elif backend == "transformerlens":
            from .replacement_model_transformerlens import (
                TransformerLensReplacementModel,
            )

            return TransformerLensReplacementModel.from_config(
                config=config,
                transcoders=transcoders,
                **kwargs,
            )
        else:
            raise ValueError(f"Unknown backend: {backend}. Must be 'nnsight' or 'transformerlens'")
