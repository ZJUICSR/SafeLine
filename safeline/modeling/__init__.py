# -*- coding: utf-8 -*-
"""Multi-family multimodal model wrappers and checkpoint utilities for safeline.

The package splits the implementation into focused modules:

* :mod:`safeline.modeling.protocol`  - verbalizer protocol and decision head
* :mod:`safeline.modeling.encoder_mixin` - multimodal encoding and collation
* :mod:`safeline.modeling.fsdp_mixin` - FSDP2 sharding and buffer reconstruction
* :mod:`safeline.modeling.weight_mixin` - streaming safetensors weight loading
* :mod:`safeline.modeling.base` - :class:`SafelineFamily` base class
* :mod:`safeline.modeling.families` - concrete family wrappers and registry
* :mod:`safeline.modeling.checkpoint` - sharded body loader and save helpers
"""
import os

# Optional environment flag disabling transformers hub kernels in offline runs.
os.environ.setdefault("USE_HUB_KERNELS", "0")

from safeline.modeling.base import SafelineFamily
from safeline.modeling.checkpoint import (
    dist_world,
    load_full_checkpoint_into_sharded,
    load_inference_head,
    load_inference_model,
    load_lora_adapter,
    load_sharded_body,
    save_checkpoint,
)
from safeline.modeling.families import (
    FAMILIES,
    Gemma4Family,
    Gemma4UnifiedFamily,
    MuseFamily,
    Qwen3_5Family,
    Qwen4Family,
    get_family,
)
from safeline.modeling.protocol import (
    DecisionHead,
    check_verbalizers,
    choice_labels,
    last_hidden,
    resolve_verbalizer_ids,
)
from safeline.modeling.utils import resolve_base_dir

# 32 option labels: A..Z, AA..AF.
from safeline.data import CHOICE_LABELS

MAX_CHOICE_LABELS = CHOICE_LABELS
LABELS = MAX_CHOICE_LABELS[:32]

__all__ = [
    "DecisionHead", "SafelineFamily",
    "Qwen3_5Family", "Qwen4Family", "Gemma4Family", "Gemma4UnifiedFamily", "MuseFamily",
    "FAMILIES", "get_family", "resolve_base_dir",
    "resolve_verbalizer_ids", "check_verbalizers", "choice_labels", "last_hidden",
    "load_sharded_body", "load_lora_adapter", "load_full_checkpoint_into_sharded",
    "save_checkpoint", "dist_world", "load_inference_model", "load_inference_head",
]
