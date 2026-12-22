# -*- coding: utf-8 -*-
"""Base family wrapper composing the encoder, FSDP and weight-loading mixins."""
import json
import os

import torch

from safeline.data import IMAGE_TOKENS
from safeline.modeling.encoder_mixin import MultimodalEncodingMixin
from safeline.modeling.fsdp_mixin import FSDPShardingMixin
from safeline.modeling.utils import resolve_base_dir
from safeline.modeling.weight_mixin import WeightLoadingMixin


class SafelineFamily(MultimodalEncodingMixin, FSDPShardingMixin, WeightLoadingMixin):
    """Common interface and shared helpers for every supported model family.

    Subclasses override only the family-specific hooks (processor construction,
    image kwargs/collation, model pruning and logit transform).
    """

    model_types = ()
    family = ""
    placeholder = ""

    def __init__(self, base):
        """Resolve ``base`` and load the HF config used to identify the model family."""
        self.base = resolve_base_dir(base)
        from transformers import AutoConfig

        self.config = AutoConfig.from_pretrained(self.base)
        self.family = self.model_type
        self.placeholder = IMAGE_TOKENS[self.family]

    @property
    def model_type(self):
        """Return the Hugging Face ``model_type`` string of the loaded configuration."""
        return self.config.model_type

    def load_full_model(self, dtype=torch.bfloat16):
        """Load the full multimodal CausalLM on CPU (used on rank 0 as weight source)."""
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(self.base, dtype=dtype, use_kernels=False)

    def prune_body(self, body):
        """Remove modality towers unused by the training data to save memory."""
        return body

    def build_meta_body(self, dtype=torch.float32):
        """Build the body model on the meta device (no storage allocated)."""
        from transformers import AutoModelForImageTextToText

        with torch.device("meta"):
            full = AutoModelForImageTextToText.from_config(self.config, dtype=dtype)
        body = full.model
        body = self.prune_body(body)
        return body

    @staticmethod
    def hidden_size(body):
        """Return the text hidden size of ``body`` (multimodal configs nest ``text_config``)."""
        text_cfg = getattr(body.config, "text_config", body.config)
        return int(text_cfg.hidden_size)

    # -------------------------------------------------------------- saving
    def save_metadata(self, path, extra):
        """Write ``safeline_meta.json`` with family/stage metadata into ``path``."""
        with open(os.path.join(path, "safeline_meta.json"), "w") as f:
            json.dump(extra, f, indent=1)
