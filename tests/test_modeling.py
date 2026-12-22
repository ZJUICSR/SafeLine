"""CPU tests for family detection and modeling package structure."""
import pytest

from safeline.modeling import FAMILIES, get_family, resolve_base_dir


def test_family_registry_covers_required_families():
    """Verify every required model family is registered with a matching wrapper class."""
    expected = {"qwen3_5", "qwen4_moe", "gemma4", "gemma4_unified", "muse_glimmer"}
    assert expected <= set(FAMILIES)
    for key, cls in FAMILIES.items():
        assert cls.family == key
        assert key in cls.model_types


@pytest.mark.parametrize("path", [
    "/hub/models/Qwen/Qwen3.5-4B",
    "/hub/models/Qwen/Qwen3.8-27B",
    "/hub/models/Qwen/Qwen4-35B-A3B",
    "/hub/models/google/gemma-4-E2B-it",
    "/hub/models/google/gemma-4-12B-it",
    "/hub/models/google/gemma-4-26B-A4B-it",
    "/hub/models/meta/Muse-Glimmer-1.5-30B",
])
def test_family_detection_on_local_models(path):
    """Verify family detection resolves each local model directory to a supported wrapper."""
    if not __import__("os").path.isdir(path):
        pytest.skip("local model not available")
    fam = get_family(path)
    assert fam.family in FAMILIES
    assert fam.placeholder and fam.base
    assert __import__("os").path.exists(__import__("os").path.join(fam.base, "config.json"))


def test_modeling_package_is_split_into_focused_modules():
    """Verify the modeling package is modular and family classes inherit from the shared base."""
    import safeline.modeling as modeling
    from safeline.modeling.base import SafelineFamily
    from safeline.modeling.encoder_mixin import MultimodalEncodingMixin
    from safeline.modeling.fsdp_mixin import FSDPShardingMixin
    from safeline.modeling.protocol import DecisionHead
    from safeline.modeling.weight_mixin import WeightLoadingMixin

    assert issubclass(SafelineFamily, MultimodalEncodingMixin)
    assert issubclass(SafelineFamily, FSDPShardingMixin)
    assert issubclass(SafelineFamily, WeightLoadingMixin)
    for cls in modeling.FAMILIES.values():
        assert issubclass(cls, SafelineFamily)
    assert modeling.DecisionHead is DecisionHead
    assert modeling.get_family is not None
