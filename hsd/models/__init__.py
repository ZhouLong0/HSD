from .base import VisionLanguageModel
from .factory import (
    SUPPORTED_VLM_MODEL_NAMES,
    build_vision_language_model,
    is_llava_model_name,
    validate_vision_language_model_name,
)


def _missing_model_class(class_name, import_error):
    message = (
        f"Could not import {class_name}. Install its model-specific dependencies first. "
        f"Original import error: {import_error}"
    )

    class MissingModel:
        def __init__(self, *args, **kwargs):
            raise ImportError(message)

    MissingModel.__name__ = class_name
    return MissingModel


try:
    from .qwen3vl import Qwen3VL
except ImportError as exc:
    Qwen3VL = _missing_model_class("Qwen3VL", exc)

try:
    from .qwen2_5vl import Qwen2_5VL
except ImportError as exc:
    Qwen2_5VL = _missing_model_class("Qwen2_5VL", exc)

try:
    from .internvl import InternVL
except ImportError as exc:
    InternVL = _missing_model_class("InternVL", exc)

__all__ = [
    "VisionLanguageModel",
    "Qwen3VL",
    "Qwen2_5VL",
    "InternVL",
    "SUPPORTED_VLM_MODEL_NAMES",
    "build_vision_language_model",
    "is_llava_model_name",
    "validate_vision_language_model_name",
]
