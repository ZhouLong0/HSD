import json
import os
from typing import Optional

from .base import VisionLanguageModel

QWEN3_MODEL_NAMES = (
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen3-VL-2B-Instruct",
)
QWEN2_5_MODEL_NAMES = (
    "Qwen/Qwen2.5-VL-3B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
)
INTERNVL_MODEL_NAMES = (
    "OpenGVLab/InternVL2_5-8B",
    "OpenGVLab/InternVL3-8B",
)
LLAVA_ONEVISION_REQUEST_NAME = "lmms-lab/llava-onevision-qwen2-7b-ov"
LLAVA_ONEVISION_TRANSFORMERS_NAME = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
LLAVA_ONEVISION_REMOTE_NAMES = (
    LLAVA_ONEVISION_REQUEST_NAME,
    LLAVA_ONEVISION_TRANSFORMERS_NAME,
)
SUPPORTED_VLM_MODEL_NAMES = (
    QWEN3_MODEL_NAMES
    + QWEN2_5_MODEL_NAMES
    + INTERNVL_MODEL_NAMES
)


def _expand_local_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def _existing_local_model_path(path: str) -> Optional[str]:
    expanded = _expand_local_path(path)
    if os.path.exists(expanded):
        return expanded
    return None


def _read_local_model_type(path: str) -> Optional[str]:
    config_path = os.path.join(path, "config.json")
    if not os.path.exists(config_path):
        return None
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, ValueError, TypeError):
        return None
    model_type = payload.get("model_type")
    if model_type is None:
        return None
    return str(model_type).strip().lower()


def _detect_model_family(model_name: str) -> Optional[str]:
    if model_name in QWEN3_MODEL_NAMES:
        return "qwen3"
    if model_name in QWEN2_5_MODEL_NAMES:
        return "qwen2_5"
    if model_name in INTERNVL_MODEL_NAMES:
        return "internvl"
    if model_name in LLAVA_ONEVISION_REMOTE_NAMES:
        return "llava_onevision"

    local_path = _existing_local_model_path(model_name)
    if local_path is not None:
        model_type = _read_local_model_type(local_path)
        if model_type == "llava_onevision":
            return "llava_onevision"
        if model_type in {"internvl_chat", "internvl", "internvlchatmodel"}:
            return "internvl"
        if model_type in {"qwen2_5_vl"}:
            return "qwen2_5"
        if model_type in {"qwen3_vl"}:
            return "qwen3"

        basename = os.path.basename(local_path).lower()
        if "internvl" in basename:
            return "internvl"
        if "llava" in basename and "onevision" in basename:
            return "llava_onevision"
        if "qwen2.5" in basename or "qwen2_5" in basename:
            return "qwen2_5"
        if "qwen3" in basename:
            return "qwen3"

    return None


def validate_vision_language_model_name(model_name: str) -> str:
    family = _detect_model_family(model_name)
    if family is not None:
        return family

    supported = ", ".join(SUPPORTED_VLM_MODEL_NAMES)
    raise ValueError(
        f"Unsupported vision-language model '{model_name}'. Supported remote names: {supported}. "
        "You can also pass a local checkpoint directory whose config resolves to "
        "Qwen3-VL, Qwen2.5-VL, InternVL, or LLaVA-OneVision."
    )


def is_llava_model_name(model_name: str) -> bool:
    return validate_vision_language_model_name(model_name) == "llava_onevision"


def build_vision_language_model(model_name: str) -> VisionLanguageModel:
    family = validate_vision_language_model_name(model_name)

    if family == "qwen3":
        from .qwen3vl import Qwen3VL

        return Qwen3VL(model_name=model_name)
    if family == "qwen2_5":
        from .qwen2_5vl import Qwen2_5VL

        return Qwen2_5VL(model_name=model_name)
    if family == "internvl":
        from .internvl import InternVL

        return InternVL(model_name=model_name)

    raise ValueError(
        f"Unsupported model family '{family}' for model '{model_name}'."
    )
