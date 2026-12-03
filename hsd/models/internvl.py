# The image preprocessing (build_transform, find_closest_aspect_ratio, dynamic_preprocess) follows
# InternVL's reference code (https://github.com/OpenGVLab/InternVL, MIT License, Copyright (c) 2023
# OpenGVLab). See THIRD_PARTY_NOTICES.md.

import math
import os
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from PIL import Image

from .base import VisionLanguageModel


INTERNVL2_5_8B_NAME = "OpenGVLab/InternVL2_5-8B"
INTERNVL3_8B_NAME = "OpenGVLab/InternVL3-8B"
INTERNVL_REMOTE_NAMES = (
    INTERNVL2_5_8B_NAME,
    INTERNVL3_8B_NAME,
)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"


@dataclass
class _ConversationTemplate:
    system_template: str
    system_message: str
    roles: Tuple[str, str]
    sep: str
    messages: List[List[str]] = field(default_factory=list)

    def append_message(self, role: str, message: str):
        self.messages.append([role, message])

    def get_prompt(self) -> str:
        system_prompt = self.system_template.format(system_message=self.system_message)
        prompt = system_prompt + self.sep
        for role, message in self.messages:
            if message:
                prompt += role + message + self.sep
            else:
                prompt += role
        return prompt


def _get_conv_template(name: str) -> _ConversationTemplate:
    templates: Dict[str, _ConversationTemplate] = {
        "Hermes-2": _ConversationTemplate(
            system_template="<|im_start|>system\n{system_message}",
            system_message="你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。",
            roles=("<|im_start|>user\n", "<|im_start|>assistant\n"),
            sep="<|im_end|>",
        ),
        "internlm2-chat": _ConversationTemplate(
            system_template="<|im_start|>system\n{system_message}",
            system_message="你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。",
            roles=("<|im_start|>user\n", "<|im_start|>assistant\n"),
            sep="<|im_end|>",
        ),
        "phi3-chat": _ConversationTemplate(
            system_template="<|system|>\n{system_message}",
            system_message="你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。",
            roles=("<|user|>\n", "<|assistant|>\n"),
            sep="<|end|>",
        ),
        "internvl2_5": _ConversationTemplate(
            system_template="<|im_start|>system\n{system_message}",
            system_message="你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。",
            roles=("<|im_start|>user\n", "<|im_start|>assistant\n"),
            sep="<|im_end|>\n",
        ),
    }
    normalized = str(name).strip()
    if normalized not in templates:
        raise ValueError(f"Unsupported InternVL conversation template: {normalized}")
    return templates[normalized]


class InternVL(VisionLanguageModel):
    """InternVL wrapper adapted from the vendored BaGLM implementation."""

    def __init__(
        self,
        model_name: str = INTERNVL2_5_8B_NAME,
        device: str = "cuda",
        torch_dtype: str = "bfloat16",
        trust_remote_code: bool = True,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.requested_model_name = str(model_name)
        self.model_name = self._resolve_model_name(self.requested_model_name)
        self.device = device
        self.trust_remote_code = bool(trust_remote_code)
        resolved_dtype = self._resolve_torch_dtype(torch, torch_dtype)
        if resolved_dtype in (None, "auto"):
            resolved_dtype = torch.bfloat16

        pretrained_kwargs = self._build_pretrained_kwargs()
        self.model = AutoModel.from_pretrained(
            self.model_name,
            dtype=resolved_dtype,
            low_cpu_mem_usage=True,
            use_flash_attn=True,
            trust_remote_code=self.trust_remote_code,
            device_map="auto",
            **pretrained_kwargs,
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
            use_fast=False,
            **pretrained_kwargs,
        )

        self._ensure_generate_support(self.model)
        self._ensure_generate_support(getattr(self.model, "language_model", None))

        self.processor = None
        self.device = next(self.model.parameters()).device

    @staticmethod
    def _resolve_torch_dtype(torch_module: Any, torch_dtype: Any) -> Any:
        if torch_dtype in (None, "auto"):
            return torch_dtype
        if not isinstance(torch_dtype, str):
            return torch_dtype
        try:
            return getattr(torch_module, torch_dtype)
        except AttributeError as exc:
            raise ValueError(f"Unsupported torch dtype: {torch_dtype}") from exc

    @staticmethod
    def _resolve_model_name(model_name: str) -> str:
        expanded = os.path.expanduser(model_name)
        if os.path.exists(expanded):
            return expanded
        if model_name in INTERNVL_REMOTE_NAMES:
            return model_name
        raise ValueError(
            f"Unsupported InternVL checkpoint '{model_name}'. Supported remote names: "
            f"{', '.join(INTERNVL_REMOTE_NAMES)} or a local compatible checkpoint path."
        )

    @staticmethod
    def _build_pretrained_kwargs() -> Dict[str, Any]:
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            return {"local_files_only": True}
        return {}

    @staticmethod
    def _ensure_generate_support(module: Any) -> None:
        if module is None or not hasattr(module, "prepare_inputs_for_generation"):
            return

        from transformers import GenerationConfig
        from transformers.generation.utils import GenerationMixin

        cls = module.__class__
        for name, value in GenerationMixin.__dict__.items():
            if name.startswith("__") or hasattr(cls, name):
                continue
            setattr(cls, name, value)

        if not getattr(cls, "_boundary_detection_prepare_inputs_patch", False):
            original_prepare_inputs = cls.prepare_inputs_for_generation

            def patched_prepare_inputs_for_generation(
                self,
                input_ids,
                past_key_values=None,
                attention_mask=None,
                inputs_embeds=None,
                **kwargs,
            ):
                if not InternVL._has_usable_past_key_values(past_key_values):
                    past_key_values = None
                return original_prepare_inputs(
                    self,
                    input_ids,
                    past_key_values=past_key_values,
                    attention_mask=attention_mask,
                    inputs_embeds=inputs_embeds,
                    **kwargs,
                )

            cls.prepare_inputs_for_generation = patched_prepare_inputs_for_generation
            cls._boundary_detection_prepare_inputs_patch = True

        if getattr(module, "generation_config", None) is None and getattr(module, "config", None) is not None:
            module.generation_config = GenerationConfig.from_model_config(module.config)

    @staticmethod
    def _has_usable_past_key_values(past_key_values: Any) -> bool:
        if past_key_values is None:
            return False
        try:
            first_layer = past_key_values[0]
        except (IndexError, KeyError, TypeError):
            return False
        if first_layer is None:
            return False
        if isinstance(first_layer, (list, tuple)):
            if not first_layer:
                return False
            first_state = first_layer[0]
        else:
            first_state = first_layer
        return first_state is not None and hasattr(first_state, "shape")

    def _autocast_context(self):
        import torch

        if "cuda" in str(self.device):
            return torch.amp.autocast(device_type="cuda", dtype=self.model.dtype)
        return nullcontext()

    def build_transform(self, input_size: int = 448):
        import torch
        import torchvision.transforms.functional as F

        def transform(tensor_img):
            if tensor_img.shape[0] != 3:
                tensor_img = tensor_img[[0, 0, 0], :, :]

            tensor_img = F.resize(
                tensor_img,
                [input_size, input_size],
                interpolation=F.InterpolationMode.BICUBIC,
            )
            tensor_img = tensor_img.float() / 255.0
            mean = torch.tensor(IMAGENET_MEAN, device=tensor_img.device).view(-1, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=tensor_img.device).view(-1, 1, 1)
            return (tensor_img - mean) / std

        return transform

    def find_closest_aspect_ratio(self, aspect_ratio, target_ratios, width, height, image_size):
        best_ratio_diff = float("inf")
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff:
                if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                    best_ratio = ratio
        return best_ratio

    def dynamic_preprocess(
        self,
        image,
        min_num: int = 1,
        max_num: int = 12,
        image_size: int = 448,
        use_thumbnail: bool = True,
    ):
        import torchvision.transforms.functional as F

        _, orig_height, orig_width = image.shape
        aspect_ratio = orig_width / orig_height
        target_ratios = {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if i * j <= max_num and i * j >= min_num
        }
        target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

        target_aspect_ratio = self.find_closest_aspect_ratio(
            aspect_ratio, target_ratios, orig_width, orig_height, image_size
        )
        target_width = image_size * target_aspect_ratio[0]
        target_height = image_size * target_aspect_ratio[1]
        blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

        resized_img = F.resize(
            image,
            [target_height, target_width],
            interpolation=F.InterpolationMode.BICUBIC,
        )

        processed_images = []
        for i in range(blocks):
            x = (i % (target_width // image_size)) * image_size
            y = (i // (target_width // image_size)) * image_size
            split_img = F.crop(resized_img, top=y, left=x, height=image_size, width=image_size)
            processed_images.append(split_img)

        if use_thumbnail and len(processed_images) != 1:
            thumbnail_img = F.resize(
                image,
                [image_size, image_size],
                interpolation=F.InterpolationMode.BICUBIC,
            )
            processed_images.append(thumbnail_img)

        return processed_images

    def _normalize_frames(self, video: Sequence[Any]) -> List[Image.Image]:
        if isinstance(video, (str, bytes, os.PathLike)):
            raise TypeError(
                "InternVL chunk inference expects a sequence of sampled PIL frames, not a raw video path."
            )

        frames: List[Image.Image] = []
        for frame in video:
            if not isinstance(frame, Image.Image):
                raise TypeError(
                    "InternVL received a non-PIL frame inside the chunk. "
                    f"Got type: {type(frame).__name__}"
                )
            frames.append(frame.convert("RGB"))

        if not frames:
            raise ValueError("InternVL received an empty frame chunk.")
        return frames

    def _prepare_visual_inputs(
        self,
        video: Sequence[Any],
        input_size: int = 448,
        max_num: int = 1,
        use_thumbnail: bool = True,
    ):
        import torch
        import torchvision.transforms.functional as F

        frames = self._normalize_frames(video)
        transform = self.build_transform(input_size=input_size)
        pixel_values_list = []
        num_patches_list = []

        for frame in frames:
            tensor_img = F.pil_to_tensor(frame)
            tiled_images = self.dynamic_preprocess(
                tensor_img,
                image_size=input_size,
                max_num=max_num,
                use_thumbnail=use_thumbnail,
            )
            pixel_values = torch.stack([transform(tile) for tile in tiled_images])
            num_patches_list.append(int(pixel_values.shape[0]))
            pixel_values_list.append(pixel_values)

        pixel_values = torch.cat(pixel_values_list).to(device=self.device, dtype=self.model.dtype)
        return pixel_values, num_patches_list

    def _build_prompt(self, prompt: str, num_patches_list: List[int]) -> Tuple[str, int, str]:
        template_name = getattr(self.model, "template", "internvl2_5")
        template = _get_conv_template(template_name)
        template.system_message = getattr(self.model, "system_message", template.system_message)

        video_prefix = "".join(f"Frame{i+1}: <image>\n" for i in range(len(num_patches_list)))
        template.append_message(template.roles[0], video_prefix + prompt)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()

        img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.model.img_context_token_id = img_context_token_id

        for patch_count in num_patches_list:
            image_tokens = (
                IMG_START_TOKEN
                + IMG_CONTEXT_TOKEN * self.model.num_image_token * patch_count
                + IMG_END_TOKEN
            )
            query = query.replace("<image>", image_tokens, 1)

        template_sep = template.sep.strip()
        eos_token_id = self.tokenizer.convert_tokens_to_ids(template_sep)
        return query, eos_token_id, template_sep

    def _prepare_inputs(self, video, prompt: str, **_: Any):
        import torch

        pixel_values, num_patches_list = self._prepare_visual_inputs(video)
        query, eos_token_id, template_sep = self._build_prompt(prompt, num_patches_list)
        self.tokenizer.padding_side = "left"
        model_inputs = self.tokenizer(query, return_tensors="pt")
        return {
            "pixel_values": pixel_values,
            "input_ids": model_inputs["input_ids"].to(self.device),
            "attention_mask": model_inputs["attention_mask"].to(self.device),
            "image_flags": torch.ones(
                (pixel_values.shape[0], 1),
                dtype=torch.long,
                device=pixel_values.device,
            ),
            "eos_token_id": eos_token_id,
            "template_sep": template_sep,
        }

    def infer(
        self,
        video,
        prompt: str,
        max_new_tokens: int = 2048,
        do_sample: bool = False,
        **kwargs: Any,
    ) -> str:
        prepared = self._prepare_inputs(video, prompt, **kwargs)
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "eos_token_id": prepared["eos_token_id"],
        }

        with self._autocast_context():
            generated = self.model.generate(
                pixel_values=prepared["pixel_values"],
                input_ids=prepared["input_ids"],
                attention_mask=prepared["attention_mask"],
                **generation_kwargs,
            )

        generated_sequences = generated.sequences if hasattr(generated, "sequences") else generated
        response = self.tokenizer.batch_decode(
            generated_sequences,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return response.split(prepared["template_sep"])[0].strip()

    def infer_text(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        **kwargs: Any,
    ) -> str:
        raise NotImplementedError(
            "InternVL text-only inference is out of scope in this repo pass. "
            "Use a Qwen model for bsurprise/text-only paths."
        )

    def _candidate_probs_from_logits(
        self,
        next_token_probs,
        candidate_strings: Iterable[str],
    ) -> Dict[str, float]:
        candidate_probs: Dict[str, float] = {}
        for cand in candidate_strings:
            cand_str = str(cand)
            cand_ids = self.tokenizer.encode(cand_str, add_special_tokens=False)

            if not cand_ids:
                candidate_probs[cand_str] = 0.0
                warnings.warn(
                    f"\nCandidate string '{cand_str}' tokenizes to an empty sequence. "
                    "Probability set to 0.0.\n"
                )
                continue

            if len(cand_ids) > 1:
                token_strs = self.tokenizer.convert_ids_to_tokens(cand_ids)
                warnings.warn(
                    f"\nCandidate string '{cand_str}' tokenizes to {len(cand_ids)} tokens: "
                    f"{token_strs} (IDs: {cand_ids}).\n"
                    "Probability will ONLY be calculated for the first token. "
                    "Use get_candidate_sequence_probs for exact multi-token scoring."
                )

            candidate_probs[cand_str] = float(next_token_probs[0, int(cand_ids[0])].item())
        return candidate_probs

    def get_next_token_probs(
        self,
        video,
        prompt: str,
        candidate_strings: list,
        **kwargs: Any,
    ):
        import torch

        if self.uses_exact_candidate_sequence_probs(candidate_strings):
            return self.get_candidate_sequence_probs(
                video,
                prompt,
                candidate_strings,
                **kwargs,
            )

        prepared = self._prepare_inputs(video, prompt, **kwargs)
        with torch.no_grad():
            with self._autocast_context():
                outputs = self.model(
                    pixel_values=prepared["pixel_values"],
                    input_ids=prepared["input_ids"],
                    attention_mask=prepared["attention_mask"],
                    image_flags=prepared["image_flags"],
                    use_cache=False,
                )
            next_token_logits = outputs.logits[:, -1, :]
            next_token_probs = torch.softmax(next_token_logits, dim=-1)
        return self._candidate_probs_from_logits(next_token_probs, candidate_strings)

    def uses_exact_candidate_sequence_probs(
        self,
        candidate_strings: list,
    ) -> bool:
        if self.requested_model_name != INTERNVL2_5_8B_NAME:
            return False
        return any(
            len(self.tokenizer.encode(str(cand), add_special_tokens=False)) > 1
            for cand in candidate_strings
        )

    def get_most_probable_next_token_text(
        self,
        video,
        prompt: str,
        **kwargs: Any,
    ) -> str:
        import torch

        prepared = self._prepare_inputs(video, prompt, **kwargs)
        with torch.no_grad():
            with self._autocast_context():
                outputs = self.model(
                    pixel_values=prepared["pixel_values"],
                    input_ids=prepared["input_ids"],
                    attention_mask=prepared["attention_mask"],
                    image_flags=prepared["image_flags"],
                    use_cache=False,
                )
            next_token_logits = outputs.logits[:, -1, :]

        token_id = int(torch.argmax(next_token_logits[0]).item())
        return self.tokenizer.decode([token_id], skip_special_tokens=False)

    def get_top_next_token_candidates(
        self,
        video,
        prompt: str,
        k: int = 10,
        **kwargs: Any,
    ):
        import torch

        prepared = self._prepare_inputs(video, prompt, **kwargs)
        with torch.no_grad():
            with self._autocast_context():
                outputs = self.model(
                    pixel_values=prepared["pixel_values"],
                    input_ids=prepared["input_ids"],
                    attention_mask=prepared["attention_mask"],
                    image_flags=prepared["image_flags"],
                    use_cache=False,
                )
            next_token_logits = outputs.logits[:, -1, :]
            next_token_probs = torch.softmax(next_token_logits, dim=-1)[0]
            top_probs, top_ids = torch.topk(next_token_probs, k=min(k, next_token_probs.shape[-1]))

        candidates = []
        for prob, token_id in zip(top_probs.tolist(), top_ids.tolist()):
            token_text = self.tokenizer.decode([int(token_id)], skip_special_tokens=False)
            token_piece = self.tokenizer.convert_ids_to_tokens([int(token_id)])[0]
            candidates.append(
                {
                    "token_id": int(token_id),
                    "token": token_text,
                    "token_piece": token_piece,
                    "prob": float(prob),
                }
            )
        return candidates

    def get_candidate_sequence_probs(
        self,
        video,
        prompt: str,
        candidate_strings: list,
        **kwargs: Any,
    ):
        import torch

        prepared = self._prepare_inputs(video, prompt, **kwargs)
        base_input_ids = prepared["input_ids"]
        base_attention_mask = prepared["attention_mask"]
        pixel_values = prepared["pixel_values"]
        candidate_probs: Dict[str, float] = {}

        with torch.no_grad():
            for cand in candidate_strings:
                cand_str = str(cand)
                cand_ids = self.tokenizer.encode(cand_str, add_special_tokens=False)

                if not cand_ids:
                    candidate_probs[cand_str] = 0.0
                    warnings.warn(
                        f"\nCandidate string '{cand_str}' tokenizes to an empty sequence. "
                        "Probability set to 0.0.\n"
                    )
                    continue

                cand_tensor = base_input_ids.new_tensor([cand_ids])
                cand_mask = base_attention_mask.new_ones((1, len(cand_ids)))
                input_ids = torch.cat([base_input_ids, cand_tensor], dim=1)
                attention_mask = torch.cat([base_attention_mask, cand_mask], dim=1)

                with self._autocast_context():
                    outputs = self.model(
                        pixel_values=pixel_values,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        image_flags=prepared["image_flags"],
                        use_cache=False,
                    )

                logits = outputs.logits
                base_last_pos = base_input_ids.shape[1] - 1
                log_prob = 0.0
                for offset, token_id in enumerate(cand_ids):
                    pred_pos = base_last_pos + offset
                    token_log_probs = torch.log_softmax(logits[0, pred_pos, :], dim=-1)
                    log_prob += float(token_log_probs[int(token_id)].item())

                candidate_probs[cand_str] = float(math.exp(log_prob))

        return candidate_probs
