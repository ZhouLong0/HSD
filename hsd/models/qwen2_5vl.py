from qwen_vl_utils import process_vision_info
from .base import VisionLanguageModel
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
import torch
import warnings
import math

class Qwen2_5VL(VisionLanguageModel):
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "cuda",
        torch_dtype="auto",
    ):
        # Qwen2.5-VL uses a specific model class in newer transformers
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map="auto",
        )
        self.device = device
        self.max_pixels_limit = self._get_max_pixels_limit()

    def _get_max_pixels_limit(self):
        image_processor = getattr(self.processor, "image_processor", None)
        if image_processor is None:
            return None

        limit = getattr(image_processor, "max_pixels", None)
        if isinstance(limit, (int, float)):
            return int(limit)

        return None

    def _build_generation_kwargs(self, max_new_tokens: int, do_sample: bool):
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        # Avoid HF warnings about sampling-only flags when running greedy decoding.
        if not do_sample:
            generation_kwargs["temperature"] = 1.0
        return generation_kwargs

    def _build_messages(self, video, prompt, **video_kwargs):
        """
        Builds the message list. Qwen2.5-VL supports passing 
        FPS and pixel constraints directly in the content dict.
        """
        return [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video, **video_kwargs},
                    {"type": "text", "text": prompt},
                ]
            }
        ]

    def _prepare_inputs(
        self,
        video,
        prompt,
        max_pixels=360 * 420,
        min_pixels=None,
        max_frames=None,
        sample_fps=1.0,
    ):
        safe_max_pixels = int(max_pixels)
        if self.max_pixels_limit is not None and safe_max_pixels > self.max_pixels_limit:
            safe_max_pixels = int(self.max_pixels_limit)

        message_video_kwargs = {
            "max_pixels": safe_max_pixels,
            "fps": sample_fps,
        }
        if min_pixels is not None:
            message_video_kwargs["min_pixels"] = min(int(min_pixels), safe_max_pixels)
        if max_frames is not None:
            message_video_kwargs["max_frames"] = int(max_frames)

        messages = self._build_messages(
            video,
            prompt,
            **message_video_kwargs,
        )

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # process_vision_info handles the extraction and resizing logic
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages, 
            return_video_kwargs=True
        )

        processor_kwargs = dict(video_kwargs)
        # Qwen2.5-VL consumes FPS to align temporal tokens to absolute time.
        processor_kwargs["fps"] = sample_fps

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **processor_kwargs,
        ).to(self.device)

        return inputs
    
    def infer(
        self,
        video,
        prompt,
        max_new_tokens=2048,
        sample_fps=1.0,
        do_sample=False,
    ):
        inputs = self._prepare_inputs(video, prompt, sample_fps=sample_fps)
        generation_kwargs = self._build_generation_kwargs(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
        )
        output_ids = self.model.generate(
            **inputs,
            **generation_kwargs,
        )

        # Trim the input tokens from the output
        generated_ids = [
            out[len(inp):]
            for inp, out in zip(inputs.input_ids, output_ids)
        ]

        return self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

    def infer_text(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        do_sample: bool = False,
    ) -> str:
        messages = [{
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=[text],
            return_tensors="pt"
        ).to(self.device)

        generation_kwargs = self._build_generation_kwargs(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
        )
        output_ids = self.model.generate(
            **inputs,
            **generation_kwargs,
        )

        generated_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, output_ids)]
        return self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0].strip()

    def get_next_token_probs_text(
        self,
        prompt: str,
        candidate_strings: list,
    ):
        """
        Calculates next-token probabilities for text-only prompts.
        """
        messages = [{
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.processor(
            text=[text],
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            next_token_logits = outputs.logits[:, -1, :]
            next_token_probs = torch.softmax(next_token_logits, dim=-1)

        candidate_probs = {}
        tokenizer = self.processor.tokenizer

        for cand in candidate_strings:
            cand_str = str(cand)
            cand_ids = tokenizer.encode(cand_str, add_special_tokens=False)

            if not cand_ids:
                candidate_probs[cand_str] = 0.0
                warnings.warn(
                    f"\nCandidate string '{cand_str}' tokenizes to an empty sequence. "
                    "Probability set to 0.0.\n"
                )
                continue

            if len(cand_ids) > 1:
                token_strs = tokenizer.convert_ids_to_tokens(cand_ids)
                warnings.warn(
                    f"\nCandidate string '{cand_str}' tokenizes to {len(cand_ids)} tokens: {token_strs} (IDs: {cand_ids}).\n"
                    f"Probability will ONLY be calculated for the first token '{token_strs[0]}'. "
                    "This may result in inaccurate classification."
                )

            target_token_id = cand_ids[0]
            candidate_probs[cand_str] = next_token_probs[0, target_token_id].item()

        return candidate_probs

    def get_candidate_sequence_probs_text(
        self,
        prompt: str,
        candidate_strings: list,
    ):
        """
        Calculates full sequence probabilities for text-only candidates:
        P(candidate | prompt) = product_t P(token_t | prompt + token_<t).
        """
        messages = [{
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        base_inputs = self.processor(
            text=[text],
            return_tensors="pt",
        ).to(self.device)

        base_input_ids = base_inputs.input_ids
        base_attention_mask = base_inputs.get("attention_mask")
        if base_attention_mask is None:
            base_attention_mask = torch.ones_like(base_input_ids)

        candidate_probs = {}
        tokenizer = self.processor.tokenizer

        with torch.no_grad():
            for cand in candidate_strings:
                cand_str = str(cand)
                cand_ids = tokenizer.encode(cand_str, add_special_tokens=False)

                if not cand_ids:
                    candidate_probs[cand_str] = 0.0
                    warnings.warn(
                        f"\nCandidate string '{cand_str}' tokenizes to an empty sequence. "
                        "Probability set to 0.0.\n"
                    )
                    continue

                cand_ids_tensor = base_input_ids.new_tensor([cand_ids])
                cand_attn = base_attention_mask.new_ones((1, len(cand_ids)))

                input_ids = torch.cat([base_input_ids, cand_ids_tensor], dim=1)
                attention_mask = torch.cat([base_attention_mask, cand_attn], dim=1)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                logits = outputs.logits

                base_last_pos = base_input_ids.shape[1] - 1
                log_prob = 0.0
                for j, token_id in enumerate(cand_ids):
                    pred_pos = base_last_pos + j
                    token_log_probs = torch.log_softmax(logits[0, pred_pos, :], dim=-1)
                    log_prob += float(token_log_probs[int(token_id)].item())

                candidate_probs[cand_str] = float(math.exp(log_prob))

        return candidate_probs

    def get_candidate_sequence_probs(
        self,
        video,
        prompt,
        candidate_strings: list,
        sample_fps=1.0,
    ):
        """
        Calculates full sequence probabilities for video-conditioned candidates:
        P(candidate | video, prompt) = product_t P(token_t | video, prompt + token_<t).
        """

        base_inputs = self._prepare_inputs(video, prompt, sample_fps=sample_fps)

        base_input_ids = base_inputs.input_ids
        base_attention_mask = base_inputs.get("attention_mask")
        if base_attention_mask is None:
            base_attention_mask = torch.ones_like(base_input_ids)

        static_inputs = {
            key: value
            for key, value in base_inputs.items()
            if key not in {"input_ids", "attention_mask"}
        }

        candidate_probs = {}
        tokenizer = self.processor.tokenizer

        with torch.no_grad():
            for cand in candidate_strings:
                cand_str = str(cand)
                cand_ids = tokenizer.encode(cand_str, add_special_tokens=False)

                if not cand_ids:
                    candidate_probs[cand_str] = 0.0
                    warnings.warn(
                        f"\nCandidate string '{cand_str}' tokenizes to an empty sequence. "
                        "Probability set to 0.0.\n"
                    )
                    continue

                cand_ids_tensor = base_input_ids.new_tensor([cand_ids])
                cand_attn = base_attention_mask.new_ones((1, len(cand_ids)))

                input_ids = torch.cat([base_input_ids, cand_ids_tensor], dim=1)
                attention_mask = torch.cat([base_attention_mask, cand_attn], dim=1)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **static_inputs,
                )
                logits = outputs.logits

                base_last_pos = base_input_ids.shape[1] - 1
                log_prob = 0.0
                for j, token_id in enumerate(cand_ids):
                    pred_pos = base_last_pos + j
                    token_log_probs = torch.log_softmax(logits[0, pred_pos, :], dim=-1)
                    log_prob += float(token_log_probs[int(token_id)].item())

                candidate_probs[cand_str] = float(math.exp(log_prob))

        return candidate_probs
    
    def get_next_token_probs(
        self,
        video,
        prompt,
        candidate_strings: list,
        sample_fps=1.0,
    ):
        if self.uses_exact_candidate_sequence_probs(candidate_strings):
            return self.get_candidate_sequence_probs(
                video,
                prompt,
                candidate_strings,
                sample_fps=sample_fps,
            )

        inputs = self._prepare_inputs(video, prompt, sample_fps=sample_fps)

        with torch.no_grad():
            outputs = self.model(**inputs)
            # Logits for the last generated position
            next_token_logits = outputs.logits[:, -1, :]
            next_token_probs = torch.softmax(next_token_logits, dim=-1)

        candidate_probs = {}
        tokenizer = self.processor.tokenizer

        for cand in candidate_strings:
            cand_ids = tokenizer.encode(cand, add_special_tokens=False)
            
            if not cand_ids:
                candidate_probs[cand] = 0.0
                continue
            
            if len(cand_ids) > 1:
                token_strs = tokenizer.convert_ids_to_tokens(cand_ids)
                warnings.warn(f"String '{cand}' is multiple tokens: {token_strs}. Only first token prob returned.")

            target_token_id = cand_ids[0]
            candidate_probs[cand] = next_token_probs[0, target_token_id].item()

        return candidate_probs

    def uses_exact_candidate_sequence_probs(
        self,
        candidate_strings: list,
    ) -> bool:
        tokenizer = self.processor.tokenizer
        return any(
            len(tokenizer.encode(str(cand), add_special_tokens=False)) > 1
            for cand in candidate_strings
        )

    def get_most_probable_next_token_text(
        self,
        video,
        prompt,
        sample_fps=1.0,
    ) -> str:
        inputs = self._prepare_inputs(video, prompt, sample_fps=sample_fps)

        with torch.no_grad():
            outputs = self.model(**inputs)
            next_token_logits = outputs.logits[:, -1, :]

        token_id = int(torch.argmax(next_token_logits[0]).item())
        return self.processor.tokenizer.decode([token_id], skip_special_tokens=False)
