"""Multi-turn VLM generation utilities extracted from 1_vlm_demo.py."""

import re
import torch
from typing import Dict, List, Optional, Tuple
from PIL import Image
from qwen_vl_utils import process_vision_info


def _build_initial_messages(image: Image.Image, prompt_text: str) -> list:
    """Build the initial user message with image and prompt."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]


def _add_turn(messages: list, assistant_text: str, user_text: str) -> list:
    """Append an assistant reply and a follow-up user question."""
    new_messages = messages.copy()
    new_messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
    new_messages.append({"role": "user", "content": [{"type": "text", "text": user_text}]})
    return new_messages


def _generate(model, processor, messages, temperature: float, max_new_tokens: int) -> Tuple[str, torch.Tensor, torch.Tensor]:
    """Run one generation turn and return (text, full_input_ids, generated_ids).

    Returns:
        text: Decoded output text.
        input_ids: The input_ids tensor (prompt).
        gen_ids: The generated token ids (completion only).
    """
    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text_prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    do_sample = temperature > 0
    generated_ids = model.generate(
        **inputs,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        max_new_tokens=max_new_tokens,
    )
    input_len = inputs["input_ids"].shape[1]
    gen_ids = generated_ids[:, input_len:]
    output_text = processor.batch_decode(
        gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return output_text, inputs["input_ids"], gen_ids


def generate_basic_info(
    model,
    processor,
    image: Image.Image,
    prompt_text: str,
    temperature: float = 0.7,
    max_new_tokens: int = 4096,
) -> str:
    """Generate the structured basic_info description for an image."""
    messages = _build_initial_messages(image, prompt_text)
    text, _, _ = _generate(model, processor, messages, temperature, max_new_tokens)
    return text


def count_parts(basic_info: str) -> int:
    """Count the number of parts (l_0, l_1, ...) mentioned in basic_info."""
    idx = 0
    while f"l_{idx}" in basic_info:
        idx += 1
    return idx


def generate_part_voxels(
    model,
    processor,
    messages_so_far: list,
    part_id: int,
    temperature: float = 0.7,
    max_new_tokens: int = 4096,
) -> str:
    """Generate voxel data for a single part given the conversation so far."""
    question = (
        f"Based on the structured description of l_{part_id}, generate its 3D voxel grid "
        f"in the following format (voxel grid=32, use numbers from 0 to 32767, "
        f"merge maximal consecutive runs: 199...216 -> 199-216): "
        f"184 198 199-216 230-237..."
    )
    # The caller should have already added the basic_info as assistant response
    messages = messages_so_far.copy()
    messages.append({"role": "user", "content": [{"type": "text", "text": question}]})
    text, _, _ = _generate(model, processor, messages, temperature, max_new_tokens)
    return text


def generate_full_completion(
    model,
    processor,
    image: Image.Image,
    prompt_text: str,
    temperature: float = 0.7,
    max_new_tokens: int = 4096,
    max_parts: int = 10,
) -> Dict:
    """Run the full multi-turn generation protocol.

    Returns:
        dict with keys:
            basic_info: str - the structured description
            part_voxels: dict[int, str] - voxel string per part
            num_parts: int
    """
    # Turn 1: Generate basic_info
    messages = _build_initial_messages(image, prompt_text)
    basic_info, _, _ = _generate(model, processor, messages, temperature, max_new_tokens)

    # Count parts
    num_parts = count_parts(basic_info)
    num_parts = min(num_parts, max_parts)

    # Build conversation with basic_info as assistant reply
    messages_with_basic = messages.copy()
    messages_with_basic.append(
        {"role": "assistant", "content": [{"type": "text", "text": basic_info}]}
    )

    # Turn 2..N: Generate voxels for each part
    part_voxels = {}
    current_messages = messages_with_basic
    for part_id in range(num_parts):
        question = (
            f"Based on the structured description of l_{part_id}, generate its 3D voxel grid "
            f"in the following format (voxel grid=32, use numbers from 0 to 32767, "
            f"merge maximal consecutive runs: 199...216 -> 199-216): "
            f"184 198 199-216 230-237..."
        )
        turn_messages = current_messages.copy()
        turn_messages.append({"role": "user", "content": [{"type": "text", "text": question}]})

        voxel_text, _, _ = _generate(model, processor, turn_messages, temperature, max_new_tokens)
        part_voxels[part_id] = voxel_text

        # Extend conversation for next part
        current_messages = turn_messages.copy()
        current_messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": voxel_text}]}
        )

    return {
        "basic_info": basic_info,
        "part_voxels": part_voxels,
        "num_parts": num_parts,
    }
