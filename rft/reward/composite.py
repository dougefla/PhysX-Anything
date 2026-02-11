import numpy as np
from PIL import Image
from typing import List, Optional

from rft.reward.rule_based import FormatReward, VoxelValidityReward
from rft.reward.voxel_renderer import VoxelRenderer
from rft.reward.vjepa2 import VJepa2Reward
from rft.utils.voxel_ops import dash_str_to_ints, voxel_decode


class CompositeReward:
    """Weighted reward orchestrator that gates V-JEPA2 behind rule-based checks."""

    def __init__(
        self,
        format_weight: float = 0.5,
        voxel_weight: float = 0.5,
        vjepa2_weight: float = 1.0,
        vjepa2_model_name: str = "facebook/vjepa2",
        render_resolution: int = 256,
        num_render_views: int = 4,
        device: str = None,
    ):
        self.format_weight = format_weight
        self.voxel_weight = voxel_weight
        self.vjepa2_weight = vjepa2_weight
        self.num_render_views = num_render_views
        self.render_resolution = render_resolution

        self.format_reward = FormatReward()
        self.voxel_reward = VoxelValidityReward()
        self.renderer = VoxelRenderer()
        self.vjepa2_reward = VJepa2Reward(model_name=vjepa2_model_name, device=device)

    def compute(
        self,
        input_image: Image.Image,
        basic_info_text: str,
        voxel_texts_per_part: List[str],
    ) -> float:
        """Compute weighted composite reward.

        Gates V-JEPA2 scoring behind rule-based validity to avoid wasting GPU
        on clearly invalid outputs.

        Args:
            input_image: The original input image.
            basic_info_text: The generated basic_info structured text.
            voxel_texts_per_part: List of voxel strings, one per part.

        Returns:
            Weighted reward score as float.
        """
        # Rule-based scores
        format_score = self.format_reward.compute(basic_info_text)
        voxel_score = self.voxel_reward.compute(voxel_texts_per_part)

        # Gate: only compute expensive V-JEPA2 if rule-based checks pass
        semantic_score = 0.0
        if format_score > 0.5 and voxel_score > 0.5:
            all_coords = self._collect_voxel_coords(voxel_texts_per_part)
            if all_coords is not None and len(all_coords) > 0:
                try:
                    rendered_views = self.renderer.render_multiview(
                        all_coords,
                        num_views=self.num_render_views,
                        resolution=self.render_resolution,
                    )
                    semantic_score = self.vjepa2_reward.compute(input_image, rendered_views)
                except Exception:
                    semantic_score = 0.0

        total = (
            self.format_weight * format_score
            + self.voxel_weight * voxel_score
            + self.vjepa2_weight * semantic_score
        )
        # Normalize by total weight
        weight_sum = self.format_weight + self.voxel_weight + self.vjepa2_weight
        return total / weight_sum if weight_sum > 0 else 0.0

    def _collect_voxel_coords(self, voxel_texts: List[str]) -> Optional[np.ndarray]:
        """Parse all part voxel strings and merge into a single (N, 3) coordinate array."""
        all_coords = []
        for vt in voxel_texts:
            try:
                indices = dash_str_to_ints(vt)
                if len(indices) > 0:
                    coords = voxel_decode(indices)
                    all_coords.append(coords)
            except Exception:
                continue
        if all_coords:
            return np.concatenate(all_coords, axis=0)
        return None
