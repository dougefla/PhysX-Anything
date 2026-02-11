import re
import numpy as np
from rft.utils.voxel_ops import dash_str_to_ints, voxel_decode


class FormatReward:
    """Validates the basic_info text for structural correctness."""

    VALID_GROUP_TYPES = {"A", "B", "C", "D", "CB", "E"}

    def compute(self, basic_info_text: str) -> float:
        if not basic_info_text or not basic_info_text.strip():
            return 0.0

        score = 0.0
        checks = 5  # total number of format checks

        # Check 1: Has Name field
        if re.search(r"^Name:", basic_info_text, re.MULTILINE):
            score += 1.0

        # Check 2: Has Category field
        if re.search(r"^Category:", basic_info_text, re.MULTILINE):
            score += 1.0

        # Check 3: Has Dimension field
        if re.search(r"^Dimension:", basic_info_text, re.MULTILINE):
            score += 1.0

        # Check 4: Has Parts section with valid l_ids
        parts_match = re.findall(r"^l_(\d+):", basic_info_text, re.MULTILINE)
        if parts_match:
            score += 1.0

        # Check 5: Has Group_info with valid types
        group_matches = re.findall(r"Type:\s*(\w+)", basic_info_text)
        if group_matches:
            valid_types = sum(1 for t in group_matches if t in self.VALID_GROUP_TYPES)
            if valid_types == len(group_matches) and len(group_matches) > 0:
                score += 1.0
            else:
                score += valid_types / max(len(group_matches), 1)

        return score / checks


class VoxelValidityReward:
    """Validates per-part voxel strings for correctness."""

    def compute(self, voxel_texts: list) -> float:
        if not voxel_texts:
            return 0.0

        part_scores = []
        for voxel_text in voxel_texts:
            part_scores.append(self._score_part(voxel_text))

        return sum(part_scores) / len(part_scores)

    def _score_part(self, voxel_text: str) -> float:
        if not voxel_text or not voxel_text.strip():
            return 0.0

        score = 0.0
        checks = 3

        # Check 1: Parseable as dash-separated integers
        try:
            indices = dash_str_to_ints(voxel_text)
            score += 1.0
        except Exception:
            return 0.0

        # Check 2: Non-empty and indices in valid range [0, 32768)
        if len(indices) > 0 and (indices >= 0).all() and (indices < 32768).all():
            score += 1.0

        # Check 3: Decoded xyz coordinates within [0, 32)
        try:
            coords = voxel_decode(indices)
            if len(coords) > 0 and (coords >= 0).all() and (coords < 32).all():
                score += 1.0
        except Exception:
            pass

        return score / checks
