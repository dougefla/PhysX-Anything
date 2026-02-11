import torch
import torch.nn.functional as F
from PIL import Image
from typing import List


class VJepa2Reward:
    """V-JEPA2 frozen feature extractor for semantic similarity scoring."""

    def __init__(self, model_name: str = "facebook/vjepa2", device: str = None):
        from transformers import AutoModel, AutoVideoProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.model = self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.processor = AutoVideoProcessor.from_pretrained(model_name, trust_remote_code=True)

    @torch.no_grad()
    def encode_image(self, pil_image: Image.Image) -> torch.Tensor:
        """Encode a single PIL image to a feature vector.

        Returns:
            (embed_dim,) tensor
        """
        inputs = self.processor(images=[pil_image], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model.get_vision_features(**inputs)
        # Mean pool over patch tokens -> (embed_dim,)
        features = outputs.last_hidden_state.mean(dim=1).squeeze(0)
        return F.normalize(features, dim=-1)

    @torch.no_grad()
    def encode_views(self, pil_images: List[Image.Image]) -> torch.Tensor:
        """Encode multiple views (as video frames) to a feature vector.

        Returns:
            (embed_dim,) tensor
        """
        inputs = self.processor(videos=[pil_images], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model.get_vision_features(**inputs)
        features = outputs.last_hidden_state.mean(dim=1).squeeze(0)
        return F.normalize(features, dim=-1)

    def compute(self, input_image: Image.Image, rendered_views: List[Image.Image]) -> float:
        """Compute cosine similarity between input image and rendered views.

        Returns:
            float in [0, 1]
        """
        ref_feat = self.encode_image(input_image)
        view_feat = self.encode_views(rendered_views)
        similarity = F.cosine_similarity(ref_feat.unsqueeze(0), view_feat.unsqueeze(0)).item()
        return max(0.0, min(1.0, similarity))
