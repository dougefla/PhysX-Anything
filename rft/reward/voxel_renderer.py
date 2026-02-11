import numpy as np
from PIL import Image
from typing import List
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class VoxelRenderer:
    """Renders voxel coordinates as multi-view images using matplotlib 3D scatter."""

    # Cardinal viewpoints: (elevation, azimuth)
    VIEWPOINTS = [
        (20, 45),    # front-right
        (20, 135),   # back-right
        (20, 225),   # back-left
        (20, 315),   # front-left
        (90, 0),     # top-down
        (0, 0),      # front
    ]

    def render_multiview(
        self,
        voxel_coords: np.ndarray,
        num_views: int = 4,
        resolution: int = 256,
    ) -> List[Image.Image]:
        """Render voxel point cloud from multiple viewpoints.

        Args:
            voxel_coords: (N, 3) array of integer voxel coordinates.
            num_views: Number of views to render.
            resolution: Output image resolution (square).

        Returns:
            List of PIL Images, one per view.
        """
        if voxel_coords.ndim != 2 or voxel_coords.shape[1] != 3:
            raise ValueError("voxel_coords must be (N, 3)")

        views = self.VIEWPOINTS[:num_views]
        images = []

        dpi = 100
        figsize = resolution / dpi

        for elev, azim in views:
            fig = plt.figure(figsize=(figsize, figsize), dpi=dpi)
            ax = fig.add_subplot(111, projection="3d")

            ax.scatter(
                voxel_coords[:, 0],
                voxel_coords[:, 1],
                voxel_coords[:, 2],
                c="steelblue",
                s=2,
                alpha=0.8,
                depthshade=True,
            )

            ax.view_init(elev=elev, azim=azim)
            ax.set_xlim(0, 32)
            ax.set_ylim(0, 32)
            ax.set_zlim(0, 32)
            ax.set_axis_off()
            ax.set_box_aspect([1, 1, 1])

            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            buf.seek(0)
            img = Image.open(buf).convert("RGB").resize((resolution, resolution), Image.LANCZOS)
            images.append(img)

        return images
