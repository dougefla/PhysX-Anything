import os
os.environ['ATTN_BACKEND'] = 'flash-attn'   # Can be 'flash-attn' or 'xformers', default is 'flash-attn'
os.environ['SPCONV_ALGO'] = 'native'        # Can be 'native' or 'auto', default is 'auto'.
                                            # 'auto' is faster but will do benchmarking at the beginning.
                                            # Recommended to set to 'native' if run only once.

import argparse
import imageio
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils
import ipdb
import numpy as np
import torch
import trimesh
import sys
# Add parent directory to path to access original modules
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from profiling_experiment.profiling import get_profiler

parser = argparse.ArgumentParser()
parser.add_argument("--demo_path", type=str, default='./demo', help='Input image directory')
parser.add_argument("--vlm_output_path", type=str, default='./test_demo', help='VLM output directory (from step 1)')
parser.add_argument("--ckpt", type=str, default='./pretrain/decoder', help='Decoder checkpoint path')
parser.add_argument("--profile_output", type=str, default='./profiling_results.json', help='Path to save profiling results')
args = parser.parse_args()

profiler = get_profiler()
profiler.start_step("2_decoder")

# Load a pipeline from a model folder or a Hugging Face model hub.
with profiler.profile_substep("pipeline_loading"):
    pipeline = TrellisImageTo3DPipeline.from_pretrained(args.ckpt)
    pipeline.cuda()

basepath=args.demo_path
filepath=args.vlm_output_path
namelist=os.listdir(basepath)


for idx, name in enumerate(namelist):
    image = Image.open(os.path.join(basepath,name))
    qwenpath=os.path.join(filepath,name[:-4])

    if os.path.exists(os.path.join(qwenpath,'allind.npy')):
        with profiler.profile_substep(f"image_{idx}_{name}_preprocessing"):
            newcoords=np.load(os.path.join(qwenpath,'allind.npy'))

            size=32
            resolution=64

            newcoords=newcoords+32-(size)//2

            ss = torch.zeros(1, resolution, resolution, resolution, dtype=torch.long)
            ss[:, newcoords[:, 0], newcoords[:, 1], newcoords[:, 2]] = 1
            ss=ss.cuda().float().unsqueeze(0)

        with profiler.profile_substep(f"image_{idx}_{name}_decoder_inference"):
            outputs = pipeline.run_control(ss,image,seed=1,)

        with profiler.profile_substep(f"image_{idx}_{name}_postprocessing"):
            glb = postprocessing_utils.to_glb(
                outputs['gaussian'][0],
                outputs['mesh'][0],
                simplify=0.5,          # Ratio of triangles to remove in the simplification process
                texture_size=1024,      # Size of the texture used for the GLB
            )




            glb.export(os.path.join(qwenpath,'sample.glb'))

profiler.end_step()
profiler.print_summary()
profiler.save(args.profile_output)
