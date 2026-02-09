import numpy as np
import imageio
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Configuration
DATA_NAME = "mydata"
INPUT_DIR = f"/Users/fulian/workspace/pybullet/{DATA_NAME}_force_comparison"
OUTPUT_DIR = f"/Users/fulian/workspace/pybullet/{DATA_NAME}_force_grid"
VIDEO_FPS = 30

# Grid layout (rows x cols)
GRID_COLS = 3
GRID_ROWS = 2

# Label settings
LABEL_HEIGHT = 30
LABEL_BG_COLOR = (40, 40, 40)
LABEL_TEXT_COLOR = (255, 255, 255)


def add_label_to_frame(frame, label_text):
    """Add a label bar at the top of the frame."""
    h, w = frame.shape[:2]

    # Create new frame with label space
    new_frame = np.zeros((h + LABEL_HEIGHT, w, 3), dtype=np.uint8)
    new_frame[:LABEL_HEIGHT, :] = LABEL_BG_COLOR
    new_frame[LABEL_HEIGHT:, :] = frame

    # Convert to PIL to add text
    img = Image.fromarray(new_frame)
    draw = ImageDraw.Draw(img)

    # Try to use a default font, fall back to default if not available
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    except:
        font = ImageFont.load_default()

    # Center the text
    bbox = draw.textbbox((0, 0), label_text, font=font)
    text_w = bbox[2] - bbox[0]
    text_x = (w - text_w) // 2
    text_y = (LABEL_HEIGHT - (bbox[3] - bbox[1])) // 2

    draw.text((text_x, text_y), label_text, fill=LABEL_TEXT_COLOR, font=font)

    return np.array(img)


def read_video_frames(video_path):
    """Read all frames from a video file."""
    reader = imageio.get_reader(video_path)
    frames = [frame for frame in reader]
    reader.close()
    return frames


def create_grid_frame(frames_dict, force_levels, frame_idx):
    """Create a single grid frame from multiple video frames."""
    # Get frame size from first video
    first_force = force_levels[0]
    if frame_idx >= len(frames_dict[first_force]):
        frame_idx = len(frames_dict[first_force]) - 1

    sample_frame = frames_dict[first_force][0]
    h, w = sample_frame.shape[:2]

    # Add label to each frame
    labeled_frames = []
    for force in force_levels:
        if frame_idx < len(frames_dict[force]):
            frame = frames_dict[force][frame_idx]
        else:
            frame = frames_dict[force][-1]  # Use last frame if video is shorter

        labeled_frame = add_label_to_frame(frame, f"Force: {force}")
        labeled_frames.append(labeled_frame)

    # Pad with black frames if not enough videos
    labeled_h, labeled_w = labeled_frames[0].shape[:2]
    while len(labeled_frames) < GRID_ROWS * GRID_COLS:
        black_frame = np.zeros((labeled_h, labeled_w, 3), dtype=np.uint8)
        labeled_frames.append(black_frame)

    # Arrange in grid
    rows = []
    for row_idx in range(GRID_ROWS):
        row_frames = labeled_frames[row_idx * GRID_COLS:(row_idx + 1) * GRID_COLS]
        row = np.concatenate(row_frames, axis=1)
        rows.append(row)

    grid_frame = np.concatenate(rows, axis=0)
    return grid_frame


def merge_model_videos(model_dir, output_path):
    """Merge all force videos for a model into a grid video."""
    # Find all force videos
    video_files = sorted(Path(model_dir).glob("force_*.mp4"))

    if not video_files:
        print(f"  No videos found in {model_dir}")
        return False

    # Extract force levels and sort numerically
    force_videos = []
    for vf in video_files:
        force_str = vf.stem.replace("force_", "")
        try:
            force = float(force_str)
            force_videos.append((force, str(vf)))
        except ValueError:
            continue

    force_videos.sort(key=lambda x: x[0])
    force_levels = [fv[0] for fv in force_videos]

    print(f"  Found {len(force_levels)} force levels: {force_levels}")

    # Read all videos
    frames_dict = {}
    min_frames = float('inf')
    for force, video_path in force_videos:
        print(f"    Reading force={force}...")
        frames = read_video_frames(video_path)
        frames_dict[force] = frames
        min_frames = min(min_frames, len(frames))

    # Create grid frames
    print(f"  Creating grid video ({min_frames} frames)...")
    grid_frames = []
    for frame_idx in range(min_frames):
        grid_frame = create_grid_frame(frames_dict, force_levels, frame_idx)
        grid_frames.append(grid_frame)

    # Save video
    imageio.mimsave(output_path, grid_frames, fps=VIDEO_FPS)
    print(f"  Saved: {output_path}")
    return True


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Find all model directories
    model_dirs = sorted([d for d in Path(INPUT_DIR).iterdir() if d.is_dir()])

    if not model_dirs:
        print(f"No model directories found in {INPUT_DIR}")
        return

    print(f"Found {len(model_dirs)} models to merge\n")

    # Sort by numeric model ID
    def sort_key(d):
        try:
            return int(d.name.replace("model_", ""))
        except ValueError:
            return d.name

    model_dirs = sorted(model_dirs, key=sort_key)

    success_count = 0
    for i, model_dir in enumerate(model_dirs):
        model_name = model_dir.name
        output_path = os.path.join(OUTPUT_DIR, f"{model_name}_grid.mp4")

        print(f"[{i+1}/{len(model_dirs)}] Merging {model_name}...")
        if merge_model_videos(str(model_dir), output_path):
            success_count += 1

    print(f"\nDone! Merged {success_count}/{len(model_dirs)} models")
    print(f"Grid videos saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
