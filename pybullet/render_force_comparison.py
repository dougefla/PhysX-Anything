import pybullet as p
import pybullet_data
import numpy as np
import imageio
import math
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Configuration
DATA_NAME = "mydata"
TEST_DEMO_DIR = f"/Users/fulian/workspace/pybullet/{DATA_NAME}"
OUTPUT_DIR = f"/Users/fulian/workspace/pybullet/{DATA_NAME}_force_comparison"
VIDEO_FPS = 30
VIDEO_DURATION = 3  # seconds per joint animation cycle
IMAGE_WIDTH = 400
IMAGE_HEIGHT = 400

# Different force levels to compare
FORCE_LEVELS = [0.01, 0.05, 10, 50, 100, 500]

# Grid layout (rows x cols)
GRID_COLS = 3
GRID_ROWS = 2

# Label settings
LABEL_HEIGHT = 30
LABEL_BG_COLOR = (40, 40, 40)
LABEL_TEXT_COLOR = (255, 255, 255)

# Physics settings
SIMULATION_FREQ = 240  # Hz (steps per second)

# Camera settings
CAM_DISTANCE = 2
CAM_YAW = 45
CAM_PITCH = -30


def get_model_bounds(robot_id):
    """Calculate bounding box of the model to auto-adjust camera."""
    aabb_min = np.array([float('inf')] * 3)
    aabb_max = np.array([float('-inf')] * 3)

    aabb = p.getAABB(robot_id, -1)
    aabb_min = np.minimum(aabb_min, aabb[0])
    aabb_max = np.maximum(aabb_max, aabb[1])

    for i in range(p.getNumJoints(robot_id)):
        aabb = p.getAABB(robot_id, i)
        aabb_min = np.minimum(aabb_min, aabb[0])
        aabb_max = np.maximum(aabb_max, aabb[1])

    center = (aabb_min + aabb_max) / 2
    size = np.linalg.norm(aabb_max - aabb_min)
    return center, size


def capture_frame(width, height, cam_distance, cam_yaw, cam_pitch, cam_target):
    """Capture a single frame from the simulation."""
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=cam_target,
        distance=cam_distance,
        yaw=cam_yaw,
        pitch=cam_pitch,
        roll=0,
        upAxisIndex=2
    )

    projection_matrix = p.computeProjectionMatrixFOV(
        fov=60,
        aspect=width / height,
        nearVal=0.01,
        farVal=100
    )

    _, _, rgb, _, _ = p.getCameraImage(
        width=width,
        height=height,
        viewMatrix=view_matrix,
        projectionMatrix=projection_matrix,
        renderer=p.ER_TINY_RENDERER
    )

    rgb_array = np.array(rgb, dtype=np.uint8).reshape(height, width, 4)
    return rgb_array[:, :, :3]


def get_movable_joints(robot_id):
    """Get list of movable joints with their info."""
    movable_joints = []
    num_joints = p.getNumJoints(robot_id)

    for i in range(num_joints):
        joint_info = p.getJointInfo(robot_id, i)
        joint_type = joint_info[2]
        if joint_type != p.JOINT_FIXED:
            joint_name = joint_info[1].decode('utf-8')
            lower_limit = joint_info[8]
            upper_limit = joint_info[9]
            if lower_limit >= upper_limit:
                lower_limit = -math.pi / 2
                upper_limit = math.pi / 2
            movable_joints.append({
                'index': i,
                'name': joint_name,
                'lower': lower_limit,
                'upper': upper_limit
            })

    return movable_joints


def run_physics_steps(steps_per_frame):
    """Run multiple physics steps between frames."""
    for _ in range(steps_per_frame):
        p.stepSimulation()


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

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    except:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), label_text, font=font)
    text_w = bbox[2] - bbox[0]
    text_x = (w - text_w) // 2
    text_y = (LABEL_HEIGHT - (bbox[3] - bbox[1])) // 2

    draw.text((text_x, text_y), label_text, fill=LABEL_TEXT_COLOR, font=font)

    return np.array(img)


def create_grid_frame(frames_by_force, force_levels, frame_idx):
    """Create a single grid frame from multiple video frames."""
    labeled_frames = []
    for force in force_levels:
        if frame_idx < len(frames_by_force[force]):
            frame = frames_by_force[force][frame_idx]
        else:
            frame = frames_by_force[force][-1]

        labeled_frame = add_label_to_frame(frame, f"Force: {force}")
        labeled_frames.append(labeled_frame)

    # Pad with black frames if needed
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

    return np.concatenate(rows, axis=0)


def render_frames_with_force(urdf_path, motor_force):
    """Render frames for a single model with specified motor force. Returns list of frames."""
    physics_client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / SIMULATION_FREQ)

    steps_per_frame = SIMULATION_FREQ // VIDEO_FPS

    try:
        robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=True)

        center, size = get_model_bounds(robot_id)
        cam_target = center.tolist()

        movable_joints = get_movable_joints(robot_id)

        # Disable default velocity motors
        for joint in movable_joints:
            p.setJointMotorControl2(
                robot_id, joint['index'],
                p.VELOCITY_CONTROL,
                force=0
            )

        frames = []
        frames_per_direction = int(VIDEO_FPS * VIDEO_DURATION / 2)

        if not movable_joints:
            return None

        # Animate each joint using STEP RESPONSE (fixed target, let physics do the work)
        for joint in movable_joints:
            # Reset joint to lower limit with zero velocity
            p.resetJointState(robot_id, joint['index'], joint['lower'], targetVelocity=0)

            # Forward motion: set target to upper limit and let physics move it
            target_pos = joint['upper']
            for _ in range(frames_per_direction):
                p.setJointMotorControl2(
                    robot_id, joint['index'],
                    p.POSITION_CONTROL,
                    targetPosition=target_pos,
                    force=motor_force,
                    positionGain=0.1,    # Lower gain = more visible force difference
                    velocityGain=0.1,    # Lower damping
                    maxVelocity=100.0    # Remove velocity limit
                )

                run_physics_steps(steps_per_frame)

                frame = capture_frame(IMAGE_WIDTH, IMAGE_HEIGHT, CAM_DISTANCE, CAM_YAW, CAM_PITCH, cam_target)
                frames.append(frame)

            # Backward motion: set target to lower limit
            target_pos = joint['lower']
            for _ in range(frames_per_direction):
                p.setJointMotorControl2(
                    robot_id, joint['index'],
                    p.POSITION_CONTROL,
                    targetPosition=target_pos,
                    force=motor_force,
                    positionGain=0.1,
                    velocityGain=0.1,
                    maxVelocity=100.0
                )

                run_physics_steps(steps_per_frame)

                frame = capture_frame(IMAGE_WIDTH, IMAGE_HEIGHT, CAM_DISTANCE, CAM_YAW, CAM_PITCH, cam_target)
                frames.append(frame)

            p.resetJointState(robot_id, joint['index'], joint['lower'])

        return frames

    except Exception as e:
        print(f"    Error: {e}")
        return None

    finally:
        p.disconnect()


def find_all_urdfs(base_dir):
    """Find all URDF files in the directory."""
    urdfs = []
    base_path = Path(base_dir)

    for urdf_file in sorted(base_path.rglob("*.urdf")):
        model_id = urdf_file.parent.name
        urdfs.append({
            'path': str(urdf_file),
            'model_id': model_id
        })

    return urdfs


def render_model_grid(urdf_path, output_path):
    """Render all force levels for a model and combine into grid video."""
    frames_by_force = {}

    # Render frames for each force level
    for force in FORCE_LEVELS:
        print(f"    Rendering force={force}...", end=" ", flush=True)
        frames = render_frames_with_force(urdf_path, force)
        if frames is None:
            print("failed")
            return False
        frames_by_force[force] = frames
        print(f"done ({len(frames)} frames)")

    # Find minimum frame count
    min_frames = min(len(f) for f in frames_by_force.values())

    # Create grid frames
    print(f"    Creating grid video ({min_frames} frames)...", end=" ", flush=True)
    grid_frames = []
    for frame_idx in range(min_frames):
        grid_frame = create_grid_frame(frames_by_force, FORCE_LEVELS, frame_idx)
        grid_frames.append(grid_frame)

    # Save video
    imageio.mimsave(output_path, grid_frames, fps=VIDEO_FPS)
    print("done")
    return True


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    urdfs = find_all_urdfs(TEST_DEMO_DIR)
    print(f"Found {len(urdfs)} models")
    print(f"Force levels: {FORCE_LEVELS}")
    print(f"Grid layout: {GRID_ROWS}x{GRID_COLS}\n")

    def sort_key(x):
        try:
            return int(x['model_id'])
        except ValueError:
            return x['model_id']

    urdfs = sorted(urdfs, key=sort_key)

    success_count = 0
    for i, urdf_info in enumerate(urdfs):
        model_id = urdf_info['model_id']
        urdf_path = urdf_info['path']
        output_path = os.path.join(OUTPUT_DIR, f"model_{model_id}_grid.mp4")

        print(f"[{i+1}/{len(urdfs)}] Model {model_id}:")

        if render_model_grid(urdf_path, output_path):
            success_count += 1
            print(f"    Saved: {output_path}\n")
        else:
            print(f"    Skipped (no movable joints)\n")

    print(f"Done! Rendered {success_count}/{len(urdfs)} models")
    print(f"Grid videos saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
