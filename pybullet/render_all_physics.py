import pybullet as p
import pybullet_data
import numpy as np
import imageio
import math
import os
from pathlib import Path

# Configuration
DATA_NAME = "output_birefnet_final"
TEST_DEMO_DIR = f"/Users/fulian/workspace/pybullet/data/{DATA_NAME}"
OUTPUT_DIR = f"/Users/fulian/workspace/pybullet/output/{DATA_NAME}_videos_physics"
VIDEO_FPS = 30
VIDEO_DURATION = 3  # seconds per joint animation cycle
IMAGE_WIDTH = 400
IMAGE_HEIGHT = 400

# Physics settings
SIMULATION_FREQ = 240  # Hz (steps per second)
MAX_MOTOR_FORCE = 100  # Maximum motor force/torque

# Camera settings
CAM_DISTANCE = 2
CAM_YAW = 45
CAM_PITCH = -30


def get_model_bounds(robot_id):
    """Calculate bounding box of the model to auto-adjust camera."""
    aabb_min = np.array([float('inf')] * 3)
    aabb_max = np.array([float('-inf')] * 3)

    # Get AABB for base link
    aabb = p.getAABB(robot_id, -1)
    aabb_min = np.minimum(aabb_min, aabb[0])
    aabb_max = np.maximum(aabb_max, aabb[1])

    # Get AABB for all links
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
            # Handle unlimited joints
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


def render_model(urdf_path, output_path):
    """Render a single model to video using physics simulation."""
    # Connect to PyBullet
    physics_client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / SIMULATION_FREQ)

    # Physics steps per video frame
    steps_per_frame = SIMULATION_FREQ // VIDEO_FPS

    try:
        # Load robot
        robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=True)

        # Calculate camera target based on model center
        center, size = get_model_bounds(robot_id)
        cam_distance = CAM_DISTANCE
        cam_target = center.tolist()

        # Get movable joints
        movable_joints = get_movable_joints(robot_id)

        # Disable default velocity motors (allows physics to control freely)
        for joint in movable_joints:
            p.setJointMotorControl2(
                robot_id, joint['index'],
                p.VELOCITY_CONTROL,
                force=0
            )

        frames = []
        frames_per_direction = int(VIDEO_FPS * VIDEO_DURATION / 2)

        if not movable_joints:
            # Static model - just rotate camera around it
            print(f"  No movable joints, rendering rotating view...")
            total_frames = int(VIDEO_FPS * VIDEO_DURATION)
            for i in range(total_frames):
                yaw = CAM_YAW + (360 * i / total_frames)
                frame = capture_frame(IMAGE_WIDTH, IMAGE_HEIGHT, cam_distance, yaw, CAM_PITCH, cam_target)
                frames.append(frame)
        else:
            # Animate each joint using physics
            for joint in movable_joints:
                print(f"  Animating joint: {joint['name']} (physics-based)")

                # Reset joint to lower limit
                p.resetJointState(robot_id, joint['index'], joint['lower'])

                # Forward motion: move to upper limit
                for frame_idx in range(frames_per_direction):
                    # Calculate target position with smooth trajectory
                    t = frame_idx / max(frames_per_direction - 1, 1)
                    t_smooth = 0.5 * (1 - math.cos(math.pi * t))
                    target_pos = joint['lower'] + t_smooth * (joint['upper'] - joint['lower'])

                    # Apply position control - motor will apply force to reach target
                    p.setJointMotorControl2(
                        robot_id, joint['index'],
                        p.POSITION_CONTROL,
                        targetPosition=target_pos,
                        force=MAX_MOTOR_FORCE,
                        maxVelocity=2.0
                    )

                    # Run physics simulation
                    run_physics_steps(steps_per_frame)

                    # Capture frame
                    frame = capture_frame(IMAGE_WIDTH, IMAGE_HEIGHT, cam_distance, CAM_YAW, CAM_PITCH, cam_target)
                    frames.append(frame)

                # Backward motion: move to lower limit
                for frame_idx in range(frames_per_direction):
                    t = frame_idx / max(frames_per_direction - 1, 1)
                    t_smooth = 0.5 * (1 - math.cos(math.pi * t))
                    target_pos = joint['upper'] - t_smooth * (joint['upper'] - joint['lower'])

                    p.setJointMotorControl2(
                        robot_id, joint['index'],
                        p.POSITION_CONTROL,
                        targetPosition=target_pos,
                        force=MAX_MOTOR_FORCE,
                        maxVelocity=2.0
                    )

                    run_physics_steps(steps_per_frame)

                    frame = capture_frame(IMAGE_WIDTH, IMAGE_HEIGHT, cam_distance, CAM_YAW, CAM_PITCH, cam_target)
                    frames.append(frame)

                # Reset joint back to start for next joint
                p.resetJointState(robot_id, joint['index'], joint['lower'])

        # Save video
        imageio.mimsave(output_path, frames, fps=VIDEO_FPS)
        print(f"  Saved: {output_path} ({len(frames)} frames)")
        return True

    except Exception as e:
        print(f"  Error: {e}")
        return False

    finally:
        p.disconnect()


def find_all_urdfs(base_dir):
    """Find all URDF files in the test_demo directory."""
    urdfs = []
    base_path = Path(base_dir)

    for urdf_file in sorted(base_path.rglob("*.urdf")):
        model_id = urdf_file.parent.name
        urdfs.append({
            'path': str(urdf_file),
            'model_id': model_id
        })

    return urdfs


def main():
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Find all URDFs
    urdfs = find_all_urdfs(TEST_DEMO_DIR)
    print(f"Found {len(urdfs)} models to render")
    print(f"Using physics simulation (force={MAX_MOTOR_FORCE}, freq={SIMULATION_FREQ}Hz)\n")

    # Sort by numeric model_id if possible
    def sort_key(x):
        try:
            return int(x['model_id'])
        except ValueError:
            return x['model_id']

    urdfs = sorted(urdfs, key=sort_key)

    # Render each model
    success_count = 0
    for i, urdf_info in enumerate(urdfs):
        model_id = urdf_info['model_id']
        urdf_path = urdf_info['path']
        output_path = os.path.join(OUTPUT_DIR, f"model_{model_id}.mp4")

        print(f"[{i+1}/{len(urdfs)}] Rendering model {model_id}...")
        if render_model(urdf_path, output_path):
            success_count += 1

    print(f"\nDone! Successfully rendered {success_count}/{len(urdfs)} models")
    print(f"Videos saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
