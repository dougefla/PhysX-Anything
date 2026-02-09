import pybullet as p
import pybullet_data
import numpy as np
import imageio
import math

# Configuration
URDF_PATH = "/Users/fulian/workspace/pybullet/test_demo/0/basic.urdf"
OUTPUT_VIDEO = "interaction_video.mp4"
VIDEO_FPS = 30
VIDEO_DURATION = 3  # seconds per joint animation cycle
IMAGE_WIDTH = 400
IMAGE_HEIGHT = 400

# Camera settings
CAM_DISTANCE = 1.5
CAM_YAW = 45
CAM_PITCH = -30
CAM_TARGET = [0, 0, 0.05]

def setup_simulation():
    """Initialize PyBullet in DIRECT mode for rendering."""
    physics_client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    return physics_client

def load_robot(urdf_path):
    """Load the URDF and return robot ID and joint info."""
    robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=True)

    # Get movable joints
    num_joints = p.getNumJoints(robot_id)
    movable_joints = []

    for i in range(num_joints):
        joint_info = p.getJointInfo(robot_id, i)
        joint_type = joint_info[2]
        if joint_type != p.JOINT_FIXED:
            joint_name = joint_info[1].decode('utf-8')
            lower_limit = joint_info[8]
            upper_limit = joint_info[9]
            movable_joints.append({
                'index': i,
                'name': joint_name,
                'lower': lower_limit,
                'upper': upper_limit
            })
            print(f"Found movable joint: {joint_name} [{lower_limit:.3f}, {upper_limit:.3f}]")

    return robot_id, movable_joints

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
        farVal=10
    )

    _, _, rgb, _, _ = p.getCameraImage(
        width=width,
        height=height,
        viewMatrix=view_matrix,
        projectionMatrix=projection_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL if p.isNumpyEnabled() else p.ER_TINY_RENDERER
    )

    # Convert to numpy array (RGB)
    rgb_array = np.array(rgb, dtype=np.uint8).reshape(height, width, 4)
    return rgb_array[:, :, :3]  # Remove alpha channel

def animate_joint(robot_id, joint_idx, start_pos, end_pos, num_frames):
    """Generator that animates a joint from start to end position."""
    for i in range(num_frames):
        t = i / (num_frames - 1)
        # Smooth easing (ease in-out)
        t = 0.5 * (1 - math.cos(math.pi * t))
        position = start_pos + t * (end_pos - start_pos)
        p.resetJointState(robot_id, joint_idx, position)
        yield position

def render_video(robot_id, movable_joints, output_path, fps, duration):
    """Render video of joint interactions."""
    frames = []
    frames_per_cycle = int(fps * duration)

    if not movable_joints:
        print("No movable joints found. Rendering static view.")
        for _ in range(fps * 2):  # 2 seconds of static video
            frame = capture_frame(IMAGE_WIDTH, IMAGE_HEIGHT, CAM_DISTANCE, CAM_YAW, CAM_PITCH, CAM_TARGET)
            frames.append(frame)
    else:
        for joint in movable_joints:
            print(f"Animating joint: {joint['name']}")

            # Forward motion
            for _ in animate_joint(robot_id, joint['index'], joint['lower'], joint['upper'], frames_per_cycle // 2):
                p.stepSimulation()
                frame = capture_frame(IMAGE_WIDTH, IMAGE_HEIGHT, CAM_DISTANCE, CAM_YAW, CAM_PITCH, CAM_TARGET)
                frames.append(frame)

            # Backward motion
            for _ in animate_joint(robot_id, joint['index'], joint['upper'], joint['lower'], frames_per_cycle // 2):
                p.stepSimulation()
                frame = capture_frame(IMAGE_WIDTH, IMAGE_HEIGHT, CAM_DISTANCE, CAM_YAW, CAM_PITCH, CAM_TARGET)
                frames.append(frame)

    # Save video
    print(f"Saving video to {output_path}...")
    imageio.mimsave(output_path, frames, fps=fps)
    print(f"Video saved! {len(frames)} frames, {len(frames)/fps:.1f} seconds")

def main():
    print("Setting up simulation...")
    setup_simulation()

    print(f"Loading URDF: {URDF_PATH}")
    robot_id, movable_joints = load_robot(URDF_PATH)

    print(f"\nRendering video...")
    render_video(robot_id, movable_joints, OUTPUT_VIDEO, VIDEO_FPS, VIDEO_DURATION)

    p.disconnect()
    print("Done!")

if __name__ == "__main__":
    main()
