import pybullet as p
import pybullet_data
import time

p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# Enable mouse picking for object interaction
p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 1)

# Load your URDF here
robot_id = p.loadURDF("/Users/fulian/workspace/pybullet/test_demo/0/basic.urdf", basePosition=[0,0,0], useFixedBase=True)

# Print articulation structure
num_joints = p.getNumJoints(robot_id)
print(f"\n=== Articulation Structure ===")
print(f"Total joints: {num_joints}\n")

joint_sliders = []
for i in range(num_joints):
    joint_info = p.getJointInfo(robot_id, i)
    joint_name = joint_info[1].decode('utf-8')
    joint_type = joint_info[2]
    link_name = joint_info[12].decode('utf-8')
    lower_limit = joint_info[8]
    upper_limit = joint_info[9]
    parent_index = joint_info[16]

    joint_type_names = {0: "REVOLUTE", 1: "PRISMATIC", 2: "SPHERICAL", 3: "PLANAR", 4: "FIXED"}
    type_name = joint_type_names.get(joint_type, "UNKNOWN")

    print(f"Joint {i}: {joint_name}")
    print(f"  Type: {type_name}")
    print(f"  Link: {link_name}")
    print(f"  Parent link index: {parent_index}")
    print(f"  Limits: [{lower_limit:.3f}, {upper_limit:.3f}]")
    print()

    # Add GUI slider for movable joints (not fixed)
    if joint_type != p.JOINT_FIXED:
        slider_id = p.addUserDebugParameter(joint_name, lower_limit, upper_limit, 0)
        joint_sliders.append((i, slider_id))

print("=== Use sliders in 'Params' panel to control joints ===\n")

while True:
    # Update joint positions from sliders
    for joint_idx, slider_id in joint_sliders:
        target_pos = p.readUserDebugParameter(slider_id)
        p.setJointMotorControl2(robot_id, joint_idx, p.POSITION_CONTROL, targetPosition=target_pos)

    p.stepSimulation()
    time.sleep(1./240.)