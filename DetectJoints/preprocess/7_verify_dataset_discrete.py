##### DISCRETE IMAGE SAVING WITH ROBOT MOTION CONTROL #####
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
import numpy as np
import os
import cv2
import time
import threading
from cv_bridge import CvBridge
from ultralytics import YOLO

# --- Fix for deprecated np.float alias in newer NumPy versions ---
if not hasattr(np, "float"):
    np.float = float


# -------------------------------
# YOLO-Pose setup
# -------------------------------
YOLO_POSE_MODEL_PATH = os.path.expanduser(
    "~/ETRI-Dual-Hand-Arm-Robot/src/sample_etri_dualarm_ctr/sample_etri_dualarm_ctr/robot_skeleton/runs/pose/robot_pose_train13/weights/best.pt"
)
model = YOLO(YOLO_POSE_MODEL_PATH)


class HelperFunctions:
    @staticmethod
    def get_joint_names():
        """
        Return the list of joint names.
        SHOULD MATCH THE JOINT NAMES IN ISAAC SIM
        """
        return [
            "ewellix_lift_top_joint",
            "pan_joint",
            "tilt_joint",
            *[f"left_joint_{i}" for i in range(1, 8)],
            *[f"right_joint_{i}" for i in range(1, 8)],
            *[f"left_hand_joint_{i}" for i in range(16)],
            *[f"right_hand_joint_{i}" for i in range(16)],
        ]

    @staticmethod
    def is_valid_joint_command(node_instance, joint_command):
        """Validate joint positions."""
        if len(joint_command.name) != Config.JOINTS_COUNT:
            node_instance.get_logger().error(
                "Invalid joint command: Incorrect number of names for /joint_command."
            )
            return False
        if (len(joint_command.position) != Config.JOINTS_COUNT) or (
            len(joint_command.velocity) != Config.JOINTS_COUNT
        ):
            node_instance.get_logger().error(
                "Invalid joint command: Incorrect number of position or velocity for /joint_command."
            )
            return False
        if not all(isinstance(pos, (float, int)) for pos in joint_command.position):
            node_instance.get_logger().error(
                "Invalid joint command: All positions must be floats or ints."
            )
            return False
        if not all(isinstance(vel, (float, int)) for vel in joint_command.velocity):
            node_instance.get_logger().error(
                "Invalid joint command: All velocities must be floats or ints."
            )
            return False
        return True

    @staticmethod
    def get_default_joint_position():
        """
        Return the default joint position
        - Returns a NumPy array with default joint positions (in radians or meters).
        - The count matches 49 joints.
        """
        return np.array(
            [
                0.2,  # ewellix_lift_top_joint
                0,  # pan_joint
                1.0559,  # tilt_joint
                1.5708,  # left_joint_1
                -1.5708,  # left_joint_2
                1.5708,  # left_joint_3
                -1.5708,  # left_joint_4
                0,  # left_joint_5
                0,  # left_joint_6
                0,  # left_joint_7
                1.5708,  # right_joint_1
                1.5708,  # right_joint_2
                -1.5708,  # right_joint_3
                1.5708,  # right_joint_4
                0,  # right_joint_5
                0,  # right_joint_6
                0,  # right_joint_7
                *[0 for _ in range(32)],  # All hand joints
            ]
        )


class Config:
    # Image processing
    CAMERA_RGB = "/head_camera/color/image_raw"
    QUEUE = 10

    # Motion control constants
    PUBLISH_FREQUENCY = 30.0
    STABILIZATION_WAIT = 0.5  # seconds to wait after movement for stabilization

    # Joint configuration
    JOINTS_NAME = HelperFunctions.get_joint_names()
    JOINTS_COUNT = len(JOINTS_NAME)


class DatasetVerifier(Node):
    def __init__(self):
        super().__init__("dataset_verifier")
        self.bridge = CvBridge()

        # Load YOLO-Pose model
        self.model = model
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.model(dummy, conf=0.1, verbose=False)
        self.get_logger().info("✅ Loaded YOLO-Pose model successfully.")

        self.confidence_threshold = 0.5

        # ROS Subscriptions
        self.rgb_subscription = self.create_subscription(
            Image, Config.CAMERA_RGB, self.rgb_callback, Config.QUEUE
        )

        self.rgb_image = None
        self.frame_count = 0

        # Output folders
        base_path = os.path.expanduser("~/ETRI-Dual-Hand-Arm-Robot/camera_frames")
        dataset_folder = os.path.join(base_path, "result_validation")

        self.rgb_save_path = os.path.join(dataset_folder, "rgb")
        self.rgbs_save_path = os.path.join(dataset_folder, "rgbs")
        self.skeleton_save_path = os.path.join(dataset_folder, "skeleton")

        for path in [
            self.rgb_save_path,
            self.rgbs_save_path,
            self.skeleton_save_path,
        ]:
            os.makedirs(path, exist_ok=True)

        # Define skeleton connectivity based on your robot's structure
        self.skeleton_links = self.define_skeleton_links()

        # Capture control
        self.capture_annotation = False
        self.annotation_captured = False

    def define_skeleton_links(self):
        """
        Define the skeleton connectivity for the robot.
        Returns list of tuples (start_kp_idx, end_kp_idx)
        """
        links = []

        # LEFT ARM (indices 0-10)
        links.append((0, 1))  # wrist_1 to wrist_2
        links.append((1, 2))  # wrist_2 to bracelet

        # Left fingers (4 fingers, each with base and tip)
        for i in range(4):
            base_idx = 3 + i * 2
            tip_idx = base_idx + 1
            links.append((2, base_idx))  # bracelet to finger base
            links.append((base_idx, tip_idx))  # finger base to tip

        # RIGHT ARM (indices 11-21)
        links.append((11, 12))  # wrist_1 to wrist_2
        links.append((12, 13))  # wrist_2 to bracelet

        # Right fingers (4 fingers, each with base and tip)
        for i in range(4):
            base_idx = 14 + i * 2
            tip_idx = base_idx + 1
            links.append((13, base_idx))  # bracelet to finger base
            links.append((base_idx, tip_idx))  # finger base to tip

        return links

    def predict_pose(self, frame):
        """
        Run YOLO-Pose on frame and extract keypoints.
        Returns: keypoints as numpy array of shape (num_keypoints, 2) or None
        """
        results = self.model(frame, conf=self.confidence_threshold, verbose=False)

        if len(results) == 0:
            return None

        result = results[0]

        if result.keypoints is None or len(result.keypoints) == 0:
            return None

        kpts = result.keypoints.data.cpu().numpy()

        if len(kpts) == 0:
            return None

        keypoints = kpts[0]
        xy_coords = keypoints[:, :2]

        return xy_coords

    def rgb_callback(self, msg):
        """Process RGB images and run YOLO-Pose inference"""
        self.rgb_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        # Only process if capture is requested
        if self.capture_annotation and not self.annotation_captured:
            self.process_images()
            self.annotation_captured = True
            self.capture_annotation = False

    def process_images(self):
        """Process images with YOLO-Pose predictions and save results."""

        if self.rgb_image is None:
            return

        img_h, img_w = self.rgb_image.shape[:2]

        # Run YOLO-Pose prediction
        keypoints = self.predict_pose(self.rgb_image)

        if keypoints is None:
            self.get_logger().warn("No pose detected in frame")
            return

        # --- GENERATE UNIQUE FILENAME PREFIX ---
        unique_id = f"{self.frame_count:06d}"
        base_img_filename = f"{unique_id}.png"

        # 1. Save original RGB
        rgb_img = self.rgb_image.copy()
        cv2.imwrite(
            os.path.join(self.rgb_save_path, f"rgb_{base_img_filename}"), rgb_img
        )

        # 2. Create RGB with skeleton overlay (rgbs)
        rgbs_img = self.rgb_image.copy()
        self.draw_skeleton(rgbs_img, keypoints, self.skeleton_links)
        cv2.imwrite(
            os.path.join(self.rgbs_save_path, f"rgbs_{base_img_filename}"), rgbs_img
        )

        # 3. Create black canvas with skeleton only
        skeleton_img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        self.draw_skeleton(skeleton_img, keypoints, self.skeleton_links)
        cv2.imwrite(
            os.path.join(self.skeleton_save_path, f"skeleton_{base_img_filename}"),
            skeleton_img,
        )

        # Display (resized for viewing)
        display_rgbs = cv2.resize(rgbs_img, None, fx=0.5, fy=0.5)
        display_skeleton = cv2.resize(skeleton_img, None, fx=0.5, fy=0.5)

        cv2.imshow("RGB with Skeleton", display_rgbs)
        cv2.imshow("Skeleton Only", display_skeleton)
        cv2.waitKey(1)

        self.frame_count += 1
        self.get_logger().info(f"✅ Captured and saved frame {self.frame_count}")

    def draw_skeleton(
        self, img, keypoints, links, joint_color=(0, 255, 255), link_color=(255, 0, 0)
    ):
        """
        Draw skeleton (keypoints and links) on the image.
        """
        if keypoints is None or len(keypoints) == 0:
            return

        # Draw links first (so keypoints appear on top)
        for start_idx, end_idx in links:
            if start_idx < len(keypoints) and end_idx < len(keypoints):
                pt1 = keypoints[start_idx]
                pt2 = keypoints[end_idx]

                if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                    cv2.line(
                        img,
                        (int(pt1[0]), int(pt1[1])),
                        (int(pt2[0]), int(pt2[1])),
                        link_color,
                        2,
                    )

        # Draw keypoints
        for kp in keypoints:
            x, y = kp
            if x > 0 and y > 0:
                cv2.circle(img, (int(x), int(y)), 6, joint_color, -1)
                cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255), 1)

    def request_annotation_capture(self):
        """Request capture of next annotated frame"""
        self.capture_annotation = True
        self.annotation_captured = False
        self.get_logger().info("📸 Annotation capture requested")


class CommandProcessor(Node):
    def __init__(self):
        super().__init__("command_processor")

        # Publisher setup
        self.publisher_ = self.create_publisher(JointState, "joint_command", 10)

        # State storage
        self.joint_command = JointState()
        self.default_position = HelperFunctions.get_default_joint_position()

        self.image_processor = None

    def set_image_processor(self, image_processor):
        """Set reference to image processor for annotation capture"""
        self.image_processor = image_processor

    def capture_annotated_frame(self, description=""):
        """Capture annotated frame after movement stabilizes"""
        if self.image_processor is None:
            self.get_logger().warn("Image processor not set, cannot capture annotation")
            return

        self.get_logger().info(f"⏳ Waiting for stabilization... ({description})")
        time.sleep(Config.STABILIZATION_WAIT)

        # Request annotation capture
        self.image_processor.request_annotation_capture()

        # Wait for capture to complete
        timeout = 2.0
        start = time.time()
        while not self.image_processor.annotation_captured:
            time.sleep(0.05)
            if time.time() - start > timeout:
                self.get_logger().warn("Annotation capture timeout")
                break

    def publish_1D_joint_position(self, joint_names, amplitude):
        """Move specified joints once in one direction."""
        total_duration = 1
        start_time = time.time()
        joint_indices = [Config.JOINTS_NAME.index(name) for name in joint_names]
        initial_positions = self.default_position[joint_indices].copy()

        while time.time() - start_time < total_duration:
            elapsed_time = time.time() - start_time

            # Move gradually in one direction
            progress = min(elapsed_time / total_duration, 1.0)
            new_positions = initial_positions + amplitude * progress

            # Apply to default positions
            for idx, joint_idx in enumerate(joint_indices):
                self.default_position[joint_idx] = new_positions[idx]

            self.joint_command.header.stamp = self.get_clock().now().to_msg()
            self.joint_command.name = Config.JOINTS_NAME
            self.joint_command.position = self.default_position.tolist()
            self.joint_command.velocity = [0.0] * Config.JOINTS_COUNT

            if HelperFunctions.is_valid_joint_command(self, self.joint_command):
                self.publisher_.publish(self.joint_command)
            time.sleep(1.0 / Config.PUBLISH_FREQUENCY)

        time.sleep(1)

    def publish_1D_joint_position_stepwise(
        self, joint_names, amplitude, num_steps=5, pause_time=3.0
    ):
        """
        Move specified joints gradually in multiple steps.
        """
        joint_indices = [Config.JOINTS_NAME.index(name) for name in joint_names]
        initial_positions = self.default_position[joint_indices].copy()

        step_size = amplitude / num_steps

        for step in range(1, num_steps + 1):
            cumulative_amplitude = step_size * step
            new_positions = initial_positions + cumulative_amplitude

            for idx, joint_idx in enumerate(joint_indices):
                self.default_position[joint_idx] = new_positions[idx]

            self.joint_command.header.stamp = self.get_clock().now().to_msg()
            self.joint_command.name = Config.JOINTS_NAME
            self.joint_command.position = self.default_position.tolist()
            self.joint_command.velocity = [0.0] * Config.JOINTS_COUNT

            if HelperFunctions.is_valid_joint_command(self, self.joint_command):
                self.publisher_.publish(self.joint_command)

            self.get_logger().info(
                f"Step {step}/{num_steps}: Moving {joint_names} by {cumulative_amplitude:.4f} rad"
            )

            if step < num_steps:
                time.sleep(pause_time)
            else:
                time.sleep(1.0 / Config.PUBLISH_FREQUENCY)

    def move_to_default_pose(self):
        """Move all joints back to their default position instantly"""
        self.joint_command.header.stamp = self.get_clock().now().to_msg()
        self.joint_command.position = (
            HelperFunctions.get_default_joint_position().tolist()
        )
        if HelperFunctions.is_valid_joint_command(self, self.joint_command):
            self.publisher_.publish(self.joint_command)

    def simple_move(self):
        """Simple left arm movement: raise, move left, stop - with stepwise execution and captures"""
        time.sleep(5)
        self.get_logger().info("Starting simple left arm movement...")

        # Initial pose capture
        self.get_logger().info("Capturing initial pose...")
        self.capture_annotated_frame("initial pose")
        time.sleep(1.0)

        # Raise left arm - divided into 5 steps with 3 second pauses
        self.get_logger().info("Raising arm...")
        self.publish_1D_joint_position_stepwise(
            ["left_joint_1"], 0.3, num_steps=5, pause_time=3.0
        )
        self.capture_annotated_frame("raised arm joint_1")

        self.publish_1D_joint_position_stepwise(
            ["left_joint_7"], -1.2, num_steps=5, pause_time=3.0
        )
        self.capture_annotated_frame("raised arm joint_7")
        time.sleep(1.0)

        # Move arm to the left - divided into 5 steps with 3 second pauses
        self.get_logger().info("Moving arm to the left...")
        self.publish_1D_joint_position_stepwise(
            ["left_joint_4"], 0.3, num_steps=5, pause_time=3.0
        )
        self.capture_annotated_frame("moved left joint_4")

        self.publish_1D_joint_position_stepwise(
            ["left_joint_2"], -0.4, num_steps=5, pause_time=3.0
        )
        self.capture_annotated_frame("moved left joint_2")
        time.sleep(1.0)

        # Final pose capture
        self.get_logger().info("Capturing final pose...")
        self.capture_annotated_frame("final pose")

        self.get_logger().info("Movement sequence complete!")
        time.sleep(5)

    def execute_robot_motions(self):
        """Execute the robot motion sequence"""
        self.simple_move()


def main():
    rclpy.init()

    try:
        # Create nodes
        command_node = CommandProcessor()
        verifier_node = DatasetVerifier()

        # Link them together
        command_node.set_image_processor(verifier_node)

        # Create separate executors
        from rclpy.executors import SingleThreadedExecutor

        command_executor = SingleThreadedExecutor()
        verifier_executor = SingleThreadedExecutor()

        command_executor.add_node(command_node)
        verifier_executor.add_node(verifier_node)

        # Spin verifier node in separate thread (handles callbacks)
        verifier_thread = threading.Thread(target=verifier_executor.spin, daemon=True)
        verifier_thread.start()

        # Spin command node in separate thread
        command_spin_thread = threading.Thread(
            target=command_executor.spin, daemon=True
        )
        command_spin_thread.start()

        print("=" * 60)
        print("Dataset Verification with Command Control Started")
        print("=" * 60)
        print("This node will:")
        print("1. Execute robot movements")
        print("2. Capture frames at key positions")
        print("3. Run YOLO-Pose inference on captured frames")
        print("4. Save results to result_validation folder:")
        print("   - rgb/: Original RGB images")
        print("   - rgbs/: RGB with skeleton overlay")
        print("   - skeleton/: Skeleton only on black background")
        print("=" * 60)
        print("Press Ctrl+C to stop")
        print("=" * 60)

        # Wait for initialization
        print("Waiting for initialization...")
        time.sleep(2.0)

        # Execute robot motions
        print("Starting robot motions...")
        command_node.execute_robot_motions()

        # Keep alive after motions
        print("Motions complete, waiting for final captures...")
        time.sleep(2.0)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        print("Shutting down...")
        command_executor.shutdown()
        verifier_executor.shutdown()
        command_node.destroy_node()
        verifier_node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()

        command_spin_thread.join(timeout=1)
        verifier_thread.join(timeout=1)


if __name__ == "__main__":
    main()
