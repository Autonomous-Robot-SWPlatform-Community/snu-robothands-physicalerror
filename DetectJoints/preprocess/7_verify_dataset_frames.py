##### ONLY CAMERA FRAMES NO MOVEMENT INCLUDED #####
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import numpy as np
import os
import cv2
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


class Config:
    # Image processing
    CAMERA_RGB = "/head_camera/color/image_raw"
    QUEUE = 10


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
        # Adjust these indices to match your YOLO-Pose keypoint order
        self.skeleton_links = self.define_skeleton_links()

    def define_skeleton_links(self):
        """
        Define the skeleton connectivity for the robot.
        Returns list of tuples (start_kp_idx, end_kp_idx)

        Adjust these indices based on your YOLO-Pose model's keypoint order:
        Expected order from your code:
        0-2: left_wrist_1, left_wrist_2, left_bracelet
        3-10: left_finger bases and tips (4 fingers x 2 points)
        11-13: right_wrist_1, right_wrist_2, right_bracelet
        14-21: right_finger bases and tips (4 fingers x 2 points)
        """
        links = []

        # LEFT ARM (indices 0-10)
        # Wrist connections
        links.append((0, 1))  # wrist_1 to wrist_2
        links.append((1, 2))  # wrist_2 to bracelet

        # Left fingers (4 fingers, each with base and tip)
        for i in range(4):
            base_idx = 3 + i * 2
            tip_idx = base_idx + 1
            links.append((2, base_idx))  # bracelet to finger base
            links.append((base_idx, tip_idx))  # finger base to tip

        # RIGHT ARM (indices 11-21)
        # Wrist connections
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

        # Get first detection (assuming single robot)
        result = results[0]

        if result.keypoints is None or len(result.keypoints) == 0:
            return None

        # Extract keypoints (x, y coordinates)
        # keypoints shape: (num_detections, num_keypoints, 3) where 3 = (x, y, confidence)
        kpts = result.keypoints.data.cpu().numpy()

        if len(kpts) == 0:
            return None

        # Take first detection
        keypoints = kpts[0]  # shape: (num_keypoints, 3)

        # Filter out low-confidence keypoints (set to None or keep for visualization)
        # Here we'll keep them but you can filter based on confidence threshold
        xy_coords = keypoints[:, :2]  # Extract only x, y

        return xy_coords

    def rgb_callback(self, msg):
        """Process RGB images and run YOLO-Pose inference"""
        self.rgb_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.process_images()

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

        if self.frame_count % 10 == 0:
            self.get_logger().info(f"Processed {self.frame_count} frames")

    def draw_skeleton(
        self, img, keypoints, links, joint_color=(0, 255, 255), link_color=(255, 0, 0)
    ):
        """
        Draw skeleton (keypoints and links) on the image.

        Args:
            img: OpenCV image (BGR)
            keypoints: numpy array of shape (num_keypoints, 2) with (x, y) coordinates
            links: list of tuples indicating connections [(idx1, idx2), ...]
            joint_color: BGR color for keypoints
            link_color: BGR color for links
        """
        if keypoints is None or len(keypoints) == 0:
            return

        # Draw links first (so keypoints appear on top)
        for start_idx, end_idx in links:
            if start_idx < len(keypoints) and end_idx < len(keypoints):
                pt1 = keypoints[start_idx]
                pt2 = keypoints[end_idx]

                # Check if both points are valid (not zero or out of frame)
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
            if x > 0 and y > 0:  # Only draw valid keypoints
                # Yellow filled circle
                cv2.circle(img, (int(x), int(y)), 6, joint_color, -1)
                # White border
                cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255), 1)


def main():
    rclpy.init()

    try:
        verifier_node = DatasetVerifier()

        print("=" * 60)
        print("Dataset Verification Node Started")
        print("=" * 60)
        print("This node will:")
        print("1. Subscribe to RGB camera feed")
        print("2. Run YOLO-Pose inference on each frame")
        print("3. Save results to result_validation folder:")
        print("   - rgb/: Original RGB images")
        print("   - rgbs/: RGB with skeleton overlay")
        print("   - skeleton/: Skeleton only on black background")
        print("=" * 60)
        print("Press Ctrl+C to stop")
        print("=" * 60)

        rclpy.spin(verifier_node)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        verifier_node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
