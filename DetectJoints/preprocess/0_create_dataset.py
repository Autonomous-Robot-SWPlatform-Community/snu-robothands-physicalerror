import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState, Image
import numpy as np
import time
import logging
import os
import threading
from multiprocessing import Process
from cv_bridge import CvBridge
import cv2
from collections import defaultdict
from ultralytics import YOLO
from urdfpy import URDF
import yaml
import pathlib
import tf2_ros
import rclpy.duration
import time
import json
import glob

# --- Fix for deprecated np.float alias in newer NumPy versions ---
if not hasattr(np, "float"):
    np.float = float


# -------------------------------
# YOLO setup
# -------------------------------
YOLO_MODEL_PATH = os.path.expanduser("~/runs/detect/train5/weights/best.pt")
model = YOLO(YOLO_MODEL_PATH)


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
        # *(0 for _ in range(16)),  # finger joints of left hand
        # *(0 for _ in range(16)),  # finger joints of right hand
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
                0,  # left_hand_joint_0
                0,  # left_hand_joint_1
                0,  # left_hand_joint_2
                0,  # left_hand_joint_3
                0,  # left_hand_joint_4
                0,  # left_hand_joint_5
                0,  # left_hand_joint_6
                0,  # left_hand_joint_7
                0,  # left_hand_joint_8
                0,  # left_hand_joint_9
                0,  # left_hand_joint_10
                0,  # left_hand_joint_11
                0,  # left_hand_joint_12
                0,  # left_hand_joint_13
                0,  # left_hand_joint_14
                0,  # left_hand_joint_15
                0,  # right_hand_joint_0
                0,  # right_hand_joint_1
                0,  # right_hand_joint_2
                0,  # right_hand_joint_3
                0,  # right_hand_joint_4
                0,  # right_hand_joint_5
                0,  # right_hand_joint_6
                0,  # right_hand_joint_7
                0,  # right_hand_joint_8
                0,  # right_hand_joint_9
                0,  # right_hand_joint_10
                0,  # right_hand_joint_11
                0,  # right_hand_joint_12
                0,  # right_hand_joint_13
                0,  # right_hand_joint_14
                0,  # right_hand_joint_15
            ]
        )

    @staticmethod
    def get_movement_description(joint_name, curr_pos, prev_pos):
        """Return semantic description of movement based on joint name and direction."""
        if curr_pos > prev_pos:
            if "lift" in joint_name:
                return "moving up"
            elif "tilt" in joint_name:
                return "tilting up"
            elif "pan" in joint_name:
                return "panning left"
            elif "hand" in joint_name:
                return "closing/grabbing"
            else:
                return "moving forward"
        elif curr_pos < prev_pos:
            if "lift" in joint_name:
                return "moving down"
            elif "tilt" in joint_name:
                return "tilting down"
            elif "pan" in joint_name:
                return "panning right"
            elif "hand" in joint_name:
                return "opening/spreading"
            else:
                return "moving backward"
        else:
            return "holding position"

    def load_camera_calibration(
        path="/home/nadeen/ETRI-Dual-Hand-Arm-Robot/src/sample_etri_dualarm_ctr/sample_etri_dualarm_ctr/camera_calib.yaml",
    ):
        p = pathlib.Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Camera calibration file not found: {path}")
        with open(p, "r") as f:
            data = yaml.safe_load(f)
        K = np.array(data["camera_matrix"], dtype=np.float64)
        dist = np.array(data["dist_coeff"], dtype=np.float64).reshape(-1, 1)
        image_size = tuple(data.get("image_size", (1280, 720)))
        return K, dist, image_size


class Config:
    # Motion control constants
    SINE_FREQUENCY = 1
    PUBLISH_FREQUENCY = 30.0
    ITERATIONS = 2

    JOINTS_NAME = HelperFunctions.get_joint_names()
    JOINTS_COUNT = len(JOINTS_NAME)

    # Stall detection
    VEL_THRESH = 0.01

    # Thermal model parameters
    K_T = 0.12  # Nm/A
    R_MOTOR = 0.2  # Ω
    C_TH = 250.0  # J/°C (thermal mass)
    R_TH = 5.0  # °C/W (thermal resistance)
    MAX_TORQUE_NM = 200.0
    MAX_DISSIPATION_W = 500.0
    MECH_LOSS_FRAC = 0.2
    T_AMBIENT = 25.0  # Ambient temperature (°C)
    LEAD_SCREW_M_PER_REV = 0.01  # Example: 10 mm lead screw
    GEAR_RATIO_LIFT = 5.0  # Example gearbox ratio for lift actuator

    # Image processing
    CAMERA_RGB = "/head_camera/color/image_raw"
    CAMERA_DEPTH = "/head_camera/depth/image_rect_raw"
    QUEUE = 10

    STABILIZATION_WAIT = 0.5  # seconds to wait after movement for stabilization


class ImageProcessor(Node):
    def __init__(self):
        super().__init__("image_processor")
        self.bridge = CvBridge()

        # TF buffer and listener
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_timeout = rclpy.duration.Duration(seconds=0.02)

        try:
            self.K, self.dist, self.image_size = (
                HelperFunctions.load_camera_calibration()
            )
            self.get_logger().info("✅ Loaded camera calibration successfully.")
        except FileNotFoundError as e:
            self.get_logger().error(str(e))
            self.K, self.dist, self.image_size = None, None, None

        # YOLO class names from your dataset
        self.CLASS_ID_MAP = {
            0: "objects",
            1: "dumbbell",
            2: "mustard bottle",
            3: "robot arm",
            4: "robot base",
            5: "robot hand",
            6: "spam can",
        }
        self.SELF_CLASS_IDS = [3, 4, 5]  # mark self

        self.model = model
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.model(dummy, conf=0.1, verbose=False)

        # Load URDF once
        if not hasattr(self, "robot_model"):
            self.robot_model = URDF.load(
                "/home/nadeen/ETRI-Dual-Hand-Arm-Robot/urdf/etri_dualarm_robot (original).urdf"
            )

        self.confidence_threshold = 0.5

        ##### RO GET IMAGE FRAMES FROM ISAAC SIM #####
        # # ROS Subscriptions
        # self.rgb_subscription = self.create_subscription(
        #     Image, "/head_camera/color/image_raw", self.rgb_callback, 10
        # )
        # self.depth_subscription = self.create_subscription(
        #     Image, "/head_camera/depth/image_rect_raw", self.depth_callback, 10
        # )

  
        self.joint_state_subscription = self.create_subscription(
            JointState, "/joint_states", self.joint_state_callback, 10
        )
        self.joint_positions = {}

        self.rgb_image = None
        self.depth_image = None
        self.frame_count = 0

        # Output folders
        base_path = os.path.expanduser("~/ETRI-Dual-Hand-Arm-Robot/camera_frames")
        dataset_folder = os.path.join(base_path, "alot_of_pix")

        self.rgb_save_path = os.path.join(dataset_folder, "rgb")
        self.depth_save_path = os.path.join(dataset_folder, "depth")
        self.rgbs_save_path = os.path.join(dataset_folder, "rgbs")
        self.skeleton_save_path = os.path.join(dataset_folder, "skeleton")
        self.annotation_save_path = os.path.join(dataset_folder, "annotation")
        self.yaml_save_path = os.path.join(dataset_folder, "yaml")
        self.json_save_path = os.path.join(dataset_folder, "json")

        for path in [
            self.rgb_save_path,
            self.depth_save_path,
            self.rgbs_save_path,
            self.annotation_save_path,
            self.skeleton_save_path,
            self.yaml_save_path,
            self.json_save_path,
        ]:
            os.makedirs(path, exist_ok=True)

        self.capture_annotation = False
        self.annotation_captured = False

        # for training
        self.robot_keypoints = [
            "left_wrist_1",
            "left_wrist_2",
            "left_bracelet",
            "left_finger1_base",
            "left_finger1_tip",
            "left_finger2_base",
            "left_finger2_tip",
            "left_finger3_base",
            "left_finger3_tip",
            "left_finger4_base",
            "left_finger4_tip",
            "right_wrist_1",
            "right_wrist_2",
            "right_bracelet",
            "right_finger1_base",
            "right_finger1_tip",
            "right_finger2_base",
            "right_finger2_tip",
            "right_finger3_base",
            "right_finger3_tip",
            "right_finger4_base",
            "right_finger4_tip",
        ]
        self.class_id = 0  # robot

    def detect_objects(self, frame, score_threshold=0.5):
        """Run YOLOv8 on a frame and return boxes, scores, labels."""
        results = self.model(frame, conf=score_threshold, verbose=False)
        pred = results[0]

        if pred.boxes is not None and len(pred.boxes) > 0:
            boxes = pred.boxes.xyxy.cpu().numpy()
            scores = pred.boxes.conf.cpu().numpy()
            labels = pred.boxes.cls.cpu().numpy().astype(int)
        else:
            boxes, scores, labels = np.array([]), np.array([]), np.array([])
        return boxes, scores, labels

    def rgb_callback(self, msg):
        self.rgb_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def depth_callback(self, msg):
        self.depth_image = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding="passthrough"
        )
        if self.rgb_image is not None:
            self.process_images()

    ##### TO GET IMAGES FROM FOLDER #####
    def process_images_from_folder(self, rgb_folder_path):
        """
        Iterates through all images in a folder, loads them, and calls 
        the main processing logic.
        """
        self.get_logger().info(f"Starting to process images from: {rgb_folder_path}")
        
        # Get list of all PNG files in the folder and sort them
        image_files = sorted(glob.glob(os.path.join(rgb_folder_path, "*.png")))

        # Assuming your depth images are named similarly or can be inferred
        # We will use the base name to find a corresponding depth image.
        
        for file_path in image_files:
            base_name = os.path.basename(file_path).replace(".png", "")
            unique_id = base_name.split('_')[-1] # Extract '000000' from 'rgb_000000'

            # --- Load RGB Image ---
            rgb_image = cv2.imread(file_path, cv2.IMREAD_COLOR)
            if rgb_image is None:
                self.get_logger().warn(f"Could not load RGB image: {file_path}")
                continue
            self.rgb_image = rgb_image
            self.depth_image = None  # Reset depth image
            
            # Set the frame count based on the unique ID for output consistency
            try:
                self.frame_count = int(unique_id)
            except ValueError:
                self.get_logger().warn(f"Could not parse unique_id: {unique_id}")

            # Call the existing image processing logic
            self.process_images() 
            
            # Introduce a small delay to control the processing speed
            # time.sleep(0.01) 
            
        self.get_logger().info("Finished processing all images in the folder.")
        # Quit the program or signal completion

    def merge_self_boxes(self, boxes, scores, labels):
        """
        Merge bounding boxes for specific robot parts ('self') based on their class
        and horizontal position to distinguish Left Arm, Right Arm, Left Hand, and Right Hand.
        """
        center_x_threshold = self.image_size[0] / 2 if self.image_size else 640
        self_box_groups = defaultdict(list)
        external_boxes_data = []

        # 1. Group 'self' boxes by their side (Left/Right) and class label
        for idx, label in enumerate(labels):
            box = boxes[idx].astype(int)
            score = scores[idx]
            class_name = self.CLASS_ID_MAP.get(label, str(label))
            category = "self" if label in self.SELF_CLASS_IDS else "external"

            if category == "self":
                # Calculate the center x
                center_x = (box[0] + box[2]) / 2

                # Determine side: 0=Left, 1=Right (using index for simplicity)
                side_index = 0 if center_x < center_x_threshold else 1

                # Get specific component name for key: 'arm', 'hand', 'base'
                component_name = "base"
                if class_name == "robot arm":
                    component_name = "arm"
                elif class_name == "robot hand":
                    component_name = "hand"

                # Create a unique key (SideIndex, ComponentName)
                group_key = (side_index, component_name)

                # Store box details for merging
                self_box_groups[group_key].append(box)
            else:
                external_boxes_data.append(
                    {
                        "box": box,
                        "score": score,
                        "class_name": class_name,
                        "category": "external",
                    }
                )

        # 2. Merge boxes within each group
        merged_results = external_boxes_data
        side_names = ["left", "right"]

        def merge_boxes_fn(box_list, name):
            if not box_list:
                return None

            box_array = np.array(box_list)
            # Find the min x1, min y1, max x2, max y2 across all boxes
            x1 = np.min(box_array[:, 0])
            y1 = np.min(box_array[:, 1])
            x2 = np.max(box_array[:, 2])
            y2 = np.max(box_array[:, 3])

            return {
                "box": np.array([x1, y1, x2, y2]),
                "class_name": name,
                "category": "self",
                "score": 1.0,  # Assigned a high score since it's a merged box
            }

        for (side_idx, component_name), box_list in self_box_groups.items():
            # Skip merging 'robot base' if detected, or handle it separately if needed
            if component_name == "base":
                # For simplicity, we will merge the 'base' boxes into one large 'robot base' box
                # or you can drop it if it clutters the arm/hand view.
                # Here, we merge all 'base' boxes regardless of side to one box:
                if side_idx == 0:  # Only process base once
                    merged_base = merge_boxes_fn(box_list, "robot base")
                    if merged_base:
                        merged_results.append(merged_base)
                continue

            side_name = side_names[side_idx]

            # Create the combined name (e.g., "Left Arm", "Right Hand")
            merged_name = f"robot {side_name} {component_name}"

            merged_box_data = merge_boxes_fn(box_list, merged_name)

            if merged_box_data:
                merged_results.append(merged_box_data)

        return merged_results

    def process_images(self):
        """Process images with annotations overlay on RGB and save all required files."""

        # Check for image data before proceeding
        if self.rgb_image is None:
            self.get_logger().warn("Waiting for RGB image data...")
            return

        # --- Detection and Image Preparation ---
        boxes, scores, labels = self.detect_objects(self.rgb_image)

        # 1. Image for full annotations (BBs + KPs)
        annotated_rgb = self.rgb_image.copy()
        # 2. Image for keypoints only ('rgbs' folder)
        keypoint_only_rgb = self.rgb_image.copy()

        # # Prepare depth visualization (for display only)
        # depth_vis = cv2.normalize(self.depth_image, None, 0, 255, cv2.NORM_MINMAX)
        # depth_vis = np.uint8(depth_vis)
        # depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

        # --- Merge and draw YOLO detections (BBs) on annotated_rgb ---
        merged_boxes_data = self.merge_self_boxes(boxes, scores, labels)

        for data in merged_boxes_data:
            x1, y1, x2, y2 = data["box"].astype(int)
            class_name = data["class_name"]
            category = data["category"]
            score = data.get("score", 1.0)

            # Draw on annotated RGB
            color = (128, 128, 128) if category == "self" else (0, 255, 0)
            cv2.rectangle(annotated_rgb, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated_rgb,
                f"{class_name}:{score:.2f}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        # --- Get robot skeleton (joints_2d are the pixel coordinates) ---
        joints_2d, links = self.compute_actual_skeleton()

        # --- GENERATE UNIQUE FILENAME PREFIX ---
        unique_id = f"{self.frame_count:06d}"

        # Initialize annotation data outside the if block for consistency
        annotation = []

        # --- Create black canvas for full skeleton image ---
        img_h, img_w = self.rgb_image.shape[:2]
        # Create a black image (HxWx3, all zeros) for the skeleton visualization
        skeleton_img = np.zeros((img_h, img_w, 3), dtype=np.uint8)

        if joints_2d:

            # --- Draw Links/Bones on Black Skeleton Image (NEW LOGIC) ---
            # Assuming links is a list of tuples (joint_A_index, joint_B_index)
            for start_idx, end_idx in links:
                if 0 <= start_idx < len(joints_2d) and 0 <= end_idx < len(joints_2d):
                    p1 = tuple(map(int, joints_2d[start_idx]))
                    p2 = tuple(map(int, joints_2d[end_idx]))
                    # Draw the line (link) in a specific color (e.g., blue)
                    cv2.line(
                        skeleton_img, p1, p2, (255, 0, 0), 2
                    )  # Blue line for links

            # --- Draw Keypoints on all relevant images ---
            for x, y in joints_2d:
                # Drawing function
                def draw_keypoint(img, x, y):
                    cv2.circle(
                        img, (int(x), int(y)), 6, (0, 255, 255), -1
                    )  # Yellow fill
                    cv2.circle(
                        img, (int(x), (y)), 6, (255, 255, 255), 1
                    )  # White border

                # Draw on Annotated RGB (BBs + KPs)
                draw_keypoint(annotated_rgb, x, y)

                # Draw on Keypoint Only RGB (KPs only)
                draw_keypoint(keypoint_only_rgb, x, y)

                # Draw on Black Skeleton Image
                draw_keypoint(skeleton_img, x, y)

            # --- Prepare Data Structures ---

            # Normalize keypoints for YOLO format (x_norm, y_norm, visibility=2)
            keypoints_norm = [[x / img_w, y / img_h, 2] for x, y in joints_2d]

            # Compute bounding box around all keypoints
            xs = [kp[0] for kp in keypoints_norm]
            ys = [kp[1] for kp in keypoints_norm]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            bbox = [
                (x_min + x_max) / 2,  # x_center_norm
                (y_min + y_max) / 2,  # y_center_norm
                x_max - x_min,  # width_norm
                y_max - y_min,  # height_norm
            ]

            # Prepare YAML content (YOLO format)
            annotation = [
                {"class": self.class_id, "bbox": bbox, "keypoints": keypoints_norm}
            ]

            # Prepare Raw Skeleton Data (JSON format)
            skeleton_data = {
                "frame_id": unique_id,
                "joints_2d_px": [[int(x), int(y)] for x, y in joints_2d],
                "keypoints_norm": keypoints_norm,
                "links": links,
                "class_id": self.class_id,
            }

            # --- START SAVING FILES ---
            base_img_filename = f"{unique_id}.png"

            # 1. SAVE ORIGINAL RGB (rgb folder)
            cv2.imwrite(
                os.path.join(self.rgb_save_path, f"rgb_{base_img_filename}"),
                self.rgb_image,
            )

            # 2. SAVE DEPTH IMAGE (depth folder)
            # depth_filename = f"depth_{unique_id}.tiff"
            # cv2.imwrite(
            #     os.path.join(self.depth_save_path, depth_filename), self.depth_image
            # )

            # 3. SAVE RGB WITH KEYPOINTS ONLY (rgbs folder)
            cv2.imwrite(
                os.path.join(self.rgbs_save_path, f"rgbs_{base_img_filename}"),
                keypoint_only_rgb,
            )

            # 4. SAVE ANNOTATED RGB (BBs + KPs) (annotations folder)
            cv2.imwrite(
                os.path.join(
                    self.annotation_save_path, f"annotated_{base_img_filename}"
                ),
                annotated_rgb,
            )

            # 5. SAVE RAW SKELETON DATA (JSON folder) (UPDATED PATH)
            json_path = os.path.join(self.json_save_path, f"data_{unique_id}.json")
            with open(json_path, "w") as f:
                json.dump(skeleton_data, f, indent=4)

            # 6. SAVE YAML ANNOTATION (yaml folder)
            yaml_filename = f"yaml_{unique_id}.yaml"
            yaml_path = os.path.join(self.yaml_save_path, yaml_filename)
            with open(yaml_path, "w") as f:
                yaml.dump(annotation, f)

            # 7. SAVE FULL SKELETON IMAGE (skeleton folder) (NEW STEP)
            skeleton_img_filename = f"skeleton_{base_img_filename}"
            cv2.imwrite(
                os.path.join(self.skeleton_save_path, skeleton_img_filename),
                skeleton_img,
            )

            # --- END SAVING FILES ---

        # --- Display windows (resized) ---
        # display_depth = cv2.resize(depth_color, None, fx=0.5, fy=0.5)
        display_annotated = cv2.resize(annotated_rgb, None, fx=0.5, fy=0.5)

        cv2.imshow("Annotated RGB (BBs + KPs)", display_annotated)
        # cv2.imshow(
        #     "Full Skeleton Image", cv2.resize(skeleton_img, None, fx=0.5, fy=0.5)
        # )
        cv2.waitKey(1)

        self.frame_count += 1

    def joint_state_callback(self, msg):
        """Store latest joint positions."""
        self.joint_positions = {name: pos for name, pos in zip(msg.name, msg.position)}

    # using simplified skeleton
    def compute_actual_skeleton(self, camera_frame="RSD455"):
        """
        SIMPLIFIED skeleton with reduced joints:
        - shoulder, elbow, wrist (proper link names)
        - 2 joints per finger (base + tip)
        Returns: (joints_2d, links)
        """

        # Define the exact LINKS we will try to project
        left_arm_core = [
            "left_spherical_wrist_1_link",
            "left_spherical_wrist_2_link",
            "left_bracelet_link",
        ]

        right_arm_core = [
            "right_spherical_wrist_1_link",
            "right_spherical_wrist_2_link",
            "right_bracelet_link",
        ]

        # SIMPLIFIED: Only 2 joints per finger (base + tip)
        left_fingers = [
            ["left_hand_link_0", "left_hand_link_3_tip"],
            ["left_hand_link_4", "left_hand_link_7_tip"],
            ["left_hand_link_8", "left_hand_link_11_tip"],
            ["left_hand_link_12", "left_hand_link_15_tip"],
        ]

        right_fingers = [
            ["right_hand_link_0", "right_hand_link_3_tip"],
            ["right_hand_link_4", "right_hand_link_7_tip"],
            ["right_hand_link_8", "right_hand_link_11_tip"],
            ["right_hand_link_12", "right_hand_link_15_tip"],
        ]

        # Compose the full list of links
        links_to_project = []
        links_to_project += left_arm_core
        links_to_project += [j for finger in left_fingers for j in finger]
        links_to_project += right_arm_core
        links_to_project += [j for finger in right_fingers for j in finger]

        # TF lookup + projection to 2D
        joints_2d = []
        link_names = []

        # ADJUSTED CALIBRATION OFFSETS - tune these values based on your images
        u_offset = -5  # Positive moves right, negative moves left
        v_offset = -5  # Positive moves down, negative moves up

        for link in links_to_project:
            pos_3d = self.lookup_link_tf(link, camera_frame)
            if pos_3d is None:
                continue

            # Transform camera coordinates -> optical projection
            x_cam, y_cam, z_cam = pos_3d

            x = y_cam
            y = -z_cam
            z = -x_cam

            if z <= 0:
                self.get_logger().warn(
                    f"❌ {link} filtered: z={z:.3f} <= 0 (behind camera)"
                )
                continue

            fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
            u = int(fx * x / z + cx)
            v = int(fy * y / z + cy)

            # Apply calibration offset
            u = int(u + u_offset)
            v = int(v + v_offset)

            if (
                -200 <= u < self.image_size[0] + 200
                and -200 <= v < self.image_size[1] + 200
            ):
                joints_2d.append((u, v))
                link_names.append(link)

        # Build connectivity (still needed for return, but won't be drawn)
        simple_pairs = []

        # LEFT ARM
        simple_pairs.append(
            ("left_spherical_wrist_1_link", "left_spherical_wrist_2_link")
        )
        simple_pairs.append(("left_spherical_wrist_2_link", "left_bracelet_link"))

        for finger in left_fingers:
            base = finger[0]
            tip = finger[1]
            simple_pairs.append(("left_bracelet_link", base))
            simple_pairs.append((base, tip))

        # RIGHT ARM
        simple_pairs.append(
            ("right_spherical_wrist_1_link", "right_spherical_wrist_2_link")
        )
        simple_pairs.append(("right_spherical_wrist_2_link", "right_bracelet_link"))

        for finger in right_fingers:
            base = finger[0]
            tip = finger[1]
            simple_pairs.append(("right_bracelet_link", base))
            simple_pairs.append((base, tip))

        # Convert named pairs to indices
        links = []
        for p, c in simple_pairs:
            if p in link_names and c in link_names:
                links.append((link_names.index(p), link_names.index(c)))

        return joints_2d, links

    def request_annotation_capture(self):
        """Request capture of next annotated frame"""
        self.capture_annotation = True
        self.annotation_captured = False
        self.get_logger().info("📸 Annotation capture requested")

    def draw_skeleton(
        self, img, joints, links, joint_color=(0, 255, 0), link_color=(0, 0, 255)
    ):
        """
        Draw joints and links on the RGB image.
        - img: OpenCV image (BGR)
        - joints: list or np.array of 2D joint positions [(x, y), ...]
        - links: list of tuples indicating connections [(i1, i2), (i2, i3), ...]
        """
        for x, y in joints:
            cv2.circle(img, (int(x), int(y)), 4, joint_color, -1)

        for i1, i2 in links:
            x1, y1 = joints[i1]
            x2, y2 = joints[i2]
            cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), link_color, 2)

    def lookup_link_tf(self, link_name, target_frame="RSD455"):
        try:
            trans = self.tf_buffer.lookup_transform(
                target_frame, link_name, rclpy.time.Time(), timeout=self.tf_timeout
            )
            t = trans.transform.translation
            return np.array([t.x, t.y, t.z])
        except Exception as e:
            self.get_logger().warn(f"TF lookup failed for {link_name}: {e}")
            return None

    def request_annotation_capture(self):
        """Request capture of next annotated frame"""
        self.capture_annotation = True
        self.annotation_captured = False
        self.get_logger().info("📸 Annotation capture requested")

    def draw_keypoints_only(
        self, img, joints, keypoint_color=(0, 255, 255), keypoint_radius=6
    ):
        """
        Draw only joint keypoints on the image, no links.
        - img: OpenCV image (BGR)
        - joints: list or np.array of 2D joint positions [(x, y), ...]
        - keypoint_color: BGR color for keypoints
        - keypoint_radius: radius of keypoint circles
        """
        for x, y in joints:
            cv2.circle(img, (int(x), int(y)), keypoint_radius, keypoint_color, -1)
            # Optional: add a white border for better visibility
            cv2.circle(img, (int(x), int(y)), keypoint_radius, (255, 255, 255), 1)


class CommandProcessor(Node):
    def __init__(self):
        super().__init__("command_processor")

        # Publisher setup
        self.publisher_ = self.create_publisher(JointState, "joint_command", 10)
        self.subscriber_ = self.create_subscription(
            JointState, "/joint_states", self.estimate_temp_callback, 10
        )

        # State storage
        self.joint_command = JointState()
        self.default_position = HelperFunctions.get_default_joint_position()
        self.prev_positions = {}
        self.latest_velocity = {}
        self.latest_effort = {}
        self.latest_temp = {name: Config.T_AMBIENT for name in Config.JOINTS_NAME}
        self.latest_time = {name: time.time() for name in Config.JOINTS_NAME}
        self.joint_history = defaultdict(list)
        self.lock = threading.Lock()

        # Logging setup
        self.file_logger = logging.getLogger("joint_logger")
        self.file_logger.setLevel(logging.INFO)
        log_dir = os.path.expanduser("~/ETRI-Dual-Hand-Arm-Robot/joints_logs")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "holding_objects.txt")
        fh = logging.FileHandler(log_path, mode="w")
        fh.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
        self.file_logger.addHandler(fh)

        self.R_motor = Config.R_MOTOR
        self.dt = 1.0 / Config.PUBLISH_FREQUENCY
        self.vel_thresh = Config.VEL_THRESH
        self.active_joints = set()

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

    def estimate_temp_callback(self, data):
        for i, name in enumerate(data.name):
            if name not in self.latest_temp:
                with self.lock:
                    self.latest_temp[name] = Config.T_AMBIENT
                    self.latest_time[name] = time.time()

            if name not in self.active_joints:
                continue

            curr_pos = data.position[i] if i < len(data.position) else float("nan")
            vel = data.velocity[i] if i < len(data.velocity) else 0.0
            eff_raw = data.effort[i] if i < len(data.effort) else 0.0

            # --- Torque conversion ---
            if name == "ewellix_lift_top_joint":
                # Prismatic → rotational torque at motor
                torque_motor = (
                    eff_raw
                    * (Config.LEAD_SCREW_M_PER_REV / (2 * np.pi))
                    * Config.GEAR_RATIO_LIFT
                )
            else:
                torque_motor = eff_raw

            # Clamp torque
            if abs(torque_motor) > Config.MAX_TORQUE_NM:
                self.get_logger().warn(f"{name}: Torque {torque_motor:.1f} Nm clipped")
                torque_motor = np.clip(
                    torque_motor, -Config.MAX_TORQUE_NM, Config.MAX_TORQUE_NM
                )

            # --- Current from torque ---
            # Use the effective K_T. NOTE: Config contains two K_T assignments in original file;
            # Python will use the last assignment. Ensure K_T is set to the desired physical value.
            I = torque_motor / Config.K_T if Config.K_T != 0 else 0.0

            # --- Electrical copper losses (always present) ---
            P_cu = (I**2) * Config.R_MOTOR

            # --- Mechanical power ---
            P_mech = abs(torque_motor * vel)

            # --- Mechanical dissipation ---
            P_mech_loss = Config.MECH_LOSS_FRAC * P_mech

            # --- Total heat generation (cap to realistic dissipation) ---
            raw_heat = P_cu + P_mech_loss
            # Prevent absurd instantaneous heating by clamping to a motor's max dissipation
            heat = min(raw_heat, Config.MAX_DISSIPATION_W)

            # --- Cooling model ---
            # Convection increases with speed (simple fan effect).
            # Add a weak nonlinear temperature term so cooling grows for larger ΔT.
            with self.lock:
                T_prev = self.latest_temp.get(name, Config.T_AMBIENT)

            deltaT = T_prev - Config.T_AMBIENT
            # cooling_coeff scales base heat transfer (1/R_th), and increases with movement
            cooling_coeff = (1.0 / Config.R_TH) * (1.0 + 0.25 * min(abs(vel), 1.0))
            # Use a weak nonlinearity so cooling becomes stronger for larger temp differences
            # Ensure sign is preserved (heat flow direction).
            if deltaT == 0:
                cooling = 0.0
            else:
                cooling = cooling_coeff * (abs(deltaT) ** 1.08) * np.sign(deltaT)

            # --- Temperature update ---
            now = time.time()
            with self.lock:
                last_time = self.latest_time.get(name, now)
            dt = now - last_time
            if dt <= 0:
                dt = self.dt  # fallback to publish interval

            # dT = (heat_in - cooling_out) * dt / C_th
            # Note: cooling is positive when temp > ambient (i.e., it removes heat)
            # so we subtract cooling here (cooling is positive when removing heat)
            with self.lock:
                T_new = (
                    self.latest_temp.get(name, Config.T_AMBIENT)
                    + (heat - cooling) * dt / Config.C_TH
                )
                # safety cap: avoid temperatures > reasonable extreme (protect from runaway due to bugs)
                # This cap is generous; tune as needed per hardware.
                T_new = float(np.clip(T_new, -40.0, 200.0))
                self.latest_temp[name] = T_new
                self.latest_time[name] = now

            # --- Logging ---
            prev_pos = self.prev_positions.get(name, curr_pos)
            movement_desc = HelperFunctions.get_movement_description(
                name, curr_pos, prev_pos
            )
            movement_delta = abs(curr_pos - prev_pos)

            if movement_delta > 1e-4 or abs(vel) > 1e-4 or abs(eff_raw) > 1e-2:
                self.file_logger.info(
                    f"Joint: {name}, "
                    f"Initial Pos: {prev_pos:.4f}, "
                    f"Current Pos: {curr_pos:.4f}, "
                    f"Movement: {movement_desc}, "
                    f"Velocity: {vel:.4f}, "
                    f"Effort(raw): {eff_raw:.4f}, "
                    f"Torque(Nm): {torque_motor:.4f}, "
                    f"P_cu(W): {P_cu:.4f}, "
                    f"P_mech_loss(W): {P_mech_loss:.4f}, "
                    f"TotalHeat(W): {heat:.4f}, "
                    f"Temp(°C): {self.latest_temp[name]:.2f}"
                )

            self.prev_positions[name] = curr_pos
            self.latest_effort[name] = torque_motor
            self.latest_velocity[name] = vel

    def publish_1D_joint_position(self, joint_names, amplitude):
        """Move specified joints once in one direction."""
        self.active_joints = set(joint_names)
        # total_duration = Config.ITERATIONS / Config.SINE_FREQUENCY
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

        time.sleep(3)

        self.active_joints = set()

    def grab_object(self, joint, movement, amplitude, extra):
        # Separate fingers and thumb
        finger_joints = [f"{joint}{i}" for i in range(0, 12) if i not in [0, 4, 8]]
        thumb_joints = [f"{joint}{i}" for i in range(13, 16)]

        self.publish_1D_joint_position([f"{joint}12"], amplitude)

        # Gradual thumb closure
        for step in np.linspace(*movement):
            self.publish_1D_joint_position(thumb_joints, step)
            time.sleep(0.05)
            # time.sleep(2)

        if extra["active"]:
            self.publish_1D_joint_position([extra["joint"]], extra["amplitude"])

        # Gradual finger closure
        for step in np.linspace(*movement):
            self.publish_1D_joint_position(finger_joints, step)
            time.sleep(0.05)
            # time.sleep(2)

    def release_object(self, joint, movement, amplitude):
        # Separate fingers and thumb
        finger_joints = [f"{joint}{i}" for i in range(0, 12) if i not in [0, 4, 8]]
        thumb_joints = [f"{joint}{i}" for i in range(13, 16)]

        # Gradual thumb openning
        for step in np.linspace(*movement):
            self.publish_1D_joint_position(thumb_joints, step)
            time.sleep(0.05)
            # time.sleep(2)

        self.publish_1D_joint_position([f"{joint}{12}"], amplitude)

        # Gradual fingers openning
        for step in np.linspace(*movement):
            self.publish_1D_joint_position(finger_joints, step)
            time.sleep(0.05)
            # time.sleep(2)

    def move_to_default_pose(self):
        """Move all joints back to their default position instantly"""
        self.joint_command.header.stamp = self.get_clock().now().to_msg()
        self.joint_command.position = (
            HelperFunctions.get_default_joint_position().tolist()
        )
        if HelperFunctions.is_valid_joint_command(self, self.joint_command):
            self.publisher_.publish(self.joint_command)

    def move_mustard(self):
        time.sleep(5)

        self.get_logger().info("reach the mustard..")
        self.publish_1D_joint_position(["right_joint_1"], -0.4)
        self.publish_1D_joint_position(["right_joint_4"], -0.6)
        self.publish_1D_joint_position(["right_joint_2"], 0.175)
        self.capture_annotated_frame("reaching mustard")  # NEW

        self.get_logger().info("grab the mustard..")
        self.publish_1D_joint_position(["right_joint_7"], 0.175)
        self.grab_object("right_hand_joint_", (0, 0.25, 8), 2, {"active": False})
        self.capture_annotated_frame("grabbing mustard")  # NEW
        time.sleep(0.5)
        # time.sleep(2)

        self.get_logger().info("lift the mustard..")
        self.publish_1D_joint_position(["right_joint_4"], 0.6)
        self.capture_annotated_frame("lifting mustard")  # NEW
        time.sleep(0.5)
        # time.sleep(2)

        self.get_logger().info("move the mustard..")
        self.publish_1D_joint_position(["right_joint_2"], -0.3)
        self.publish_1D_joint_position(["right_joint_4"], -0.6)
        self.capture_annotated_frame("moving mustard")  # NEW
        time.sleep(0.5)
        # time.sleep(2)

        self.get_logger().info("release the mustard..")
        self.publish_1D_joint_position(["right_joint_7"], -0.175)
        self.release_object("right_hand_joint_", (-0.25, 0.0, 8), -2)
        self.publish_1D_joint_position(["right_joint_4"], 0.8)
        self.capture_annotated_frame("releasing mustard")  # NEW
        time.sleep(0.5)
        # time.sleep(2)

        self.get_logger().info("back to default position..")
        self.move_to_default_pose()

        time.sleep(5)

    def move_spam(self):
        time.sleep(5)

        self.get_logger().info("reach the spam..")
        self.publish_1D_joint_position(["left_joint_1"], 0.8)
        self.publish_1D_joint_position(["left_joint_7"], -1.6)
        self.publish_1D_joint_position(["left_joint_4"], 1)
        self.capture_annotated_frame("reaching spam")  # NEW

        self.get_logger().info("grab the spam..")
        self.grab_object(
            "left_hand_joint_",
            (0, 0.25, 5),
            5,
            {"active": True, "joint": "left_joint_4", "amplitude": 0.1},
        )
        self.capture_annotated_frame("grabbing spam")  # NEW
        time.sleep(0.5)
        # time.sleep(2)

        self.get_logger().info("lift the spam..")
        self.publish_1D_joint_position(["left_joint_4"], -0.6)
        self.capture_annotated_frame("lifting spam")  # NEW
        time.sleep(0.5)
        # time.sleep(2)

        self.get_logger().info("move the spam..")
        self.publish_1D_joint_position(["left_joint_2"], -0.3)
        self.publish_1D_joint_position(["left_joint_4"], 0.6)
        self.capture_annotated_frame("moving spam")  # NEW
        time.sleep(0.5)
        # time.sleep(2)

        self.get_logger().info("release the spam..")
        self.release_object("left_hand_joint_", (-0.25, 0.0, 5), -5)
        self.publish_1D_joint_position(["left_joint_7"], 1.6)
        self.publish_1D_joint_position(["left_joint_4"], -1.0)
        self.capture_annotated_frame("releasing spam")  # NEW
        time.sleep(0.5)
        # time.sleep(2)

        self.get_logger().info("back to default position..")
        self.move_to_default_pose()

        time.sleep(5)

    def publish_1D_joint_position_stepwise(
        self, joint_names, amplitude, num_steps=5, pause_time=3.0
    ):
        """
        Move specified joints gradually in multiple steps.

        Args:
            joint_names: List of joint names to move
            amplitude: Total amplitude/radians to move
            num_steps: Number of steps to divide the movement (default: 5)
            pause_time: Time to pause between steps in seconds (default: 3.0)
        """
        self.active_joints = set(joint_names)
        joint_indices = [Config.JOINTS_NAME.index(name) for name in joint_names]
        initial_positions = self.default_position[joint_indices].copy()

        # Calculate step size
        step_size = amplitude / num_steps

        # Execute each step
        for step in range(1, num_steps + 1):
            # Calculate cumulative position for this step
            cumulative_amplitude = step_size * step
            new_positions = initial_positions + cumulative_amplitude

            # Apply to default positions
            for idx, joint_idx in enumerate(joint_indices):
                self.default_position[joint_idx] = new_positions[idx]

            # Publish the command
            self.joint_command.header.stamp = self.get_clock().now().to_msg()
            self.joint_command.name = Config.JOINTS_NAME
            self.joint_command.position = self.default_position.tolist()
            self.joint_command.velocity = [0.0] * Config.JOINTS_COUNT

            if HelperFunctions.is_valid_joint_command(self, self.joint_command):
                self.publisher_.publish(self.joint_command)

            self.get_logger().info(
                f"Step {step}/{num_steps}: Moving {joint_names} by {cumulative_amplitude:.4f} rad"
            )

            # Pause between steps (except after the last step)
            if step < num_steps:
                time.sleep(pause_time)
            else:
                # Small delay after final step for stabilization
                time.sleep(1.0 / Config.PUBLISH_FREQUENCY)

        self.active_joints = set()

    def simple_move(self):
        """Simple left arm movement: raise, move left, stop - with stepwise execution"""
        time.sleep(5)
        self.get_logger().info("Starting simple left arm movement...")

        # Raise left arm - divided into 5 steps with 3 second pauses
        self.get_logger().info("Raising arm...")
        self.publish_1D_joint_position_stepwise(
            ["left_joint_1"], 0.3, num_steps=5, pause_time=3.0
        )
        self.publish_1D_joint_position_stepwise(
            ["left_joint_7"], -1.2, num_steps=5, pause_time=3.0
        )
        time.sleep(1.0)

        # Move arm to the left - divided into 5 steps with 3 second pauses
        self.get_logger().info("Moving arm to the left...")
        self.publish_1D_joint_position_stepwise(
            ["left_joint_4"], 0.3, num_steps=5, pause_time=3.0
        )
        self.publish_1D_joint_position_stepwise(
            ["left_joint_2"], -0.4, num_steps=5, pause_time=3.0
        )
        time.sleep(1.0)

        self.get_logger().info("Movement sequence complete!")
        time.sleep(5)

    def execute_robot_motions(self):
        """Execute the robot motion sequence"""
        # self.move_mustard()
        # self.move_spam()
        self.simple_move()

def main():
    rclpy.init()

    # Define the folder path for the source RGB images
    # NOTE: You must ensure this path is correct for your file structure
    SOURCE_RGB_FOLDER = os.path.expanduser(
        "/home/nadeen/ETRI-Dual-Hand-Arm-Robot/camera_frames/alot_of_pix/cleaned"
    )

    # Create nodes
    # command_node = CommandProcessor()
    image_node = ImageProcessor()

    # Link them together
    # command_node.set_image_processor(image_node)

    # Create separate executors for each node
    from rclpy.executors import SingleThreadedExecutor

    # command_executor = SingleThreadedExecutor()
    image_executor = SingleThreadedExecutor()

    # command_executor.add_node(command_node)
    image_executor.add_node(image_node)

    # Spin image node in separate thread (handles callbacks)
    image_thread = threading.Thread(target=image_executor.spin, daemon=True)
    image_thread.start()

    # Spin command node in separate thread (handles temperature callbacks)
    # command_spin_thread = threading.Thread(target=command_executor.spin, daemon=True)
    # command_spin_thread.start()

    try:
        # Wait for nodes to initialize and start receiving data
        print("Waiting for initialization...")
        time.sleep(2.0)

        # Execute robot motions in main thread
        print("Starting offline image processing...")
        # command_node.execute_robot_motions()
        
        # --- OFFLINE PROCESSING CALL ---
        # NOTE: This line assumes you implement a 'process_images_from_folder' 
        # method in the ImageProcessor class (as suggested in the prior answer).
        image_node.process_images_from_folder(SOURCE_RGB_FOLDER)
        # -----------------------------

        # Keep alive for a bit after motions complete
        print("Processing complete, waiting for final captures...")
        time.sleep(2.0)

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        # Cleanup
        print("Shutting down...")
        # command_executor.shutdown()
        image_executor.shutdown()
        # command_node.destroy_node()
        image_node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()

        # command_spin_thread.join(timeout=1)
        image_thread.join(timeout=1)

if __name__ == "__main__":
    main()
