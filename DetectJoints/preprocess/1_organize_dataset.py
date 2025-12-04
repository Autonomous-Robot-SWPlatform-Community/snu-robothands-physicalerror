import os
import shutil
from glob import glob
import random

src_folder = "/home/nadeen/ETRI-Dual-Hand-Arm-Robot/camera_frames/simple_move_annotations/dataset"
train_img_folder = "/home/nadeen/simple_dataset/images/train"
val_img_folder = "/home/nadeen/simple_dataset/images/val"
train_label_folder = "/home/nadeen/simple_dataset/labels/train"
val_label_folder = "/home/nadeen/simple_dataset/labels/val"

os.makedirs(train_img_folder, exist_ok=True)
os.makedirs(val_img_folder, exist_ok=True)
os.makedirs(train_label_folder, exist_ok=True)
os.makedirs(val_label_folder, exist_ok=True)

images = glob(os.path.join(src_folder, "rgb_*.png"))
random.shuffle(images)
split_idx = int(0.8 * len(images))
train_images = images[:split_idx]
val_images = images[split_idx:]

def move_image_and_label(img_path, img_dest, label_dest):
    base = os.path.basename(img_path)
    number = base.replace("rgb_", "").replace(".png", "")  # Extract number
    label_name = f"yaml_{number}.yaml"
    label_path = os.path.join(src_folder, label_name)
    
    shutil.copy(img_path, img_dest)
    if os.path.exists(label_path):
        shutil.copy(label_path, label_dest)

for img in train_images:
    move_image_and_label(img, train_img_folder, train_label_folder)

for img in val_images:
    move_image_and_label(img, val_img_folder, val_label_folder)
