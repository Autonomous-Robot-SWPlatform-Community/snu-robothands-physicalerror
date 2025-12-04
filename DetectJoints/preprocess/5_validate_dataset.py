import os
from pathlib import Path

def validate_yolo_pose_dataset(dataset_path):
    """
    Validates YOLO pose dataset structure and label format
    """
    dataset_path = Path(dataset_path)
    
    # Check directory structure
    required_dirs = [
        dataset_path / "images" / "train",
        dataset_path / "images" / "val",
        dataset_path / "labels" / "train",
        dataset_path / "labels" / "val"
    ]
    
    print("=" * 60)
    print("YOLO POSE DATASET VALIDATION")
    print("=" * 60)
    
    for dir_path in required_dirs:
        if dir_path.exists():
            print(f"✓ Found: {dir_path}")
        else:
            print(f"✗ Missing: {dir_path}")
            return
    
    # Check train set
    print("\n" + "=" * 60)
    print("CHECKING TRAIN SET")
    print("=" * 60)
    
    train_img_dir = dataset_path / "images" / "train"
    train_lbl_dir = dataset_path / "labels" / "train"
    
    # Get all images and labels
    image_files = sorted([f.stem for f in train_img_dir.glob("*.png")])
    label_files = sorted([f.stem for f in train_lbl_dir.glob("*.txt")])
    
    print(f"\nFound {len(image_files)} images")
    print(f"Found {len(label_files)} labels")
    
    # Check filename matching
    print("\n--- Filename Matching ---")
    missing_labels = set(image_files) - set(label_files)
    missing_images = set(label_files) - set(image_files)
    
    if missing_labels:
        print(f"✗ {len(missing_labels)} images missing labels:")
        for name in list(missing_labels)[:5]:
            print(f"  - {name}.png has no {name}.txt")
        if len(missing_labels) > 5:
            print(f"  ... and {len(missing_labels) - 5} more")
    
    if missing_images:
        print(f"✗ {len(missing_images)} labels without images:")
        for name in list(missing_images)[:5]:
            print(f"  - {name}.txt has no {name}.png")
    
    if not missing_labels and not missing_images:
        print(f"✓ All {len(image_files)} images have matching label files")
    
    # Validate label format
    print("\n--- Label Format Validation ---")
    valid_count = 0
    invalid_count = 0
    
    for label_file in list(train_lbl_dir.glob("*.txt"))[:5]:  # Check first 5
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        if not lines:
            print(f"✗ {label_file.name}: Empty file")
            invalid_count += 1
            continue
        
        for line_num, line in enumerate(lines, 1):
            parts = line.strip().split()
            
            # Expected format: class x y w h + 22 keypoints * 3 values = 5 + 66 = 71 values
            expected_values = 5 + (22 * 3)  # 71 total
            
            if len(parts) != expected_values:
                print(f"✗ {label_file.name} line {line_num}: Expected {expected_values} values, got {len(parts)}")
                invalid_count += 1
                continue
            
            # Check if all values are numeric
            try:
                values = [float(v) for v in parts]
                
                # Validate ranges
                class_id = int(values[0])
                x, y, w, h = values[1:5]
                
                issues = []
                if not (0 <= x <= 1):
                    issues.append(f"x_center={x:.3f} outside [0,1]")
                if not (0 <= y <= 1):
                    issues.append(f"y_center={y:.3f} outside [0,1]")
                if not (0 <= w <= 1):
                    issues.append(f"width={w:.3f} outside [0,1]")
                if not (0 <= h <= 1):
                    issues.append(f"height={h:.3f} outside [0,1]")
                
                # Check keypoints
                for i in range(22):
                    kpt_x = values[5 + i*3]
                    kpt_y = values[5 + i*3 + 1]
                    kpt_v = values[5 + i*3 + 2]
                    
                    if not (0 <= kpt_x <= 1):
                        issues.append(f"kpt{i}_x={kpt_x:.3f} outside [0,1]")
                    if not (0 <= kpt_y <= 1):
                        issues.append(f"kpt{i}_y={kpt_y:.3f} outside [0,1]")
                    if kpt_v not in [0, 1, 2]:
                        issues.append(f"kpt{i}_visibility={kpt_v} not in [0,1,2]")
                
                if issues:
                    print(f"✗ {label_file.name} line {line_num}:")
                    for issue in issues[:3]:  # Show first 3 issues
                        print(f"    {issue}")
                    invalid_count += 1
                else:
                    print(f"✓ {label_file.name} line {line_num}: Valid")
                    valid_count += 1
                    
            except ValueError as e:
                print(f"✗ {label_file.name} line {line_num}: Non-numeric values found")
                invalid_count += 1
    
    print(f"\n{valid_count} valid labels, {invalid_count} invalid labels (checked first 5 files)")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    if missing_labels or missing_images:
        print("✗ ISSUE: Filename mismatch between images and labels")
        print("  FIX: Ensure each .png has a matching .txt with the same name")
    
    if invalid_count > 0:
        print("✗ ISSUE: Invalid label format detected")
        print("  FIX: Check label values are normalized [0-1] and format is correct")
    
    if not missing_labels and not missing_images and invalid_count == 0:
        print("✓ Dataset structure looks good!")
        print("\nIf training still fails, the issue may be with the .cache files.")
        print("Try deleting them:")
        print("  rm /home/nadeen/simple_dataset/labels/train.cache")
        print("  rm /home/nadeen/simple_dataset/labels/val.cache")

if __name__ == "__main__":
    dataset_path = "/home/nadeen/simple_dataset"
    validate_yolo_pose_dataset(dataset_path)
