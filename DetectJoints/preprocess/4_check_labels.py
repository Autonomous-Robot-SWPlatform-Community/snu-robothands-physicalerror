import os

train_labels = "/home/nadeen/simple_dataset/labels/train"
val_labels = "/home/nadeen/simple_dataset/labels/val"

def check_and_fix_labels(folder):
    txt_files = [f for f in os.listdir(folder) if f.endswith('.txt')]
    print(f"\nChecking {len(txt_files)} files in {folder}")
    
    errors = []
    fixed = 0
    
    for txt_file in txt_files:
        txt_path = os.path.join(folder, txt_file)
        
        with open(txt_path, "r") as f:
            lines = f.readlines()
        
        if not lines:
            errors.append(f"{txt_file}: Empty file")
            continue
        
        line = lines[0].strip()
        values = line.split()
        
        # Check number of columns
        if len(values) != 71:
            errors.append(f"{txt_file}: Has {len(values)} columns, expected 71")
            continue
        
        # Check for negative values
        try:
            nums = [float(v) for v in values]
            
            # Check if any values are negative (except class which should be 0)
            has_negative = any(n < 0 for n in nums[1:])  # Skip class ID
            
            if has_negative:
                errors.append(f"{txt_file}: Has negative values")
                # Try to fix by clipping to 0
                nums = [max(0, n) for n in nums]
                
                # Write fixed version
                with open(txt_path, "w") as f:
                    f.write(" ".join(str(n) for n in nums))
                fixed += 1
                
        except ValueError:
            errors.append(f"{txt_file}: Contains non-numeric values")
    
    print(f"Fixed {fixed} files with negative values")
    
    if errors:
        print(f"\nFound {len(errors)} errors:")
        for err in errors[:10]:  # Show first 10
            print(f"  - {err}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")
    else:
        print("All files look good! ✅")

check_and_fix_labels(train_labels)
check_and_fix_labels(val_labels)




# import os

# # Paths
# train_labels = "/home/nadeen/dataset/labels/train"
# val_labels = "/home/nadeen/dataset/labels/val"
# train_images = "/home/nadeen/dataset/images/train"
# val_images = "/home/nadeen/dataset/images/val"

# # Expected columns in YOLOpose TXT file (class + 22 keypoints × 3)
# EXPECTED_COLUMNS = 71

# def clean_labels(labels_folder, images_folder):
#     txt_files = [f for f in os.listdir(labels_folder) if f.endswith('.txt')]
#     removed_count = 0

#     for txt_file in txt_files:
#         txt_path = os.path.join(labels_folder, txt_file)
#         base_name = os.path.splitext(txt_file)[0]

#         try:
#             with open(txt_path, "r") as f:
#                 lines = f.readlines()

#             # Empty file or wrong number of columns
#             if not lines or len(lines[0].strip().split()) != EXPECTED_COLUMNS:
#                 raise ValueError("Empty or wrong column count")

#             # Check for negative values (skip class ID)
#             values = [float(x) for x in lines[0].strip().split()]
#             if any(v < 0 for v in values[1:]):
#                 raise ValueError("Negative values found")

#         except Exception as e:
#             # Delete TXT file
#             os.remove(txt_path)
#             removed_count += 1
#             print(f"❌ Removed {txt_path} ({e})")

#             # Delete corresponding image
#             for ext in [".png", ".jpg", ".jpeg"]:
#                 img_path = os.path.join(images_folder, base_name + ext)
#                 if os.path.exists(img_path):
#                     os.remove(img_path)
#                     print(f"❌ Removed {img_path}")

#     print(f"\n✅ Done! Removed {removed_count} problematic label/image pairs.")

# # Run for train and val
# clean_labels(train_labels, train_images)
# clean_labels(val_labels, val_images)