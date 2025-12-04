import os
import yaml

# Paths - these folders already contain your YAML files
train_labels = "/home/nadeen/simple_dataset/labels/train"
val_labels = "/home/nadeen/simple_dataset/labels/val"

def convert_yaml_to_txt(folder):
    converted_count = 0
    
    # Find all YAML files in the folder
    yaml_files = [f for f in os.listdir(folder) if f.endswith('.yaml')]
    
    print(f"Found {len(yaml_files)} YAML files in {folder}")
    
    for yaml_name in yaml_files:
        base_name = os.path.splitext(yaml_name)[0]
        yaml_path = os.path.join(folder, yaml_name)

        # Load YAML
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)

        # Check if data is a list and has at least one element
        if isinstance(data, list) and len(data) > 0:
            # Get the first annotation
            annotation = data[0]
            
            # Extract keypoints
            if 'keypoints' in annotation:
                keypoints = annotation['keypoints']
                bbox = annotation.get('bbox', [])
                
                # YOLO format: class x_center y_center width height keypoints...
                line = ["0"]  # class ID
                
                # Add bbox
                if bbox:
                    line += [str(coord) for coord in bbox]
                
                # Add keypoints (x, y, visibility)
                for x, y, v in keypoints:
                    line += [str(x), str(y), str(v)]

                # Save TXT in the same folder
                txt_file = os.path.join(folder, base_name + ".txt")
                with open(txt_file, "w") as out:
                    out.write(" ".join(line))
                converted_count += 1
            else:
                print(f"No 'keypoints' key found in {yaml_name}")
        else:
            print(f"Unexpected data format in {yaml_name}")
    
    print(f"Converted {converted_count} files in {folder}\n")
    return converted_count

# Convert files in both folders
train_count = convert_yaml_to_txt(train_labels)
val_count = convert_yaml_to_txt(val_labels)

print(f"Done! Train: {train_count}, Val: {val_count}")