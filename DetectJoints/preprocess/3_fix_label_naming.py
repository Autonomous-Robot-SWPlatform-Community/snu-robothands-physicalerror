import os
import shutil
from pathlib import Path

def fix_label_filenames(dataset_path, dry_run=True):
    """
    Renames label files from yaml_XXXXXX.txt to rgb_XXXXXX.txt to match image filenames
    
    Args:
        dataset_path: Path to simple_dataset root
        dry_run: If True, only shows what would be renamed without actually doing it
    """
    dataset_path = Path(dataset_path)
    
    for split in ['train', 'val']:
        print(f"\n{'='*60}")
        print(f"Processing {split.upper()} set")
        print(f"{'='*60}")
        
        img_dir = dataset_path / "images" / split
        lbl_dir = dataset_path / "labels" / split
        
        # Get all images
        images = {f.stem: f for f in img_dir.glob("*.png")}
        print(f"Found {len(images)} images")
        
        # Get all labels
        labels = {f.stem: f for f in lbl_dir.glob("*.txt")}
        print(f"Found {len(labels)} labels")
        
        # Find matching pairs by number
        renamed_count = 0
        not_found_count = 0
        
        for label_stem, label_path in labels.items():
            # Extract number from yaml_XXXXXX
            if label_stem.startswith('yaml_'):
                number = label_stem.replace('yaml_', '')
                new_stem = f'rgb_{number}'
                
                # Check if corresponding image exists
                if new_stem in images:
                    new_label_path = lbl_dir / f'{new_stem}.txt'
                    
                    if dry_run:
                        print(f"  Would rename: {label_path.name} -> {new_label_path.name}")
                    else:
                        shutil.move(str(label_path), str(new_label_path))
                        print(f"  ✓ Renamed: {label_path.name} -> {new_label_path.name}")
                    
                    renamed_count += 1
                else:
                    print(f"  ✗ No matching image for: {label_path.name} (looking for {new_stem}.png)")
                    not_found_count += 1
        
        print(f"\n{split.upper()} Summary:")
        print(f"  - {renamed_count} labels {'would be' if dry_run else 'were'} renamed")
        if not_found_count > 0:
            print(f"  - {not_found_count} labels have no matching images")
        
        # Check remaining mismatches
        if not dry_run:
            remaining_labels = {f.stem for f in lbl_dir.glob("*.txt")}
            remaining_images = {f.stem for f in img_dir.glob("*.png")}
            
            missing_labels = remaining_images - remaining_labels
            if missing_labels:
                print(f"\n  ⚠ Still {len(missing_labels)} images without labels:")
                for name in list(missing_labels)[:5]:
                    print(f"    - {name}.png")
    
    print(f"\n{'='*60}")
    if dry_run:
        print("DRY RUN - No files were actually renamed")
        print("Run with dry_run=False to apply changes")
    else:
        print("DONE! Files have been renamed")
        print("\nNext steps:")
        print("1. Delete cache files:")
        print("   rm /home/nadeen/simple_dataset/labels/train.cache")
        print("   rm /home/nadeen/simple_dataset/labels/val.cache")
        print("2. Run training again")
    print(f"{'='*60}")

if __name__ == "__main__":
    dataset_path = "/home/nadeen/simple_dataset"
    
    # First run in dry-run mode to see what will happen
    print("DRY RUN MODE - Showing what would be renamed...")
    fix_label_filenames(dataset_path, dry_run=True)
    
    # Uncomment the line below to actually rename the files
    fix_label_filenames(dataset_path, dry_run=False)
