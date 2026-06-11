import os
import zipfile
import io
import shutil
import random
from pathlib import Path

def main():
    print("=== Starting Data Preparation & Cleaning ===")
    
    # 1. Define paths
    project_root = Path(__file__).resolve().parent.parent
    dataset_dir = project_root / "dataset"
    outer_zip_path = dataset_dir / "Project5_Ag_Crop and weed detection.zip"
    
    raw_extract_dir = dataset_dir / "raw_extracted"
    raw_extract_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if outer zip exists
    if not outer_zip_path.exists():
        print(f"Error: Outer zip file not found at {outer_zip_path}")
        return
        
    print(f"Reading outer zip file: {outer_zip_path}")
    
    # 2. Extract nested zip from outer zip
    nested_zip_name = "Project5_Ag_Crop and weed detection/Project5_Ag_Crop and weed detection.zip"
    
    with zipfile.ZipFile(outer_zip_path, 'r') as outer_zip:
        if nested_zip_name not in outer_zip.namelist():
            print(f"Error: Could not find nested zip '{nested_zip_name}' inside outer zip.")
            # Let's list what is in outer zip in case the path is slightly different
            print("Outer zip file list:", outer_zip.namelist())
            return
            
        print("Extracting nested zip contents...")
        nested_zip_bytes = outer_zip.read(nested_zip_name)
        
    # 3. Extract contents of the nested zip to dataset/raw_extracted
    with zipfile.ZipFile(io.BytesIO(nested_zip_bytes), 'r') as nested_zip:
        nested_zip.extractall(raw_extract_dir)
        print(f"Nested zip extracted successfully to {raw_extract_dir}")
        
    # 4. Find all JPEGs and TXTs
    # Files are extracted under dataset/raw_extracted/agri_data/data/
    data_dir = raw_extract_dir / "agri_data" / "data"
    if not data_dir.exists():
        # Let's scan raw_extract_dir to find where data is
        print("Scanning directory to locate image and label files...")
        candidates = list(raw_extract_dir.glob("**/agri_*.jpeg"))
        if candidates:
            data_dir = candidates[0].parent
        else:
            print("Error: Could not find images in extracted contents.")
            return
            
    print(f"Found data directory: {data_dir}")
    
    images = sorted(list(data_dir.glob("*.jpeg")) + list(data_dir.glob("*.jpg")))
    labels = sorted(list(data_dir.glob("*.txt")))
    
    print(f"Total images found: {len(images)}")
    print(f"Total labels found: {len(labels)}")
    
    # Exclude classes.txt if present in data_dir
    labels = [l for l in labels if l.name != "classes.txt"]
    print(f"Labels excluding classes.txt: {len(labels)}")
    
    # 5. Data cleaning and pairing
    paired_data = []
    missing_labels_count = 0
    missing_images_count = 0
    invalid_labels_count = 0
    
    for img_path in images:
        label_path = data_dir / f"{img_path.stem}.txt"
        
        # If label file does not exist, we'll create an empty label file later
        if not label_path.exists():
            missing_labels_count += 1
            cleaned_boxes = []
        else:
            # Clean label contents
            cleaned_boxes = []
            try:
                with open(label_path, 'r', encoding='utf-8', errors='ignore') as lf:
                    lines = lf.readlines()
                
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        invalid_labels_count += 1
                        continue # Skip malformed box
                    
                    cls_id, x, y, w, h = parts
                    
                    # Convert to numeric values, validate
                    try:
                        cls_id = int(cls_id)
                        x, y, w, h = float(x), float(y), float(w), float(h)
                    except ValueError:
                        # Sometimes class might be 'crop' or 'weed' (though we saw it's usually 0/1)
                        if cls_id == 'crop':
                            cls_id = 0
                        elif cls_id == 'weed':
                            cls_id = 1
                        else:
                            invalid_labels_count += 1
                            continue # Skip if class is invalid
                            
                        try:
                            x, y, w, h = float(x), float(y), float(w), float(h)
                        except ValueError:
                            invalid_labels_count += 1
                            continue
                            
                    # Clip coordinates to [0, 1] as required by YOLO format
                    x = max(0.0, min(1.0, x))
                    y = max(0.0, min(1.0, y))
                    w = max(0.0, min(1.0, w))
                    h = max(0.0, min(1.0, h))
                    
                    cleaned_boxes.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            except Exception as e:
                print(f"Warning reading label {label_path}: {e}")
                invalid_labels_count += 1
                
        paired_data.append((img_path, cleaned_boxes))
        
    print(f"Cleaned labeling stats:")
    print(f" - Images without matching label file: {missing_labels_count} (empty label files will be created)")
    print(f" - Bounding boxes cleaned/validated: {invalid_labels_count} issues resolved or skipped")
    
    # 6. Perform Train (70%), Valid (15%), Test (15%) split
    random.seed(42) # Reproducibility
    random.shuffle(paired_data)
    
    total = len(paired_data)
    train_split = int(0.70 * total)
    val_split = int(0.15 * total) + train_split
    
    train_data = paired_data[:train_split]
    val_data = paired_data[train_split:val_split]
    test_data = paired_data[val_split:]
    
    splits = {
        'train': train_data,
        'valid': val_data,
        'test': test_data
    }
    
    print(f"Split distribution: Train={len(train_data)}, Valid={len(val_data)}, Test={len(test_data)}")
    
    # 7. Create output folders and write files
    for split_name, split_list in splits.items():
        split_img_dir = dataset_dir / split_name / "images"
        split_lbl_dir = dataset_dir / split_name / "labels"
        
        # Ensure directories exist and are clean
        if split_img_dir.exists():
            shutil.rmtree(split_img_dir)
        if split_lbl_dir.exists():
            shutil.rmtree(split_lbl_dir)
            
        split_img_dir.mkdir(parents=True, exist_ok=True)
        split_lbl_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path, boxes in split_list:
            # Copy image
            dest_img_path = split_img_dir / img_path.name
            shutil.copy(img_path, dest_img_path)
            
            # Write label file
            dest_lbl_path = split_lbl_dir / f"{img_path.stem}.txt"
            with open(dest_lbl_path, 'w', encoding='utf-8') as lf:
                lf.write("\n".join(boxes) + ("\n" if boxes else ""))
                
    # 8. Create data.yaml
    data_yaml_content = f"""path: {dataset_dir.as_posix()}
train: train/images
val: valid/images
test: test/images

names:
  0: crop
  1: weed
"""
    
    data_yaml_path = dataset_dir / "data.yaml"
    with open(data_yaml_path, 'w', encoding='utf-8') as yf:
        yf.write(data_yaml_content)
        
    print(f"Written data config to {data_yaml_path}")
    print("=== Data Preparation and Splitting Completed successfully! ===")

if __name__ == "__main__":
    main()
