"""
CREATE SEGMENTED IMAGES FOR CLASSIFICATION
- Gaussian blur
- HSV color range thresholding (green)
- Morfologi Open + Close
- Connected components filtering (area minimum)
- Bitwise AND
- Hasil: hanya objek saja (background = black)
- Label: hanya class name
"""

import cv2
import numpy as np
from pathlib import Path
import shutil

class SegmentationProcessor:
    """Advanced segmentation with HSV + morfologi"""
    
    def __init__(self):
        # HSV range untuk warna hijau (tanaman)
        # Sesuaikan range ini sesuai dengan dataset Anda
        self.lower_green = np.array([35, 40, 40])      # Lower HSV
        self.upper_green = np.array([90, 255, 255])    # Upper HSV
        self.min_area = 500                             # Minimum area untuk filter
    
    def process(self, image, mask=None):
        """
        Segmentasi menggunakan HSV + morfologi
        
        Args:
            image: Original image (BGR)
            mask: Optional pre-computed binary mask
        
        Returns:
            segmented: Segmented image (hanya object, background=black)
            clean: Binary mask yang digunakan
        """
        # 1) Gaussian blur
        blur = cv2.GaussianBlur(image, (5, 5), 0)
        
        # 2) Convert ke HSV dan threshold warna hijau
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        hsv_mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        
        # 3) Morfologi Open + Close
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # 4) Filter area kecil (connected components)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(hsv_mask, connectivity=8)
        clean = np.zeros_like(hsv_mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= self.min_area:
                clean[labels == i] = 255
        
        # 5) Terapkan mask ke gambar asli (Bitwise AND)
        segmented = cv2.bitwise_and(image, image, mask=clean)
        
        return segmented, clean

def create_segmented_images():
    """
    Workflow:
    1. Gaussian blur
    2. HSV thresholding untuk warna hijau
    3. Morfologi Open + Close
    4. Connected components filtering (area minimum)
    5. Bitwise AND
    6. Result: hanya objek (background = black)
    7. Extract class dari label
    8. Organize by class folder
    """
    
    # Initialize processor
    processor = SegmentationProcessor()
    
    # Using existing train/valid/test structure
    root_path = Path('.')
    output_path = Path('dataset') / 'segmented_images_classification'
    
    # Class names
    CLASS_NAMES = ['Acuminata', 'Adansonii', 'Esqueleto']
    
    # Map class names to IDs
    CLASS_NAME_TO_ID = {
        'Acuminata': 0,
        'Adansonii': 1,
        'Esqueleto': 2
    }
    
    # Create output structure: output_path/train/class_name, output_path/val/class_name
    for split in ['train', 'valid', 'test']:
        for class_name in CLASS_NAMES:
            (output_path / split / class_name).mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("CREATE SEGMENTED IMAGES FOR CLASSIFICATION")
    print("=" * 80)
    print("\nWorkflow:")
    print("  1. Gaussian blur (5x5)")
    print("  2. HSV thresholding (warna hijau)")
    print("  3. Morfologi Open + Close (7x7 kernel, 2 iterasi)")
    print("  4. Connected components filtering (area >= 500 px)")
    print("  5. Bitwise AND")
    print("  6. Result: hanya objek (background = black)")
    print(f"\nClass Names: {CLASS_NAMES}")
    print(f"\nUsing dataset structure: train/valid/test")
    print("=" * 80)
    
    for split in ['train', 'valid', 'test']:
        labels_dir = root_path / split / 'labels'
        images_dir = root_path / split / 'images'
        output_split_dir = output_path / split
        
        if not labels_dir.exists():
            print(f"\n!! {split} labels not found")
            continue
        
        label_files = sorted(labels_dir.glob('*.txt'))
        print(f"\n{split.upper()}: {len(label_files)} images")
        
        successful = 0
        failed = 0
        
        for label_file in label_files:
            img_name = label_file.stem + '.jpg'
            img_file = images_dir / img_name
            
            if not img_file.exists():
                print(f"  !! Image not found: {img_name}")
                failed += 1
                continue
            
            # Find mask - cari di dataset/masks atau di subfolder
            # Try multiple locations
            mask_file = Path('dataset/masks') / (label_file.stem + '.png')
            if not mask_file.exists():
                mask_file = Path('dataset/masks') / (label_file.stem + '.jpg')
            if not mask_file.exists():
                # Try original images folder
                for mask_ext in ['.png', '.jpg', '.JPG', '.PNG']:
                    mask_file = images_dir / (label_file.stem + mask_ext)
                    if mask_file.exists():
                        break
            
            if not mask_file.exists():
                print(f"  !! Mask not found: {img_name}")
                failed += 1
                continue
            
            # Read original image
            orig_img = cv2.imread(str(img_file))
            if orig_img is None:
                print(f"  !! Cannot read image: {img_name}")
                failed += 1
                continue
            
            # Apply segmentation menggunakan HSV + morfologi
            segmented_img, clean_mask = processor.process(orig_img)
            
            # Extract class dari filename (prefix sebelum underscore)
            # Contoh: Ac_T-105-_jpg.rf.edb02f949034da6c0052fde0cee2ef54.txt → Ac → Acuminata
            # Ad → Adansonii, E/Es/Eq → Esqueleto
            filename_prefix = label_file.stem.split('_')[0]
            
            # Map prefix ke class name
            if filename_prefix.startswith('Ac'):
                class_name = 'Acuminata'
                class_id = 0
            elif filename_prefix.startswith('Ad'):
                class_name = 'Adansonii'
                class_id = 1
            elif filename_prefix.startswith('E'):  # Es, Eq, atau E
                class_name = 'Esqueleto'
                class_id = 2
            else:
                print(f"  !! Unknown prefix: {filename_prefix} in {label_file.name}")
                failed += 1
                continue
            
            # Save segmented image ke class folder
            output_img_file = output_split_dir / class_name / img_name
            cv2.imwrite(str(output_img_file), segmented_img)
            
            print(f"  OK {img_name} -> {class_name}")
            successful += 1
        
        print(f"  Successful: {successful}, Failed: {failed}")
        
        # Count images per class
        print(f"\n  {split.upper()} - Images per class:")
        for class_name in CLASS_NAMES:
            class_dir = output_split_dir / class_name
            count = len(list(class_dir.glob('*.jpg')))
            print(f"    - {class_name}: {count} images")
    
    print("\n" + "=" * 80)
    print("✅ DONE!")
    print("=" * 80)
    print(f"\nOutput: {output_path}")
    print("\nStructure:")
    print(f"  {output_path}/train/Acuminata/")
    print(f"  {output_path}/train/Adansonii/")
    print(f"  {output_path}/train/Esqueleto/")
    print(f"  {output_path}/valid/Acuminata/")
    print(f"  {output_path}/valid/Adansonii/")
    print(f"  {output_path}/valid/Esqueleto/")
    print(f"  {output_path}/test/Acuminata/")
    print(f"  {output_path}/test/Adansonii/")
    print(f"  {output_path}/test/Esqueleto/")
    print("\nReady for classification training!")
    print("=" * 80)

if __name__ == "__main__":
    create_segmented_images()
