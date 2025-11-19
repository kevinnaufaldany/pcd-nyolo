from pathlib import Path
import shutil

# Configuration
CLASS_NAMES = ['Acuminata', 'Adansonii', 'Esqueleto']

def extract_class_from_filename(filename):
    """Extract class from filename prefix"""
    prefix = filename.split('_')[0]
    
    if prefix.startswith('Ac'):
        return 'Acuminata'
    elif prefix.startswith('Ad'):
        return 'Adansonii'
    elif prefix.startswith('E'):
        return 'Esqueleto'
    else:
        return None

def split_folder(source_folder, output_folder, split_name):
    """Split images in folder by class"""
    # Create output directories
    for class_name in CLASS_NAMES:
        class_dir = output_folder / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all jpg files
    image_files = list(source_folder.glob('*.jpg'))
    print(f"Found {len(image_files)} images in {source_folder}")
    
    class_counts = {class_name: 0 for class_name in CLASS_NAMES}
    errors = 0
    
    for img_file in sorted(image_files):
        class_name = extract_class_from_filename(img_file.name)
        
        if class_name is None:
            errors += 1
            continue
        
        # Copy to class folder
        dest_file = output_folder / class_name / img_file.name
        shutil.copy2(img_file, dest_file)
        class_counts[class_name] += 1
    
    print(f"✅ Split complete:")
    for class_name in CLASS_NAMES:
        print(f"  - {class_name}: {class_counts[class_name]} images")
    if errors > 0:
        print(f"⚠️  Errors: {errors}")
    
    return class_counts

print("\n" + "=" * 80)
print("DATASET SPLIT UTILITY - Organize images by class")
print("=" * 80)

# ============================================================================
# 1. SPLIT ORIGINAL DATASET - train
# ============================================================================
print("\n📁 TASK 1: Splitting dataset/original/train...")
print("-" * 80)

split_folder(
    Path('dataset/original/train'),
    Path('dataset/original/train_split'),
    'train'
)

# ============================================================================
# 2. SPLIT ORIGINAL DATASET - valid
# ============================================================================
print("\n📁 TASK 2: Splitting dataset/original/valid...")
print("-" * 80)

split_folder(
    Path('dataset/original/valid'),
    Path('dataset/original/valid_split'),
    'valid'
)

# ============================================================================
# 3. SPLIT ORIGINAL DATASET - test
# ============================================================================
print("\n📁 TASK 3: Splitting dataset/original/test...")
print("-" * 80)

split_folder(
    Path('dataset/original/test'),
    Path('dataset/original/test_split'),
    'test'
)

# ============================================================================
# 4. SPLIT SEGMENTED DATASET - test
# ============================================================================
print("\n📁 TASK 4: Splitting dataset/segmented/test...")
print("-" * 80)

split_folder(
    Path('dataset/segmented/test'),
    Path('dataset/segmented/test_split'),
    'test'
)

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("✅ ALL SPLITS COMPLETED!")
print("=" * 80)

print("\n📂 Original Dataset (now split by class):")
print(f"  dataset/original/train_split/Acuminata/, Adansonii/, Esqueleto/")
print(f"  dataset/original/valid_split/Acuminata/, Adansonii/, Esqueleto/")
print(f"  dataset/original/test_split/Acuminata/, Adansonii/, Esqueleto/")

print(f"\n📂 Segmented Dataset:")
print(f"  dataset/segmented/train/ ✓ (already split)")
print(f"  dataset/segmented/test_split/Acuminata/, Adansonii/, Esqueleto/")
print(f"  dataset/segmented/val_split/Acuminata/, Adansonii/, Esqueleto/")

print("\n" + "=" * 80)