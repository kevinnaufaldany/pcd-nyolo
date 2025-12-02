"""
Segmentasi seluruh folder
Gunakan script ini untuk segmentasi batch pada folder
Contoh: folder 'test' akan menjadi 'test_segmented'
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
import shutil


class SegmentationProcessor:
    """Advanced segmentation with HSV + morfologi"""
    
    def __init__(self):
        # HSV range untuk warna hijau (tanaman)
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


def get_image_files(folder_path):
    """Dapatkan semua file gambar dalam folder (termasuk subfolder)"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    folder = Path(folder_path)
    
    image_files = []
    for ext in image_extensions:
        image_files.extend(folder.rglob(f"*{ext}"))
        image_files.extend(folder.rglob(f"*{ext.upper()}"))
    
    return sorted(set(image_files))


def segment_folder(input_folder, output_folder=None, save_mask=False, preserve_structure=True):
    """
    Segmentasi semua gambar dalam folder
    
    Args:
        input_folder: Path ke folder input
        output_folder: Path ke folder output (default: input_folder + '_segmented')
        save_mask: Simpan binary mask juga (default: False)
        preserve_structure: Pertahankan struktur subfolder (default: True)
    
    Returns:
        dict: Statistik hasil proses
    """
    input_folder = Path(input_folder)
    
    if not input_folder.exists():
        print(f"[ERROR] Folder tidak ditemukan: {input_folder}")
        return None
    
    # Tentukan output folder
    if output_folder is None:
        output_folder = input_folder.parent / f"{input_folder.name}_segmented"
    else:
        output_folder = Path(output_folder)
    
    # Buat output folder
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Dapatkan semua file gambar
    image_files = get_image_files(input_folder)
    
    if not image_files:
        print(f"[WARNING] Tidak ada gambar ditemukan di: {input_folder}")
        return None
    
    print(f"\n{'='*60}")
    print(f"SEGMENTASI FOLDER")
    print(f"{'='*60}")
    print(f"Input folder  : {input_folder}")
    print(f"Output folder : {output_folder}")
    print(f"Jumlah gambar : {len(image_files)}")
    print(f"Save mask     : {'Ya' if save_mask else 'Tidak'}")
    print(f"{'='*60}\n")
    
    # Inisialisasi processor
    processor = SegmentationProcessor()
    
    # Statistik
    stats = {
        'total': len(image_files),
        'success': 0,
        'failed': 0,
        'failed_files': []
    }
    
    # Proses setiap gambar
    for img_path in tqdm(image_files, desc="Processing", unit="img"):
        try:
            # Baca gambar
            image = cv2.imread(str(img_path))
            if image is None:
                stats['failed'] += 1
                stats['failed_files'].append(str(img_path))
                continue
            
            # Proses segmentasi
            segmented, mask = processor.process(image)
            
            # Tentukan path output
            if preserve_structure:
                # Pertahankan struktur subfolder
                relative_path = img_path.relative_to(input_folder)
                output_path = output_folder / relative_path
            else:
                # Semua file di root output folder
                output_path = output_folder / img_path.name
            
            # Buat parent folder jika perlu
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Simpan hasil segmentasi
            cv2.imwrite(str(output_path), segmented)
            
            # Simpan mask jika diminta
            if save_mask:
                mask_path = output_path.parent / f"{output_path.stem}_mask{output_path.suffix}"
                cv2.imwrite(str(mask_path), mask)
            
            stats['success'] += 1
            
        except Exception as e:
            stats['failed'] += 1
            stats['failed_files'].append(f"{img_path}: {str(e)}")
    
    # Tampilkan hasil
    print(f"\n{'='*60}")
    print("HASIL PROSES")
    print(f"{'='*60}")
    print(f"Total gambar   : {stats['total']}")
    print(f"Berhasil       : {stats['success']}")
    print(f"Gagal          : {stats['failed']}")
    print(f"Output folder  : {output_folder}")
    
    if stats['failed_files']:
        print(f"\nFile yang gagal:")
        for f in stats['failed_files'][:10]:  # Tampilkan max 10
            print(f"  - {f}")
        if len(stats['failed_files']) > 10:
            print(f"  ... dan {len(stats['failed_files']) - 10} file lainnya")
    
    print(f"{'='*60}\n")
    
    return stats


def process_multiple_folders(folders, output_base=None, save_mask=False):
    """
    Proses multiple folder sekaligus
    
    Args:
        folders: List of folder paths
        output_base: Base folder untuk output (default: sama dengan input)
        save_mask: Simpan binary mask
    """
    all_stats = {}
    
    for folder in folders:
        folder = Path(folder)
        if output_base:
            output_folder = Path(output_base) / f"{folder.name}_segmented"
        else:
            output_folder = None
        
        stats = segment_folder(folder, output_folder, save_mask)
        if stats:
            all_stats[str(folder)] = stats
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY - SEMUA FOLDER")
    print("="*60)
    
    total_all = sum(s['total'] for s in all_stats.values())
    success_all = sum(s['success'] for s in all_stats.values())
    failed_all = sum(s['failed'] for s in all_stats.values())
    
    print(f"Total folder   : {len(all_stats)}")
    print(f"Total gambar   : {total_all}")
    print(f"Total berhasil : {success_all}")
    print(f"Total gagal    : {failed_all}")
    print("="*60 + "\n")
    
    return all_stats


def main():
    parser = argparse.ArgumentParser(
        description="Segmentasi seluruh folder gambar",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh penggunaan:
  python segment_folder.py test
      -> Akan membuat folder 'test_segmented'
  
  python segment_folder.py test -o hasil_segmentasi
      -> Output ke folder 'hasil_segmentasi'
  
  python segment_folder.py test --save-mask
      -> Simpan juga binary mask
  
  python segment_folder.py folder1 folder2 folder3
      -> Proses multiple folder sekaligus
        """
    )
    
    parser.add_argument("input", nargs="*", help="Path ke folder input (bisa multiple)")
    parser.add_argument("-o", "--output", help="Path ke folder output")
    parser.add_argument("--save-mask", action="store_true", help="Simpan binary mask")
    parser.add_argument("--flat", action="store_true", 
                        help="Jangan pertahankan struktur subfolder")
    
    args = parser.parse_args()
    
    if args.input:
        if len(args.input) == 1:
            # Single folder
            segment_folder(
                args.input[0], 
                args.output, 
                save_mask=args.save_mask,
                preserve_structure=not args.flat
            )
        else:
            # Multiple folders
            process_multiple_folders(
                args.input, 
                args.output, 
                save_mask=args.save_mask
            )
    else:
        # Mode input manual
        print("\n" + "="*60)
        print("SEGMENTASI FOLDER - Mode Batch")
        print("="*60)
        print("\nPilihan:")
        print("1. Segmentasi satu folder")
        print("2. Segmentasi multiple folder")
        print("3. Segmentasi folder 'test' (default)")
        
        choice = input("\nPilih (1/2/3): ").strip()
        
        if choice == "1":
            input_folder = input("Masukkan path folder: ").strip().strip('"')
            output_folder = input("Path output (kosongkan untuk auto): ").strip().strip('"')
            save_mask = input("Simpan mask? (y/n): ").strip().lower() == 'y'
            
            if not output_folder:
                output_folder = None
            
            segment_folder(input_folder, output_folder, save_mask)
            
        elif choice == "2":
            print("Masukkan path folder (satu per baris, kosongkan untuk selesai):")
            folders = []
            while True:
                folder = input("  > ").strip().strip('"')
                if not folder:
                    break
                folders.append(folder)
            
            if folders:
                save_mask = input("Simpan mask? (y/n): ").strip().lower() == 'y'
                process_multiple_folders(folders, save_mask=save_mask)
            else:
                print("[WARNING] Tidak ada folder yang dimasukkan")
                
        else:
            # Default: proses folder 'test'
            test_folder = Path(__file__).parent / "test"
            if test_folder.exists():
                save_mask = input("Simpan mask? (y/n): ").strip().lower() == 'y'
                segment_folder(test_folder, save_mask=save_mask)
            else:
                print(f"[ERROR] Folder 'test' tidak ditemukan di: {test_folder}")


if __name__ == "__main__":
    main()
