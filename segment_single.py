"""
Segmentasi gambar satu per satu
Gunakan script ini untuk test segmentasi pada gambar individual
"""

import cv2
import numpy as np
import argparse
from pathlib import Path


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


def segment_image(input_path, output_path=None, show_result=True):
    """
    Segmentasi satu gambar
    
    Args:
        input_path: Path ke gambar input
        output_path: Path untuk menyimpan hasil (opsional)
        show_result: Tampilkan hasil di window (default: True)
    
    Returns:
        segmented: Gambar hasil segmentasi
        mask: Binary mask
    """
    # Baca gambar
    image = cv2.imread(str(input_path))
    if image is None:
        print(f"[ERROR] Tidak bisa membaca gambar: {input_path}")
        return None, None
    
    # Proses segmentasi
    processor = SegmentationProcessor()
    segmented, mask = processor.process(image)
    
    # Simpan hasil jika output_path diberikan
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), segmented)
        print(f"[SAVED] Hasil disimpan ke: {output_path}")
        
        # Simpan mask juga
        mask_path = output_path.parent / f"{output_path.stem}_mask{output_path.suffix}"
        cv2.imwrite(str(mask_path), mask)
        print(f"[SAVED] Mask disimpan ke: {mask_path}")
    
    # Tampilkan hasil
    if show_result:
        # Resize untuk display jika gambar terlalu besar
        max_display = 800
        h, w = image.shape[:2]
        scale = min(max_display / w, max_display / h, 1.0)
        
        if scale < 1.0:
            display_size = (int(w * scale), int(h * scale))
            image_display = cv2.resize(image, display_size)
            segmented_display = cv2.resize(segmented, display_size)
            mask_display = cv2.resize(mask, display_size)
        else:
            image_display = image
            segmented_display = segmented
            mask_display = mask
        
        # Convert mask ke 3 channel untuk concatenate
        mask_3ch = cv2.cvtColor(mask_display, cv2.COLOR_GRAY2BGR)
        
        # Gabungkan 3 gambar horizontal: Original | Mask | Segmented
        combined = np.hstack([image_display, mask_3ch, segmented_display])
        
        cv2.imshow("Original | Mask | Segmented", combined)
        print("\n[INFO] Tekan 'q' atau 'ESC' untuk keluar, 's' untuk save")
        
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord('q') or key == 27:  # q atau ESC
                break
            elif key == ord('s'):
                if output_path is None:
                    input_p = Path(input_path)
                    default_output = input_p.parent / f"{input_p.stem}_segmented{input_p.suffix}"
                    cv2.imwrite(str(default_output), segmented)
                    print(f"[SAVED] Hasil disimpan ke: {default_output}")
        
        cv2.destroyAllWindows()
    
    return segmented, mask


def interactive_mode():
    """Mode interaktif untuk segmentasi dengan adjust parameter"""
    print("\n" + "="*50)
    print("MODE INTERAKTIF - Segmentasi dengan Adjust Parameter")
    print("="*50)
    
    input_path = input("\nMasukkan path gambar: ").strip().strip('"')
    
    image = cv2.imread(input_path)
    if image is None:
        print(f"[ERROR] Tidak bisa membaca gambar: {input_path}")
        return
    
    # Parameter default
    params = {
        'h_low': 35, 'h_high': 90,
        's_low': 40, 's_high': 255,
        'v_low': 40, 'v_high': 255,
        'min_area': 500
    }
    
    def update_segmentation():
        processor = SegmentationProcessor()
        processor.lower_green = np.array([params['h_low'], params['s_low'], params['v_low']])
        processor.upper_green = np.array([params['h_high'], params['s_high'], params['v_high']])
        processor.min_area = params['min_area']
        return processor.process(image)
    
    # Buat window dengan trackbars
    cv2.namedWindow("Parameter Tuning", cv2.WINDOW_NORMAL)
    
    def nothing(x):
        pass
    
    cv2.createTrackbar("H Low", "Parameter Tuning", params['h_low'], 180, nothing)
    cv2.createTrackbar("H High", "Parameter Tuning", params['h_high'], 180, nothing)
    cv2.createTrackbar("S Low", "Parameter Tuning", params['s_low'], 255, nothing)
    cv2.createTrackbar("S High", "Parameter Tuning", params['s_high'], 255, nothing)
    cv2.createTrackbar("V Low", "Parameter Tuning", params['v_low'], 255, nothing)
    cv2.createTrackbar("V High", "Parameter Tuning", params['v_high'], 255, nothing)
    cv2.createTrackbar("Min Area", "Parameter Tuning", params['min_area'], 5000, nothing)
    
    print("\n[INFO] Gunakan trackbar untuk adjust parameter")
    print("[INFO] Tekan 's' untuk save, 'q' untuk keluar")
    
    while True:
        # Baca nilai trackbar
        params['h_low'] = cv2.getTrackbarPos("H Low", "Parameter Tuning")
        params['h_high'] = cv2.getTrackbarPos("H High", "Parameter Tuning")
        params['s_low'] = cv2.getTrackbarPos("S Low", "Parameter Tuning")
        params['s_high'] = cv2.getTrackbarPos("S High", "Parameter Tuning")
        params['v_low'] = cv2.getTrackbarPos("V Low", "Parameter Tuning")
        params['v_high'] = cv2.getTrackbarPos("V High", "Parameter Tuning")
        params['min_area'] = cv2.getTrackbarPos("Min Area", "Parameter Tuning")
        
        # Update segmentasi
        segmented, mask = update_segmentation()
        
        # Resize untuk display
        max_display = 600
        h, w = image.shape[:2]
        scale = min(max_display / w, max_display / h, 1.0)
        
        if scale < 1.0:
            display_size = (int(w * scale), int(h * scale))
            image_display = cv2.resize(image, display_size)
            segmented_display = cv2.resize(segmented, display_size)
            mask_display = cv2.resize(mask, display_size)
        else:
            image_display = image.copy()
            segmented_display = segmented
            mask_display = mask
        
        mask_3ch = cv2.cvtColor(mask_display, cv2.COLOR_GRAY2BGR)
        combined = np.hstack([image_display, mask_3ch, segmented_display])
        
        cv2.imshow("Parameter Tuning", combined)
        
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            input_p = Path(input_path)
            output = input_p.parent / f"{input_p.stem}_segmented{input_p.suffix}"
            cv2.imwrite(str(output), segmented)
            print(f"\n[SAVED] Hasil disimpan ke: {output}")
            print(f"[PARAMS] H: [{params['h_low']}-{params['h_high']}], "
                  f"S: [{params['s_low']}-{params['s_high']}], "
                  f"V: [{params['v_low']}-{params['v_high']}], "
                  f"Min Area: {params['min_area']}")
    
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Segmentasi gambar satu per satu")
    parser.add_argument("input", nargs="?", help="Path ke gambar input")
    parser.add_argument("-o", "--output", help="Path untuk menyimpan hasil")
    parser.add_argument("--no-show", action="store_true", help="Jangan tampilkan hasil")
    parser.add_argument("-i", "--interactive", action="store_true", 
                        help="Mode interaktif dengan parameter tuning")
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_mode()
    elif args.input:
        segment_image(args.input, args.output, show_result=not args.no_show)
    else:
        # Mode input manual
        print("\n" + "="*50)
        print("SEGMENTASI GAMBAR - Mode Single")
        print("="*50)
        print("\nPilihan:")
        print("1. Segmentasi gambar tunggal")
        print("2. Mode interaktif (adjust parameter)")
        
        choice = input("\nPilih (1/2): ").strip()
        
        if choice == "2":
            interactive_mode()
        else:
            input_path = input("Masukkan path gambar: ").strip().strip('"')
            save_choice = input("Simpan hasil? (y/n): ").strip().lower()
            
            if save_choice == 'y':
                output_path = input("Path output (kosongkan untuk auto): ").strip().strip('"')
                if not output_path:
                    input_p = Path(input_path)
                    output_path = input_p.parent / f"{input_p.stem}_segmented{input_p.suffix}"
                segment_image(input_path, output_path)
            else:
                segment_image(input_path)


if __name__ == "__main__":
    main()
