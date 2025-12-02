"""
YOLO CLASSIFICATION - WINDOWS COMPATIBLE VERSION
Mengatasi multiprocessing issue di Windows dengan proper main guard
"""

if __name__ == "__main__":
    from ultralytics import YOLO
    import shutil
    from pathlib import Path
    
    # Setup dataset
    data_path = Path("dataset/segmented")
    train_path = data_path / "train"
    val_path = data_path / "val"
    
    print("\n" + "="*80)
    print("YOLO CLASSIFICATION TRAINING - WINDOWS")
    print("="*80)
        
    train_count = len(list(train_path.rglob("*.jpg")))
    val_count = len(list(val_path.rglob("*.jpg")))
    
    print(f"Train: {train_count} images")
    print(f"Val:   {val_count} images")
    print("\nStarting training...\n")
    
    # Load model
    model = YOLO("yolov8n-cls.pt")
    
    # Train
    results = model.train(
        data=str(data_path),
        epochs=100,
        imgsz=224,
        batch=32,
        device=0,
        patience=7,
        optimizer="SGD",
        lr0=0.001,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        name="yolo_segmented",
        pretrained=True,
        verbose=True,
        workers=0,  # Set to 0 to avoid multiprocessing issues on Windows
    )
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print(f"Best model: runs/yolo_segmented/weights/best.pt")
    print("="*80)