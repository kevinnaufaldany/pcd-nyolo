"""
Streamlit App untuk Klasifikasi Daun Monstera
- Menu Original: Klasifikasi langsung dengan model original
- Menu Segmentasi: Segmentasi dulu, baru klasifikasi dengan model segmented
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from pathlib import Path
import io


# ==================== KONFIGURASI ====================
# Path ke model
MODEL_ORIGINAL_PATH = "runs/classify/yolo_original/weights/best.pt"
MODEL_SEGMENTED_PATH = "runs/classify/yolo_segmented/weights/best.pt"

# Nama kelas (sesuaikan dengan dataset Anda)
CLASS_NAMES = ["Acuminata", "Adansonii", "Esqueleto"]


# ==================== SEGMENTATION PROCESSOR ====================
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


# ==================== HELPER FUNCTIONS ====================
@st.cache_resource
def load_model(model_path):
    """Load YOLO model dengan caching"""
    try:
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def pil_to_cv2(pil_image):
    """Convert PIL Image ke OpenCV format (BGR)"""
    rgb_image = np.array(pil_image)
    if len(rgb_image.shape) == 2:  # Grayscale
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_GRAY2BGR)
    elif rgb_image.shape[2] == 4:  # RGBA
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGBA2BGR)
    else:  # RGB
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    return bgr_image


def cv2_to_pil(cv2_image):
    """Convert OpenCV format (BGR) ke PIL Image"""
    rgb_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_image)


def predict_image(model, image):
    """
    Prediksi gambar menggunakan model YOLO
    
    Args:
        model: YOLO model
        image: PIL Image atau numpy array (BGR)
    
    Returns:
        dict: Hasil prediksi dengan class name dan confidence
    """
    results = model.predict(image, verbose=False)
    
    if results and len(results) > 0:
        result = results[0]
        probs = result.probs
        
        if probs is not None:
            top5_indices = probs.top5
            top5_confs = probs.top5conf.cpu().numpy()
            
            predictions = []
            for idx, conf in zip(top5_indices, top5_confs):
                class_name = result.names[idx]
                predictions.append({
                    "class": class_name,
                    "confidence": float(conf)
                })
            
            return {
                "top_prediction": predictions[0] if predictions else None,
                "all_predictions": predictions
            }
    
    return None


# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Klasifikasi Daun Monstera",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #E8F5E9;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    .confidence-high {
        color: #2E7D32;
        font-weight: bold;
    }
    .confidence-medium {
        color: #FF9800;
        font-weight: bold;
    }
    .confidence-low {
        color: #F44336;
        font-weight: bold;
    }
    .stProgress > div > div > div > div {
        background-color: #4CAF50;
    }
</style>
""", unsafe_allow_html=True)


# ==================== SIDEBAR ====================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/monstera-leaf.png", width=80)
    st.title("🌿 Menu")
    
    menu = st.radio(
        "Pilih Mode Klasifikasi:",
        ["🖼️ Original", "✂️ Segmentasi"],
        index=0
    )
    
    st.markdown("---")
    
    st.markdown("### ℹ️ Tentang Aplikasi")
    st.markdown("""
    Aplikasi ini mengklasifikasikan jenis daun Monstera:
    - **Acuminata**
    - **Adansonii** 
    - **Esqueleto**
    """)
    
    st.markdown("---")
    
    st.markdown("### 🔧 Mode Klasifikasi")
    if "Original" in menu:
        st.info("**Mode Original**: Gambar langsung diproses tanpa preprocessing tambahan.")
    else:
        st.info("**Mode Segmentasi**: Gambar akan di-segmentasi terlebih dahulu untuk menghilangkan background sebelum klasifikasi.")
    
    st.markdown("---")
    st.markdown("Made with ❤️ using Streamlit & YOLOv8")


# ==================== MAIN CONTENT ====================
st.markdown('<h1 class="main-header">🌿 Klasifikasi Daun Monstera</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload gambar daun Monstera untuk mengetahui jenisnya</p>', unsafe_allow_html=True)


# Mode Original
if "Original" in menu:
    st.markdown("## 🖼️ Mode Original")
    st.markdown("Klasifikasi menggunakan model yang dilatih dengan gambar original.")
    
    # Load model
    model = load_model(MODEL_ORIGINAL_PATH)
    
    if model is None:
        st.error("❌ Model tidak ditemukan! Pastikan file model ada di path yang benar.")
        st.stop()
    
    # Upload gambar
    uploaded_file = st.file_uploader(
        "Upload gambar daun Monstera",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="original_uploader"
    )
    
    if uploaded_file is not None:
        # Load gambar
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📷 Gambar Input")
            st.image(image, use_container_width=True)
        
        with col2:
            st.markdown("### 🔮 Hasil Prediksi")
            
            with st.spinner("Memproses prediksi..."):
                result = predict_image(model, image)
            
            if result and result["top_prediction"]:
                top = result["top_prediction"]
                confidence = top["confidence"] * 100
                
                # Warna berdasarkan confidence
                if confidence >= 80:
                    conf_class = "confidence-high"
                elif confidence >= 50:
                    conf_class = "confidence-medium"
                else:
                    conf_class = "confidence-low"
                
                st.markdown(f"""
                <div class="prediction-box">
                    <h2 style="margin:0;">🏆 {top['class']}</h2>
                    <p class="{conf_class}" style="font-size: 1.5rem;">
                        Confidence: {confidence:.2f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # Progress bar untuk semua prediksi
                st.markdown("#### 📊 Semua Prediksi")
                for pred in result["all_predictions"]:
                    conf = pred["confidence"] * 100
                    st.write(f"**{pred['class']}**")
                    st.progress(pred["confidence"])
                    st.caption(f"{conf:.2f}%")
            else:
                st.error("❌ Tidak dapat melakukan prediksi")


# Mode Segmentasi
else:
    st.markdown("## ✂️ Mode Segmentasi")
    st.markdown("Gambar akan di-segmentasi terlebih dahulu sebelum klasifikasi.")
    
    # Load model
    model = load_model(MODEL_SEGMENTED_PATH)
    
    if model is None:
        st.error("❌ Model tidak ditemukan! Pastikan file model ada di path yang benar.")
        st.stop()
    
    # Inisialisasi processor
    processor = SegmentationProcessor()
    
    # Upload gambar
    uploaded_file = st.file_uploader(
        "Upload gambar daun Monstera",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="segmented_uploader"
    )
    
    if uploaded_file is not None:
        # Load gambar
        pil_image = Image.open(uploaded_file)
        cv2_image = pil_to_cv2(pil_image)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 📷 Gambar Original")
            st.image(pil_image, use_container_width=True)
        
        with col2:
            st.markdown("### ✂️ Hasil Segmentasi")
            with st.spinner("Melakukan segmentasi..."):
                segmented, mask = processor.process(cv2_image)
                segmented_pil = cv2_to_pil(segmented)
            st.image(segmented_pil, use_container_width=True)
        
        with col3:
            st.markdown("### 🎭 Binary Mask")
            st.image(mask, use_container_width=True)
        
        st.markdown("---")
        
        # Prediksi
        st.markdown("### 🔮 Hasil Prediksi")
        
        with st.spinner("Memproses prediksi..."):
            result = predict_image(model, segmented_pil)
        
        if result and result["top_prediction"]:
            top = result["top_prediction"]
            confidence = top["confidence"] * 100
            
            # Warna berdasarkan confidence
            if confidence >= 80:
                conf_class = "confidence-high"
            elif confidence >= 50:
                conf_class = "confidence-medium"
            else:
                conf_class = "confidence-low"
            
            col_pred1, col_pred2 = st.columns([1, 2])
            
            with col_pred1:
                st.markdown(f"""
                <div class="prediction-box">
                    <h2 style="margin:0;">🏆 {top['class']}</h2>
                    <p class="{conf_class}" style="font-size: 1.5rem;">
                        Confidence: {confidence:.2f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            with col_pred2:
                # Progress bar untuk semua prediksi
                st.markdown("#### 📊 Semua Prediksi")
                for pred in result["all_predictions"]:
                    conf = pred["confidence"] * 100
                    col_a, col_b = st.columns([3, 1])
                    with col_a:
                        st.write(f"**{pred['class']}**")
                        st.progress(pred["confidence"])
                    with col_b:
                        st.write(f"{conf:.2f}%")
        else:
            st.error("❌ Tidak dapat melakukan prediksi")


# ==================== FOOTER ====================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888;">
    <p>🌿 Klasifikasi Daun Monstera | YOLOv8 Classification</p>
    <p>Jenis: Acuminata, Adansonii, Esqueleto</p>
</div>
""", unsafe_allow_html=True)
