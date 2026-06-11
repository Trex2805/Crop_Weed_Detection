import streamlit as st
import os
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import cv2
from ultralytics import YOLO

# Page configuration
st.set_page_config(
    page_title="Crop & Weed AI Detection System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (CSS) for premium look
st.markdown("""
<style>
    .main-title {
        font-family: 'Outfit', 'Inter', sans-serif;
        color: #2e7d32;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0.1rem;
        text-align: center;
    }
    .subtitle {
        font-family: 'Inter', sans-serif;
        color: #555;
        font-size: 1.2rem;
        margin-bottom: 2rem;
        text-align: center;
    }
    .metric-card {
        background-color: #f1f8e9;
        border-left: 5px solid #4caf50;
        padding: 1.5rem;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #2e7d32;
    }
    .metric-label {
        font-size: 1rem;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .card-weed {
        background-color: #ffebee;
        border-left: 5px solid #ef5350;
    }
    .card-weed .metric-value {
        color: #c62828;
    }
</style>
""", unsafe_allow_html=True)

# Define paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ERROR_DIR = REPORTS_DIR / "error_analysis"

# Cache YOLO model loading
@st.cache_resource
def load_model(weights_name):
    weights_path = MODELS_DIR / weights_name
    if not weights_path.exists():
        # Fallback to YOLOv8n if custom weight is not trained
        return YOLO("yolov8n.pt")
    return YOLO(str(weights_path))

# Title
st.markdown("<div class='main-title'>🌱 Crop & Weed AI Detection System</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>A Deep Learning Pipeline for Precision Agriculture & Smart Spraying</div>", unsafe_allow_html=True)

# Sidebar
st.sidebar.image("https://img.icons8.com/color/144/precision-agriculture.png", width=120)
st.sidebar.markdown("### Model Settings")

# Model selection
available_models = ["best.pt", "yolov8n.pt", "yolov8s.pt"]
existing_weights = [f for f in available_models if (MODELS_DIR / f).exists() or f.endswith(".pt")]
selected_model_name = st.sidebar.selectbox("Select Model Weight File", existing_weights)

model = load_model(selected_model_name)

# Threshold sliders
conf_thresh = st.sidebar.slider("Confidence Threshold", 0.05, 1.0, 0.25, 0.05)
iou_thresh = st.sidebar.slider("NMS IoU Threshold", 0.05, 1.0, 0.45, 0.05)

st.sidebar.markdown("---")
st.sidebar.markdown("### Dataset Classes")
st.sidebar.success("**Class 0: Crop (Sesame)**")
st.sidebar.error("**Class 1: Weed (Wild herbs)**")

st.sidebar.markdown("---")
st.sidebar.markdown("### Project Goal")
st.sidebar.info("Develop an automated computer vision system to identify weeds in sesame crops, enabling selective pesticide spraying to protect crops and save environment.")

# Tabs
tab1, tab2, tab3 = st.tabs(["🚀 Live Detection", "📊 Exploratory Data Analysis (EDA)", "📈 Model Performance & Metrics"])

# Tab 1: Live Detection
with tab1:
    st.markdown("### Run Inference on Images & Videos")
    
    file_type = st.radio("Select file type to analyze:", ["Image", "Video"], horizontal=True)
    
    if file_type == "Image":
        uploaded_file = st.file_uploader("Upload an Image (JPG/JPEG/PNG)", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            # Read PIL Image
            image = Image.open(uploaded_file)
            st.info("Image uploaded successfully! Processing...")
            
            # Predict
            res = model.predict(source=image, conf=conf_thresh, iou=iou_thresh, verbose=False)[0]
            
            # Draw detections
            img_cv = np.array(image)
            # convert from RGB to BGR
            img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)
            
            crop_count = 0
            weed_count = 0
            bbox_records = []
            
            for i, box in enumerate(res.boxes):
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = xyxy
                
                # Colors: Green for crop, Red for weed
                color = (0, 255, 0) if cls_id == 0 else (0, 0, 255)
                label = f"{'Crop' if cls_id == 0 else 'Weed'} {conf:.2f}"
                
                # Count
                if cls_id == 0:
                    crop_count += 1
                else:
                    weed_count += 1
                    
                # Draw Box
                cv2.rectangle(img_cv, (x1, y1), (x2, y2), color, 2)
                # Text overlay
                t_size = cv2.getTextSize(label, 0, fontScale=0.5, thickness=1)[0]
                c2 = x1 + t_size[0], y1 - t_size[1] - 3
                cv2.rectangle(img_cv, (x1, y1), c2, color, -1, cv2.LINE_AA)
                cv2.putText(img_cv, label, (x1, y1 - 2), 0, 0.5, (255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
                
                bbox_records.append({
                    "BBox Index": i + 1,
                    "Class": "Crop (Sesame)" if cls_id == 0 else "Weed",
                    "Confidence": f"{conf:.2%}",
                    "X1": x1,
                    "Y1": y1,
                    "X2": x2,
                    "Y2": y2,
                    "Width": x2 - x1,
                    "Height": y2 - y1
                })
                
            # Convert back to RGB for streamlit
            annotated_img = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            
            # Display results
            col_stat1, col_stat2 = st.columns(2)
            with col_stat1:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>🌱 Sesame Crops Detected</div>
                    <div class='metric-value'>{crop_count}</div>
                </div>
                """, unsafe_allow_html=True)
            with col_stat2:
                st.markdown(f"""
                <div class='metric-card card-weed'>
                    <div class='metric-label'>⚠️ Weeds Detected</div>
                    <div class='metric-value'>{weed_count}</div>
                </div>
                """, unsafe_allow_html=True)
                
            # Layout Columns
            col_img1, col_img2 = st.columns(2)
            with col_img1:
                st.markdown("#### Original Image")
                st.image(image, use_container_width=True)
            with col_img2:
                st.markdown("#### Annotated Output")
                st.image(annotated_img, use_container_width=True)
                
            # Download buttons
            # Save annotated image bytes
            annotated_pil = Image.fromarray(annotated_img)
            import io
            buf = io.BytesIO()
            annotated_pil.save(buf, format="JPEG")
            byte_im = buf.getvalue()
            
            st.download_button(
                label="Download Annotated Image",
                data=byte_im,
                file_name=f"detected_{uploaded_file.name}",
                mime="image/jpeg"
            )
            
            # Dataframe coordinates
            if bbox_records:
                st.markdown("#### Detected Bounding Boxes Coordinates:")
                df_boxes = pd.DataFrame(bbox_records)
                st.dataframe(df_boxes, use_container_width=True)
                
                csv = df_boxes.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Coordinates as CSV",
                    data=csv,
                    file_name="detections_coordinates.csv",
                    mime="text/csv"
                )
            else:
                st.warning("No crops or weeds detected. Try lowering the confidence threshold.")
                
    elif file_type == "Video":
        uploaded_video = st.file_uploader("Upload a Video (MP4/AVI/MOV)", type=["mp4", "avi", "mov"])
        
        if uploaded_video is not None:
            st.info("Processing video file... This might take a moment depending on length.")
            
            # Save temporary video to run OpenCV
            temp_video_path = PROJECT_ROOT / "temp_video.mp4"
            with open(temp_video_path, "wb") as f:
                f.write(uploaded_video.read())
                
            cap = cv2.VideoCapture(str(temp_video_path))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            temp_out_path = PROJECT_ROOT / "temp_video_annotated.mp4"
            # Use H264 codec for web compatibility if possible, fallback to mp4v
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(str(temp_out_path), fourcc, fps, (width, height))
            
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            
            frame_idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                res = model.predict(source=frame, conf=conf_thresh, iou=iou_thresh, verbose=False)[0]
                
                # Draw boxes
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    xyxy = box.xyxy[0].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = xyxy
                    
                    color = (0, 255, 0) if cls_id == 0 else (0, 0, 255)
                    label = f"{'Crop' if cls_id == 0 else 'Weed'} {conf:.2f}"
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    t_size = cv2.getTextSize(label, 0, fontScale=0.5, thickness=1)[0]
                    c2 = x1 + t_size[0], y1 - t_size[1] - 3
                    cv2.rectangle(frame, (x1, y1), c2, color, -1, cv2.LINE_AA)
                    cv2.putText(frame, label, (x1, y1 - 2), 0, 0.5, (255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
                    
                out_writer.write(frame)
                frame_idx += 1
                progress_bar.progress(min(1.0, frame_idx / total_frames))
                status_text.text(f"Processing frame {frame_idx}/{total_frames}")
                
            cap.release()
            out_writer.release()
            
            st.success("Video processed successfully!")
            
            # Streamlit displays mp4 videos natively, let's offer download or show
            with open(temp_out_path, "rb") as video_file:
                video_bytes = video_file.read()
                
            st.video(video_bytes)
            
            st.download_button(
                label="Download Annotated Video",
                data=video_bytes,
                file_name="detected_video.mp4",
                mime="video/mp4"
            )
            
            # Clean up temp files
            try:
                os.remove(temp_video_path)
                os.remove(temp_out_path)
            except:
                pass

# Tab 2: Exploratory Data Analysis
with tab2:
    st.markdown("### Exploratory Data Analysis (EDA)")
    
    eda_summary_path = REPORTS_DIR / "eda_summary.md"
    if eda_summary_path.exists():
        with open(eda_summary_path, 'r', encoding='utf-8') as f:
            st.markdown(f.read())
    else:
        st.warning("EDA summary report not found. Run `src/eda.py` to generate it.")
        
    st.markdown("### Visualization Figures")
    col_fig1, col_fig2 = st.columns(2)
    
    with col_fig1:
        st.markdown("#### 1. Dataset Class Split Balance")
        fig1_path = FIGURES_DIR / "class_distribution_per_split.png"
        if fig1_path.exists():
            st.image(str(fig1_path), use_container_width=True)
        else:
            st.caption("Figure not available yet.")
            
        st.markdown("#### 3. Bounding Box Areas and Aspect Ratios")
        fig3_path = FIGURES_DIR / "bbox_area_aspect_ratio_boxplots.png"
        if fig3_path.exists():
            st.image(str(fig3_path), use_container_width=True)
        else:
            st.caption("Figure not available yet.")
            
    with col_fig2:
        st.markdown("#### 2. Relative Bounding Box Sizes")
        fig2_path = FIGURES_DIR / "bbox_size_distribution.png"
        if fig2_path.exists():
            st.image(str(fig2_path), use_container_width=True)
        else:
            st.caption("Figure not available yet.")
            
        st.markdown("#### 4. Spatial Density Coordinates Heatmap")
        fig4_path = FIGURES_DIR / "bbox_spatial_heatmap.png"
        if fig4_path.exists():
            st.image(str(fig4_path), use_container_width=True)
        else:
            st.caption("Figure not available yet.")
            
    st.markdown("#### 5. Sample Training Images with Ground Truth BBoxes")
    fig5_path = FIGURES_DIR / "dataset_samples_overlay.png"
    if fig5_path.exists():
        st.image(str(fig5_path), use_container_width=True)
    else:
        st.caption("Figure not available yet.")

# Tab 3: Model performance
with tab3:
    st.markdown("### Model Training & Test Set Metrics")
    
    # Load evaluation report
    eval_metrics_path = REPORTS_DIR / "evaluation_metrics.md"
    if eval_metrics_path.exists():
        with open(eval_metrics_path, 'r', encoding='utf-8') as f:
            st.markdown(f.read())
    else:
        st.warning("Evaluation metrics report not found. Run `src/evaluate.py` to generate metrics.")
        
    st.markdown("### Training Logs & Performance Curves")
    col_metric1, col_metric2 = st.columns(2)
    
    with col_metric1:
        st.markdown("#### Confusion Matrix (Normalized)")
        cm_path = FIGURES_DIR / "confusion_matrix_normalized.png"
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
        else:
            st.caption("Confusion matrix not available. Train the model to generate.")
            
        st.markdown("#### F1 Curve")
        f1_path = FIGURES_DIR / "F1_Curve.png"
        if f1_path.exists():
            st.image(str(f1_path), use_container_width=True)
        else:
            st.caption("F1 Curve not available.")
            
    with col_metric2:
        st.markdown("#### Precision-Recall Curve")
        pr_path = FIGURES_DIR / "PR_Curve.png"
        if pr_path.exists():
            st.image(str(pr_path), use_container_width=True)
        else:
            st.caption("PR Curve not available.")
            
        st.markdown("#### Validation Batches Samples (Predictions)")
        val_pred_path = FIGURES_DIR / "val_batch0_pred.jpg"
        if val_pred_path.exists():
            st.image(str(val_pred_path), use_container_width=True)
        else:
            st.caption("Validation prediction samples not available.")
            
    st.markdown("### Visual Error Analysis (Ground Truth vs Prediction)")
    st.markdown("These samples help identify specific failure modes like overlapping boxes or small weed misclassifications.")
    
    if ERROR_DIR.exists():
        error_images = list(ERROR_DIR.glob("*.png"))
        if error_images:
            for error_img in error_images[:3]:
                st.markdown(f"##### Error analysis for: {error_img.name.replace('error_', '')}")
                st.image(str(error_img), use_container_width=True)
        else:
            st.caption("No error analysis images found. Run `src/evaluate.py` to populate.")
    else:
        st.caption("No error analysis folder. Run `src/evaluate.py` first.")
