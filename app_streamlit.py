import streamlit as st
import torch
import cv2
import numpy as np
import base64
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader

from PIL import Image
from skimage.measure import label, regionprops
from sklearn.cluster import KMeans
import tempfile
import os

from model_unetpp import build_unetpp

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- UI SETTINGS ---------------- #
st.set_page_config(page_title="Skin Lesion AI - ABCD Report", layout="wide")

st.markdown("""
<style>
    .main { background-color: #f9fafb; }
    .report-box {
        background: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #0072CE;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

st.title("🩺 Skin Lesion Analyzer – UNet++ ABCD Evaluation")
st.write("Upload a dermoscopic image to analyze lesion morphology using UNet++ segmentation.")


# ---------------- Load Model ---------------- #
model = build_unetpp().to(device)
model.load_state_dict(torch.load("./outputs/unetpp_isic.pth", map_location=device))
model.eval()


# ---------------- Core Functions ---------------- #
def predict_mask(image_np):
    img_resized = cv2.resize(image_np, (256, 256))
    img_tensor = torch.tensor(img_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        pred = model(img_tensor)
        pred = (pred.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

    return cv2.resize(pred, (image_np.shape[1], image_np.shape[0]))


def calculate_abcd(image_np, mask):
    results = {}

    # A - Asymmetry
    h, w = mask.shape
    left, right = mask[:, :w//2], cv2.flip(mask[:, w//2:], 1)
    asym = 1.0 - np.sum(left == right) / np.sum(mask)
    results["Asymmetry"] = asym

    # B - Border irregularity
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt, hull = contours[0], cv2.convexHull(contours[0])
        results["Border Irregularity"] = cv2.arcLength(cnt, True) / cv2.arcLength(hull, True)
    else:
        results["Border Irregularity"] = 1.0

    # C - Color variation
    lesion_pixels = image_np[mask == 1].reshape(-1, 3)
    num_colors = len(np.unique(KMeans(n_clusters=3).fit(lesion_pixels).labels_)) if len(lesion_pixels) > 10 else 1
    results["Color Variations"] = num_colors

    # D - Diameter (approx)
    labeled = label(mask)
    props = regionprops(labeled)
    results["Diameter (Pixels)"] = max(props[0].major_axis_length, props[0].minor_axis_length) if props else 0

    return results


def risk_classifier(abcd):
    score = (
        abcd["Asymmetry"] * 0.35 +
        abcd["Border Irregularity"] * 0.30 +
        abcd["Color Variations"] * 0.20 +
        (abcd["Diameter (Pixels)"] / 300) * 0.15
    )
    if score < 0.35:
        return "🟢 Low Risk"
    elif score < 0.65:
        return "🟡 Moderate Risk"
    return "🔴 High Risk"


def generate_pdf(image, overlay, abcd, risk_level):
    temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    c = canvas.Canvas(temp_pdf.name, pagesize=A4)
    width, height = A4

    c.setTitle("ABCD Dermatology Report - UNet++")

    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, height - 50, "Skin Lesion ABCD Diagnostic Report")

    c.setFont("Helvetica", 12)
    c.drawString(50, height - 80, f"Risk Level: {risk_level}")

    img_small = ImageReader(Image.fromarray(np.uint8(image)).resize((250,250)))
    mask_small = ImageReader(Image.fromarray(np.uint8(overlay)).resize((250,250)))

    c.drawString(50, height - 140, "Original Image")
    c.drawImage(img_small, 50, height - 390)

    c.drawString(330, height - 140, "Segmentation Overlay")
    c.drawImage(mask_small, 330, height - 390)

    y = height - 430
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "ABCD Measurements:")
    y -= 25
    
    c.setFont("Helvetica", 12)
    for key, value in abcd.items():
        c.drawString(50, y, f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")
        y -= 20

    c.showPage()
    c.save()
    return temp_pdf.name


# ---------------- UI HANDLING ---------------- #
uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded:
    col1, col2 = st.columns(2)

    image = Image.open(uploaded).convert("RGB")
    image_np = np.array(image)

    with col1:
        st.subheader("Input Image")
        st.image(image, use_column_width=True)

    mask = predict_mask(image_np)
    overlay = image_np.copy()
    overlay[mask == 1] = [255, 0, 0]

    with col2:
        st.subheader("Segmentation Result")
        st.image(overlay, use_column_width=True)

    abcd = calculate_abcd(image_np, mask)
    risk_level = risk_classifier(abcd)

    st.markdown("### 🧾 ABCD Dermatology Report")
    st.markdown(f"**Diagnosis Estimate:** {risk_level}")
    st.markdown("---")

    colA, colB, colC, colD = st.columns(4)
    colA.metric("Asymmetry", f"{abcd['Asymmetry']:.2f}")
    colB.metric("Border Score", f"{abcd['Border Irregularity']:.2f}")
    colC.metric("Color Variants", abcd["Color Variations"])
    colD.metric("Diameter", f"{abcd['Diameter (Pixels)']:.0f} px")

    st.info("⚠️ Not for medical diagnosis. Research only.")

    # 📌 Add PDF Download Button
    if st.button("📄 Generate Downloadable PDF Report"):
        pdf_path = generate_pdf(image_np, overlay, abcd, risk_level)
        
        with open(pdf_path, "rb") as f:
            st.download_button("⬇ Download PDF Report", f, file_name="ABCD_Report.pdf", mime="application/pdf")

else:
    st.warning("👆 Please upload an image to analyze.")
