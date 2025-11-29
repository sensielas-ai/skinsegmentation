import os
import cv2
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

IMG_DIR = r"G:\My Drive\ISIC2018\ISIC2018_Task1-2_Training_Input"
MASK_DIR = "./pred_masks"
SAVE_PDF = "./Prediction_Report.pdf"

images_list = [f for f in os.listdir(IMG_DIR) if f.endswith(".jpg")]

print(f"Generating PDF for {len(images_list)} images...")

c = canvas.Canvas(SAVE_PDF, pagesize=A4)
page_width, page_height = A4

for img_name in images_list:
    img_path = os.path.join(IMG_DIR, img_name)
    mask_path = os.path.join(MASK_DIR, img_name.replace(".jpg", "_mask.png"))

    if not os.path.exists(mask_path):
        print(f"Mask missing for {img_name}, skipping...")
        continue

    # Read images
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)

    # Resize for PDF (max width for side-by-side)
    img = cv2.resize(img, (400, 400))
    mask = cv2.resize(mask, (400, 400))

    img_file = "temp_img.jpg"
    mask_file = "temp_mask.jpg"

    cv2.imwrite(img_file, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(mask_file, cv2.cvtColor(mask, cv2.COLOR_RGB2BGR))

    # Title (filename)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, page_height - 50, f"File: {img_name}")

    # Place images on PDF
    c.drawImage(img_file, 50, page_height - 450, 400, 400)  # Left
    c.drawImage(mask_file, 500, page_height - 450, 400, 400)  # Right

    c.setFont("Helvetica", 12)
    c.drawString(200, page_height - 470, "Real Image")
    c.drawString(650, page_height - 470, "Predicted Mask")

    c.showPage()  # New page

# Save PDF
c.save()

# Cleanup temporary images
os.remove("temp_img.jpg")
os.remove("temp_mask.jpg")

print(f"\n✓ PDF successfully created: {SAVE_PDF}")
