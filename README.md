title: Surface Defect Detection DL 26 T3
emoji: 📉
colorFrom: red
colorTo: red
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
pinned: false
short_description: Pixel-level defect segmentation on industrial surface images
Industrial Surface Defect Segmentation
Demo for the IITM BS Deep Learning & GenAI project (Kaggle competition on pixel-level surface anomaly segmentation). Upload a surface image and the app marks where four types of defects (defect_a to defect_d) are found.

How to use
Upload a surface image (best size: 800 x 128).
Click Submit.
The right side shows the image with coloured masks and a text list of which defect types were found.
Overlay colours: red = defect_a, green = defect_b, blue = defect_c, orange = defect_d.

Model
SegFormer (mit_b3 encoder) from segmentation_models_pytorch, 3 input channels, 4 output classes
Trained on the competition data with pair-wise Dice loss; weights are in weights.pt
Preprocessing: resize to 800 x 128, divide by 255, ImageNet mean/std normalisation
Inference: average of the normal, left-right flipped and up-down flipped predictions
Per-class thresholds tuned on validation: 0.2, 0.4, 0.3, 0.4
Notes and limitations
The demo uses a single model for speed. The final Kaggle submission used an ensemble.
No minimum-region-size filtering is applied here, so very small false detections can appear.
Images that are not 800 x 128 are stretched to that size, so results may be less reliable.
Files
app.py: Gradio interface and prediction code
model.py: builds the SegFormer architecture
weights.pt: trained weights
requirements.txt: Python packages
Author
Amirah Fathima, IITM BS Data Science and Applications
