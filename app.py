import gradio as gr
import numpy as np
import torch
from PIL import Image

from model import build_model

try:                                  
    import spaces
    gpu = spaces.GPU(duration=20)
except ImportError:                    
    def gpu(fn):
        return fn

NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
THRESHOLDS = [0.2, 0.4, 0.3, 0.4]      # per-class values tuned on validation
COLORS = np.array([[230, 57, 70], [42, 157, 143], [69, 123, 255], [244, 162, 97]], dtype=np.float32)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # ImageNet values, same as training
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = build_model()
checkpoint = torch.load("weights.pt", map_location="cpu")
model.load_state_dict(checkpoint["model_state_dict"])
# model.load_state_dict(torch.load("weights.pt", map_location="cpu"))
model.to(device).eval()


def prepare_image(img):                # copied from the notebook
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    return img.transpose(2, 0, 1)


def predict_probs(x):
    """Flip averaging: average the normal, left-right and up-down predictions."""
    with torch.no_grad():
        probs = torch.sigmoid(model(x))
        probs = probs + torch.sigmoid(model(x.flip(3))).flip(3)
        probs = probs + torch.sigmoid(model(x.flip(2))).flip(2)
    return probs / 3


@gpu
def predict(image):
    if image is None:
        return None, "Please upload an image first."
    img = np.asarray(image.convert("RGB").resize((800, 128)))      # (128, 800, 3)
    x = torch.from_numpy(prepare_image(img))[None].to(device)      # (1, 3, 128, 800)
    probs = predict_probs(x)[0].cpu().numpy()                      # (4, 128, 800)

    canvas = img.astype(np.float32)
    lines = []
    for c in range(4):
        hit = probs[c] > THRESHOLDS[c]
        canvas[hit] = 0.5 * canvas[hit] + 0.5 * COLORS[c]
        if hit.sum() > 0:
            lines.append(f"{NAMES[c]}: found ({int(hit.sum())} pixels)")
        else:
            lines.append(f"{NAMES[c]}: not found")
    return Image.fromarray(canvas.astype(np.uint8)), "\n".join(lines)


with gr.Blocks(title="Surface Defect Detection") as demo:
    gr.HTML(
        """
        <div style="padding:18px 22px;border-radius:14px;
                    background:linear-gradient(90deg,#0f766e,#1d4ed8);color:white;">
          <h1 style="margin:0;font-size:26px;">Industrial Surface Defect Segmentation</h1>
          <p style="margin:6px 0 0;opacity:.9;">
            · IITM BS Deep Learning &amp; GenAI Project · Built by Amirah Fathima
          </p>
        </div>
        """
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Upload a surface image")
            btn = gr.Button("Submit", variant="primary", elem_id="submit-btn")
        with gr.Column():
            out_img = gr.Image(label="Predicted masks")
            out_txt = gr.Textbox(label="Defects found", lines=4)
    gr.Markdown(
        "**Overlay colours:** 🔴 defect_a · 🟢 defect_b · 🔵 defect_c · 🟠 defect_d\n\n"
        "*Best results with 800×128 surface images. Other sizes are stretched to 800×128, "
        "so results may be less reliable.*"
    )
    btn.click(predict, inputs=inp, outputs=[out_img, out_txt], api_name="predict")

CSS = """
#submit-btn {
    background: linear-gradient(90deg, #14b8a6, #3b82f6) !important;
    color: white !important;
    border: none !important;
    font-weight: 600;
}
"""
FORCE_DARK = "() => { document.body.classList.add('dark'); }"

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
                css=CSS, js=FORCE_DARK)
