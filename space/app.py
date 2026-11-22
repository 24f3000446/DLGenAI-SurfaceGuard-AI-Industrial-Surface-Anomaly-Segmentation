"""Gradio demo of SurfaceGuard AI: upload a steel-surface strip and see the predicted defect masks."""
import os
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # no network check at start-up

try:  # Hugging Face helper; it has to be imported before torch or any other CUDA package
    import spaces
    gpu = spaces.GPU
except ImportError:  # on a laptop the package does not exist
    def gpu(fn):
        return fn

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from src.config import CFG, CLASSES, get_device
from src.data import VALID_TFMS
from src.models import load_model
from src.postprocess import apply_rules, load_settings, predict_probs

HERE = Path(__file__).parent
device = get_device()
model = load_model("segformer_b2", HERE / "models" / "segformer_b2_last.pth", device)
settings = load_settings(HERE / "models" / "tuned_segformer_b2.json")

COLOURS = {"defect_a": (255, 0, 0), "defect_b": (0, 255, 0), "defect_c": (0, 0, 255), "defect_d": (255, 255, 0)}
LEGEND = "red = defect_a, green = defect_b, blue = defect_c, yellow = defect_d"


def to_rgb(image):
    """Gradio gives a numpy array; make it an RGB uint8 array of shape (H, W, 3)."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    return img[..., :3].astype(np.uint8)


@gpu
def predict(image, use_tta):
    if image is None:
        return None, None, "Please upload or select an image."
    img = to_rgb(image)
    note = ""
    if img.shape[:2] != (CFG["img_h"], CFG["img_w"]):
        img = cv2.resize(img, (CFG["img_w"], CFG["img_h"]), interpolation=cv2.INTER_AREA)
        note = ("The image was resized to 800x128, the size the model was trained on. "
                "The result is only meaningful for steel-strip images of this kind.")
    x = VALID_TFMS(image=img)["image"].unsqueeze(0)
    probs = predict_probs(model, [(x, None)], device, tta=bool(use_tta))  # (1, 4, H, W)
    masks = apply_rules(probs, settings)[0].cpu().numpy()                 # (4, H, W)

    overlay = img.astype(np.float32)
    rows = []
    for k, cls in enumerate(CLASSES):
        m = masks[k] > 0
        if m.any():
            overlay[m] = 0.5 * overlay[m] + 0.5 * np.array(COLOURS[cls], dtype=np.float32)
        rows.append({"defect type": cls, "found": "yes" if m.any() else "no",
                     "area (pixels)": int(m.sum()),
                     "highest probability": round(float(probs[0, k].float().max()), 3)})
    return overlay.astype(np.uint8), pd.DataFrame(rows), note + "  " + LEGEND


with gr.Blocks(title="SurfaceGuard AI") as demo:
    gr.Markdown(
        "# SurfaceGuard AI\n"
        "Pixel-level detection of four defect types on steel-surface strips (800x128 pixels). "
        "Model: SegFormer-B2 fine-tuned on the competition data, with flip test-time augmentation "
        "and per-class post-processing (validation Dice 0.69, Kaggle leaderboard score 0.71578)."
    )
    with gr.Row():
        inp = gr.Image(type="numpy", label="Steel surface strip")
        out = gr.Image(label="Predicted defects")
    tta = gr.Checkbox(value=True, label="Flip test-time augmentation (slower, more reliable)")
    run = gr.Button("Find defects")
    table = gr.Dataframe(label="Result per defect type")
    status = gr.Markdown()
    run.click(predict, inputs=[inp, tta], outputs=[out, table, status])

    examples = sorted((HERE / "examples").glob("*.jpg"))
    if examples:
        gr.Examples(examples=[[str(p)] for p in examples], inputs=[inp])

demo.launch()