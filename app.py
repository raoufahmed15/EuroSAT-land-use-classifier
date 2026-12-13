"""EuroSAT land-use classifier — Streamlit demo for a from-scratch CNN.

Loads eurosat_cnn.pt (written by the training notebook), proves
the checkpoint matches the hand-written architecture in model.py, and offers
two tabs: single image and batch.  Preprocessing mirrors training exactly:
PIL open, RGB convert,
bilinear resize to input_size, numpy array, tensor / 255, checkpoint mean
and std, unsqueeze(0).  torch is used only for the forward pass.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from model import EuroSATNet

BASE_DIR = Path(__file__).resolve().parent
CKPT_PATH = BASE_DIR / "eurosat_cnn.pt"
EXPECTED_PARAMS = 242_826
ACCENT = "#2f7d5f"  # the one accent colour, used only by the probability bars

# The only custom CSS in the app: the probability-bar block (with a small
# grow-in animation so the bars feel alive on every rerun).
BAR_CSS = (
    "<style>"
    ".bar-row{display:flex;align-items:center;gap:.6rem;margin:.35rem 0;}"
    ".bar-label{flex:0 1 auto;max-width:40%;font-weight:600;color:#26333d;overflow:hidden;"
    "text-overflow:ellipsis;white-space:nowrap;}"
    ".bar-value{flex:0 0 52px;text-align:right;font-variant-numeric:tabular-nums;color:#5b6b76;}"
    ".bar-track{flex:1;height:10px;border-radius:999px;background:#edf1ee;overflow:hidden;}"
    ".bar-fill{height:100%;background:" + ACCENT + ";border-radius:999px;transform-origin:0 50%;"
    "animation:bar-grow .7s cubic-bezier(.2,.7,.3,1) both;}"
    "@keyframes bar-grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}"
    "</style>"
)


class CheckpointError(Exception):
    """Raised when the checkpoint does not match the architecture."""


@st.cache_resource
def load_model():
    """Load the checkpoint once and prove it matches the architecture.

    Raises FileNotFoundError (missing checkpoint) or CheckpointError (wrong
    keys, wrong shapes, wrong parameter count); the caller turns these into
    st.error instead of a traceback.
    """
    if not CKPT_PATH.exists():
        raise FileNotFoundError(
            f"checkpoint not found — expected it at {CKPT_PATH} (absolute: {CKPT_PATH.resolve()})"
        )
    try:
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    except TypeError:  # torch versions without the weights_only argument
        ckpt = torch.load(CKPT_PATH, map_location="cpu")

    classes = list(ckpt["classes"])
    model = EuroSATNet(num_classes=len(classes))
    try:
        model.load_state_dict(ckpt["state_dict"])
        param_count = sum(parameter.numel() for parameter in model.parameters())
        # The architecture proof: an exact parameter count for 10 classes.
        assert param_count == EXPECTED_PARAMS, (
            f"parameter count is {param_count:,}, expected {EXPECTED_PARAMS:,}"
        )
    except (KeyError, ValueError, AssertionError) as exc:
        raise CheckpointError(str(exc)) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return {
        "model": model,
        "device": device,
        "classes": classes,
        "mean": [float(v) for v in ckpt["mean"]],
        "std": [float(v) for v in ckpt["std"]],
        "input_size": int(ckpt["input_size"]),
        "test_acc": float(ckpt["test_acc"]),
        "history": list(ckpt["history"]),
        "params": param_count,
    }


def preprocess(pil_image, input_size, mean, std):
    """Training-time preprocessing, in the training-time order."""
    image = ImageOps.exif_transpose(pil_image).convert("RGB")
    image = image.resize((input_size, input_size), Image.BILINEAR)
    array = np.array(image)
    tensor = torch.from_numpy(array).permute(2, 0, 1).float().div(255.0)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return ((tensor - mean_t) / std_t).unsqueeze(0)


def predict(pil_image, bundle):
    """Softmax probabilities for one PIL image; forward pass under no_grad."""
    x = preprocess(pil_image, bundle["input_size"], bundle["mean"], bundle["std"])
    model = bundle["model"]
    with torch.no_grad():
        logits = model(x.to(bundle["device"]))
    logits = logits.cpu().numpy()[0]
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def open_image(upload):
    """Decode an upload to a PIL image; returns (image, None) or (None, reason)."""
    try:
        image = Image.open(upload)
        image.load()  # force the decode so corrupt files fail here, not later
        return image, None
    except Exception as exc:  # any decode failure becomes a user-facing error
        return None, f"could not read the image ({type(exc).__name__}: {exc})"


def probability_bars(probs, classes, top=3):
    """HTML rows (label, value, animated track+fill) for the top-k probabilities."""
    order = np.argsort(probs)[::-1][:top]
    rows = []
    for rank, idx in enumerate(order, start=1):
        pct = probs[idx] * 100
        rows.append(
            '<div class="bar-row">'
            f'<span class="bar-label">{rank}. {classes[int(idx)]}</span>'
            f'<span class="bar-value">{pct:.1f}%</span>'
            '<div class="bar-track">'
            f'<div class="bar-fill" style="width:{pct:.1f}%"></div>'
            "</div></div>"
        )
    return BAR_CSS + "".join(rows)


if __name__ == "__main__":  # streamlit runs the script as __main__
    st.set_page_config(page_title="EuroSAT land use classifier", layout="wide",
                       page_icon=":material/landscape:")

    try:
        with st.spinner("Loading checkpoint and building the model..."):
            bundle = load_model()
    except (FileNotFoundError, CheckpointError) as exc:
        st.error(f"The model could not be loaded: {exc}")
        st.stop()

    classes = bundle["classes"]

    st.title("EuroSAT land use classifier")
    st.markdown(
        f"Predicts one of {len(classes)} Sentinel-2 land-use classes from a 64×64 RGB patch: "
        + ", ".join(classes)
        + "."
    )

    with st.sidebar:
        st.subheader("Model card")
        st.markdown(
            f"**Dataset** EuroSAT RGB  \n"
            f"**Classes** {len(classes)}  \n"
            f"**Parameters** {bundle['params']:,}  \n"
            f"**Input size** {bundle['input_size']}×{bundle['input_size']} px  \n"
            f"**Test accuracy** {bundle['test_acc'] * 100:.1f}%  \n"
            f"**Epochs trained** {len(bundle['history'])}  \n"
            f"**Device** {bundle['device']}"
        )
        st.caption(
            "The network was built and trained from scratch on EuroSAT RGB — "
            "no pretrained weights, no ready-made architectures."
        )

    tab_single, tab_batch = st.tabs(["Single image", "Batch"])

    # ------------------------------------------------------------------ tab 1
    with tab_single:
        upload = st.file_uploader(
            "Drop a jpg, jpeg or png image", type=["jpg", "jpeg", "png"], key="single"
        )
        if upload is None:
            st.caption("Sentinel-2-style patches work best; anything else is resized bilinearly, as in training.")
        else:
            image, decode_error = open_image(upload)
            if decode_error:
                st.error(decode_error)
            else:
                if min(image.size) < 32:
                    st.warning(
                        "This image is smaller than 32 pixels on a side — the prediction will be "
                        "unreliable, but here it is anyway."
                    )
                st.image(image, caption=upload.name, use_container_width=True)
                try:
                    probs = predict(image, bundle)
                except Exception as exc:
                    st.error(f"Inference failed: {type(exc).__name__}: {exc}")
                else:
                    top = int(np.argmax(probs))
                    st.markdown(f"## {classes[top]} · {probs[top] * 100:.1f}%")
                    st.caption("Top three classes")
                    st.markdown(probability_bars(probs, classes, top=3), unsafe_allow_html=True)

    # ------------------------------------------------------------------ tab 2
    with tab_batch:
        uploads = st.file_uploader(
            "Drop several images", type=["jpg", "jpeg", "png"],
            accept_multiple_files=True, key="batch",
        )
        if uploads:
            rows, unreadable = [], []
            progress = st.progress(0.0, text="Classifying the batch...")
            for i, upload in enumerate(uploads):
                image, decode_error = open_image(upload)
                if decode_error:
                    unreadable.append(upload.name)
                    rows.append({"filename": upload.name, "predicted class": "(unreadable)",
                                 "confidence (%)": np.nan, "runner-up": "—"})
                else:
                    try:
                        probs = predict(image, bundle)
                    except Exception as exc:
                        unreadable.append(upload.name)
                        rows.append({"filename": upload.name,
                                     "predicted class": f"(error: {type(exc).__name__})",
                                     "confidence (%)": np.nan, "runner-up": "—"})
                    else:
                        order = np.argsort(probs)[::-1]
                        rows.append({
                            "filename": upload.name,
                            "predicted class": classes[int(order[0])],
                            "confidence (%)": round(probs[order[0]] * 100, 1),
                            "runner-up": classes[int(order[1])],
                        })
                progress.progress((i + 1) / len(uploads),
                                  text=f"Classifying {upload.name} ({i + 1} of {len(uploads)})")

            table = (
                pd.DataFrame(rows)
                .sort_values("confidence (%)", ascending=False, na_position="last")
                .reset_index(drop=True)
            )
            st.dataframe(table, use_container_width=True, hide_index=True)
            if unreadable:
                st.warning(f"{len(unreadable)} file(s) could not be read: {', '.join(unreadable)}")
            counts = table[~table["predicted class"].str.startswith("(")]["predicted class"].value_counts()
            if len(counts):
                st.bar_chart(counts, use_container_width=True)
            csv = table.to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV", data=csv,
                               file_name="eurosat_batch_predictions.csv", mime="text/csv")

    st.divider()
    with st.expander("How to read this"):
        st.markdown(
            "**A softmax confidence is a relative, not an absolute, statement.** "
            f"It only says how much this patch looks like each of the {len(classes)} classes "
            "compared with the alternatives, given what a small model could learn from the "
            "training data. It is not a guarantee: an unusual patch can get a confident wrong "
            "answer, and the model has no “none of the above” option, so it always picks a class."
        )
        st.markdown(
            "**The model is small and from scratch.** "
            f"{bundle['params']:,} parameters reading {bundle['input_size']}×{bundle['input_size']} "
            "RGB patches — every layer is hand-written tensor code and nothing was pretrained, "
            "so it sees far less than a large network would and can confuse classes that look "
            "alike from orbit, such as annual and permanent crops."
        )
        st.markdown(
            f"**The accuracy in the model card was measured once on the held-out test split** "
            f"({bundle['test_acc'] * 100:.1f}% on images the model never saw, after "
            f"{len(bundle['history'])} epochs of training). Treat it as the expected hit rate on "
            "similar Sentinel-2 patches — ordinary photographs will do worse."
        )

    st.caption(
        "Dataset: EuroSAT RGB — Sentinel-2 imagery, 27,000 labelled 64×64 patches in "
        f"{len(classes)} land-use classes. This model is a teaching demo, not a production classifier."
    )
