"""Transformers provider: CPU relative depth with Depth Anything V2 Small and captions with Florence-2 base."""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps

PROVIDER = "transformers"
UPSTREAM_VERSION = "5.27.1"
CAPABILITY = "image.analyze.depth@1"
MODEL_FILES = "depth-anything-v2-small"
_PROCESSOR = None
_MODEL = None

CAPTION = "image.analyze.caption@1"
CAPTION_FILES = "florence-2-base"
# What Florence-2 is asked for at each length.
CAPTION_TASKS = {
    "sentence": "<CAPTION>",
    "short": "<DETAILED_CAPTION>",
    "paragraph": "<MORE_DETAILED_CAPTION>",
}
_CAPTIONER = None


def _model_dir(name=MODEL_FILES):
    files_dir = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
    return os.path.join(files_dir, name)


def _ensure_windows_username():
    """Provide a username when the isolated Windows runtime omits it."""
    if os.name != "nt":
        return

    username_keys = ("LOGNAME", "USER", "LNAME", "USERNAME")

    if any(os.environ.get(key) for key in username_keys):
        return

    import ntpath

    user_profile = os.environ.get("USERPROFILE", "")
    username = ntpath.basename(user_profile.rstrip("\\/"))

    os.environ["USERNAME"] = username or "creativeworkshop"


def _load_estimator():
    """Load the pinned model once, strictly from the runtime-installed local files."""
    global _PROCESSOR, _MODEL

    if _PROCESSOR is None or _MODEL is None:
        _ensure_windows_username()
        import torch

        from transformers import AutoModelForDepthEstimation
        from transformers.models.dpt.image_processing_pil_dpt import (
            DPTImageProcessorPil,
        )

        model_dir = _model_dir()

        if not os.path.isfile(os.path.join(model_dir, "model.safetensors")):
            raise FileNotFoundError(
                f"Depth Anything V2 Small weights were not found in {model_dir}; "
                "run `bin/cw add transformers` while connected to the internet"
            )

        # Use the explicit PIL backend instead of AutoImageProcessor.
        _PROCESSOR = DPTImageProcessorPil.from_pretrained(
            model_dir,
            local_files_only=True,
        )

        _MODEL = AutoModelForDepthEstimation.from_pretrained(
            model_dir,
            local_files_only=True,
            use_safetensors=True,
        )

        _MODEL.to("cpu")
        _MODEL.eval()

    return _PROCESSOR, _MODEL

def _normalise_depth(prediction):
    """Convert a 2-D prediction to an 8-bit grayscale image."""
    values = np.asarray(prediction, dtype=np.float32)

    # Remove leading batch/channel dimensions, but retain H and W.
    while values.ndim > 2 and values.shape[0] == 1:
        values = values[0]

    if values.ndim != 2 or not values.size:
        raise ValueError("depth model returned an invalid prediction shape")

    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("depth model returned no finite depth values")

    low = float(values[finite].min())
    high = float(values[finite].max())
    values = np.nan_to_num(values, nan=low, posinf=high, neginf=low)

    if high - low <= 1e-8:
        pixels = np.zeros(values.shape, dtype=np.uint8)
    else:
        scaled = np.clip((values - low) / (high - low), 0.0, 1.0)
        pixels = np.rint(scaled * 255.0).astype(np.uint8)

    return Image.fromarray(pixels)


def _estimate(image):
    processor, model = _load_estimator()
    import torch

    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        outputs = model(**inputs)
    processed = processor.post_process_depth_estimation(
        outputs, target_sizes=[(image.height, image.width)]
    )
    if not processed or "predicted_depth" not in processed[0]:
        raise ValueError("depth model did not return predicted_depth")
    return _normalise_depth(processed[0]["predicted_depth"])


def _load_captioner():
    """Load the pinned caption model once, strictly from the runtime-installed local files."""
    global _CAPTIONER

    if _CAPTIONER is None:
        _ensure_windows_username()
        import torch

        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        model_dir = _model_dir(CAPTION_FILES)
        if not os.path.isfile(os.path.join(model_dir, "model.safetensors")):
            raise FileNotFoundError(
                f"Florence-2 weights were not found in {model_dir}; "
                "run `bin/cw add transformers` while connected to the internet"
            )

        processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        # The weights are stored in half precision, which many CPUs run slowly or not at all.
        model = Florence2ForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True, dtype=torch.float32
        )
        model.to("cpu")
        model.eval()
        _CAPTIONER = processor, model

    return _CAPTIONER


def _visible_rgb(image):
    """The picture as a person sees it: upright, 8-bit, transparent areas on white."""
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I;16"):
        # Pillow clips 16-bit grey instead of scaling it, which turns the picture white.
        image = Image.fromarray((np.asarray(image) // 257).astype(np.uint8))
    if image.has_transparency_data:
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white, image)
    return image.convert("RGB")


def _write_caption(image, length):
    processor, model = _load_captioner()
    import torch

    inputs = processor(text=CAPTION_TASKS[length], images=image, return_tensors="pt")
    with torch.inference_mode():
        tokens = model.generate(**inputs, max_new_tokens=512, num_beams=3, do_sample=False)
    text = processor.batch_decode(tokens, skip_special_tokens=True)[0]
    # Longer answers open with "The image shows", which says nothing in a caption.
    text = " ".join(text.split()).removeprefix("The image shows ")
    if not text:
        raise ValueError("no caption could be written for this picture")
    return text[0].upper() + text[1:]


def caption(params):
    with Image.open(params["inputs"]["image"]["path"]) as opened:
        image = _visible_rgb(opened)
    length = params["settings"]["length"]
    text = _write_caption(image, length)

    os.makedirs(params["output_dir"], exist_ok=True)
    output = os.path.join(params["output_dir"], "caption.txt")
    with open(output, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    return {"outputs": {"caption": {
        "path": output,
        "format": "txt",
        "props": {"language": "en", "words": len(text.split())},
    }}}


def invoke(params):
    capability = params["capability"]
    if capability == CAPTION:
        return caption(params)
    if capability != CAPABILITY:
        raise LookupError(f"{PROVIDER} does not implement {capability}")

    source = params["inputs"]["image"]["path"]
    output_dir = params["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = image.size
        depth = _estimate(image)

    if depth.size != (width, height):
        raise ValueError(
            f"depth model returned {depth.size[0]}x{depth.size[1]}, "
            f"expected {width}x{height}"
        )

    output = os.path.join(output_dir, "depth.png")
    depth.save(output, format="PNG")
    return {"outputs": {"depth": {
        "path": output,
        "format": "png",
        "props": {"width": width, "height": height, "mode": "L", "depth_kind": "relative"},
    }}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id = request.get("id")
        try:
            method = request.get("method")
            if method == "describe":
                result = {"provider": PROVIDER, "upstream_version": UPSTREAM_VERSION,
                          "bindings": [CAPTION, CAPABILITY]}
            elif method == "invoke":
                result = invoke(request.get("params") or {})
            elif method == "shutdown":
                response = {"jsonrpc": "2.0", "id": request_id, "result": {"ok": True}}
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(f"unknown method: {method}")
            response = {"jsonrpc": "2.0", "id": request_id, "result": result}
        except Exception as exc:
            response = {"jsonrpc": "2.0", "id": request_id,
                        "error": {"code": -32000, "message": str(exc),
                                  "data": {"code": "transformers.failed", "message": str(exc), "fix": "check the input image and provider installation"}}}
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
