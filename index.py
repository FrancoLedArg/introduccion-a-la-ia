"""
Pipeline Colab: captura RGB → Haar → transferencia de estilo (TensorFlow Hub) en la región de cara.
Ejecutar desde colab.ipynb o llamar run_pipeline() tras importar el módulo.
"""
from __future__ import annotations

import functools
import io
from base64 import b64decode
from pathlib import Path

import cv2
import numpy as np
import PIL
import tensorflow as tf
import tensorflow_hub as hub

try:
    from google.colab.patches import cv2_imshow
    from google.colab.output import eval_js
    from IPython.display import Javascript, display
except ImportError:  # ejecución local sin Colab
    cv2_imshow = None
    eval_js = None
    Javascript = display = None

import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Índice en la lista ordenada de imágenes bajo assets/ (0 = primera). En Colab podés usar # @param
STYLE_INDEX = 0  # @param {type:"integer"}

HUB_HANDLE = "https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2"
CONTENT_SIZE = (256, 256)
STYLE_SIZE = (256, 256)


def imshow_colab_or_plt(rgb: np.ndarray, title: str | None = None) -> None:
    if cv2_imshow is not None:
        if title:
            print(title)
        cv2_imshow(rgb)
    else:
        plt.figure(figsize=(8, 6))
        plt.imshow(rgb)
        plt.axis("off")
        if title:
            plt.title(title)
        plt.show()


def capture_image() -> np.ndarray:
    if eval_js is None or Javascript is None or display is None:
        raise RuntimeError("capture_image() requiere Google Colab (eval_js / Javascript).")
    display(
        Javascript(
            """
    async function captureImage() {
        const video = document.createElement('video');
        const canvas = document.createElement('canvas');
        document.body.appendChild(video);
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = stream;
        await video.play();

        const context = canvas.getContext('2d');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        context.drawImage(video, 0, 0);
        stream.getTracks()[0].stop();
        video.remove();
        return canvas.toDataURL('image/png');
    }
    """
        )
    )
    data = eval_js("captureImage()")
    binary = b64decode(data.split(",")[1])
    image = np.array(PIL.Image.open(io.BytesIO(binary)).convert("RGB"))
    return image


def list_style_images(assets_dir: Path | None = None) -> list[Path]:
    base = assets_dir if assets_dir is not None else Path.cwd() / "assets"
    if not base.is_dir():
        return []
    patterns = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.JPEG", "*.PNG", "*.WEBP")
    found: set[Path] = set()
    for pat in patterns:
        found.update(base.glob(pat))
    return sorted(found, key=lambda p: p.name.lower())


def load_haar_cascades() -> tuple[
    cv2.CascadeClassifier,
    cv2.CascadeClassifier,
    cv2.CascadeClassifier,
    cv2.CascadeClassifier,
]:
    d = cv2.data.haarcascades
    face = cv2.CascadeClassifier(d + "haarcascade_frontalface_default.xml")
    eye = cv2.CascadeClassifier(d + "haarcascade_eye.xml")
    nose = cv2.CascadeClassifier(d + "haarcascade_mcs_nose.xml")
    mouth = cv2.CascadeClassifier(d + "haarcascade_mcs_mouth.xml")
    return face, eye, nose, mouth


def crop_center(image: tf.Tensor) -> tf.Tensor:
    shape = tf.shape(image)
    h, w = shape[1], shape[2]
    new_side = tf.minimum(h, w)
    offset_y = tf.maximum(h - w, 0) // 2
    offset_x = tf.maximum(w - h, 0) // 2
    return tf.image.crop_to_bounding_box(image, offset_y, offset_x, new_side, new_side)


def np_rgb_to_hub_batch(
    rgb_uint8: np.ndarray,
    image_size: tuple[int, int],
    preserve_aspect_ratio: bool = True,
) -> tf.Tensor:
    img = tf.constant(rgb_uint8, dtype=tf.float32) / 255.0
    img = img[tf.newaxis, ...]
    img = crop_center(img)
    return tf.image.resize(img, image_size, preserve_aspect_ratio=preserve_aspect_ratio)


def load_style_tensor_from_path(path: Path) -> tf.Tensor:
    data = path.read_bytes()
    img = tf.io.decode_image(data, channels=3, dtype=tf.float32)[tf.newaxis, ...]
    img = crop_center(img)
    img = tf.image.resize(img, STYLE_SIZE, preserve_aspect_ratio=True)
    return tf.nn.avg_pool(img, ksize=[1, 3, 3, 1], strides=[1, 1, 1, 1], padding="SAME")


@functools.lru_cache(maxsize=1)
def load_hub_module():
    return hub.load(HUB_HANDLE)


def square_bbox(x: int, y: int, w: int, h: int, scale: float = 1.1) -> tuple[int, int, int]:
    """Cuadrado centrado en el bbox de cara; devuelve x0, y0, lado (clamped a la imagen)."""
    cx = x + w // 2
    cy = y + h // 2
    side = int(max(w, h) * scale)
    x0 = cx - side // 2
    y0 = cy - side // 2
    return x0, y0, side


def clamp_square(x0: int, y0: int, side: int, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    x0 = max(0, min(x0, img_w - 1))
    y0 = max(0, min(y0, img_h - 1))
    side = min(side, img_w - x0, img_h - y0)
    return x0, y0, max(1, side), max(1, side)


def tf_batch_to_rgb_uint8(batch: tf.Tensor) -> np.ndarray:
    out = batch[0].numpy()
    return (np.clip(out * 255.0, 0, 255)).astype(np.uint8)


def blend_patch_ellipse(
    background: np.ndarray,
    patch: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
) -> np.ndarray:
    """Pega patch RGB redimensionado a (w,h) en background con máscara elipse y borde suave."""
    result = background.copy()
    patch_r = cv2.resize(patch, (w, h), interpolation=cv2.INTER_LINEAR)

    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        mask,
        (w // 2, h // 2),
        (int(w * 0.45), int(h * 0.48)),
        0,
        0,
        360,
        1.0,
        -1,
    )
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(w, h) * 0.05)
    mask = mask[..., np.newaxis]

    roi = result[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    blended = roi * (1 - mask) + patch_r.astype(np.float32) * mask
    result[y0 : y0 + h, x0 : x0 + w] = np.clip(blended, 0, 255).astype(np.uint8)
    return result


def draw_face_debug_bgr(
    bgr: np.ndarray,
    gray: np.ndarray,
    face_cascade: cv2.CascadeClassifier,
    eye_cascade: cv2.CascadeClassifier,
    nose_cascade: cv2.CascadeClassifier,
    mouth_cascade: cv2.CascadeClassifier,
) -> np.ndarray:
    out = bgr.copy()
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), 2)
        roi_gray = gray[y : y + h, x : x + w]
        roi_color = out[y : y + h, x : x + w]
        for (ex, ey, ew, eh) in eye_cascade.detectMultiScale(roi_gray):
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)
        for (nx, ny, nw, nh) in nose_cascade.detectMultiScale(roi_gray):
            cv2.rectangle(roi_color, (nx, ny), (nx + nw, ny + nh), (0, 0, 255), 2)
        for (mx, my, mw, mh) in mouth_cascade.detectMultiScale(roi_gray):
            cv2.rectangle(roi_color, (mx, my), (mx + mw, my + mh), (255, 255, 0), 2)
    return out


def run_pipeline(style_index: int | None = None, assets_dir: Path | None = None) -> None:
    style_index = STYLE_INDEX if style_index is None else style_index
    image_rgb = capture_image()
    h_img, w_img = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    face_cascade, eye_cascade, nose_cascade, mouth_cascade = load_haar_cascades()
    bgr_for_debug = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    debug_bgr = draw_face_debug_bgr(
        bgr_for_debug, gray, face_cascade, eye_cascade, nose_cascade, mouth_cascade
    )
    debug_rgb = cv2.cvtColor(debug_bgr, cv2.COLOR_BGR2RGB)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    style_paths = list_style_images(assets_dir)
    if not style_paths:
        print("No se encontraron imágenes de estilo en assets/. Revisá la ruta y %cd al repo.")
        imshow_colab_or_plt(debug_rgb, "Detecciones (sin estilos)")
        return

    style_index = int(style_index) % len(style_paths)
    style_path = style_paths[style_index]
    print(f"Estilos disponibles ({len(style_paths)}):")
    for i, p in enumerate(style_paths):
        mark = " <--" if i == style_index else ""
        print(f"  [{i}] {p.name}{mark}")

    if len(faces) == 0:
        print("No se detectó ningún rostro; mostrando captura y galería de detecciones vacías.")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].imshow(image_rgb)
        axes[0].set_title("Captura original")
        axes[0].axis("off")
        axes[1].imshow(debug_rgb)
        axes[1].set_title("Haar (sin rostro)")
        axes[1].axis("off")
        plt.tight_layout()
        plt.show()
        return

    hub_module = load_hub_module()
    style_tensor = load_style_tensor_from_path(style_path)

    x, y, w, h = faces[0]
    x0, y0, side = square_bbox(x, y, w, h)
    x0, y0, cw, ch = clamp_square(x0, y0, side, w_img, h_img)
    face_crop = image_rgb[y0 : y0 + ch, x0 : x0 + cw]
    content_tensor = np_rgb_to_hub_batch(face_crop, CONTENT_SIZE, preserve_aspect_ratio=False)

    stylized = hub_module(content_tensor, style_tensor)[0]
    styl_patch = tf_batch_to_rgb_uint8(stylized)

    composed = blend_patch_ellipse(image_rgb, styl_patch, x0, y0, cw, ch)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(image_rgb)
    axes[0].add_patch(
        patches.Rectangle((x, y), w, h, linewidth=2, edgecolor="lime", facecolor="none")
    )
    axes[0].set_title("Original + bbox cara")
    axes[0].axis("off")

    axes[1].imshow(PIL.Image.open(style_path).convert("RGB"))
    axes[1].set_title(f"Estilo [{style_index}]: {style_path.name}")
    axes[1].axis("off")

    axes[2].imshow(composed)
    axes[2].set_title("Resultado (cara estilizada)")
    axes[2].axis("off")
    plt.tight_layout()
    plt.show()

    imshow_colab_or_plt(debug_rgb, "Referencia: Haar (rostro, ojos, nariz, boca)")


if __name__ == "__main__":
    run_pipeline()
