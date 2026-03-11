"""
Underwater Image Enhancement Framework
--------------------------------------

This repository provides a simplified implementation of the proposed
underwater image enhancement pipeline used in our research.

NOTE:
Some implementation details are intentionally omitted in this public
version of the code. Please refer to the published paper for the full
algorithmic description and mathematical formulation.
"""

import os
import numpy as np
import imageio.v2 as imageio
import pandas as pd
from skimage import img_as_float, img_as_ubyte, color
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ---------------------- IMAGE LOADING ----------------------
def load_image(path):
    img = imageio.imread(path)
    img = img_as_float(img)

    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)

    return np.clip(img, 0, 1)


def save_image(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img8 = img_as_ubyte(np.clip(img, 0, 1))
    imageio.imwrite(path, img8)


# ---------------------- BASIC METRICS ----------------------
def mse_metric(I, J):
    return float(np.mean((I - J) ** 2))


def rmse_metric(I, J):
    return float(np.sqrt(np.mean((I - J) ** 2)))


def evaluate_metrics(J, I):

    metrics = {}

    metrics["PSNR"] = peak_signal_noise_ratio(I, J, data_range=1)
    metrics["SSIM"] = structural_similarity(I, J, channel_axis=-1, data_range=1)

    metrics["MSE"] = mse_metric(I, J)
    metrics["RMSE"] = rmse_metric(I, J)

    return metrics


# ---------------------- AMBIENT LIGHT ESTIMATION ----------------------
def estimate_ambient(I):
    """
    Ambient Light Estimation

    Underwater images are affected by strong light scattering and
    absorption. These effects introduce a global illumination
    component called ambient light.

    This step estimates the background illumination color present
    in the underwater scene. The estimation typically relies on
    global intensity statistics and spatial smoothing to obtain
    a stable ambient light map.

    The estimated ambient light is later used in the image
    restoration model to compensate for color attenuation.

    NOTE:
    The exact estimation strategy used in the proposed method is
    not included in this public repository.
    """

    # Implementation intentionally omitted
    return np.ones_like(I) * np.mean(I)


# ---------------------- DEPTH PROXY COMPUTATION ----------------------
def depth_proxy(I):
    """
    Depth Proxy Computation

    In underwater environments, different wavelengths of light
    attenuate at different rates as they travel through water.

    This property allows us to estimate a relative depth map
    (depth proxy) using color attenuation cues.

    Regions with stronger attenuation are assumed to be farther
    from the camera, while less attenuated regions are considered
    closer.

    The computed depth proxy guides the transmission estimation
    during the restoration stage.

    NOTE:
    The mathematical formulation of this depth estimation method
    is described in detail in the paper.
    """

    # Simplified placeholder depth map
    gray = color.rgb2gray(I)
    return gray


# ---------------------- TRANSMISSION REFINEMENT ----------------------
def refine_transmission(depth):
    """
    Transmission Refinement

    The transmission map represents the portion of scene radiance
    that reaches the camera after traveling through water.

    An initial transmission estimate is derived from the depth proxy.
    This estimate is then refined using spatial regularization to
    ensure smoothness while preserving important structural edges.

    A refined transmission map helps to better recover the true
    scene radiance during image restoration.

    NOTE:
    The exact refinement procedure used in the proposed method is
    not fully included in this repository.
    """

    # Simplified transmission estimation
    transmission = np.exp(-depth)
    transmission = np.clip(transmission, 0.1, 1)

    return transmission


# ---------------------- IMAGE RECOVERY ----------------------
def recover_image(I, A, t):
    """
    Image Restoration Model

    Using the estimated ambient light (A) and transmission map (t),
    the degraded underwater image is restored based on a simplified
    image formation model.

    This step attempts to recover the true scene radiance by
    compensating for scattering and attenuation effects.
    """

    J = (I - A) / (t[..., None] + 1e-6) + A
    return np.clip(J, 0, 1)


# ---------------------- SAFE REFINEMENT BLOCK ----------------------
def safe_refinement(J):
    """
    Safe Refinement Block

    After the primary restoration stage, a mild refinement step is
    applied to improve perceptual quality.

    This stage performs gentle contrast normalization and
    edge-aware enhancement while avoiding excessive sharpening
    or color distortion.

    The goal is to enhance visual clarity while preserving
    natural appearance.

    NOTE:
    Only a simplified refinement strategy is included here.
    """

    p1, p99 = np.percentile(J, (1, 99))
    J = np.clip((J - p1) / (p99 - p1 + 1e-6), 0, 1)

    return J


# ---------------------- SOLVER ITERATIONS ----------------------
def enhancement_solver(I):
    """
    Iterative Enhancement Solver

    The proposed enhancement framework employs an iterative
    optimization strategy to progressively improve image quality.

    Each iteration typically consists of:

    1. Ambient light estimation
    2. Depth proxy computation
    3. Transmission estimation and refinement
    4. Scene radiance recovery
    5. Color and contrast correction

    This alternating optimization process gradually improves
    visibility, color balance, and structural clarity.

    NOTE:
    The complete optimization pipeline is described in the paper.
    """

    J = I.copy()

    for _ in range(3):

        A = estimate_ambient(J)
        depth = depth_proxy(J)
        t = refine_transmission(depth)

        J = recover_image(J, A, t)

    J = safe_refinement(J)

    return J


# ---------------------- MAIN LOOP ----------------------
def main():

    input_folder = "dataset/U45"
    output_folder = "results"

    os.makedirs(output_folder, exist_ok=True)

    records = []

    for fname in os.listdir(input_folder):

        if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            continue

        print("Processing:", fname)

        img_path = os.path.join(input_folder, fname)

        I = load_image(img_path)

        J = enhancement_solver(I)

        save_path = os.path.join(output_folder, fname)
        save_image(save_path, J)

        M = evaluate_metrics(J, I)
        M["Image"] = fname

        records.append(M)

    df = pd.DataFrame(records)

    excel_path = os.path.join(output_folder, "metrics.xlsx")
    df.to_excel(excel_path, index=False)

    print("\nProcessing Completed")
    print("Metrics saved to:", excel_path)


if __name__ == "__main__":
    main()