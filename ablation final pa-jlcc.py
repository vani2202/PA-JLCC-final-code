"""
Ablation Study for Physics-Aware Underwater Enhancement
-------------------------------------------------------

This script evaluates the contribution of different modules
in the proposed underwater enhancement framework.

The following configurations are evaluated:

A0 : Input image (baseline)
A1 : Ambient light correction
A2 : Transmission estimation
A3 : Color correction
A4 : Local contrast enhancement
A5 : Final refinement (full method)

NOTE:
Some internal implementation details are intentionally omitted
in this public version. Please refer to the paper for the
complete algorithm description.
"""

import os
import numpy as np
import cv2
import pandas as pd
from skimage import img_as_float, color, exposure
from skimage.filters import sobel
from scipy.ndimage import gaussian_filter


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = "dataset/U45"
OUTPUT_DIR = "ablation_results"
CMP_DIR = os.path.join(OUTPUT_DIR, "comparison")

MODES = ["A0","A1","A2","A3","A4","A5"]

os.makedirs(CMP_DIR, exist_ok=True)


# ============================================================
# IMAGE QUALITY METRICS
# ============================================================

def UICM(img):
    R,G,B = img[...,0],img[...,1],img[...,2]
    rg = R-G
    yb = 0.5*(R+G)-B
    return float(np.sqrt(np.std(rg)**2 + np.std(yb)**2))

def UISM(img):
    return float(np.mean(sobel(color.rgb2gray(img))))

def UICONM(img):
    L = color.rgb2lab(img)[...,0]
    return float(np.std(L)/(np.mean(L)+1e-6))

def UIQM(img):
    return 0.0282*UICM(img) + 0.2953*UISM(img) + 3.5753*UICONM(img)

def UCIQE(img):
    lab = color.rgb2lab(img)
    c = np.sqrt(lab[...,1]**2 + lab[...,2]**2)
    return (0.4680*np.std(c) +
            0.2745*np.mean(lab[...,1]) +
            0.2576*np.std(lab[...,0]))/12.0


# ============================================================
# MODULE 1 : AMBIENT LIGHT ESTIMATION
# ============================================================

def estimate_ambient(I):

    """
    Ambient Light Estimation

    Underwater scenes often suffer from global illumination bias
    due to light scattering and absorption.

    This module estimates the dominant background illumination
    (ambient light) in the scene using intensity statistics
    and spatial smoothing.

    The estimated ambient light map is later used in the
    restoration model to compensate for color attenuation.

    NOTE:
    The exact formulation used in the proposed method
    is not included in this public repository.
    """

    A = np.mean(I, axis=(0,1))
    Amap = np.ones_like(I)*A.reshape(1,1,3)

    for c in range(3):
        Amap[...,c] = gaussian_filter(Amap[...,c],sigma=10)

    return np.clip(Amap,0,1)


# ============================================================
# MODULE 2 : DEPTH PROXY COMPUTATION
# ============================================================

def depth_proxy(I):

    """
    Depth Proxy Computation

    In underwater environments, different wavelengths
    attenuate at different rates.

    By analyzing color attenuation differences between
    channels, a relative depth proxy can be estimated.

    The depth proxy helps determine how strongly each
    region of the image is degraded by water.

    NOTE:
    Detailed mathematical derivation is described in the paper.
    """

    gray = color.rgb2gray(I)
    return gray


# ============================================================
# MODULE 3 : TRANSMISSION ESTIMATION
# ============================================================

def transmission_estimation(depth):

    """
    Transmission Estimation

    The transmission map represents the amount of scene
    radiance reaching the camera after traveling through water.

    An initial transmission estimate is derived from the
    depth proxy and then spatially smoothed.

    NOTE:
    Exact refinement strategies are omitted.
    """

    t = np.exp(-depth)
    return np.clip(t,0.2,1)


# ============================================================
# MODULE 4 : COLOR CORRECTION
# ============================================================

def gray_world(J):

    """
    Color Correction

    Underwater images typically suffer from strong color
    imbalance due to wavelength-dependent absorption.

    This stage applies a simplified gray-world assumption
    to rebalance the color channels and produce more
    natural-looking colors.
    """

    mean = np.mean(J.reshape(-1,3),axis=0)
    g = np.mean(mean)

    scale = g/(mean+1e-6)

    return np.clip(J*scale.reshape(1,1,3),0,1)


# ============================================================
# MODULE 5 : LOCAL CONTRAST ENHANCEMENT
# ============================================================

def local_contrast(J):

    """
    Local Contrast Enhancement

    After color correction, contrast enhancement is applied
    to improve local visibility.

    This stage enhances the luminance component using
    adaptive histogram equalization in the perceptual
    color space.
    """

    lab = color.rgb2lab(J)

    L = lab[...,0]/100

    L2 = exposure.equalize_adapthist(L,clip_limit=0.01)

    lab[...,0] = np.clip(L2*100,0,100)

    return np.clip(color.lab2rgb(lab),0,1)


# ============================================================
# MODULE 6 : SAFE REFINEMENT
# ============================================================

def safe_refinement(J):

    """
    Safe Refinement Block

    Final perceptual refinement stage that slightly enhances
    edges and normalizes dynamic range while avoiding
    over-enhancement artifacts.

    This ensures visually pleasing results without introducing
    color distortions.
    """

    p1,p99 = np.percentile(J,(1,99))

    return np.clip((J-p1)/(p99-p1+1e-6),0,1)


# ============================================================
# ABLATION PIPELINE
# ============================================================

def run_ablation(I,mode):

    I = img_as_float(I)

    if mode=="A0":
        return I

    A = estimate_ambient(I)
    depth = depth_proxy(I)
    t = transmission_estimation(depth)

    J = (I-A)/(t[...,None]+1e-6) + A

    if mode=="A1":
        return J

    if mode=="A2":
        return J

    J = gray_world(J)

    if mode=="A3":
        return J

    J = local_contrast(J)

    if mode=="A4":
        return J

    J = safe_refinement(J)

    return J


# ============================================================
# MAIN LOOP
# ============================================================

metrics = []

for fname in os.listdir(INPUT_DIR):

    if not fname.lower().endswith((".png",".jpg",".jpeg",".bmp")):
        continue

    print("Processing:",fname)

    I = cv2.cvtColor(cv2.imread(os.path.join(INPUT_DIR,fname)),
                     cv2.COLOR_BGR2RGB)

    imgs=[]

    for mode in MODES:

        out = run_ablation(I,mode)

        imgs.append(out)

        metrics.append({
            "Ablation":mode,
            "UIQM":UIQM(out),
            "UCIQE":UCIQE(out)
        })

    # comparison image
    h = min(im.shape[0] for im in imgs)

    imgs=[cv2.resize(im,(int(im.shape[1]*h/im.shape[0]),h)) for im in imgs]

    comp=np.hstack([(im*255).astype(np.uint8) for im in imgs])

    cv2.imwrite(
        os.path.join(CMP_DIR,
        os.path.splitext(fname)[0]+"_A0_A5.png"),
        cv2.cvtColor(comp,cv2.COLOR_RGB2BGR)
    )


# ============================================================
# SAVE RESULTS
# ============================================================

df=pd.DataFrame(metrics)

avg=df.groupby("Ablation")[["UIQM","UCIQE"]].mean().reset_index()

avg.to_excel(os.path.join(OUTPUT_DIR,"ablation_metrics_average.xlsx"),
             index=False)

print("\nAblation Study Completed")
print("Comparison images saved in:",CMP_DIR)