"""Evaluation metrics for image contrast analysis.

Provides RMS Contrast, Contrast Improvement Ratio (CIR), EME and the
original-vs-processed similarity metrics (MSE, PSNR, SSIM, NCC, MAE), plus a chunked
batch evaluator and report/export helpers.

Memory rule: arrays are never stored in session_state — each image is
decoded on demand, evaluated, and immediately discarded.
"""
from __future__ import annotations

import csv
import io
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import data
import processing as P
import batch
import export


# ------------------------------------------------------------------ metrics --

EPS = 1e-6  # small epsilon for log safety


def rms_contrast(arr: np.ndarray) -> float:
    """C_RMS = sqrt( (1/MN) * Σ(I_ij - μ)^2 )"""
    if arr.size == 0:
        return 0.0
    mu = arr.astype(np.float64).mean()
    return float(np.sqrt(np.mean((arr.astype(np.float64) - mu) ** 2)))


def cir(rms_orig: float, rms_proc: float) -> float | None:
    """CIR = RMS(processed) / RMS(original).  None when original RMS ≈ 0."""
    if rms_orig < EPS:
        return None
    return rms_proc / rms_orig


def eme(arr: np.ndarray, block_size: int = 8) -> float:
    """EME = (20 / (k1*k2)) * ΣΣ log10((Imax + ε) / (Imin + ε))"""
    h, w = arr.shape[:2]
    k1 = max(1, h // block_size)
    k2 = max(1, w // block_size)
    total = 0.0
    a = arr.astype(np.float64)
    for r in range(k1):
        for c in range(k2):
            blk = a[r * block_size:(r + 1) * block_size,
                     c * block_size:(c + 1) * block_size]
            if blk.size == 0:
                continue
            i_max = blk.max()
            i_min = blk.min()
            total += np.log10((i_max + EPS) / (i_min + EPS))
    return float(20.0 / max(k1 * k2, 1) * total)


PSNR_CAP = 100.0   # identical images give MSE = 0 (infinite PSNR); report this instead


def _pair(orig: np.ndarray, proc: np.ndarray):
    a, b = orig.astype(np.float64), proc.astype(np.float64)
    if a.shape != b.shape:
        raise ValueError("original and processed images must have the same size")
    return a, b


def mse(orig: np.ndarray, proc: np.ndarray) -> float:
    """MSE = (1/MN) * sum (I - K)^2"""
    a, b = _pair(orig, proc)
    return float(np.mean((a - b) ** 2))


def psnr(orig: np.ndarray, proc: np.ndarray, max_val: float = 255.0) -> float:
    """PSNR = 10 * log10(MAX^2 / MSE). Capped at PSNR_CAP when the images are identical."""
    m = mse(orig, proc)
    if m <= 0:
        return PSNR_CAP
    return float(min(PSNR_CAP, 10.0 * np.log10(max_val ** 2 / m)))


def ssim(orig: np.ndarray, proc: np.ndarray, max_val: float = 255.0) -> float:
    """Mean SSIM over the image, using the standard 11x11 Gaussian window (sigma 1.5),
    C1 = (0.01*MAX)^2 and C2 = (0.03*MAX)^2."""
    a, b = _pair(orig, proc)
    if min(a.shape) < 11:                      # too small for the window: one global window
        win = None
    else:
        win = (11, 11)
    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2

    def mean(x):
        return float(x.mean()) if win is None else cv2.GaussianBlur(x, win, 1.5)

    mu_a, mu_b = mean(a), mean(b)
    s_aa = mean(a * a) - mu_a * mu_a
    s_bb = mean(b * b) - mu_b * mu_b
    s_ab = mean(a * b) - mu_a * mu_b
    q = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return float(np.mean(q))


def ncc(orig: np.ndarray, proc: np.ndarray) -> float | None:
    """NCC = sum (I-Ibar)(K-Kbar) / sqrt(sum (I-Ibar)^2 * sum (K-Kbar)^2).
    None when either image is a single flat gray level (correlation is undefined)."""
    a, b = _pair(orig, proc)
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if den < EPS:
        return None
    return float((a * b).sum() / den)


def mae(orig: np.ndarray, proc: np.ndarray) -> float:
    """MAE = (1/MN) * sum |I - K|"""
    a, b = _pair(orig, proc)
    return float(np.mean(np.abs(a - b)))


# --------------------------------------------------- metric registry ----------

@dataclass(frozen=True)
class Metric:
    key: str
    name: str
    formula_html: str    # sidebar equation (uses same serif italic styling)
    description: str
    group: str = "contrast"   # "contrast" | "similarity"
    plain: str = ""           # one-line plain-English meaning
    words: str = ""           # the equation read step by step
    example: str = ""         # tiny worked example
    read: str = ""            # how to read the number
    why: str = ""             # why it matters for this app


METRICS = [
    Metric(
        "rms",
        "Root-Mean-Square(RMS) Contrast",
        'C<sub>RMS</sub> = √( (1/MN) · Σ(I<sub>ij</sub> − μ)² )',
        "Measures global contrast through pixel intensity variation.",
        plain="How spread out the brightness values are.",
        words="Find the average brightness (μ). Measure how far each pixel is from it, square those gaps, "
              "average them, then take the square root.",
        example="A flat gray image has RMS 0. An image that is half black and half white has RMS ≈ 127.",
        read="Higher = stronger contrast (a punchier image). Lower = flatter, more washed-out.",
        why="Tells you whether a technique made the whole image more or less contrasty.",
    ),
    Metric(
        "cir",
        "Contrast Improvement Ratio(CIR)",
        'CIR = C<sub>RMS</sub>(processed) / C<sub>RMS</sub>(original)',
        "Measures the relative change in global contrast between original and processed images.",
        plain="How many times more (or less) contrast the result has.",
        words="Divide the processed image's RMS contrast by the original's.",
        example="Original RMS 30, processed RMS 60 → CIR = 2.0, twice the contrast.",
        read="Above 1 = contrast went up. Exactly 1 = unchanged. Below 1 = contrast went down.",
        why="The quickest single number to judge whether a contrast technique did its job.",
    ),
    Metric(
        "eme",
        "Effective Measure of Enhancement(EME)",
        'EME = (20 / k₁k₂) · ΣΣ log₁₀( (I<sub>max</sub> + ε) / (I<sub>min</sub> + ε) )',
        "Evaluates local contrast by dividing the image into blocks and measuring local intensity ranges.",
        plain="How much contrast there is in small local patches.",
        words="Cut the image into small blocks (k₁ × k₂ of them). In each, compare the brightest to the darkest "
              "pixel as a ratio, take the log, and average over all blocks (ε avoids dividing by zero).",
        example="A block ranging from 20 to 200 scores higher than one ranging from 100 to 110.",
        read="Higher = more fine detail and edges. Use the block-size slider to change the patch size.",
        why="Global contrast can miss local detail; EME shows whether small structures (like thin bones) stand out.",
    ),
    Metric(
        "mse",
        "Mean Squared Error (MSE)",
        'MSE = (1/MN) · ΣΣ [ I(i,j) − K(i,j) ]²',
        "Average squared difference between the original and processed pixels.",
        group="similarity",
        plain="How big the pixel changes are, with large changes counting extra.",
        words="For every pixel, subtract the processed value K from the original value I, square it, then average "
              "over all M × N pixels.",
        example="A pixel changes from 100 to 110: error 10, squared 100. A pixel changing by 30 counts 900.",
        read="Lower = less change. 0 = identical images.",
        why="Shows how strongly a technique rewrites the image. A negative has a high MSE by design, so high does not mean bad.",
    ),
    Metric(
        "psnr",
        "Peak Signal-to-Noise Ratio (PSNR)",
        'PSNR = 10 · log₁₀( MAX² / MSE )',
        "MSE on a decibel scale, relative to the brightest possible value (MAX = 255).",
        group="similarity",
        plain="The same idea as MSE, flipped so that bigger means closer.",
        words="Take the largest possible pixel value squared (255²), divide by the MSE, then convert to decibels.",
        example="About 40 dB: almost identical. About 20 dB: a clear change. Identical images are shown as 100 dB.",
        read="Higher = closer to the original (dB). Rough guide: above 30 very close, 20–30 noticeable, below 20 strong change.",
        why="A standard quality score from image compression and denoising. Here it shows how far a result drifted from the original.",
    ),
    Metric(
        "ssim",
        "Structural Similarity Index (SSIM)",
        'SSIM = (2μ<sub>x</sub>μ<sub>y</sub> + C₁)(2σ<sub>xy</sub> + C₂) / '
        '((μ<sub>x</sub>² + μ<sub>y</sub>² + C₁)(σ<sub>x</sub>² + σ<sub>y</sub>² + C₂))',
        "Compares brightness, contrast and structure in small windows, then averages.",
        group="similarity",
        plain="Whether the two images still look structurally alike, closer to how people see.",
        words="In each small window compare three things: average brightness (μ), contrast (σ) and how the pixel "
              "patterns line up (σₓᵧ). C₁ and C₂ are tiny constants that avoid dividing by zero. Average over windows.",
        example="Brightening an image keeps its shapes, so SSIM stays high. Scrambling the shapes drops it fast.",
        read="Close to 1 = same structure. Closer to 0 = different. A negative image can score near 0 or below.",
        why="Tells you whether edges and anatomy survived the technique, even if brightness changed.",
    ),
    Metric(
        "ncc",
        "Normalized Cross-Correlation (NCC)",
        'NCC = Σ (I − Ī)(K − K̄) / √( Σ(I − Ī)² · Σ(K − K̄)² )',
        "Correlation between the original and processed pixel patterns.",
        group="similarity",
        plain="Do the bright and dark areas of the two images still match up?",
        words="Subtract each image's average (Ī and K̄), multiply the two images pixel by pixel and add up, "
              "then scale so the result stays between −1 and 1.",
        example="A brighter copy of an image still has NCC = 1. A negative has NCC = −1 (perfectly opposite).",
        read="1 = same pattern. 0 = unrelated. −1 = inverted. Shown as N/A for a completely flat image.",
        why="Ignores overall brightness and contrast shifts, so it checks that the picture content is preserved.",
    ),
    Metric(
        "mae",
        "Mean Absolute Error (MAE)",
        'MAE = (1/MN) · ΣΣ | I(i,j) − K(i,j) |',
        "Average absolute difference between the original and processed pixels.",
        group="similarity",
        plain="On average, how many gray levels each pixel moved.",
        words="For every pixel take the size of the difference between original I and processed K (ignore the sign), "
              "then average over all M × N pixels.",
        example="MAE = 12 means a typical pixel is 12 levels (out of 255) brighter or darker.",
        read="Lower = less change. 0 = identical images.",
        why="The easiest similarity number to read, because it is in plain gray levels.",
    ),
]
SIM_KEYS = ("mse", "psnr", "ssim", "ncc", "mae")
METRIC_BY_KEY = {m.key: m for m in METRICS}
def sentence_lines(text: str) -> list[str]:
    """Split text so every sentence ("Higher = …", "Lower = …") gets its own line."""
    return [p.strip() for p in text.replace(". ", ".\n").split("\n") if p.strip()]


AGG_ROWS = [("RMS (Original)", "rms_orig"), ("RMS (Processed)", "rms_proc"), ("CIR", "cir"),
            ("EME (Original)", "eme_orig"), ("EME (Processed)", "eme_proc"),
            ("MSE", "mse"), ("PSNR (dB)", "psnr"), ("SSIM", "ssim"), ("NCC", "ncc"), ("MAE", "mae")]


# ---------------------------------------------------- state --------------------

def init_eval_state():
    """Call once from data.init_state to register evaluation session keys."""
    defaults = {
        "eval_results": [],     # list of dicts per image
        "eval_job": None,       # running eval job
        "eval_block_size": 8,   # EME block size
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


# --------------------------------------------- evaluate one image pair --------

def evaluate_pair(orig_arr: np.ndarray, proc_arr: np.ndarray,
                  block_size: int = 8) -> dict:
    """Compute all metrics for a (original, processed) pair."""
    rms_o = rms_contrast(orig_arr)
    rms_p = rms_contrast(proc_arr)
    cir_v = cir(rms_o, rms_p)
    eme_o = eme(orig_arr, block_size)
    eme_p = eme(proc_arr, block_size)
    ncc_v = ncc(orig_arr, proc_arr)
    return {
        "rms_orig": round(rms_o, 4),
        "rms_proc": round(rms_p, 4),
        "cir": round(cir_v, 4) if cir_v is not None else None,
        "eme_orig": round(eme_o, 4),
        "eme_proc": round(eme_p, 4),
        "mse": round(mse(orig_arr, proc_arr), 4),
        "psnr": round(psnr(orig_arr, proc_arr), 4),
        "ssim": round(ssim(orig_arr, proc_arr), 4),
        "ncc": round(ncc_v, 4) if ncc_v is not None else None,
        "mae": round(mae(orig_arr, proc_arr), 4),
    }


def evaluate_single(arr: np.ndarray, block_size: int = 8) -> dict:
    """Standalone metrics for a single image (no CIR)."""
    rms_v = rms_contrast(arr)
    eme_v = eme(arr, block_size)
    return {
        "rms_orig": round(rms_v, 4),
        "rms_proc": None,
        "cir": None,
        "eme_orig": round(eme_v, 4),
        "eme_proc": None,
        **{k: None for k in SIM_KEYS},
    }


# --------------------------------------------- batch evaluation ---------------

def start_eval_job(tech_key: str | None = None):
    """Launch an evaluation job over currently loaded images.
    If tech_key is None, use the currently selected transformation.
    """
    s = st.session_state
    tkey = tech_key or s.tech
    t = P.get(tkey)
    params = batch.params_for(t)
    block_size = s.get("eval_block_size", 8)
    s.eval_results = []
    s.eval_job = {
        "active": True,
        "ids": [i["id"] for i in s.imgs],
        "pos": 0,
        "tech_key": tkey,
        "tech_name": t.name,
        "params": params,
        "block_size": block_size,
        "t0": time.time(),
        "done": 0,
        "failed": 0,
    }


def cancel_eval_job():
    if st.session_state.eval_job:
        st.session_state.eval_job["active"] = False


def eval_step(budget: float = 0.45) -> bool:
    """Process evaluation items for ~budget seconds. Returns True when done."""
    s = st.session_state
    job = s.eval_job
    if not job or not job["active"]:
        return True
    t = P.get(job["tech_key"])
    end = time.perf_counter() + budget
    while job["pos"] < len(job["ids"]) and time.perf_counter() < end:
        item = data.find(job["ids"][job["pos"]])
        job["pos"] += 1
        if item is None:
            continue
        try:
            arr, _ = data.load_gray(item["path"], max_side=1024)
            proc = t.func(arr, **job["params"])
            metrics = evaluate_pair(arr, proc, job["block_size"])
            s.eval_results.append({
                "name": item["name"],
                "id": item["id"],
                "tech": job["tech_name"],
                "status": "done",
                **metrics,
            })
            job["done"] += 1
        except Exception as e:
            s.eval_results.append({
                "name": item["name"],
                "id": item["id"],
                "tech": job["tech_name"],
                "status": "failed",
                "error": str(e)[:100],
                "rms_orig": None, "rms_proc": None, "cir": None,
                "eme_orig": None, "eme_proc": None,
                **{k: None for k in SIM_KEYS},
            })
            job["failed"] += 1
    if job["pos"] >= len(job["ids"]):
        job["active"] = False
        return True
    return False


# ------------------------------------------------ results helpers -------------

def eval_dataframe() -> pd.DataFrame:
    rows = st.session_state.eval_results
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    cols = ["name", "tech", "rms_orig", "rms_proc", "cir", "eme_orig", "eme_proc",
            "mse", "psnr", "ssim", "ncc", "mae", "status"]
    cols = [c for c in cols if c in df.columns]
    df = df[cols].copy()
    rename = {
        "name": "Image", "tech": "Transformation",
        "rms_orig": "RMS (Original)", "rms_proc": "RMS (Processed)",
        "cir": "CIR", "eme_orig": "EME (Original)", "eme_proc": "EME (Processed)",
        "mse": "MSE", "psnr": "PSNR (dB)", "ssim": "SSIM", "ncc": "NCC", "mae": "MAE",
        "status": "Status",
    }
    df.rename(columns=rename, inplace=True)
    return df


def summary_stats() -> dict | None:
    """Compute aggregate statistics from eval_results."""
    rows = [r for r in st.session_state.eval_results if r["status"] == "done"]
    if not rows:
        return None
    total = len(st.session_state.eval_results)
    done = len(rows)
    failed = total - done

    rms_o = [r["rms_orig"] for r in rows if r["rms_orig"] is not None]
    rms_p = [r["rms_proc"] for r in rows if r["rms_proc"] is not None]
    cirs = [r["cir"] for r in rows if r["cir"] is not None]
    eme_o = [r["eme_orig"] for r in rows if r["eme_orig"] is not None]
    eme_p = [r["eme_proc"] for r in rows if r["eme_proc"] is not None]

    def agg(vals):
        if not vals:
            return {"mean": None, "min": None, "max": None, "std": None}
        a = np.array(vals)
        return {"mean": round(float(a.mean()), 4), "min": round(float(a.min()), 4),
                "max": round(float(a.max()), 4), "std": round(float(a.std()), 4)}

    # Mutually exclusive categories for contrast change
    TOL = 0.005  # changes within ±0.5% are considered effectively unchanged
    unchanged = sum(1 for c in cirs if abs(c - 1.0) <= TOL)
    increased = sum(1 for c in cirs if c > 1.0 + TOL)
    decreased = sum(1 for c in cirs if c < 1.0 - TOL)
    n_cir = max(len(cirs), 1)

    return {
        "total": total, "done": done, "failed": failed,
        "rms_orig": agg(rms_o), "rms_proc": agg(rms_p),
        "cir": agg(cirs), "eme_orig": agg(eme_o), "eme_proc": agg(eme_p),
        **{k: agg([r[k] for r in rows if r.get(k) is not None]) for k in SIM_KEYS},
        "pct_increased": round(100 * increased / n_cir, 1),
        "pct_unchanged": round(100 * unchanged / n_cir, 1),
        "pct_decreased": round(100 * decreased / n_cir, 1),
    }


# ------------------------------------------------ auto conclusion -------------

def generate_conclusion(stats: dict, tech_name: str) -> str:
    """Generate a cohesive, humanized, and data-driven analytical summary."""
    if stats is None or stats["done"] == 0:
        return "No evaluation data available to summarize."

    n = stats["done"]
    total = stats["total"]
    failed = stats["failed"]
    cir_s = stats["cir"]
    rms_o, rms_p = stats["rms_orig"], stats["rms_proc"]
    eme_o, eme_p = stats["eme_orig"], stats["eme_proc"]

    paragraphs = []

    # 1. Executive Summary
    mean_cir = cir_s["mean"]
    pct_inc = stats["pct_increased"]
    pct_dec = stats["pct_decreased"]
    pct_unc = stats["pct_unchanged"]

    if mean_cir is not None:
        if mean_cir > 1.05:
            trend = "an overall gain in image contrast"
        elif mean_cir >= 0.995:
            trend = "relatively stable contrast levels"
        else:
            trend = "an overall reduction in image contrast"

        lead = (
            f"Evaluating **{tech_name}** across **{n:,}** image{'s' if n != 1 else ''} "
            f"demonstrated {trend}, achieving an average Contrast Improvement Ratio (CIR) of **{mean_cir:.3f}**."
        )
    else:
        lead = f"Evaluated **{tech_name}** on **{n:,}** image{'s' if n != 1 else ''}."

    if failed > 0:
        lead += f" *(Note: {failed:,} of {total:,} images could not be processed due to errors.)*"
    paragraphs.append(lead)

    # 2. Distribution and Consistency
    dist_parts = []
    if mean_cir is not None:
        breakdown = []
        if pct_inc > 0:
            breakdown.append(f"**{pct_inc:.0f}%** of images showed higher contrast")
        if pct_unc > 0:
            breakdown.append(f"**{pct_unc:.0f}%** remained virtually unchanged")
        if pct_dec > 0:
            breakdown.append(f"**{pct_dec:.0f}%** experienced lower contrast")

        if breakdown:
            dist_parts.append(f"Across the cohort, {', '.join(breakdown)}.")

        std = cir_s["std"]
        c_min, c_max = cir_s["min"], cir_s["max"]
        if std is not None and c_min is not None and c_max is not None:
            if std <= 0.10:
                dist_parts.append(
                    f"Results were remarkably consistent across test samples, with CIR values tightly bounded "
                    f"between {c_min:.3f} and {c_max:.3f} (σ = {std:.3f})."
                )
            elif std <= 0.25:
                dist_parts.append(
                    f"The effect was moderately uniform across images, spanning from {c_min:.3f} to {c_max:.3f} (σ = {std:.3f})."
                )
            else:
                dist_parts.append(
                    f"There was noticeable variability in how individual images responded, ranging widely from "
                    f"{c_min:.3f} up to {c_max:.3f} (σ = {std:.3f}), suggesting sensitivity to initial exposure or content."
                )

    if dist_parts:
        paragraphs.append(" ".join(dist_parts))

    # 3. Global (RMS) & Local (EME) Details
    metrics_detail = []
    if rms_o["mean"] is not None and rms_p["mean"] is not None:
        delta_rms = rms_p["mean"] - rms_o["mean"]
        direction = "increased" if delta_rms > 0 else ("decreased" if delta_rms < 0 else "held steady")
        metrics_detail.append(
            f"Global Root Mean Square (RMS) contrast {direction} from **{rms_o['mean']:.2f}** to **{rms_p['mean']:.2f}** "
            f"({'+' if delta_rms >= 0 else ''}{delta_rms:.2f} shift)."
        )

    if eme_o["mean"] is not None and eme_p["mean"] is not None:
        delta_eme = eme_p["mean"] - eme_o["mean"]
        if delta_eme > 0.5:
            metrics_detail.append(
                f"Local block contrast (EME) also improved from **{eme_o['mean']:.2f}** to **{eme_p['mean']:.2f}**, "
                f"indicating enhanced intra-region edge definition."
            )
        elif delta_eme < -0.5:
            metrics_detail.append(
                f"Local block contrast (EME) dropped slightly from **{eme_o['mean']:.2f}** to **{eme_p['mean']:.2f}**, "
                f"reflecting compression in local feature separation."
            )
        else:
            metrics_detail.append(
                f"Local block contrast (EME) remained largely steady at **{eme_p['mean']:.2f}** (baseline: {eme_o['mean']:.2f})."
            )

    if metrics_detail:
        paragraphs.append(" ".join(metrics_detail))

    # 4. Similarity to the original
    if stats["ssim"]["mean"] is not None:
        ps = stats["psnr"]["mean"]
        sm = stats["ssim"]["mean"]
        level = ("stayed very close to" if sm >= 0.9 else "stayed fairly similar to" if sm >= 0.6
                 else "changed substantially from")
        paragraphs.append(
            f"Compared with the originals, the processed images {level} the originals "
            f"(mean SSIM **{sm:.3f}**, PSNR **{ps:.1f} dB**, MAE **{stats['mae']['mean']:.1f}** gray levels). "
            f"These numbers measure how much the technique changed the image, not whether it is better.")

    return "\n\n".join(paragraphs)


# ------------------------------------------------ export / report -------------

def eval_xlsx_bytes() -> bytes:
    """Per-image evaluation results as an Excel workbook."""
    df = eval_dataframe()
    return export.to_xlsx({"Results": df}) if not df.empty else b""


def eval_report_xlsx() -> bytes:
    """Full evaluation report as an Excel workbook: summary + conclusion, aggregate
    statistics, per-image results and a guide to every metric."""
    stats = summary_stats()
    rows = st.session_state.eval_results
    if not rows:
        return b""
    tech_name = rows[0].get("tech", "Unknown")
    summary = [("Report", "Pixio — Evaluation Report"),
               ("Generated", datetime.now().strftime("%Y-%m-%d %H:%M")),
               ("Transformation", tech_name)]
    sheets = {}
    if stats:
        summary += [("Total images", stats["total"]), ("Successful", stats["done"]),
                    ("Failed", stats["failed"]),
                    ("Contrast increased (%)", stats["pct_increased"]),
                    ("Contrast unchanged (%)", stats["pct_unchanged"]),
                    ("Contrast decreased (%)", stats["pct_decreased"]), ("", "")]
        summary += [("Conclusion" if i == 0 else "", export.plain(p))
                    for i, p in enumerate(generate_conclusion(stats, tech_name).split("\n\n"))]
    sheets["Summary"] = pd.DataFrame(summary, columns=["Item", "Value"])
    if stats:
        sheets["Aggregate Statistics"] = pd.DataFrame(
            [{"Metric": label, "Mean": stats[k]["mean"], "Min": stats[k]["min"],
              "Max": stats[k]["max"], "Std": stats[k]["std"]}
             for label, k in AGG_ROWS if stats[k]["mean"] is not None])
    df = eval_dataframe()
    if not df.empty:
        sheets["Individual Results"] = df
    sheets["Metric Guide"] = pd.DataFrame(
        [{"Metric": m.name, "Type": m.group.title(), "Equation": export.plain(m.formula_html),
          "In plain words": m.plain, "How it works": m.words, "Example": m.example,
          "Better when": "\n".join(sentence_lines(m.read)), "Why it matters here": m.why}
         for m in METRICS])
    return export.to_xlsx(sheets)
