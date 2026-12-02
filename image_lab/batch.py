"""Chunked batch runner (driven by a fragment) + exports. No output images are kept in RAM."""
from __future__ import annotations

import io
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import streamlit as st
from PIL import Image

import data
import processing as P


WORKERS = min(8, os.cpu_count() or 1)
CHUNK = WORKERS * 2     # images compressed in parallel per round


def params_for(t: P.Transform) -> dict:
    return {v.key: st.session_state.get(f"v_{t.key}_{v.key}", v.default) for v in t.vars}


def selected() -> list:
    """Techniques to run: every one in "All techniques" mode, else the selected one."""
    s = st.session_state
    return list(P.TRANSFORMS) if s.all_techs else [P.get(s.tech)]


def start_job(compress: bool = False):
    s = st.session_state
    s.results = {}
    s.zip_path = None
    # Never store processed arrays in session_state — reprocess on demand at zip time
    s.job = {"active": True, "ids": [i["id"] for i in s.imgs], "pos": 0,
             "techs": [(t.key, params_for(t)) for t in selected()],
             "t0": time.time(), "done": 0, "failed": 0,
             "compress": compress}


def start_compressed_job():
    """Compress every image first, then process the small copies."""
    start_job(compress=True)


def _compress_many(pool, items: list) -> list:
    """Compress items in parallel. Returns one compressed path or Exception per item."""
    futs = [pool.submit(data.compress, it["path"], data.compressed_path(it["id"])) for it in items]
    return [f.exception() or f.result() for f in futs]


def _run_one(item, job, load):
    """Load one image, run every technique of the job and record the outcome (the output is discarded)."""
    s = st.session_state
    try:
        arr = load()
        runs = []       # (technique name, ms)
        for key, params in job["techs"]:
            t = P.get(key)
            t0 = time.perf_counter()
            t.func(arr, **params)
            runs.append((t.name, round((time.perf_counter() - t0) * 1000, 2)))
        s.results[item["id"]] = {"status": "done", "runs": runs,
                                 "small": bool(job.get("compress")),
                                 "dims": f"{arr.shape[1]}×{arr.shape[0]}"}
        job["done"] += 1
    except Exception as e:
        s.results[item["id"]] = {"status": "failed",
                                 "runs": [(P.get(k).name, None) for k, _ in job["techs"]],
                                 "error": str(e)[:80]}
        job["failed"] += 1


def _step_compressed(job, end):
    """Like the normal loop, but in chunks: compress a chunk in parallel, then process it."""
    def load(src):
        if isinstance(src, Exception):
            raise src
        return data.load_gray(src, max_side=None)[0]

    with ThreadPoolExecutor(WORKERS) as pool:
        while job["pos"] < len(job["ids"]) and time.perf_counter() < end:
            ids = job["ids"][job["pos"]:job["pos"] + CHUNK]
            items = [it for it in map(data.find, ids) if it]
            for item, src in zip(items, _compress_many(pool, items)):
                _run_one(item, job, lambda: load(src))
            job["pos"] += len(ids)


def result_source(item: dict) -> str:
    """File the displayed result is computed from: the compressed copy after a
    successful "Compress & process" run, otherwise the original."""
    r = st.session_state.results.get(item["id"], {})
    small = data.compressed_path(item["id"])
    return small if r.get("small") and os.path.exists(small) else item["path"]


def cancel_job():
    if st.session_state.job:
        st.session_state.job["active"] = False


def step(budget: float = 0.45) -> bool:
    """Process items for ~budget seconds. Returns True when the job is finished."""
    s = st.session_state
    job = s.job
    if not job or not job["active"]:
        return True
    end = time.perf_counter() + budget
    if job.get("compress"):
        _step_compressed(job, end)
    while job["pos"] < len(job["ids"]) and time.perf_counter() < end:
        item = data.find(job["ids"][job["pos"]])
        job["pos"] += 1
        if item is None:
            continue
        # Cap at 1024 px during batch — fast enough, good quality for stats
        _run_one(item, job, lambda: data.load_gray(item["path"], max_side=1024)[0])
    if job["pos"] >= len(job["ids"]):
        job["active"] = False
        return True
    return False


def table() -> pd.DataFrame:
    rows = []
    for i, it in enumerate(st.session_state.imgs):
        r = st.session_state.results.get(it["id"])
        for tech, ms in (r["runs"] if r else []):
            rows.append({"#": i + 1, "Name": (f'{os.path.splitext(it["name"])[0]}_compressed{os.path.splitext(it["name"])[1]}'
                                  if r.get("small") else it["name"]), "Size (px)": data.dims(it),
                         "Processed at (px)": r.get("dims", ""), "Status": r["status"],
                         "Time (ms)": ms, "Transformation": tech,
                         "Note": r.get("error", "")})
    return pd.DataFrame(rows)


def build_zip(progress=None) -> str:
    """Reprocess and stream images directly into a zip on disk — no RAM accumulation.
    After a compressed run the small copies are exported, otherwise full resolution."""
    s = st.session_state
    techs = [(t, params_for(t)) for t in selected()]
    path = os.path.join(data.workdir(), "results.zip")
    n = len(s.imgs)
    small = bool(s.job and s.job.get("compress"))
    # "Apply all techniques": one folder per technique, e.g. "01_Image_negative/"
    folders = {t.key: f"{k:02d}_{t.name.split(' (')[0].replace(' ', '_')}/"
               for k, (t, _) in enumerate(techs, 1)} if s.all_techs else {}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for i, it in enumerate(s.imgs):
            try:
                small = bool(s.results.get(it["id"], {}).get("small", small))
                tag = "compressed_processed" if small else "processed"
                src = data.compress(it["path"], data.compressed_path(it["id"])) if small else it["path"]
                arr, _ = data.load_gray(src, max_side=None)
                stem = os.path.splitext(it["name"])[0]
                for t, params in techs:
                    buf = io.BytesIO()
                    Image.fromarray(t.func(arr, **params), "L").save(buf, "PNG")
                    folder = folders.get(t.key, "")
                    z.writestr(f"{folder}{i + 1:05d}_{stem}_{tag}_{t.key}.png", buf.getvalue())
            except Exception:
                pass
            if progress and (i % 5 == 0 or i + 1 == n):
                progress((i + 1) / n)
    return path
