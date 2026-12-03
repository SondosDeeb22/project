"""All rendering. Each function draws one region of the page."""
from __future__ import annotations

import html
import io
import math
import re
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

import batch
import data
import processing as P
import evaluation as ev
import export

TABS = ["Workbench", "All results", "Evaluate"]
# PIXIO logo mark (pixel "P"), unmodified geometry; colours come from CSS variables (see styles.css)
LOGO = ('<svg class="pixio-mark" width="24" height="24" viewBox="0 0 100 100" role="img" aria-label="PIXIO logo">'
        '<rect x="2" y="2" width="16" height="16" rx="3.5"/><rect x="22" y="2" width="16" height="16" rx="3.5"/><rect x="42" y="2" width="16" height="16" rx="3.5"/><rect x="62" y="2" width="16" height="16" rx="3.5"/><rect x="2" y="22" width="16" height="16" rx="3.5"/><rect x="82" y="22" width="16" height="16" rx="3.5" class="px-b"/><rect x="2" y="42" width="16" height="16" rx="3.5"/><rect x="22" y="42" width="16" height="16" rx="3.5"/><rect x="42" y="42" width="16" height="16" rx="3.5"/><rect x="62" y="42" width="16" height="16" rx="3.5" class="px-hi"/><rect x="2" y="62" width="16" height="16" rx="3.5"/><rect x="22" y="62" width="16" height="16" rx="3.5" class="px-f1"/><rect x="42" y="62" width="16" height="16" rx="3.5" class="px-f2"/><rect x="2" y="82" width="16" height="16" rx="3.5"/></svg>')


def md(html: str):
    st.markdown(html, unsafe_allow_html=True)


def inject_css():
    css = (Path(__file__).parent / "styles.css").read_text(encoding="utf-8")
    md(f"<style>{css}</style>")


def thumb_css(rules: dict):
    """Per-button background images (used for Browse strip and Grid tiles)."""
    css = "".join(f'.st-key-{k} button{{background-image:url("{u}")}}' for k, u in rules.items())
    md(f"<style>{css}</style>")


def sec(title: str, note: str = "", css_class: str = ""):
    class_attr = f' class="sec {css_class}"' if css_class else ' class="sec"'
    md(f'<div{class_attr}><span>{title}</span><small>{note}</small></div>')


def global_header():
    """Unified header spanning full width of the application."""
    md(f'<div class="global-header">'
       f'<a href="/?view=landing" target="_top" style="text-decoration:none;color:inherit;display:inline-flex;align-items:center;gap:10px;cursor:pointer;">'
       f'{LOGO}<span>Pixio</span></div>')


LANDING_PAGE = Path(__file__).parent / "Pixio landing page.html"


def landing_page():
    """Render the landing page. Its workbench links point to /?view=workbench."""
    st.markdown("""
    <style>
    /* hide Streamlit chrome while the landing page is shown */
    html, body, .stApp {
        overflow: hidden !important;
        height: 100vh !important;
        margin: 0 !important;
        padding: 0 !important;
        background: #171819 !important;
    }
    .stMainBlockContainer, .block-container {
        padding: 0 !important;
        max-width: 100% !important;
        height: 100vh !important;
        overflow: hidden !important;
    }
    section[data-testid="stSidebar"], header[data-testid="stHeader"],
    [data-testid="stToolbar"], [data-testid="stStatusWidget"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }
    iframe {
        border: none !important;
        width: 100vw !important;
        height: 100vh !important;
        display: block !important;
    }
    </style>
    """, unsafe_allow_html=True)
    # Inside the srcdoc iframe a relative link resolves against about:srcdoc, so
    # give the buttons the app's absolute address, computed here on the server.
    from urllib.parse import urlsplit
    try:
        u = urlsplit(st.context.url)
        target = f"{u.scheme}://{u.netloc}{u.path.rstrip('/')}/?view=workbench"
    except Exception:
        target = "/?view=workbench"
    html = LANDING_PAGE.read_text(encoding="utf-8").replace("/?view=workbench", target)
    st.iframe(html, height=1200)


# -------------------------------------------------------------- callbacks ---
def cb_tech(key):
    s = st.session_state
    s.tech = key
    s.zip_path = None               # a built ZIP belongs to the previous selection
    if s.get("tab") != "Evaluate":  # Evaluate always works on a single technique
        s.all_techs = False


def cb_all_techs():
    st.session_state.all_techs = True
    st.session_state.zip_path = None


def cb_select(i):
    data.select(i)


def cb_remove(item_id):
    data.remove(item_id)


def cb_step(d):
    data.select(st.session_state.cur + d)


def cb_page(d, total_pages):
    st.session_state.page = max(0, min(st.session_state.page + d, total_pages - 1))


def cb_grid_page(d, pages):
    st.session_state.grid_page = max(0, min(st.session_state.grid_page + d, pages - 1))


RES_PAGE = 100


def cb_res_page(d, pages):
    st.session_state.res_page = max(0, min(st.session_state.get("res_page", 0) + d, pages - 1))


def cb_open_row():
    sel = st.session_state.get("res_table")
    rows = sel["selection"]["rows"] if sel else []
    if rows:
        df = batch.table()
        i = st.session_state.get("res_page", 0) * RES_PAGE + rows[0]
        if i < len(df):
            data.select(int(df.iloc[i]["#"]) - 1)
            st.session_state.tab = "Workbench"


# ---------------------------------------------------------------- sidebar ---
def sidebar():
    s = st.session_state
    tab = s.get("tab") or "Workbench"
    with st.sidebar:
        # --- Transformation section (always shown) ---
        sec("Transformation", css_class="sec-transformation")
        show_all = s.all_techs and tab != "Evaluate"
        with st.container(key="tlist"):
            if tab != "Evaluate":
                st.button("All techniques", key="t_all", on_click=cb_all_techs,
                          type="primary" if show_all else "secondary")
            for group in ("Intensity", "Contrast"):
                md(f'<div class="grp" style="padding:12px 12px 4px 12px;border-top:1px solid var(--b2);border-bottom:1px solid var(--b2);margin-top:8px; margin-bottom:20px; padding-top:8px;padding-bottom:8px">{group}</div>')
                for t in P.TRANSFORMS:
                    if t.group == group:
                        st.button(t.name, key=f"t_{t.key}", on_click=cb_tech, args=(t.key,),
                                  type="primary" if s.tech == t.key and not show_all else "secondary")

        sec("Equation", css_class="sec-equation")
        for t in (P.TRANSFORMS if show_all else [P.get(s.tech)]):
            if show_all:
                md(f'<div class="eq-label">{t.name}</div>')
            md(f'<div class="eq">{t.formula}</div>')
            for v in t.vars:
                is_int = float(v.step).is_integer()
                cast = int if is_int else float
                st.slider(v.label, cast(v.min), cast(v.max), cast(v.default), cast(v.step), key=f"v_{t.key}_{v.key}")

        # --- Evaluation equations section (shown when Evaluate tab is active) ---
        if tab == "Evaluate":
            sec("Evaluation Equations", css_class="sec-equation")
            for m in ev.METRICS:
                md(f'<div class="eq-label">{m.name}</div>')
                md(f'<div class="eq">{m.formula_html}</div>')
            st.slider("EME block size", 4, 32, s.get("eval_block_size", 8), 2, key="eval_block_size")

        # --- Input section ---
        n = len(s.imgs)
        sec("Input", f"{n:,} image{'s' if n != 1 else ''}", css_class="sec-input")

        if n:
            image_list()
        add_button(n)


def image_list():
    s = st.session_state
    items = s.imgs
    n = len(items)
    idx = list(range(n))
    if n > 10:
        q = st.text_input("Filter", key="filter", placeholder="Filter by name or label…",
                          label_visibility="collapsed").strip().lower()
        if q:
            idx = [i for i in idx if q in items[i]["name"].lower() or q in (items[i]["label"] or "").lower()]
    ps = data.page_size()
    pages = max(1, math.ceil(len(idx) / ps))
    page = max(0, min(s.page, pages - 1))
    s.page = page
    shown = idx[page * ps:(page + 1) * ps]
    if not shown:
        md('<div class="hint">No images match.</div>')

    rules = {}
    with st.container(key="ilist"):
        for i in shown:            # i = index in the FULL list
            it = items[i]
            k = f"sel_{it['id']}"
            rules[k] = data.thumb_uri(it["path"], 48)
            c1, cd, c2 = st.columns([6, 2, 1], vertical_alignment="center")
            c1.button(it["name"], key=k, on_click=cb_select, args=(i,),
                      type="primary" if i == s.cur else "secondary",
                      help=f"{it['name']} · {it['label'] or data.human(it['size'])}")
            cd.markdown(f'<div class="dims">{data.dims(it)}</div>', unsafe_allow_html=True)
            c2.button("×", key=f"rm_{it['id']}", on_click=cb_remove, args=(it["id"],), help=f"Remove {it['name']}")
    thumb_css(rules)
    if n > 10:
        with st.container(key="spager"):
            c1, c2, c3 = st.columns([1, 2, 1], vertical_alignment="top", gap="small")
            c1.button("‹", key="pg_prev", on_click=cb_page, args=(-1, pages), disabled=page == 0, width="stretch")
            c2.markdown(f'<div class="pg-lbl">Page <b>{page + 1:,}</b> of <b>{pages:,}</b></div>', unsafe_allow_html=True)
            c3.button("›", key="pg_next", on_click=cb_page, args=(1, pages), disabled=page >= pages - 1, width="stretch")


# -------------------------------------------------------- add-images wizard ---
QUALITY = {"original": "Process original images", "compress": "Resize, then process"}
SCOPE = {"one": "Processing technique", "all": "Apply all techniques"}


def cb_open_wizard():
    s = st.session_state
    s.wiz = {"step": 1, "quality": "original", "scope": "one", "tech": s.tech, "msg": ""}
    s.up_gen += 1           # fresh, empty uploader
    s.wiz_open = True


def cb_wiz_step(d):
    """Save the current step's answers (its widgets disappear), then move."""
    s = st.session_state
    for k in ("quality", "scope", "tech"):
        if s.get(f"wiz_{k}"):
            s.wiz[k] = s[f"wiz_{k}"]
    s.wiz["step"] += d
    s.wiz["msg"] = ""


def cb_clear_msg():
    if st.session_state.wiz:
        st.session_state.wiz["msg"] = ""


def cb_wiz_finish():
    """Add the chosen images, apply the answers and start processing."""
    s = st.session_state
    w = s.wiz
    for k in ("quality", "scope", "tech"):      # latest widget values (callbacks run before the rerun)
        if s.get(f"wiz_{k}"):
            w[k] = s[f"wiz_{k}"]
    files = s.get(f"up_{s.up_gen}") or []
    if not files:
        w["msg"] = "Choose at least one image."
        return
    first_new = len(s.imgs)
    if not data.add_files(files):
        w["msg"] = "These images are already in the list."
        return
    s.up_gen += 1
    s.all_techs = w["scope"] == "all"
    if not s.all_techs:
        s.tech = w["tech"]
    data.select(first_new)
    s.tab = "Workbench"
    batch.start_job(compress=w["quality"] == "compress")
    s.wiz = None


def add_button(n: int):
    s = st.session_state
    running = bool(s.job and s.job["active"]) or bool(s.eval_job and s.eval_job["active"])
    with st.container(key="add_empty" if n == 0 else "add_more"):
        st.button("+ Add images" if n == 0 else "+ Add more images", key="add_images",
                  on_click=cb_open_wizard, disabled=running, width="stretch")


def open_wizard_if_requested():
    s = st.session_state
    if s.wiz_open:
        s.wiz_open = False      # shown once per click; closing it needs no extra state
        wizard()


@st.dialog("Add images", width="medium")
def wizard():
    s = st.session_state
    w = s.wiz
    if w is None:               # finished
        st.rerun()
    with st.container(key="wizard"):
        w["quality"] = st.radio("How should the images be processed?", list(QUALITY), key="wiz_quality",
                                index=list(QUALITY).index(w["quality"]), format_func=QUALITY.get,
                                captions=["Slow, but higher quality", "Faster, but less quality"])
        w["scope"] = st.radio("What should be applied?", list(SCOPE), key="wiz_scope",
                              index=list(SCOPE).index(w["scope"]), format_func=SCOPE.get)
        keys = [t.key for t in P.TRANSFORMS]
        if w["scope"] == "one":
            w["tech"] = st.selectbox("Technique", keys, key="wiz_tech", index=keys.index(w["tech"]),
                                     format_func=lambda k: P.get(k).name)
        else:
            md(f'<div class="hint">Each image is shown with all {len(keys)} results in a grid.</div>')
        files = st.file_uploader("Images", type=data.EXTS, accept_multiple_files=True,
                                 key=f"up_{s.up_gen}", on_change=cb_clear_msg)
        md('<div class="up-load"><span>Loading images…</span><div class="bar"><div></div></div></div>')
        if files:
            md(f'<div class="hint">{len(files):,} image{"s" if len(files) != 1 else ""} selected</div>')
        if w["msg"]:
            st.warning(w["msg"])
        # the uploader only reports files once they finish uploading, so the button stays greyed out until then
        st.button("Process", key="wiz_done", type="primary", on_click=cb_wiz_finish,
                  disabled=not files, width="stretch")


# ----------------------------------------------------------------- header ---
def compute_view():
    s = st.session_state
    if not s.imgs:
        return None
    it = s.imgs[max(0, min(s.cur, len(s.imgs) - 1))]
    t = P.get(s.tech)
    params = batch.params_for(t)
    try:
        arr, size = data.load_gray_cached(it["path"])
        src = batch.result_source(it)
        base = arr if src == it["path"] else data.load_gray_cached(src)[0]
        out = t.func(base, **params)
    except Exception as e:
        return {"error": str(e), "item": it}
    return {"item": it, "arr": arr, "out": out, "size": size, "tech": t, "params": params}


def header(view):
    s = st.session_state
    n = len(s.imgs)
    done = sum(1 for r in s.results.values() if r["status"] == "done")

    def fmt(tab):
        if tab == "All results" and n > 1 and s.results:
            return f"All results · {done:,}" + (f" / {n:,}" if done != n else "")
        return tab

    with st.container(key="topbar"):
        c = st.columns([10, 2, 1.6], vertical_alignment="center")
        with c[0]:
            st.segmented_control("Page", TABS, key="tab", format_func=fmt, label_visibility="collapsed")

        has_results = bool(s.results and done > 0)
        running = bool(s.job and s.job["active"])

        with c[1]:
            is_eval = s.get("tab") == "Evaluate"
            if is_eval:
                label = "Evaluate image" if n <= 1 else f"Evaluate all {n:,}"
                click_fn = ev.start_eval_job
            else:
                label = "Process image" if n <= 1 else f"Process all {n:,}"
                click_fn = batch.start_job
            st.button(label, key="process", type="primary", on_click=click_fn,
                      disabled=n == 0 or running)

        with c[2]:
            # Single-image download (current view, no batch job needed)
            if not has_results and s.all_techs:
                st.button("Download", key="dl", disabled=True, help="Process the images first")
            elif not has_results and view and "out" in view:
                buf = io.BytesIO()
                Image.fromarray(view["out"], "L").save(buf, "PNG")
                st.download_button(
                    "Download",
                    buf.getvalue(),
                    file_name=f"{view['item']['name'].rsplit('.', 1)[0]}_"
                              f"{'compressed_' if batch.result_source(view['item']) != view['item']['path'] else ''}"
                              f"processed_{view['tech'].key}.png",
                    mime="image/png",
                    key="dl",
                )
            elif has_results and s.zip_path:
                # ZIP already built — offer direct download
                try:
                    with open(s.zip_path, "rb") as f:
                        st.download_button("Download ZIP", f.read(),
                                           file_name="processed_images.zip",
                                           mime="application/zip", key="dl")
                except OSError:
                    s.zip_path = None
                    st.button("Download ZIP", key="dl", disabled=True)
            elif has_results:
                # ZIP not built yet — build on click (lazy, not on every rerun)
                if st.button("Prepare ZIP", key="dl"):
                    st.toast("Writing ZIP…", icon="⏳")
                    s.zip_path = batch.build_zip()
                    st.rerun()
            else:
                st.button("Download", key="dl", disabled=True)


# ----------------------------------------------------------- batch banner ---
def banner():
    s = st.session_state
    job = s.job
    if not job or not job["active"]:
        return
    runner = st.fragment(run_every=0.6)(_banner_body)
    runner()


def _banner_body():
    s = st.session_state
    job = s.job
    finished = batch.step()
    verb = "Compressing & processing" if job.get("compress") else "Processing"
    total = len(job["ids"])
    pct = 100 * job["pos"] / max(total, 1)
    el = max(time.time() - job["t0"], 1e-6)
    rate = job["pos"] / el
    left = (total - job["pos"]) / rate if rate else 0
    if finished:
        st.rerun()
    with st.container(key="banner"):
        c = st.columns([3.2, 4, 2.6, 1.1], vertical_alignment="center")
        c[0].markdown(f'<div class="banner">{verb} {job["pos"]:,} / {total:,}</div>', unsafe_allow_html=True)
        c[1].markdown(f'<div class="bar"><div style="width:{pct:.1f}%"></div></div>', unsafe_allow_html=True)
        c[2].markdown(f'<div class="meta">{rate:,.0f} images/s · {left:,.0f} s left</div>', unsafe_allow_html=True)
        c[3].button("Cancel", key="cancel", on_click=batch.cancel_job)



# -------------------------------------------------------------- workbench ---
def panel(title, uri, right=""):
    return (f'<div class="pn"><div class="pt"><span>{title}</span><span>{right}</span></div>'
            f'<div class="vp"><img src="{uri}" alt="{title}"></div></div>')


def hist_panel(title, arr, ymax, color):
    h = np.bincount(arr.ravel(), minlength=256).astype(float).reshape(64, 4).sum(1)
    W, H, bw = 280, 170, 280 / 64
    bars = "".join(
        f'<rect x="{i * bw:.2f}" y="{H - v / ymax * H * .96:.2f}" width="{bw - .6:.2f}" height="{v / ymax * H * .96:.2f}" fill="{color}"/>'
        for i, v in enumerate(h))
    return (f'<div class="pn"><div class="pt"><span>{title}</span></div><div class="hp">'
            f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{title}">{bars}</svg>'
            f'<div class="ax"><span>0</span><span>128</span><span>255</span></div></div></div>')


def nav(view):
    s = st.session_state
    n, cur = len(s.imgs), s.cur
    grid_mode = (s.get("mode") or "Single") == "Grid"
    c = st.columns([1.0], vertical_alignment="center")
    if grid_mode:
        c[0].markdown(f'<div class="navlbl">{n:,} image{"s" if n != 1 else ""}</div>', unsafe_allow_html=True)
    else:
        c[0].markdown('', unsafe_allow_html=True)


def empty_state():
    md('<div class="empty"><b>No images yet</b><span>Click <i>Add images</i> in the Input section on the left '
       'to choose how to process them and upload them.</span></div>')


def grid_with_header(t, params):
    """Grid view with header showing page info and mode toggle."""
    s = st.session_state
    items, n = s.imgs, len(s.imgs)
    # the grid shows exactly the images of the sidebar's current page
    per = data.page_size()
    idx = list(range(n))
    q = (s.get("filter") or "").strip().lower() if n > 10 else ""
    if q:
        idx = [i for i in idx if q in items[i]["name"].lower() or q in (items[i]["label"] or "").lower()]
    pages = max(1, math.ceil(len(idx) / per))
    gp = max(0, min(s.page, pages - 1))
    s.page = gp
    page_items = [items[i] for i in idx[gp * per:(gp + 1) * per]]
    ptuple = tuple(sorted(params.items()))

    # Grid bar with card styling
    with st.container(key="viewer"):
        h = st.columns([8, 3], vertical_alignment="center")
        h[0].markdown(f'<div class="vh"><b>{n:,} image{"s" if n != 1 else ""}</b><span>{"All techniques" if s.all_techs else t.name}</span></div>', unsafe_allow_html=True)
        with h[1]:
            st.segmented_control("Mode", ["Single", "Grid"], default="Single", key="mode", label_visibility="collapsed")

    # Create grid cards using the same panel helper
    cards = []
    for it in page_items:
        if s.all_techs:
            cards.append(all_card(it))
            continue
        o, r = data.card_uris(it["path"], t.key, ptuple)
        src, rdims = batch.result_source(it), ""
        if src != it["path"]:
            r = data.card_uris(src, t.key, ptuple)[1]
            rdims = s.results[it["id"]]["dims"]
        name = html.escape(it["name"])
        cards.append(
            f'<div class="gcard">'
            f'<div class="vh"><b title="{name}">{name}</b><span class="dims">{data.dims(it)}</span></div>'
            f'<div class="pair">'
            f'{panel("Original", o)}{panel("Result", r, rdims)}'
            f'</div></div>')
    md(f'<div class="cards{" wide" if s.all_techs else ""}">' + "".join(cards) + "</div>")

    # Navigation controls
    if pages > 1:
        with st.container(key="gpager"):
            c = st.columns([1, 2, 1], vertical_alignment="top")
            c[0].button("‹", key="gp_prev", help="Previous page", on_click=cb_page, args=(-1, pages),
                        disabled=gp == 0, width="stretch")
            c[1].markdown(f'<div class="pg-lbl">Page <b>{gp + 1:,}</b> of <b>{pages:,}</b>'
                          '</div>',
                          unsafe_allow_html=True)
            c[2].button("›", key="gp_next", help="Next page", on_click=cb_page, args=(1, pages),
                        disabled=gp >= pages - 1, width="stretch")


def all_card(it):
    """Grid-mode card: the original plus a thumbnail of every technique."""
    src, small = batch.result_source(it), ""
    if src != it["path"]:
        small = st.session_state.results[it["id"]]["dims"]
    panels, orig = [], data.GRAY_GIF
    for t in P.TRANSFORMS:
        ptuple = tuple(sorted(batch.params_for(t).items()))
        o, r = data.card_uris(src, t.key, ptuple)
        orig = o if src == it["path"] else orig
        panels.append(panel(t.name, r, small))
    if src != it["path"]:
        orig = data.card_uris(it["path"], "negative", ())[0]
    name = html.escape(it["name"])
    return (f'<div class="gcard"><div class="vh"><b title="{name}">{name}</b>'
            f'<span class="dims">{data.dims(it)}</span></div>'
            f'<div class="multi">{panel("Original", orig)}{"".join(panels)}</div></div>')


def all_techniques(view):
    """Single image: the original and every technique side by side."""
    it = view["item"]
    src = batch.result_source(it)
    panels = [panel("Original", data.to_uri(view["arr"], 700), data.dims(it))]
    for t in P.TRANSFORMS:
        try:
            uri, dims = data.result_uri(src, t.key, tuple(sorted(batch.params_for(t).items())))
        except Exception:
            uri, dims = data.GRAY_GIF, "failed"
        panels.append(panel(t.name, uri, dims))
    md(f'<div class="gcard"><div class="multi">{"".join(panels)}</div></div>')


def workbench(view):
    s = st.session_state
    if not s.imgs:
        empty_state()
        return
    if view is None or "error" in view:
        st.error(f"Could not read this image: {view.get('error') if view else ''}")
        return
    t, params = view["tech"], view["params"]
    mode = s.get("mode") or "Single"
    if mode == "Grid":
        grid_with_header(t, params)
        return
    arr, out = view["arr"], view["out"]

    # Create big card with file title and two small image cards
    file_name = view["item"]["name"]
    n, cur = len(s.imgs), s.cur

    # Viewer bar card with header only
    with st.container(key="viewer"):
        h = st.columns([5, 0.6, 0.6, 2], vertical_alignment="center")
        h[0].markdown(f'<div class="vh"><b>{file_name}</b><span>{cur + 1} of {n}</span></div>', unsafe_allow_html=True)
        h[1].button("‹", key="prev", on_click=cb_step, args=(-1,), disabled=cur <= 0)
        h[2].button("›", key="next", on_click=cb_step, args=(1,), disabled=cur >= n - 1)
        with h[3]:
            st.segmented_control("Mode", ["Single", "Grid"], default=mode, key="mode", label_visibility="collapsed")

    if s.all_techs:
        all_techniques(view)
        return

    # Image card (separate from bar)
    md(f'<div class="gcard single"><div class="pair">'
       f'{panel("Original", data.to_uri(arr), data.dims(view["item"]))}'
       f'{panel(f"Result · {t.name}", data.to_uri(out), f"{out.shape[1]}×{out.shape[0]}")}'
       f'</div></div>')

    if t.shows_histogram:
        a = np.bincount(arr.ravel(), minlength=256).astype(float).reshape(64, 4).sum(1)
        b = np.bincount(out.ravel(), minlength=256).astype(float).reshape(64, 4).sum(1)
        ymax = max(a.max(), b.max(), 1)
        md('<div class="pair">' + hist_panel("Histogram · Original", arr, ymax, "#8A8A90")
           + hist_panel("Histogram · Equalized", out, ymax, "#6C9BD1") + "</div>")


# ------------------------------------------------ evaluate tab ----------------

def evaluate_tab():
    """Full Evaluate Results tab — input, progress, dashboard, export."""
    s = st.session_state
    n = len(s.imgs)
    job = s.eval_job

    # ---- running evaluation banner ----
    if job and job["active"]:
        _eval_banner()
        return

    # ---- results dashboard (if we have them) ----
    if s.eval_results:
        _eval_dashboard()
        return

    # ---- launch / input screen ----
    if n == 0:
        md('<div class="empty"><b>No images loaded</b><span>Load images in the Input section '
           'to start an evaluation.</span></div>')
        return

    t = P.get(s.tech)
    cnt = min(n, 1000)
    md('<div class="pn" style="padding:16px 18px;width:100%;margin-bottom:18px">'
       '<b style="color:var(--tx);font-size:15px">Evaluate Results</b>'
       '<p style="color:var(--tx2);margin:8px 0 14px;line-height:1.5">'
       'Measures how each image changed, using contrast metrics (RMS, CIR, EME) and Accuracy and '
       'Similarity to the original using different techniques (MSE, PSNR, SSIM, NCC, MAE).</p>'
       f'<div class="meta" style="line-height:1.7">Transformation applied: '
       f'<b style="color:var(--tx)">{t.name}</b><br>'
       f'Input images: <b style="color:var(--tx)">{cnt:,} image{"s" if cnt != 1 else ""}</b></div></div>')
    metrics_guide()


def _eval_banner():
    """Progress banner for running evaluation (fragment-driven)."""
    runner = st.fragment(run_every=0.6)(_eval_banner_body)
    runner()


def _eval_banner_body():
    s = st.session_state
    job = s.eval_job
    finished = ev.eval_step()
    total = len(job["ids"])
    pct = 100 * job["pos"] / max(total, 1)
    el = max(time.time() - job["t0"], 1e-6)
    rate = job["pos"] / el
    left = (total - job["pos"]) / rate if rate else 0
    if finished:
        st.rerun()
    with st.container(key="eval_banner"):
        c = st.columns([2.2, 5, 2.6, 1.1], vertical_alignment="center")
        c[0].markdown(f'<div class="banner">Evaluating {job["pos"]:,} / {total:,}</div>',
                      unsafe_allow_html=True)
        c[1].markdown(f'<div class="bar"><div style="width:{pct:.1f}%"></div></div>',
                      unsafe_allow_html=True)
        c[2].markdown(f'<div class="meta">{rate:,.0f} img/s · {left:,.0f} s left</div>',
                      unsafe_allow_html=True)
        c[3].button("Cancel", key="eval_cancel", on_click=ev.cancel_eval_job)


def _eval_dashboard():
    """Full results dashboard with table, stats, conclusion, and export."""
    s = st.session_state
    df = ev.eval_dataframe()
    stats = ev.summary_stats()
    tech_name = s.eval_results[0].get("tech", "Unknown") if s.eval_results else "Unknown"

    # ---- summary cards row ----
    if stats:
        cards = [_stat_card("Total", stats["total"]), _stat_card("Done", stats["done"], "#6CBC9B"),
                 _stat_card("Failed", stats["failed"], "#FF8585" if stats["failed"] else None)]
        if stats["cir"]["mean"] is not None:
            color = "#6CBC9B" if stats["cir"]["mean"] > 1 else "#FF8585"
            cards.append(_stat_card("Mean CIR", f"{stats['cir']['mean']:.3f}", color))
        cards += [_stat_card("↑ Contrast", f"{stats['pct_increased']:.0f}%"),
                  _stat_card("↓ Contrast", f"{stats['pct_decreased']:.0f}%")]
        md('<div class="stat-row">' + "".join(cards) + '</div>')

    # ---- written conclusion ----
    if stats:
        md(_conclusion_card(stats, tech_name))
    metrics_guide()

    # ---- statistics table (only meaningful for more than one image) ----
    if stats and stats["done"] > 1:
        rows_html = ""
        for label, key in ev.AGG_ROWS:
            v = stats[key]
            if v["mean"] is not None:
                rows_html += (f'<tr><td style="color:var(--tx)">{label}</td>'
                              f'<td>{v["mean"]:.4f}</td><td>{v["min"]:.4f}</td>'
                              f'<td>{v["max"]:.4f}</td><td>{v["std"]:.4f}</td></tr>')
        md('<div class="pn agg"><div class="pt">Statistics across all evaluated images</div>'
           '<table class="eval-tbl"><thead><tr><th>Metric</th><th>Mean</th><th>Min</th>'
           f'<th>Max</th><th>Standard Deviation</th></tr></thead><tbody>{rows_html}</tbody></table></div>')

    # ---- individual results ----
    if not df.empty:
        def cell(v):
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return "–"
            return f"{v:.4f}" if isinstance(v, float) else html.escape(str(v))
        head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
        body = "".join("<tr>" + "".join(
            f'<td style="color:var(--tx)">{cell(v)}</td>' if j == 0 else f"<td>{cell(v)}</td>"
            for j, v in enumerate(r)) + "</tr>" for r in df.itertuples(index=False))
        md('<div class="pn agg"><div class="pt">Individual results'
           f'<span>{len(df):,} image{"s" if len(df) != 1 else ""}</span></div>'
           '<div class="agg-scroll"><table class="eval-tbl"><thead><tr>' + head +
           f'</tr></thead><tbody>{body}</tbody></table></div></div>')

    # ---- export buttons ----
    c1, c3, _ = st.columns([1.5, 0.6, 8], gap="small")
    report = ev.eval_report_xlsx()
    if report:
        c1.download_button("Download Excel report", report, "evaluation_report.xlsx",
                           export.XLSX_MIME, key="eval_report")
    if c3.button("Clear", key="eval_clear_dash"):
        st.session_state.eval_results = []
        st.session_state.eval_job = None
        st.rerun()


ARROW = {"up": "\u25b2", "down": "\u25bc", "flat": "\u25cf"}


def _dir(delta, tol=0.5):
    """Direction class for a change: up / down / flat."""
    return "up" if delta > tol else "down" if delta < -tol else "flat"


def _ba_meter(title, orig, proc, hint):
    """Before/after pair of bars on one shared scale, with the change as a badge."""
    if orig is None or proc is None:
        return ""
    hi = max(orig, proc, 1e-9) * 1.08
    d = proc - orig
    k = _dir(d)
    return (f'<div class="cv-m"><div class="cv-m-t"><span>{title}</span>'
            f'<b class="{k}">{ARROW[k]} {d:+.2f}</b></div>'
            f'<div class="cv-row"><em>before</em><div class="cv-track">'
            f'<i class="base" style="width:{orig / hi * 100:.1f}%" title="original: {orig:.2f}"></i>'
            f'</div><b>{orig:.2f}</b></div>'
            f'<div class="cv-row"><em>after</em><div class="cv-track">'
            f'<i class="{k}" style="width:{proc / hi * 100:.1f}%" title="processed: {proc:.2f}"></i>'
            f'</div><b>{proc:.2f}</b></div>'
            f'<small>{hint}</small></div>')


def _gauge(title, val, hi, value_txt, scale_txt):
    """One neutral magnitude meter on a fixed, labelled scale."""
    if val is None:
        return ""
    frac = min(max(val / hi, 0.0), 1.0)
    return (f'<div class="cv-g"><div class="cv-m-t"><span>{title}</span><b>{value_txt}</b></div>'
            f'<div class="cv-track"><i class="neu" style="width:{frac * 100:.1f}%" '
            f'title="{value_txt}"></i></div><small>{scale_txt}</small></div>')


def _conclusion_card(stats, tech_name):
    """Page-width card: the evaluation result as a verdict, charts and written analysis."""
    n, failed, c = stats["done"], stats["failed"], stats["cir"]
    mean = c["mean"]
    if mean is None:
        k, head = "flat", "Contrast change could not be measured"
    elif mean > 1.05:
        k, head = "up", "Contrast increased overall"
    elif mean >= 0.995:
        k, head = "flat", "Contrast stayed about the same"
    else:
        k, head = "down", "Contrast decreased overall"

    sub = f'{n:,} image{"s" if n != 1 else ""} evaluated'
    if failed:
        sub += f" \u00b7 {failed:,} could not be read"
    out = [f'<div class="pn agg concl"><div class="pt">Conclusion'
           f'<span>{html.escape(tech_name)}</span></div><div class="ct-body">']

    # --- verdict: headline + hero CIR ---
    hero = (f'<div class="cv-hero"><b class="{k}">{mean:.2f}\u00d7</b>'
            f'<span>average contrast<br>(CIR)</span></div>' if mean is not None else "")
    out.append(f'<div class="cv-head {k}"><div><b>{ARROW[k]} {head}</b>'
               f'<span>{sub}</span></div>{hero}</div>')

    # --- distribution of per-image outcomes ---
    if mean is not None:
        parts = [(stats["pct_increased"], "up", "higher contrast"),
                 (stats["pct_unchanged"], "flat", "unchanged"),
                 (stats["pct_decreased"], "down", "lower contrast")]
        parts = [p for p in parts if p[0] > 0]
        if parts:
            out.append(f'<div class="cv-sec"><div class="cv-lbl">How the {n:,} '
                       f'image{"s" if n != 1 else ""} responded</div><div class="cv-bar">'
                       + "".join(f'<i class="{cls}" style="width:{pct}%" '
                                 f'title="{pct:.0f}% {lbl}"></i>' for pct, cls, lbl in parts)
                       + '</div><div class="cv-key">'
                       + "".join(f'<span><i class="{cls}"></i><b>{pct:.0f}%</b> {lbl}</span>'
                                 for pct, cls, lbl in parts)
                       + f'</div><small class="cv-rng">CIR ranged {c["min"]:.2f}\u2013{c["max"]:.2f} '
                         f'(\u03c3 {c["std"]:.2f})</small></div>')

    # --- before / after contrast meters ---
    meters = (_ba_meter("Global contrast (RMS)", stats["rms_orig"]["mean"], stats["rms_proc"]["mean"],
                        "spread of brightness over the whole image")
              + _ba_meter("Local contrast (EME)", stats["eme_orig"]["mean"], stats["eme_proc"]["mean"],
                          "detail and edges inside small blocks"))
    if meters:
        out.append('<div class="cv-sec"><div class="cv-lbl">Contrast before and after</div>'
                   f'<div class="cv-grid">{meters}</div></div>')

    # --- how far the result moved from the original ---
    if stats["ssim"]["mean"] is not None:
        out.append('<div class="cv-sec"><div class="cv-lbl">Distance from the original</div>'
                   '<div class="cv-grid3">'
                   + _gauge("Structure kept (SSIM)", stats["ssim"]["mean"], 1.0,
                            f'{stats["ssim"]["mean"]:.3f}', "scale 0 \u2192 1 \u00b7 1 = same structure")
                   + _gauge("Closeness (PSNR)", stats["psnr"]["mean"], 40.0,
                            f'{stats["psnr"]["mean"]:.1f} dB', "scale 0 \u2192 40 dB \u00b7 higher = closer")
                   + _gauge("Typical pixel change (MAE)", stats["mae"]["mean"], 255.0,
                            f'{stats["mae"]["mean"]:.1f}', "scale 0 \u2192 255 gray levels \u00b7 lower = closer")
                   + '</div><small class="cv-note">These three measure how much the technique '
                     'changed the image \u2014 not whether the result is better.</small></div>')

    # --- written analysis ---
    paras = []
    for i, para in enumerate(ev.generate_conclusion(stats, tech_name).split("\n\n")):
        para = html.escape(para.strip())
        if not para:
            continue
        para = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", para)      # **bold**
        para = re.sub(r"\*(.+?)\*", r"<em>\1</em>", para)          # *italic*
        paras.append(f'<p{" class=lead" if not paras else ""}>{para}</p>')
    if paras:
        out.append('<div class="cv-sec cv-text"><div class="cv-lbl">In words</div>'
                   + "".join(paras) + '</div>')

    out.append('</div></div>')
    return "".join(out)


SYMBOLS = [("I", "original pixel"), ("K", "processed pixel"), ("M × N", "image width × height"),
           ("Σ", "add them all up"), ("μ", "average brightness"), ("σ", "spread of brightness"),
           ("Ī  K̄", "average of I, of K"), ("MAX", "brightest value (255)")]
# how to judge each metric at a glance: (css class, badge text)
BADGE = {"rms": ("up", "↑ Higher"), "cir": ("one", "&gt; 1 = more"), "eme": ("up", "↑ Higher"),
         "mse": ("down", "↓ Lower"), "psnr": ("up", "↑ Higher"), "ssim": ("one", "→ 1"),
         "ncc": ("one", "→ 1"), "mae": ("down", "↓ Lower")}


def _metric_row(m):
    cls, badge = BADGE.get(m.key, ("one", ""))
    steps = [("Step by step", m.words), ("Example", m.example), ("Why it matters here", m.why)]
    more = "".join(f'<div class="mg-step"><span>{k}</span>{html.escape(v)}</div>' for k, v in steps if v)
    return (f'<tr><td class="mg-m"><b>{m.name}</b>'
            f'<details><summary>How it works</summary>{more}</details></td>'
            f'<td><div class="mg-eq">{m.formula_html}</div></td>'
            f'<td>{html.escape(m.plain)}</td>'
            f'<td><span class="mg-badge {cls}">{badge}</span><div class="mg-read">{"<br>".join(html.escape(x) for x in ev.sentence_lines(m.read))}</div></td></tr>')


def metrics_guide():
    """Plain-language guide: one table of every metric, plus a symbol key."""
    with st.expander("Technical Overview of the Metrics", expanded=False):
        chips = "".join(f'<span class="mg-chip"><b>{sym}</b>{html.escape(txt)}</span>' for sym, txt in SYMBOLS)
        md(f'<div class="mg-sym"><div class="mg-sym-t">Symbols used in the equations</div>'
           f'<div class="mg-chips">{chips}</div></div>')
        groups = (("contrast", "Contrast metrics", "How strong is the contrast, and did the technique raise it?"),
                  ("similarity", "Similarity and Accuracy methods",
                   "How far did the result move from the original? These techniques change the image on purpose, "
                   "so a lower similarity is not automatically worse."))
        body = ""
        for key, title, note in groups:
            body += (f'<tr class="mg-grp"><td colspan="4"><b>{title}</b><span>{note}</span></td></tr>'
                     + "".join(_metric_row(m) for m in ev.METRICS if m.group == key))
        md('<div class="mg-wrap"><table class="mg-tbl"><thead><tr><th>Metric</th><th>Equation</th>'
           f'<th>Description</th><th>Optimal Direction</th></tr></thead><tbody>{body}</tbody></table></div>')


def _stat_card(label, value, color=None):
    vc = f'color:{color};' if color else 'color:var(--tx);'
    return (f'<div class="stat-card"><div class="stat-val" style="{vc}">{value}</div>'
            f'<div class="stat-lbl">{label}</div></div>')


# ---------------------------------------------------------- other tabs ------
def results_tab():
    s = st.session_state
    df = batch.table()
    if df.empty:
        md('<div class="empty"><b>Nothing processed yet</b><span>Use the button in the header to run the selected '
           'transformation on your images.</span></div>')
        return
    done = sum(1 for r in s.results.values() if r["status"] == "done")
    failed = len(s.results) - done
    n_tech = df["Transformation"].nunique()
    mean = df["Time (ms)"].dropna().mean()
    md(f'<div class="meta">{done:,} done · {failed:,} failed · mean {mean:.2f} ms per {"technique" if n_tech > 1 else "image"} · '
       f'{f"All techniques ({n_tech})" if n_tech > 1 else df["Transformation"].iloc[0]}</div>')
    pages = max(1, math.ceil(len(df) / RES_PAGE))
    rp = max(0, min(s.get("res_page", 0), pages - 1))
    s.res_page = rp
    st.dataframe(df.iloc[rp * RES_PAGE:(rp + 1) * RES_PAGE], hide_index=True, width="stretch",
                 on_select=cb_open_row, selection_mode="single-row", key=f"res_table", height="content")
    if pages > 1:
        with st.container(key="rpager"):
            p = st.columns([1, 4, 1], vertical_alignment="center")
            p[0].button("‹", key="rp_prev", help="Previous page", on_click=cb_res_page, args=(-1, pages),
                        disabled=rp == 0, width="stretch")
            p[1].markdown(f'<div class="pg-lbl">Page <b>{rp + 1:,}</b> of <b>{pages:,}</b> · rows '
                          f'{rp * RES_PAGE + 1:,}–{min((rp + 1) * RES_PAGE, len(df)):,} of {len(df):,}</div>',
                          unsafe_allow_html=True)
            p[2].button("›", key="rp_next", help="Next page", on_click=cb_res_page, args=(1, pages),
                        disabled=rp >= pages - 1, width="stretch")
    with st.container(key="ractions"):
        c = st.columns([1, 1, 1, 5], vertical_alignment="center")
        c[0].download_button("Export Excel", export.to_xlsx({"Results": df}), "image_lab_results.xlsx",
                             export.XLSX_MIME, width="stretch")
        if s.zip_path:
            try:
                with open(s.zip_path, "rb") as f:
                    c[1].download_button("Download ZIP", f, "image_lab_results.zip", "application/zip",
                                         key="zip_dl", width="stretch")
            except OSError:
                s.zip_path = None


def about_tab():
    md("""<div class="pn" style="padding:16px 18px;color:var(--tx2);line-height:1.6;max-width:760px">
<b style="color:var(--tx)">Pixio</b> · COM 508 Advanced Digital Image Processing<br><br>
Pick a transformation, adjust its variables, and compare the result with the original. Works with a few uploaded
images or with thousands. Images are stored on disk and decoded on demand,
so memory stays flat. Use <i>Process all</i> to run the technique over every image; export the table as Excel
or the transformed images as a ZIP.</div>""")


def footer():
    md('<div class="footer"><span>© Pixio 2026 · v.1.0 · By Prof. Dr. Kamil Dimililer and Sondos Deeb. All rights reserved.</span></div>')
