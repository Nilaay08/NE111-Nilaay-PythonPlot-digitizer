"""
NE 111 Term Project - Plot Digitizer
====================================
A single-page Streamlit app that extracts x-y data from an image of a graph.

How it works
------------
1. CALIBRATE: the user clicks three points on the image (the origin, a point
   on the x-axis and a point on the y-axis) and types in the values those
   points have on the graph. The two axis directions are treated as vectors,
   so the maths still works when the scan is rotated or slightly skewed.
2. DIGITIZE: the user clicks on data points. Every click is stored in image
   pixels and converted to graph values using the calibration.

Run locally with:   streamlit run app.py
"""

import csv
import hashlib
import html
import io
import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

# One colour per dataset (with a matching emoji for tab and menu labels).
# A new dataset takes the first colour not already in use.
PALETTE = [
    ("#1f77b4", "🔵"), ("#d62728", "🔴"), ("#2ca02c", "🟢"), ("#ff7f0e", "🟠"),
    ("#9467bd", "🟣"), ("#8c564b", "🟤"), ("#e6b800", "🟡"),
]

IMAGE_TYPES = ["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"]

CAL_COLOR = "#ff00ff"          # colour of the calibration markers
CAL_STEPS = ["Origin", "X-axis point", "Y-axis point"]
CAL_KEYS = {"Origin": "origin", "X-axis point": "xpt", "Y-axis point": "ypt"}
CAL_SHORT = {"origin": "O", "xpt": "X", "ypt": "Y"}
CAL_HINTS = {
    "Origin": "Where the axes meet, or any point whose x and y values you know.",
    "X-axis point": "A point far along the x-axis, e.g. the last labelled tick.",
    "Y-axis point": "A point far up the y-axis, e.g. the top labelled tick.",
}

MODE_CAL = "Calibrate axes"
MODE_ADD = "Add data points"

RENDER_WIDTH = 1200            # width (px) of the picture sent to the browser
MIN_ASPECT = 1.35              # tall images get side margins so they fit on screen
MARGIN_COLOR = "#d9d9d9"


# --------------------------------------------------------------------------
# Image loading
# --------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_image(file_bytes):
    """Open png / jpg / gif / tiff bytes and return an 8-bit RGB image."""
    img = Image.open(io.BytesIO(file_bytes))
    img.seek(0)                               # first frame of a gif / tiff
    img = ImageOps.exif_transpose(img)        # respect phone-camera rotation

    # 16-bit and floating point greyscale (common in tiff scans) must be
    # stretched to 0-255 by hand, otherwise they come out black or white.
    if img.mode in ("I", "F") or img.mode.startswith("I;16"):
        arr = np.asarray(img, dtype=np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(arr)
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")

    # Transparent images are pasted onto white so the graph stays readable.
    if img.mode in ("RGBA", "LA", "P", "PA"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, "white")
        return Image.alpha_composite(background, img).convert("RGB")

    return img.convert("RGB")                 # greyscale, CMYK, 1-bit, RGB


def get_font(size):
    """Return a font of the given size (falls back on old Pillow versions)."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


@st.cache_data(show_spinner=False)
def make_sample_image(tilt=0):
    """Draw a small demo graph, optionally tilted like a crooked scan.

    Blue series:  y = 10 + 8x        Red series:  y = x^2
    """
    width, height = 800, 560
    left, right, top, bottom = 90, 760, 40, 480
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = get_font(15)

    def to_px(x, y):                          # x: 0-10, y: 0-100
        return (left + x / 10 * (right - left),
                bottom - y / 100 * (bottom - top))

    for i in range(11):                       # ticks, grid and numbers
        px, _ = to_px(i, 0)
        _, py = to_px(0, i * 10)
        draw.line([(px, top), (px, bottom)], fill="#e6e6e6")
        draw.line([(left, py), (right, py)], fill="#e6e6e6")
        draw.line([(px, bottom), (px, bottom + 6)], fill="black", width=2)
        draw.line([(left - 6, py), (left, py)], fill="black", width=2)
        draw.text((px, bottom + 10), str(i), fill="black", font=font, anchor="ma")
        draw.text((left - 10, py), str(i * 10), fill="black", font=font, anchor="rm")

    draw.line([(left, top), (left, bottom), (right, bottom)], fill="black", width=2)
    draw.text(((left + right) / 2, bottom + 40), "Time (s)", fill="black",
              font=font, anchor="ma")
    draw.text((left - 60, top - 25), "Signal (mV)", fill="black", font=font)

    xs = list(range(11))
    for func, colour in ((lambda x: 10 + 8 * x, "#1f77b4"), (lambda x: x * x, "#d62728")):
        pts = [to_px(x, func(x)) for x in xs]
        draw.line(pts, fill=colour, width=2)
        for px, py in pts:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=colour)

    if tilt:
        img = img.rotate(tilt, resample=Image.BICUBIC, expand=True, fillcolor="white")
    return img


# --------------------------------------------------------------------------
# Calibration maths
# --------------------------------------------------------------------------

def build_calibration(points, x0, y0, x1, y1, x_log, y_log):
    """Turn the three clicked points and their values into a calibration.

    points : dict with pixel positions for "origin", "xpt" and "ypt"
    x0, y0 : graph values at the origin
    x1     : x value at the x-axis point,  y1 : y value at the y-axis point

    Returns (calibration_dict, None) on success or (None, error_message).
    """
    missing = [step for step in CAL_STEPS if points[CAL_KEYS[step]] is None]
    if missing:
        return None, "Still to click: " + ", ".join(missing) + "."

    # Log axes are handled by working with log10 of the values.
    if x_log and (x0 <= 0 or x1 <= 0):
        return None, "A log x-axis needs calibration values greater than zero."
    if y_log and (y0 <= 0 or y1 <= 0):
        return None, "A log y-axis needs calibration values greater than zero."
    u0, u1 = (math.log10(x0), math.log10(x1)) if x_log else (x0, x1)
    v0, v1 = (math.log10(y0), math.log10(y1)) if y_log else (y0, y1)
    if u0 == u1:
        return None, "The origin and the x-axis point need different x values."
    if v0 == v1:
        return None, "The origin and the y-axis point need different y values."

    origin = np.array(points["origin"], dtype=float)
    ex = np.array(points["xpt"], dtype=float) - origin    # along the x-axis
    ey = np.array(points["ypt"], dtype=float) - origin    # along the y-axis
    basis = np.column_stack([ex, ey])
    # The determinant is zero when the three points lie on one straight line.
    if abs(np.linalg.det(basis)) < 1e-6 * max(1.0, np.linalg.norm(ex) * np.linalg.norm(ey)):
        return None, "The three calibration points are in a line. Click them again."

    return {
        "origin": origin, "basis": basis, "inverse": np.linalg.inv(basis),
        "u0": u0, "u1": u1, "v0": v0, "v1": v1,
        "x_log": x_log, "y_log": y_log,
        # Tilt of the x-axis on the image (image y points down, hence the minus)
        "tilt": math.degrees(math.atan2(-ex[1], ex[0]) if u1 > u0
                             else math.atan2(ex[1], -ex[0])),
    }, None


def pixel_to_data(cal, px, py):
    """Convert an image pixel to graph values."""
    # Write the pixel as  origin + a*ex + b*ey  and solve for a and b.
    a, b = cal["inverse"] @ (np.array([px, py], dtype=float) - cal["origin"])
    u = cal["u0"] + a * (cal["u1"] - cal["u0"])
    v = cal["v0"] + b * (cal["v1"] - cal["v0"])
    x = 10.0 ** u if cal["x_log"] else u
    y = 10.0 ** v if cal["y_log"] else v
    return float(x), float(y)


def data_to_pixel(cal, x, y):
    """Convert graph values back to an image pixel (used by the table)."""
    u = math.log10(x) if cal["x_log"] else x
    v = math.log10(y) if cal["y_log"] else y
    a = (u - cal["u0"]) / (cal["u1"] - cal["u0"])
    b = (v - cal["v0"]) / (cal["v1"] - cal["v0"])
    px, py = cal["origin"] + cal["basis"] @ np.array([a, b])
    return float(px), float(py)


# --------------------------------------------------------------------------
# Session state helpers
# --------------------------------------------------------------------------

def new_dataset():
    """Append an empty dataset with a fresh name and colour, and select it."""
    ss = st.session_state
    used = {d["color"] for d in ss.datasets}
    free = [p for p in PALETTE if p[0] not in used]
    number = ss.next_id
    ss.next_id += 1
    color, emoji = free[0] if free else PALETTE[(number - 1) % len(PALETTE)]
    ss.datasets.append({
        "id": number,
        "name": f"Dataset {number}",
        "color": color,
        "emoji": emoji,
        "points": [],                          # list of (px, py) image pixels
    })
    ss.active_id = number


def reset_everything():
    """Forget calibration and all points (used when a new image is loaded)."""
    ss = st.session_state
    ss.datasets = []
    ss.next_id = 1
    new_dataset()
    ss.cal_points = {"origin": None, "xpt": None, "ypt": None}
    ss.mode = MODE_CAL
    ss.cal_target = CAL_STEPS[0]
    ss.zoom = 1.0
    ss.pan_x = 50
    ss.pan_y = 50


def active_dataset():
    ss = st.session_state
    for d in ss.datasets:
        if d["id"] == ss.active_id:
            return d
    ss.active_id = ss.datasets[0]["id"]
    return ss.datasets[0]


def display_names(datasets):
    """Dataset names made unique, so table columns never clash."""
    seen, names = {}, []
    for d in datasets:
        count = seen.get(d["name"], 0) + 1
        seen[d["name"]] = count
        names.append(d["name"] if count == 1 else f"{d['name']} ({count})")
    return names


# ---- button / widget callbacks (run before the page is redrawn) ----------

def cb_undo():
    points = active_dataset()["points"]
    if points:
        points.pop()


def cb_clear():
    active_dataset()["points"] = []


def cb_delete():
    ss = st.session_state
    ss.datasets = [d for d in ss.datasets if d["id"] != ss.active_id]
    if not ss.datasets:                        # always keep one dataset
        new_dataset()
    ss.active_id = ss.datasets[-1]["id"]


def cb_rename(dataset_id):
    ss = st.session_state
    name = ss[f"name_{dataset_id}"].strip()
    for d in ss.datasets:
        if d["id"] == dataset_id and name:
            d["name"] = name


def cb_pick(picker_key):
    st.session_state.active_id = st.session_state[picker_key]


def cb_reset_calibration():
    ss = st.session_state
    ss.cal_points = {"origin": None, "xpt": None, "ypt": None}
    ss.mode = MODE_CAL
    ss.cal_target = CAL_STEPS[0]


def cb_reset_view():
    ss = st.session_state
    ss.zoom, ss.pan_x, ss.pan_y = 1.0, 50, 50


def cb_use_sample():
    st.session_state.use_sample = True


# --------------------------------------------------------------------------
# Drawing the image with its overlay
# --------------------------------------------------------------------------

def get_view(img, zoom, pan_x, pan_y):
    """Work out which part of the image is visible.

    Returns (x0, y0, scale, out_w, out_h, pad_x, canvas_w): the top-left
    corner of the visible region in image pixels, the image-pixel -> rendered
    pixel scale, the size of the resized region, and the grey margin added on
    each side of tall images so the picture is never taller than the screen.
    """
    width, height = img.size
    view_w, view_h = width / zoom, height / zoom
    x0 = (width - view_w) * pan_x / 100
    y0 = (height - view_h) * pan_y / 100
    scale = min(RENDER_WIDTH / view_w, RENDER_WIDTH / MIN_ASPECT / view_h)
    out_w, out_h = max(1, round(view_w * scale)), max(1, round(view_h * scale))
    canvas_w = max(out_w, math.ceil(out_h * MIN_ASPECT))
    return x0, y0, scale, out_w, out_h, (canvas_w - out_w) // 2, canvas_w


def view_background(img, image_id, view):
    """The visible part of the image, cropped and resized (kept between reruns
    so a click does not have to resize a large scan again)."""
    key = (image_id, view)
    cached = st.session_state.get("_background")
    if cached is None or cached[0] != key:
        x0, y0, scale, out_w, out_h, pad_x, canvas_w = view
        box = (x0, y0, x0 + out_w / scale, y0 + out_h / scale)
        canvas = Image.new("RGB", (canvas_w, out_h), MARGIN_COLOR)
        canvas.paste(img.resize((out_w, out_h), Image.LANCZOS, box=box), (pad_x, 0))
        cached = (key, canvas)
        st.session_state["_background"] = cached
    return cached[1]


def render_view(background, view, datasets, cal_points, active_id):
    """Draw every marker on top of the visible part of the image."""
    x0, y0, scale, _, _, pad_x, _ = view
    canvas = background.copy()
    draw = ImageDraw.Draw(canvas)
    font = get_font(18)

    def to_screen(point):
        return (point[0] - x0) * scale + pad_x, (point[1] - y0) * scale

    # Calibration: lines along the two axes, then a cross-hair on each point.
    if cal_points["origin"] is not None:
        start = to_screen(cal_points["origin"])
        for key in ("xpt", "ypt"):
            if cal_points[key] is not None:
                draw.line([start, to_screen(cal_points[key])], fill=CAL_COLOR, width=2)
    for key, point in cal_points.items():
        if point is None:
            continue
        sx, sy = to_screen(point)
        draw.line([(sx - 14, sy), (sx + 14, sy)], fill=CAL_COLOR, width=3)
        draw.line([(sx, sy - 14), (sx, sy + 14)], fill=CAL_COLOR, width=3)
        draw.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], outline=CAL_COLOR, width=2)
        draw.text((sx + 12, sy - 28), CAL_SHORT[key], fill=CAL_COLOR, font=font,
                  stroke_width=3, stroke_fill="white")

    # Data points: a hollow ring with four ticks (a reticle) in the dataset's
    # colour, so it stands out from the plot's own dots and the exact clicked
    # spot stays visible in the middle. The active dataset is drawn larger.
    for d in datasets:
        r = 11 if d["id"] == active_id else 8
        for point in d["points"]:
            sx, sy = to_screen(point)
            ticks = [((sx - r - 7, sy), (sx - r + 2, sy)), ((sx + r - 2, sy), (sx + r + 7, sy)),
                     ((sx, sy - r - 7), (sx, sy - r + 2)), ((sx, sy + r - 2), (sx, sy + r + 7))]
            for colour, width in (("white", 7), (d["color"], 3)):   # halo, then colour
                draw.ellipse([sx - r, sy - r, sx + r, sy + r], outline=colour, width=width)
                for line in ticks:
                    draw.line(line, fill=colour, width=width)
            draw.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=d["color"])
    return canvas


# --------------------------------------------------------------------------
# Tables, preview plot and CSV
# --------------------------------------------------------------------------

def dataset_values(cal, dataset):
    """Graph values [(x, y), ...] for every clicked point of a dataset."""
    return [pixel_to_data(cal, px, py) for px, py in dataset["points"]]


def dataset_table(cal, dataset):
    """Two-column table (x, y) of one dataset, for editing."""
    values = dataset_values(cal, dataset)
    return pd.DataFrame({"x": [x for x, _ in values], "y": [y for _, y in values]},
                        dtype=float)


def apply_dataset_edits(edited, dataset, cal):
    """Copy edits made in a dataset's table back onto its clicked points.

    Returns "changed", "unchanged", "pending" (a row is only half filled in)
    or an error message starting with "error:".
    """
    xs = pd.to_numeric(edited["x"], errors="coerce").to_numpy(dtype=float)
    ys = pd.to_numeric(edited["y"], errors="coerce").to_numpy(dtype=float)
    old_values = dataset_values(cal, dataset)
    points, changed = [], False
    for x, y in zip(xs, ys):
        if np.isnan(x) and np.isnan(y):
            continue                           # empty row
        if np.isnan(x) or np.isnan(y):
            return "pending"                   # user is still typing this row
        if (cal["x_log"] and x <= 0) or (cal["y_log"] and y <= 0):
            return "error:Values on a log axis must be greater than zero."
        row = len(points)
        if row < len(old_values) and np.allclose((x, y), old_values[row], rtol=1e-9, atol=0):
            points.append(dataset["points"][row])          # untouched row
        else:
            points.append(data_to_pixel(cal, float(x), float(y)))
            changed = True
    if len(points) != len(dataset["points"]):
        changed = True
    if not changed:
        return "unchanged"
    dataset["points"] = points
    return "changed"


def make_chart(datasets, cal, x_label, y_label):
    """Re-plot the digitized data so it can be compared with the original."""
    names = display_names(datasets)
    rows = [{"Dataset": name, "x": x, "y": y, "order": i}
            for name, d in zip(names, datasets)
            for i, (x, y) in enumerate(dataset_values(cal, d))]
    if not rows:
        return None
    scale_x = alt.Scale(type="log") if cal["x_log"] else alt.Scale(zero=False)
    scale_y = alt.Scale(type="log") if cal["y_log"] else alt.Scale(zero=False)
    return alt.Chart(pd.DataFrame(rows)).mark_line(point=True).encode(
        x=alt.X("x:Q", title=x_label, scale=scale_x),
        y=alt.Y("y:Q", title=y_label, scale=scale_y),
        color=alt.Color("Dataset:N", legend=alt.Legend(orient="bottom", title=None),
                        scale=alt.Scale(domain=names, range=[d["color"] for d in datasets])),
        order="order:Q",
        tooltip=["Dataset:N", alt.Tooltip("x:Q", title=x_label, format=".5g"),
                 alt.Tooltip("y:Q", title=y_label, format=".5g")],
    ).properties(height=330).configure_view(strokeWidth=0).configure_axis(
        gridColor="#e5eee7", domainColor="#9fcfae", tickColor="#9fcfae",
        labelColor="#4b5563", titleColor="#10261b", titleFontWeight=600,
    ).configure_legend(labelColor="#10261b")


def make_csv(datasets, cal, x_label, y_label):
    """CSV text: row 1 dataset names, row 2 axis labels, then the values."""
    values = [dataset_values(cal, d) for d in datasets]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([cell for d in datasets for cell in (d["name"], "")])
    writer.writerow([x_label, y_label] * len(datasets))
    for row in range(max([len(v) for v in values] + [0])):
        line = []
        for vals in values:
            line += [f"{vals[row][0]:.6g}", f"{vals[row][1]:.6g}"] if row < len(vals) else ["", ""]
        writer.writerow(line)
    return buffer.getvalue()


def csv_preview_html(datasets, csv_text):
    """The CSV drawn as a table, laid out like the example in the handout."""
    rows = list(csv.reader(io.StringIO(csv_text)))
    head = "".join(f"<th colspan='2' class='ds' style='color:{d['color']}'>"
                   f"{d['emoji']} {html.escape(d['name'])}</th>" for d in datasets)
    labels = "".join(f"<th class='{'ds' if i % 2 == 0 else ''}'>{html.escape(v)}</th>"
                     for i, v in enumerate(rows[1]))
    body = "".join("<tr>" + "".join(f"<td class='{'ds' if i % 2 == 0 else ''}'>"
                                    f"{html.escape(v)}</td>" for i, v in enumerate(r))
                   + "</tr>" for r in rows[2:])
    if not body:
        body = (f"<tr><td colspan='{2 * len(datasets)}' class='empty'>"
                "No points yet. Click on the image to add some.</td></tr>")
    return ("<div class='csv-wrap'><table class='csv-table'>"
            f"<thead><tr>{head}</tr><tr>{labels}</tr></thead><tbody>{body}</tbody>"
            "</table></div>")


# --------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------

HOW_TO = """
1. **Upload** a picture of a graph in the sidebar (or try the sample graph).
2. **Name the axes** and choose **linear** or **logarithmic** for each one.
3. **Calibrate:** click the origin, then a point on the x-axis, then a point on
   the y-axis, and type their values in *Calibration values* above the image.
   Tilted scans are handled automatically.
4. **Digitize:** click on the data points. Use **➕ New** for each extra line and
   rename it. **↩️ Undo** removes the last point; zoom in for precise clicks.
5. **Check and export:** fix numbers in the table if needed, compare the preview
   plot with the original, then press **⬇️ Download CSV**.
"""

FEATURES = [
    ("🧭", "Tilted scans", "Crooked or rotated scans are straightened out by the calibration."),
    ("📐", "Linear & log axes", "Linear, semi-log and log-log plots all work."),
    ("🎨", "Many datasets", "Each line gets its own name and colour."),
    ("🔍", "Zoom for precision", "Zoom in up to 10× to click exactly on a point."),
    ("✏️", "Edit as you go", "Undo, delete or type over any point in the table."),
    ("📄", "CSV export", "Dataset names, axis names, then the values."),
]

STEPS = ["Upload", "Calibrate", "Digitize", "Export"]

# All the styling for the page. Streamlit gives elements made with key="..."
# the CSS class "st-key-...", which is how the cards and buttons are targeted.
APP_CSS = """
<style>
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1400px; }

/* ---------- header: flat sage panel on graph paper with the step tracker ---------- */
.hero { border-radius: 14px; padding: 22px 26px 18px; margin-bottom: 18px; color: #143d2b;
        border: 1px solid #c9dbc9; border-left: 6px solid #2f6b4f;
        background-color: #e6efe4;
        background-image:
            linear-gradient(rgba(47, 107, 79, .13) 1px, transparent 1px),
            linear-gradient(90deg, rgba(47, 107, 79, .13) 1px, transparent 1px),
            linear-gradient(rgba(47, 107, 79, .06) 1px, transparent 1px),
            linear-gradient(90deg, rgba(47, 107, 79, .06) 1px, transparent 1px);
        background-size: 100px 100px, 100px 100px, 20px 20px, 20px 20px; }
.hero-top { display: flex; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
.hero-title { display: flex; align-items: center; gap: 12px; font-size: 2rem; font-weight: 700;
              letter-spacing: -.01em; line-height: 1.15; color: #143d2b; }
.hero-title svg { flex: none; }
.hero-sub { color: #4a6b58; margin: 6px 0 16px; font-size: 1rem; }
.hero-stats { display: flex; gap: 8px; flex-wrap: wrap; align-items: flex-start; }
.pill { background: #fff; border: 1px solid #c9dbc9; color: #2f6b4f; padding: 5px 11px;
        border-radius: 6px; font-size: .84rem; font-weight: 600;
        font-variant-numeric: tabular-nums; }
.steps { display: flex; gap: 8px; flex-wrap: wrap; }
.step { display: flex; align-items: center; gap: 8px; padding: 5px 13px 5px 5px;
        border-radius: 8px; font-weight: 600; font-size: .88rem; color: #6b8577;
        background: #fff; border: 1px solid #c9dbc9; }
.step .num { width: 24px; height: 24px; border-radius: 5px; display: inline-flex;
             align-items: center; justify-content: center; font-size: .8rem;
             background: #edf3ec; color: #6b8577; }
.step.done { color: #2f6b4f; }
.step.done .num { background: #d7e8d5; color: #2f6b4f; }
.step.current { background: #2f6b4f; color: #fff; border-color: #2f6b4f; }
.step.current .num { background: #fff; color: #2f6b4f; }

/* ---------- white cards ---------- */
[class*="st-key-card_"] { background: #fff; border: 1px solid #e1ece4; border-radius: 20px;
        padding: 18px 18px 16px; box-shadow: 0 14px 32px -22px rgba(16, 61, 40, .45); }
.card-title { font-weight: 700; font-size: 1.04rem; color: #10261b; display: flex;
              align-items: center; gap: 9px; margin-bottom: 4px; }
.card-title .ico { width: 32px; height: 32px; border-radius: 10px; display: inline-flex;
                   align-items: center; justify-content: center; font-size: 1rem;
                   background: linear-gradient(135deg, #e4f1e7, #eef6d6); }
.muted { color: #6b7280; font-size: .93rem; }
.section-title { font-size: 1.45rem; font-weight: 700; color: #10261b; margin: 26px 0 12px;
                 display: flex; align-items: center; gap: 12px; }
.section-title::after { content: ""; flex: 1; height: 3px; border-radius: 3px;
                        background: linear-gradient(90deg, #9fcfae, rgba(159, 207, 174,0)); }
[data-testid="stExpander"] details { border-radius: 14px; border-color: #d3e6d8;
                                     background: #f5faf6; }
iframe[title*="image_coordinates"] { border-radius: 14px;
        box-shadow: 0 12px 30px -16px rgba(16, 38, 27, .55); }

/* ---------- landing page feature tiles ---------- */
.features { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.feature { background: #fff; border: 1px solid #e1ece4; border-radius: 18px; padding: 16px 18px;
           box-shadow: 0 14px 30px -24px rgba(16, 61, 40, .55);
           transition: transform .15s ease, box-shadow .15s ease; }
.feature:hover { transform: translateY(-3px); box-shadow: 0 20px 34px -22px rgba(31, 122, 77,.6); }
.feature .ico { width: 44px; height: 44px; border-radius: 14px; display: flex; align-items: center;
                justify-content: center; font-size: 1.4rem; margin-bottom: 10px;
                background: linear-gradient(135deg, #e4f1e7, #eef6d6); }
.feature b { display: block; color: #10261b; margin-bottom: 3px; }
.feature span { color: #6b7280; font-size: .9rem; }
@media (max-width: 640px) { .features { grid-template-columns: 1fr; }
                            .hero-title { font-size: 1.7rem; } }

/* ---------- buttons ---------- */
.stButton button, .stDownloadButton button {
        font-weight: 600; background: #fff; color: #17472f; border: 1px solid #cde3d3;
        box-shadow: 0 1px 2px rgba(16, 38, 27, .06);
        transition: transform .12s ease, box-shadow .12s ease, background .12s ease; }
.stButton button:hover:enabled, .stDownloadButton button:hover:enabled {
        transform: translateY(-1px); background: #f2f9f3; color: #1f7a4d; border-color: #b5e550;
        box-shadow: 0 10px 20px -12px rgba(31, 122, 77, .8); }
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"],
[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #2a8f5c 0%, #6aa121 100%); color: #fff; border: none;
        box-shadow: 0 12px 24px -12px rgba(106, 161, 33, .85); }
.stButton button[kind="primary"]:hover:enabled, .stDownloadButton button[kind="primary"]:hover:enabled,
[data-testid="stBaseButton-primary"]:hover:enabled {
        background: linear-gradient(135deg, #1f7a4d 0%, #4f7d16 100%); color: #fff; }
.stButton button:disabled, .stDownloadButton button:disabled { opacity: .45; }
.st-key-btn_delete button { color: #be123c; border-color: #fecdd3; }
.st-key-btn_delete button:hover:enabled { background: #fff1f2; color: #9f1239; border-color: #fda4af; }

/* ---------- tabs as pills ---------- */
[data-baseweb="tab-list"] { gap: 6px; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }
button[data-baseweb="tab"] { background: #e9f3ec; border-radius: 999px; padding: 4px 14px;
                             height: auto; }
button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #2a8f5c, #6aa121); color: #fff; }
button[data-baseweb="tab"][aria-selected="true"] p { color: #fff; }

/* ---------- CSV preview table ---------- */
.csv-wrap { max-height: 340px; overflow: auto; border-radius: 14px; border: 1px solid #e1ece4;
            margin-bottom: 14px; display: inline-block; max-width: 100%; }
.csv-table { border-collapse: collapse; font-size: .9rem; }
.csv-table th, .csv-table td { padding: 6px 18px; border-bottom: 1px solid #e7f0e9;
                               text-align: right; white-space: nowrap; }
.csv-table th.ds, .csv-table td.ds { border-left: 2px solid #e4f1e7; }
.csv-table thead tr:first-child th { text-align: left; background: #ebf5ee; font-weight: 800; }
.csv-table thead tr:nth-child(2) th { background: #f5faf6; color: #6b7280; font-weight: 600; }
.csv-table tbody tr:nth-child(even) { background: #f9fcf9; }
.csv-table td.empty { text-align: left; color: #9ca3af; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #10261b 0%, #143d2b 100%); }
.side-brand { font-weight: 700; font-size: 1.3rem; color: #fff; padding-bottom: 14px;
              margin-bottom: 6px; border-bottom: 1px solid rgba(255,255,255,.12); }
.side-brand small { display: block; font-weight: 500; font-size: .8rem; color: #9fcfae; }
.side-title { display: flex; align-items: center; gap: 10px; font-weight: 700; color: #fff;
              margin: 16px 0 4px; font-size: 1rem; }
.side-title span { width: 26px; height: 26px; border-radius: 50%; display: inline-flex;
                   align-items: center; justify-content: center; font-size: .8rem;
                   background: linear-gradient(135deg, #2a8f5c, #b5e550); }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: rgba(181, 229, 80, .14); border: 2px dashed #b5e550; border-radius: 16px; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
        background: rgba(181, 229, 80, .24); }
[data-testid="stSidebar"] [data-testid="stExpander"] details {
        background: rgba(255,255,255,.06); border-color: rgba(255,255,255,.18); }
[data-testid="stSidebar"] .stButton button {
        background: rgba(255,255,255,.08); color: #fff; border: 1px solid rgba(255,255,255,.22); }
[data-testid="stSidebar"] .stButton button:hover:enabled {
        background: rgba(255,255,255,.16); color: #fff; border-color: #9fcfae; }
</style>
"""


def hero_html(step, stats=()):
    """Header with the title, a few live numbers and the 4 steps."""
    chips = []
    for number, name in enumerate(STEPS, start=1):
        state = "done" if number < step else "current" if number == step else ""
        mark = "✓" if number < step else str(number)
        chips.append(f"<div class='step {state}'><span class='num'>{mark}</span>{name}</div>")
    pills = "".join(f"<span class='pill'>{html.escape(p)}</span>" for p in stats)
    return ("<div class='hero'><div class='hero-top'><div>"
            "<div class='hero-title'><svg width='34' height='34' viewBox='0 0 34 34' aria-hidden='true'><rect x='1' y='1' width='32' height='32' rx='7' fill='#2f6b4f'/><path d='M8 25V9M8 25h18' stroke='#e6efe4' stroke-width='2' stroke-linecap='round' fill='none'/><path d='M11 21l5-5 4 3 6-8' stroke='#c8e07a' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round' fill='none'/></svg>Plot Digitizer</div>"
            "<div class='hero-sub'>Turn a picture of a graph back into numbers.</div></div>"
            f"<div class='hero-stats'>{pills}</div></div>"
            f"<div class='steps'>{''.join(chips)}</div></div>")


def card_title(icon, text):
    return f"<div class='card-title'><span class='ico'>{icon}</span>{text}</div>"


def side_title(number, text):
    st.markdown(f"<div class='side-title'><span>{number}</span>{text}</div>",
                unsafe_allow_html=True)


st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(APP_CSS, unsafe_allow_html=True)
ss = st.session_state
if "datasets" not in ss:
    reset_everything()
    ss.image_id = None
    ss.use_sample = False
    ss.last_click = None
# Streamlit forgets a widget's value while the widget is hidden, so restore
# the defaults for any that are missing.
for key, default in (("mode", MODE_CAL), ("cal_target", CAL_STEPS[0]),
                     ("zoom", 1.0), ("pan_x", 50), ("pan_y", 50)):
    if key not in ss:
        ss[key] = default
if ss.get("active_id") not in [d["id"] for d in ss.datasets]:
    ss.active_id = ss.datasets[0]["id"]

hero_slot = st.empty()                         # filled in once the step is known

# ---- Sidebar: image and axis settings ------------------------------------
with st.sidebar:
    st.markdown("<div class='side-brand'><svg width='22' height='22' viewBox='0 0 34 34' "
                "style='vertical-align:-4px;margin-right:8px' aria-hidden='true'>"
                "<rect x='1' y='1' width='32' height='32' rx='7' fill='#e6efe4'/>"
                "<path d='M8 25V9M8 25h18' stroke='#2f6b4f' stroke-width='2.4' "
                "stroke-linecap='round' fill='none'/><path d='M11 21l5-5 4 3 6-8' "
                "stroke='#2f6b4f' stroke-width='2.8' stroke-linecap='round' "
                "stroke-linejoin='round' fill='none'/></svg>Plot Digitizer"
                "<small>NE 111 project</small></div>",
                unsafe_allow_html=True)
    side_title(1, "Upload your graph")
    uploaded = st.file_uploader(
        "Drag an image here, or click Browse files", type=IMAGE_TYPES,
        help="PNG, JPG, GIF, TIFF, BMP or WebP, in colour or greyscale.")
    if uploaded is None:
        st.button("Use the sample graph", on_click=cb_use_sample, width="stretch",
                  key="sample_side")
        if ss.use_sample:
            st.toggle("Tilt the sample 4°", key="sample_tilt",
                      help="Shows that crooked (rotated) scans are handled.")

    side_title(2, "Name your axes")
    x_label = st.text_input("x-axis name", "x",
                            help="Used as the column heading in the table and CSV.").strip() or "x"
    y_label = st.text_input("y-axis name", "y",
                            help="Used as the column heading in the table and CSV.").strip() or "y"

    side_title(3, "Axis scales")
    x_log = st.radio("x-axis scale", ["Linear", "Logarithmic"], horizontal=True) == "Logarithmic"
    y_log = st.radio("y-axis scale", ["Linear", "Logarithmic"], horizontal=True) == "Logarithmic"

    st.divider()
    with st.expander("ℹ️ How to use"):
        st.markdown(HOW_TO)

# ---- Which image are we working on? --------------------------------------
if uploaded is not None:
    ss.use_sample = False
    file_bytes = uploaded.getvalue()
    image_id = hashlib.md5(file_bytes).hexdigest()
    try:
        image = load_image(file_bytes)
    except Exception:
        hero_slot.markdown(hero_html(1), unsafe_allow_html=True)
        st.error("That file could not be read as an image. Please try a PNG, JPG, GIF "
                 "or TIFF file.")
        st.stop()
elif ss.use_sample:
    tilt = 4 if ss.get("sample_tilt") else 0
    image_id = f"sample{tilt}"
    image = make_sample_image(tilt)
else:
    # ---- Landing page ----
    hero_slot.markdown(hero_html(1), unsafe_allow_html=True)
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        with st.container(key="card_start"):
            st.markdown(card_title("🚀", "Get started") +
                        "<p class='muted'>Use the <b>Upload your graph</b> box in the sidebar "
                        "on the left to add a picture of a graph (PNG, JPG, GIF, TIFF, BMP or "
                        "WebP). Not sure yet? Try the built-in sample first.</p>",
                        unsafe_allow_html=True)
            st.button("Try the sample graph →", on_click=cb_use_sample, type="primary",
                      key="sample_main")
        with st.container(key="card_howto"):
            st.markdown(card_title("🧭", "How it works"), unsafe_allow_html=True)
            st.markdown(HOW_TO)
    with right:
        st.markdown("<div class='features'>" + "".join(
            f"<div class='feature'><div class='ico'>{icon}</div><b>{title}</b>"
            f"<span>{text}</span></div>" for icon, title, text in FEATURES) + "</div>",
            unsafe_allow_html=True)
    st.stop()

if image_id != ss.image_id:                    # a different image: start fresh
    reset_everything()
    ss.image_id = image_id

image_col, control_col = st.columns([5, 2], gap="medium")

# ---- Image, calibration values, zoom and click handling ------------------
# This block runs BEFORE the controls on the right are created, so a click is
# allowed to change them (e.g. move on to the next calibration step).
with image_col, st.container(key="card_image"):
    banner = st.empty()                        # step-by-step instruction

    if image_id.startswith("sample"):
        st.caption("Sample graph: calibrate with origin = (0, 0), X-axis point x = 10 and "
                   "Y-axis point y = 100. Blue is y = 10 + 8x, red is y = x².")

    with st.expander("📏 Calibration values (the real values at the O, X and Y marks)",
                     expanded=ss.mode == MODE_CAL):
        c1, c2, c3, c4 = st.columns(4)
        x0 = c1.number_input("x at origin O", value=1.0 if x_log else 0.0, format="%g",
                             key=f"x0_{x_log}")
        y0 = c2.number_input("y at origin O", value=1.0 if y_log else 0.0, format="%g",
                             key=f"y0_{y_log}")
        x1 = c3.number_input("x at X-axis point X", value=10.0, format="%g", key="x1")
        y1 = c4.number_input("y at Y-axis point Y", value=10.0, format="%g", key="y1")
        if x_log or y_log:
            st.caption("On a log axis these values must be greater than zero "
                       "(e.g. 0.01, 1, 1000).")

    calibration, cal_error = build_calibration(ss.cal_points, x0, y0, x1, y1, x_log, y_log)
    all_clicked = all(p is not None for p in ss.cal_points.values())

    if ss.mode == MODE_CAL:
        message = (f"**Calibrate.** 👉 Click the **{ss.cal_target}** on the image. "
                   f"{CAL_HINTS[ss.cal_target]}")
        if all_clicked and calibration is None:
            banner.warning(message + f"  \n⚠️ {cal_error}")
        else:
            banner.info(message)
    elif calibration is None:
        banner.warning(f"**Calibrate the axes first.** {cal_error} "
                       "Switch the clicking mode to *Calibrate axes*.")
    else:
        d = active_dataset()
        banner.success(f"**Digitize.** 👉 Click data points for {d['emoji']} **{d['name']}**. "
                       "Zoom in for more precise clicks.")

    zoom_col, pan_x_col, pan_y_col, reset_col = st.columns([3, 3, 3, 2],
                                                           vertical_alignment="bottom")
    zoom_col.slider("🔍 Zoom", 1.0, 10.0, step=0.5, key="zoom",
                    help="Zoom in to click more precisely, then pan with the sliders.")
    pan_x_col.slider("Pan left ↔ right", 0, 100, key="pan_x", disabled=ss.zoom == 1.0)
    pan_y_col.slider("Pan up ↕ down", 0, 100, key="pan_y", disabled=ss.zoom == 1.0)
    reset_col.button("Reset view", on_click=cb_reset_view, width="stretch",
                     disabled=ss.zoom == 1.0)

    view = get_view(image, ss.zoom, ss.pan_x, ss.pan_y)
    click = streamlit_image_coordinates(
        render_view(view_background(image, image_id, view), view,
                    ss.datasets, ss.cal_points, ss.active_id),
        key="canvas", use_column_width="always", cursor="crosshair",
        image_format="JPEG", jpeg_quality=92,
    )

    # The component keeps reporting its last click, so only act on new ones.
    if click is not None and click["unix_time"] != ss.last_click:
        ss.last_click = click["unix_time"]
        view_x0, view_y0, view_scale, _, _, pad_x, canvas_w = view
        # screen pixel -> rendered pixel -> original image pixel
        shrink = canvas_w / click["width"]
        pixel = (view_x0 + (click["x"] * shrink - pad_x) / view_scale,
                 view_y0 + click["y"] * shrink / view_scale)

        if ss.mode == MODE_CAL:
            ss.cal_points[CAL_KEYS[ss.cal_target]] = pixel
            missing = [s for s in CAL_STEPS if ss.cal_points[CAL_KEYS[s]] is None]
            if missing:
                ss.cal_target = missing[0]     # next point still to click
            else:
                ss.mode = MODE_ADD             # calibration finished
        elif calibration is not None:
            active_dataset()["points"].append(pixel)
        st.rerun()

# ---- Header: which step are we on, plus a few live numbers -----------------
total_points = sum(len(d["points"]) for d in ss.datasets)
step = 2 if calibration is None else 4 if total_points else 3
stats = [f"{len(ss.datasets)} dataset{'s' if len(ss.datasets) != 1 else ''}",
         f"{total_points} point{'s' if total_points != 1 else ''}"]
if calibration is not None:
    stats.append(f"Tilt {round(calibration['tilt'], 1) or 0.0:.1f}°")   # no "-0.0"
hero_slot.markdown(hero_html(step, stats), unsafe_allow_html=True)

csv_text = make_csv(ss.datasets, calibration, x_label, y_label) if calibration else ""

# ---- Controls on the right ------------------------------------------------
with control_col:
    with st.container(key="card_mode"):
        st.markdown(card_title("🎯", "Clicking mode"), unsafe_allow_html=True)
        st.radio("A click on the image will…", [MODE_CAL, MODE_ADD], key="mode",
                 label_visibility="collapsed")
        if ss.mode == MODE_CAL:
            st.radio("Next click sets", CAL_STEPS, key="cal_target",
                     format_func=lambda s: s + ("  ✓" if ss.cal_points[CAL_KEYS[s]] else ""),
                     help="Pick a point here to click it again.")
        st.button("↺ Reset calibration", on_click=cb_reset_calibration, width="stretch",
                  key="btn_resetcal")

    with st.container(key="card_datasets"):
        st.markdown(card_title("📚", "Datasets"), unsafe_allow_html=True)
        names = dict(zip([d["id"] for d in ss.datasets], display_names(ss.datasets)))
        emojis = {d["id"]: d["emoji"] for d in ss.datasets}
        counts = {d["id"]: len(d["points"]) for d in ss.datasets}
        # The key changes whenever a label changes, so the menu is rebuilt and
        # never shows an old name or point count.
        ids = list(names)
        picker_key = "picker_" + hashlib.md5(
            f"{names}{counts}{ss.active_id}".encode()).hexdigest()
        st.selectbox("Active dataset (clicks go here)", ids, index=ids.index(ss.active_id),
                     format_func=lambda i: f"{emojis[i]} {names[i]}  ·  {counts[i]} pts",
                     key=picker_key, on_change=cb_pick, args=(picker_key,))
        dataset = active_dataset()
        st.text_input("Rename dataset", value=dataset["name"], key=f"name_{dataset['id']}",
                      on_change=cb_rename, args=(dataset["id"],))
        b1, b2 = st.columns(2)
        b1.button("➕ New", on_click=new_dataset, width="stretch", key="btn_new",
                  help="Start a new dataset (a new line) with its own colour.")
        b2.button("↩️ Undo", on_click=cb_undo, width="stretch", key="btn_undo",
                  disabled=not dataset["points"], help="Remove the last point you clicked.")
        b1.button("🧹 Clear", on_click=cb_clear, width="stretch", key="btn_clear",
                  disabled=not dataset["points"], help="Remove every point in this dataset.")
        b2.button("🗑️ Delete", on_click=cb_delete, width="stretch", key="btn_delete",
                  help="Delete this dataset.")

    st.download_button("⬇️ Download CSV", csv_text, file_name="digitized_data.csv",
                       mime="text/csv", type="primary", width="stretch",
                       disabled=calibration is None, key="download_top")

# ---- Data: editable tables, preview plot and CSV ---------------------------
st.markdown("<div class='section-title'>📋 Your data</div>", unsafe_allow_html=True)
if calibration is None:
    st.info("Finish the calibration to see the data table.")
    st.stop()

edit_col, plot_col = st.columns(2, gap="medium")
with edit_col, st.container(key="card_edit"):
    st.markdown(card_title("✏️", "Edit points"), unsafe_allow_html=True)
    st.caption("Change a number and its mark moves on the image. Select rows and press "
               "Delete to remove points, or type in the empty bottom row to add one.")
    tabs = st.tabs([f"{d['emoji']} {n}" for d, n in zip(ss.datasets, display_names(ss.datasets))])
    for tab, d in zip(tabs, ss.datasets):
        with tab:
            table = dataset_table(calibration, d)
            # The key changes whenever the points change, which resets the
            # editor so it never re-applies an old edit to new data.
            key = f"editor_{d['id']}_" + hashlib.md5(table.to_csv().encode()).hexdigest()
            edited = st.data_editor(
                table, key=key, num_rows="dynamic", hide_index=True, width="stretch",
                column_config={"x": st.column_config.NumberColumn(x_label, format="%.6g"),
                               "y": st.column_config.NumberColumn(y_label, format="%.6g")},
            )
            result = apply_dataset_edits(edited, d, calibration)
            if result == "changed":
                st.rerun()
            elif result.startswith("error:"):
                st.warning(result[6:])

with plot_col, st.container(key="card_plot"):
    st.markdown(card_title("📈", "Preview plot"), unsafe_allow_html=True)
    st.caption("Your digitized data re-plotted. It should look like the original graph.")
    chart = make_chart(ss.datasets, calibration, x_label, y_label)
    if chart is None:
        st.info("No points yet. Click on the image to add some.")
    else:
        st.altair_chart(chart, width="stretch")

with st.container(key="card_csv"):
    st.markdown(card_title("📄", "CSV file preview"), unsafe_allow_html=True)
    st.caption("Row 1: dataset names · Row 2: axis names · Then the x and y values.")
    st.markdown(csv_preview_html(ss.datasets, csv_text), unsafe_allow_html=True)
    st.download_button("⬇️ Download CSV", csv_text, file_name="digitized_data.csv",
                       mime="text/csv", type="primary", key="download_bottom")
