# Plot Digitizer

NE 111 term project: a single-page Streamlit web app that extracts x-y data
from a picture of a graph (for example, a scan of an old paper or textbook).

**Live app:** https://ne111-nilaay-pythonplot-digitizer.streamlit.app/

## Features

- Upload PNG, JPG, GIF, TIFF, BMP or WebP images, in colour or greyscale
- Name the x and y axes; linear, semi-log and log-log axes
- Three-click calibration (origin, x-axis point, y-axis point) that also
  handles rotated scans
- Multiple named datasets, each with its own colour, shown on the image as you click
- Undo, clear and delete; edit points in a live table and the marks move to match
- Zoom and pan for precise clicks
- Preview plot of the digitized data
- CSV export: row 1 dataset names, row 2 axis names, then the x and y values

## Files

| File | Purpose |
|---|---|
| `app.py` | The whole app |
| `pyproject.toml`, `uv.lock` | Project packages, managed with uv |
| `requirements.txt` | The same packages, pinned, for pip |
| `.python-version` | Python 3.12 |
| `.streamlit/config.toml` | Colour theme and font |

## Run it locally

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run streamlit run app.py
```

Or with pip: `pip install -r requirements.txt`, then `streamlit run app.py`.
