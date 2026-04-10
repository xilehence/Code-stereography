# Stereo Pair Generator

Generate a binocular stereo pair from a single image (SBS format), suitable for:

- Google Cardboard / SBS viewers
- View-Master disk production workflows (left/right eye exports)

## Features

- Upload any image (`png`, `jpg`, `webp`, `bmp`, `tiff`)
- Optional AI monocular depth inference (`Intel/dpt-large`)
- Automatic fallback depth estimation if AI model is unavailable
- Adjustable disparity and convergence controls
- Parallel or cross-eye pair generation
- Export as `left_eye.png`, `right_eye.png`, and `stereo_sbs.png`

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit.

## Usage Notes

- **Google Cardboard / SBS video viewer**:
  - Select `parallel` mode
  - Start with `Max disparity` around `16-28`
- **View-Master print prep**:
  - Download `LEFT` and `RIGHT` eye images
  - Place them into your disk template at the required print size
  - Keep disparity conservative for comfortable viewing in print

## Quality Notes

Depth from one image is inferred and approximate. Scenes with clear foreground/background separation work best.
