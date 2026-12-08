# Invisibility Cloak (Classical Computer Vision)

A real-time webcam effect, inspired by Harry Potter's Invisibility Cloak,
built entirely with **classical computer vision** — no machine learning,
no deep learning, no MediaPipe or YOLO. Just color thresholding,
morphology, and NumPy masking.

Wear a solid-colored cloak (red by default), stand in front of your
webcam, and the cloak — and everything inside its outline — is replaced
in real time with the background behind you.

---

## What this project does

1. Opens your webcam.
2. Captures a clean background image of the room (with nobody in frame).
3. Continuously reads live video frames.
4. Converts each frame to HSV and detects pixels matching your cloak's color.
5. Cleans up that detection into a smooth mask.
6. Replaces the cloak pixels with the matching pixels from the background image.
7. Displays the composited result — the cloak appears to make you vanish.

---

## How the invisibility effect works

The pipeline, step by step:

```
Webcam → HSV conversion → Color segmentation → Mask →
Morphological cleanup → Background replacement → Final frame
```

**1. HSV conversion.** Cameras give you BGR (blue-green-red) pixels, but
BGR mixes color and brightness together, which makes color detection
fragile under changing light. HSV (Hue, Saturation, Value) separates
"what color" (Hue) from "how bright" (Value), so thresholding a color
range stays much more reliable.

**2. Color segmentation (`cv2.inRange`).** We define a lower and upper
HSV bound for the cloak's color and threshold every pixel: inside the
range → white (255), outside → black (0). This produces a binary mask.

**3. Morphological cleanup.** Real-world masks are noisy — a few stray
pixels here, a small hole there. We use:
   - **Opening** (erode then dilate) to remove small noise specks outside the cloak.
   - **Dilation** to regrow the cloak area back to size.
   - **Closing** to fill small holes inside the cloak silhouette.

**4. Optional blur.** A Gaussian blur softens the mask's edges so the
transition between "cloak" and "not cloak" isn't a harsh, jagged line.

**5. Background replacement.** Using NumPy/OpenCV masking, every pixel
where the mask says "cloak" is replaced with the corresponding pixel
from the pre-captured background image. Everywhere else, the live frame
is kept as-is. With **alpha blending** enabled (default), the blurred
mask values act as blend weights (0.0–1.0) instead of a hard on/off
switch, which makes cloak edges look much more natural instead of
"cut out with scissors."

---

## Installation

Requires Python 3.8+.

```bash
cd invisibility_cloak
pip install -r requirements.txt
```

## How to run it

```bash
python main.py
```

1. When it starts, step out of frame — you'll see a 3-second countdown
   ("Capturing background in 3... 2... 1...").
2. Once you see "Background captured!", step back into frame wearing
   your colored cloak.
3. Hold the cloak up in front of you — the cloaked area will show the
   background instead of you.
4. Press **B** any time to recapture the background (e.g. if lighting
   changed or something in the room moved — step out of frame first).
5. Press **Q** to quit.

---

## How to choose / calibrate the cloak color

The default configuration targets a **red** cloak (red needs two HSV
ranges because it wraps around both ends of the hue wheel — see below).
To use a different color, edit the constants at the top of `main.py`:

```python
LOWER_COLOR = np.array([...])
UPPER_COLOR = np.array([...])
SINGLE_RANGE_COLOR = True   # set True for any non-red color
```

### Quick reference HSV ranges (OpenCV scale: H 0–180, S 0–255, V 0–255)

| Color        | Lower HSV        | Upper HSV         |
|--------------|-------------------|--------------------|
| Red (part 1) | `[0, 120, 70]`    | `[10, 255, 255]`   |
| Red (part 2) | `[170, 120, 70]`  | `[180, 255, 255]`  |
| Blue         | `[94, 80, 2]`     | `[126, 255, 255]`  |
| Green        | `[36, 50, 70]`    | `[89, 255, 255]`   |
| Yellow       | `[20, 100, 100]`  | `[35, 255, 255]`   |

These are good starting points, not guarantees — actual fabric color,
lighting, and camera all shift things. To dial it in precisely:

1. Set `DEBUG = True` at the top of `main.py` and run the program.
2. Watch the **"2 - HSV Mask"** window while holding up your cloak.
   - If parts of the cloak are black (not detected): your ranges are
     too narrow — widen them.
   - If background objects are showing up white: your ranges are too
     wide — narrow them, especially the Saturation (S) and Value (V)
     lower bounds.
3. A simple way to find your exact hue: take a well-lit photo of your
   cloak fabric, open it in any image editor with a color picker /
   eyedropper tool, and read off the HSV values (note: some tools use
   H 0–360 instead of OpenCV's 0–180 — divide by 2 if so).
4. Adjust `LOWER_COLOR`/`UPPER_COLOR` a bit at a time and re-run.

**General tuning tips:**
- **Hue (H)** controls which color — keep this range fairly tight.
- **Saturation (S)** lower bound filters out washed-out/gray colors —
  raise it if gray or skin tones are being falsely detected.
- **Value (V)** lower bound filters out dark shadows — raise it if dark
  corners of the room are being falsely detected as cloak.
- Bright, saturated, matte fabric (not shiny/reflective) works best.
  Avoid detecting colors that also appear on walls, floors, or your skin.

---

## How background capture works

`capture_background()` shows a live countdown so you have time to step
out of the frame, then captures **30 consecutive frames and averages
them** pixel-by-pixel. Averaging reduces camera sensor noise, giving a
cleaner background than a single snapshot — which matters because every
"invisible" pixel you see is actually a background pixel.

You can recapture the background at any time by pressing **B** — useful
if lighting changes or something in the room shifts.

---

## How HSV masking works

`create_cloak_mask()` converts the live BGR frame to HSV, then calls
`cv2.inRange(hsv, LOWER_COLOR, UPPER_COLOR)`, which returns a
single-channel image: 255 where the pixel falls inside the given HSV
range, 0 elsewhere. For red (which straddles hue 0/180), two ranges are
computed and OR'd together into one mask.

## How the background replacement creates the illusion

`apply_invisibility_effect()` combines the live frame and the captured
background using the cleaned mask:

- **Alpha blending mode** (default): the mask's blurred grayscale values
  (0–255) are normalized to a 0.0–1.0 weight per pixel, then
  `result = frame * (1 - alpha) + background * alpha`. This blends
  smoothly at the cloak's edges.
- **Hard binary mode**: `cv2.bitwise_and` extracts the background only
  where the mask is white, extracts the live frame only where it's
  black, and `cv2.add` combines them — a crisp, simple cutout.

Either way, the eye reads it as "the cloak became transparent" because
the color that visually defines the cloak's boundary is exactly what
gets replaced.

---

## Common problems and solutions

| Problem | Likely cause | Fix |
|---|---|---|
| Nothing disappears | HSV range doesn't match your cloak | Recalibrate using `DEBUG = True` and the steps above |
| Random background objects flicker/disappear | Something else in the room shares the cloak's color | Narrow the HSV range (especially S and V lower bounds); move similarly-colored objects out of frame |
| Cloak edges look jagged/blocky | Mask isn't smoothed enough | Increase `MORPH_KERNEL_SIZE`, keep `BLUR_MASK = True`, increase `BLUR_KERNEL_SIZE` |
| Flickering frame to frame | Lighting/webcam noise near the threshold edges | Increase morphology iterations, enable alpha blending, ensure good even lighting |
| "Could not access the webcam" | No webcam found, or it's in use by another app | Close other apps using the camera (Zoom, Teams, etc.); check camera permissions; confirm `cv2.VideoCapture(0)` is the right index (try `1` if you have multiple cameras) |
| Background looks "ghosted" or doubled | Something moved during the 30-frame averaging capture | Stay still and out of frame during "Capturing background..."; press B to recapture |
| Program crashes on start with no background | Background capture failed silently | The app now checks for this and shows "No background captured — press B" instead of crashing; press B to try again |
| Effect fails in low light | Value (V) channel too low to threshold reliably | Improve room lighting; lower the V lower-bound slightly as a workaround |
| Skin tone gets falsely detected (with red cloak) | Skin can overlap red hue range | Raise the Saturation (S) lower bound — skin is usually less saturated than a bright red fabric |

---

## Project structure

```
invisibility_cloak/
│
├── main.py            # Full application (all functions + main loop)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Function overview (`main.py`)

| Function | Purpose |
|---|---|
| `open_webcam()` | Opens the webcam, verifies it works, sets resolution |
| `capture_background()` | Shows countdown, captures & averages background frames |
| `create_cloak_mask()` | Converts to HSV and thresholds the cloak color |
| `remove_noise()` | Morphological cleanup + optional blur of the mask |
| `apply_invisibility_effect()` | Composites frame + background using the mask |
| `draw_instructions()` | Overlays on-screen control text |
| `main()` | Ties everything together in the real-time loop |

Enjoy making yourself disappear.
