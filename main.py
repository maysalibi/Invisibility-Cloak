"""
Invisibility Cloak — Classical Computer Vision with OpenCV
=============================================================

A real-time webcam effect that makes a colored cloak "invisible" by
replacing its pixels with a pre-captured background, using pure
classical computer vision (HSV color segmentation + morphology).

No machine learning, no deep learning, no MediaPipe/YOLO — just
color thresholding, masking, and morphological cleanup.

Run:
    python main.py

Controls:
    B - Recapture the background (step away from the camera first)
    Q - Quit

Author: You (feel free to tweak everything below)
"""

import sys
import time

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# CONFIGURATION — tweak these to match your cloak and setup
# ---------------------------------------------------------------------------

# HSV color range for the cloak. Defaults below target a RED cloak.
# (Red wraps around the HSV hue wheel, so we actually combine two ranges
# for red — see create_cloak_mask() for details.)
#
# If you're using a different color (e.g. bright blue or green), replace
# LOWER_COLOR / UPPER_COLOR with a single range — see the calibration
# guide in README.md for how to find good values for your cloak.
LOWER_COLOR = np.array([0, 120, 70])      # Lower bound of "red" (first range)
UPPER_COLOR = np.array([10, 255, 255])    # Upper bound of "red" (first range)

LOWER_COLOR2 = np.array([170, 120, 70])   # Lower bound of "red" (second range, wraps hue)
UPPER_COLOR2 = np.array([180, 255, 255])  # Upper bound of "red" (second range, wraps hue)

# Set this to True if your cloak color does NOT wrap around hue 0/180
# (e.g. blue, green, yellow). When True, only LOWER_COLOR/UPPER_COLOR
# are used and the second range is ignored.
SINGLE_RANGE_COLOR = False

# Example single-range setup for a BRIGHT BLUE cloak (uncomment and use):
# LOWER_COLOR = np.array([94, 80, 2])
# UPPER_COLOR = np.array([126, 255, 255])
# SINGLE_RANGE_COLOR = True

# Frame processing size (smaller = faster). Set to None to keep original size.
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Morphology kernel size — bigger removes more noise but can eat fine detail.
MORPH_KERNEL_SIZE = 5

# Whether to blur the mask edges for a softer, more natural look.
BLUR_MASK = True
BLUR_KERNEL_SIZE = 7  # must be odd

# Alpha blending: if True, blend cloak/background edges smoothly instead
# of a hard binary cutover. Produces a more convincing effect.
USE_ALPHA_BLEND = True

# Number of seconds to count down before capturing the background.
BACKGROUND_COUNTDOWN_SECONDS = 3

# Debug mode: show original frame, mask, and result side-by-side-ish
# (in separate windows) instead of just the final result.
DEBUG = False

# ---------------------------------------------------------------------------
# FUNCTIONS
# ---------------------------------------------------------------------------


def open_webcam():
    """
    Attempt to open the default webcam and confirm it actually works.

    Returns an opened cv2.VideoCapture object, or exits the program with
    a clear error message if no webcam is available.
    """
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Could not access the webcam.")
        print("Make sure a webcam is connected and not being used by another app.")
        sys.exit(1)

    # Try grabbing one frame to confirm the webcam is really working
    # (isOpened() can sometimes return True even if reads will fail).
    ret, _ = cap.read()
    if not ret:
        print("ERROR: Webcam opened but failed to capture a frame.")
        cap.release()
        sys.exit(1)

    if FRAME_WIDTH:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    if FRAME_HEIGHT:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    return cap


def resize_frame(frame):
    """Resize a frame to the configured processing resolution, if set."""
    if FRAME_WIDTH and FRAME_HEIGHT:
        return cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    return frame


def capture_background(cap, countdown_seconds=BACKGROUND_COUNTDOWN_SECONDS):
    """
    Capture a clean background frame with nobody standing in the scene.

    Shows an on-screen countdown so the user has time to step out of frame,
    then grabs and averages a few frames for a cleaner, less noisy result.

    Returns the captured background frame (BGR), or None if capture failed.
    """
    print("Get ready...")

    # Countdown loop — read frames continuously so the preview stays live,
    # while overlaying the countdown text.
    start_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Lost webcam feed during background capture.")
            return None

        frame = resize_frame(frame)
        elapsed = time.time() - start_time
        remaining = countdown_seconds - int(elapsed)

        if remaining <= 0:
            break

        display = frame.copy()
        text = f"Capturing background in {remaining}..."
        cv2.putText(display, text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(display, "Step out of the frame!", (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow("Invisibility Cloak", display)

        # Allow quitting even during the countdown
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return None

    # Average several frames together to reduce sensor noise in the background.
    frames_to_average = []
    for _ in range(30):
        ret, frame = cap.read()
        if ret:
            frames_to_average.append(resize_frame(frame).astype(np.float32))

    if not frames_to_average:
        print("ERROR: Failed to capture background frames.")
        return None

    background = np.mean(frames_to_average, axis=0).astype(np.uint8)
    print("Background captured!")
    return background


def create_cloak_mask(hsv_frame):
    """
    Threshold an HSV frame to produce a binary mask isolating the cloak color.

    Uses cv2.inRange() to find pixels within the configured HSV bounds.
    Red is handled specially since it wraps around both ends of the hue
    wheel (0 and 180) — we combine two ranges with a bitwise OR.

    Returns a single-channel mask (0 or 255 per pixel).
    """
    mask1 = cv2.inRange(hsv_frame, LOWER_COLOR, UPPER_COLOR)

    if SINGLE_RANGE_COLOR:
        return mask1

    mask2 = cv2.inRange(hsv_frame, LOWER_COLOR2, UPPER_COLOR2)
    return cv2.bitwise_or(mask1, mask2)


def remove_noise(mask):
    """
    Clean up a raw color mask using morphological operations.

    - Opening (erosion then dilation) removes small speckle noise outside
      the cloak region.
    - Dilation regrows the cloak region back toward its true size and
      fills small holes left inside it.

    Optionally applies a Gaussian blur to soften the mask edges, then
    re-thresholds to keep the mask usable for both binary and alpha
    blending modes.
    """
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)

    # Opening: erosion followed by dilation — strips out small noisy blobs.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # Dilation: grows the remaining mask back out and closes small gaps.
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

    # Closing: fills small holes inside the cloak region.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    if BLUR_MASK:
        # Blurring softens hard edges; this matters most when alpha
        # blending is enabled, since the blurred gradient becomes the
        # blend weight rather than a hard 0/255 cutoff.
        ksize = BLUR_KERNEL_SIZE if BLUR_KERNEL_SIZE % 2 == 1 else BLUR_KERNEL_SIZE + 1
        mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)

    return mask


def apply_invisibility_effect(frame, background, mask):
    """
    Composite the live frame and the background using the cloak mask.

    If USE_ALPHA_BLEND is True, the mask (which may contain soft/blurred
    edge values from remove_noise()) is treated as a per-pixel blend
    weight between 0 and 1, producing smooth, natural-looking edges.

    Otherwise, a hard binary mask is used: cloak pixels come entirely
    from the background, everything else comes entirely from the live
    frame.

    Returns the composited BGR frame.
    """
    if USE_ALPHA_BLEND:
        # Normalize mask to a 0.0-1.0 alpha and expand to 3 channels
        alpha = mask.astype(np.float32) / 255.0
        alpha = cv2.merge([alpha, alpha, alpha])

        frame_f = frame.astype(np.float32)
        background_f = background.astype(np.float32)

        # Where alpha is 1 -> background shows through (cloak).
        # Where alpha is 0 -> live frame shows (everything else).
        result = frame_f * (1 - alpha) + background_f * alpha
        return result.astype(np.uint8)

    # --- Hard binary masking path ---
    # Re-threshold in case the mask was blurred, so we get a clean 0/255 split.
    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    inverse_mask = cv2.bitwise_not(binary_mask)

    # Keep background only where the cloak mask is white.
    cloak_area = cv2.bitwise_and(background, background, mask=binary_mask)
    # Keep the live frame everywhere else.
    visible_area = cv2.bitwise_and(frame, frame, mask=inverse_mask)

    return cv2.add(cloak_area, visible_area)


def draw_instructions(frame):
    """Overlay the on-screen control instructions onto a frame."""
    cv2.putText(frame, "[B] Recapture background   [Q] Quit", (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "[B] Recapture background   [Q] Quit", (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def main():
    """
    Program entry point: sets up the webcam, captures an initial
    background, then runs the real-time invisibility loop until the
    user quits.
    """
    cap = open_webcam()

    background = capture_background(cap)
    if background is None:
        print("Could not capture an initial background. Exiting.")
        cap.release()
        cv2.destroyAllWindows()
        sys.exit(1)

    print("Invisibility effect running. Press B to recapture background, Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("WARNING: Failed to read frame from webcam. Stopping.")
            break

        frame = resize_frame(frame)

        # Safety net: if background is somehow missing, just show the raw feed
        # instead of crashing.
        if background is None:
            display = frame.copy()
            cv2.putText(display, "No background captured — press B", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            display = draw_instructions(display)
            cv2.imshow("Invisibility Cloak", display)
        else:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            raw_mask = create_cloak_mask(hsv)
            clean_mask = remove_noise(raw_mask)
            result = apply_invisibility_effect(frame, background, clean_mask)
            result = draw_instructions(result)

            if DEBUG:
                cv2.imshow("1 - Original", frame)
                cv2.imshow("2 - HSV Mask", clean_mask)
                cv2.imshow("3 - Invisibility Result", result)
            else:
                cv2.imshow("Invisibility Cloak", result)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Quitting...")
            break
        elif key == ord('b'):
            print("Recapturing background — step out of frame.")
            new_background = capture_background(cap)
            if new_background is not None:
                background = new_background
            else:
                print("Background recapture failed — keeping previous background.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
