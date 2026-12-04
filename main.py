import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


WINDOW = "Stereo camera"
POINT_NAMES = ("Origin", "Length", "Width", "Height")
POINT_MARKERS = ("O", "L", "W", "H")
CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 80, 1e-7)
MODEL_KEYS = ("image_size", "K1", "D1", "K2", "D2", "R", "T")


def camera_sources(args):
    backend = args.backend
    if backend == "auto":
        backend = {"win32": "msmf", "linux": "v4l2"}.get(sys.platform)
    if backend == "msmf" and sys.platform == "win32":
        left = args.left if args.left is not None else "0"
        right = args.right if args.right is not None else "1"
        if not left.isdecimal() or not right.isdecimal():
            raise ValueError("MSMF takes camera indices such as --left 0 --right 1.")
        sources = int(left), int(right)
        api = cv2.CAP_MSMF
    elif backend == "v4l2" and sys.platform == "linux":
        def node(value):
            return f"/dev/video{value}" if value.isdecimal() else value

        sources = node(args.left or "/dev/video5"), node(args.right or "/dev/video3")
        if Path(sources[0]).resolve() == Path(sources[1]).resolve():
            raise ValueError("Choose two distinct V4L2 video nodes.")
        api = cv2.CAP_V4L2
    else:
        raise ValueError("Use V4L2 on Linux or MSMF on Windows.")
    if sources[0] == sources[1]:
        raise ValueError("Choose two distinct cameras.")
    return api, sources


def open_camera(stack, source, api, size, args):
    camera = cv2.VideoCapture(source, api)
    stack.callback(camera.release)
    if not camera.isOpened():
        hint = "Check 'v4l2-ctl --list-devices' and use a video capture node."
        if api == cv2.CAP_MSMF:
            hint = "Check the camera index and Windows camera permissions."
        raise RuntimeError(f"Could not open camera {source}. {hint}")
    
    if args.fourcc:
        if not camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc)):
            print(f"Camera {source} did not accept {args.fourcc}.", file=sys.stderr)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    if not camera.set(cv2.CAP_PROP_FPS, args.fps):
        print(f"Camera {source} did not accept {args.fps:g} FPS.", file=sys.stderr)
    apply_controls(source, api, args)
    print(f"{source} via {camera.getBackendName()}")
    return camera


def v4l2_set(source, controls):
    """Set V4L2 controls (ordered dict name -> value) with v4l2-ctl. Linux only."""
    if sys.platform != "linux" or not isinstance(source, str) or not controls:
        return False
    arg = ",".join(f"{k}={v}" for k, v in controls.items())
    try:
        r = subprocess.run(["v4l2-ctl", "-d", source, f"--set-ctrl={arg}"],
                           capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        print("v4l2-ctl not available; focus/exposure not locked.", file=sys.stderr)
        return False
    if r.returncode:
        print(f"v4l2-ctl failed on {source}: {r.stderr.strip()}", file=sys.stderr)
    return r.returncode == 0


def set_focus(source, value):
    """Turn autofocus off and set a fixed focus (0-1023). Autofocus changes the focal
    length between frames and ruins calibration, so always lock it."""
    return v4l2_set(source, {"focus_automatic_continuous": 0, "focus_absolute": int(value)})


def apply_controls(source, api, args):
    if api != cv2.CAP_V4L2:
        return
    focus, exposure = getattr(args, "focus", None), getattr(args, "exposure", None)
    if focus is not None and set_focus(source, focus):
        print(f"{source}: focus locked at {focus}")
    if exposure is not None:
        v4l2_set(source, {"auto_exposure": 1, "exposure_time_absolute": int(exposure)})
        print(f"{source}: manual exposure {exposure}")


def read_pair(cameras, expected_size=None):
    left, right = cameras
    for _ in range(3):
        
        left_grabbed = left.grab()
        right_grabbed = right.grab()
        if not (left_grabbed and right_grabbed):
            continue
        left_ok, left_frame = left.retrieve()
        right_ok, right_frame = right.retrieve()
        if left_ok and right_ok and left_frame is not None and right_frame is not None:
            if left_frame.shape[:2] != right_frame.shape[:2]:
                raise RuntimeError("The cameras returned different frame sizes.")
            if expected_size is not None and left_frame.shape[1::-1] != expected_size:
                raise RuntimeError("The camera frame size changed during capture.")
            return left_frame, right_frame
    raise RuntimeError("Could not read both cameras. Check the devices, format and USB bandwidth.")

