#!/usr/bin/env python3
"""Measure a box with ONE camera and with TWO cameras (stereo) - one command, guided steps.

    python measure.py                                   # just measure
    python measure.py --length 200 --width 120 --height 80   # + show the error vs your ruler (mm)

Left camera = /dev/video5, right camera = /dev/video3 (change with --left/--right).
The window tells you what to do:
  Step 1  CALIBRATE  Move the checkerboard around in view of both cameras. Pause briefly at
                     each pose; pairs are captured automatically (15 needed). Done once;
                     saved to calibration.npz and reused next time (--recalibrate to redo).
  Step 2  TABLE      Lay the board flat on the table in the LEFT view and hold it still.
                     The table plane is locked automatically, then remove the board.
  Step 3  MEASURE    Put the box on the table inside the green zones. Press SPACE, then drag
                     from the ORIGIN corner to the end of each edge (length, width, height),
                     first in the LEFT image, then the same drag in the RIGHT image.
                     Results for 1 camera and 2 cameras appear at once (with errors if you
                     gave the true size). Q = quit and print a summary.
One camera has no depth: it can only measure length and width of things lying on the table
plane. Two cameras also give height and do not need the plane.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import time

import cv2
import numpy as np

import main as cam

PATTERN = (9, 6)
EDGES = ("Length", "Width", "Height")
COLORS = ((0, 255, 255), (255, 255, 0), (255, 0, 255))
NEEDED = 15


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--length", type=float, help="true box length in mm (optional, shows errors)")
    p.add_argument("--width", type=float, help="true box width in mm")
    p.add_argument("--height", type=float, help="true box height in mm")
    p.add_argument("--left", default="/dev/video5")
    p.add_argument("--right", default="/dev/video3")
    p.add_argument("--backend", default="auto", choices=("auto", "v4l2", "msmf"))
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--fourcc", default="MJPG")
    p.add_argument("--focus", type=int, default=300, help="fixed focus 0-1023 (autofocus OFF); F/G keys adjust")
    p.add_argument("--exposure", type=int, default=None)
    p.add_argument("--square", type=float, default=25.0, help="checkerboard square size in mm")
    p.add_argument("--cal", default="calibration.npz")
    p.add_argument("--recalibrate", action="store_true")
    a = p.parse_args()
    a.size = (1280, 720)
    return a


# ------------------------------------------------------------------ vision helpers
def board_points(square):
    o = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    o[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * square
    return o


def find_accurate(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCornersSB(g, PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    return c.astype(np.float32) if ok else None


def find_fast(frame, scale=0.5):
    g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, c = cv2.findChessboardCornersSB(g, PATTERN, 0)
    return c.astype(np.float32) / scale if ok else None


def sharpness(frame):
    h, w = frame.shape[:2]
    g = cv2.cvtColor(frame[h // 4:3 * h // 4, w // 4:3 * w // 4], cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(g, cv2.CV_64F).var()


def calibrate(pairs, size, square):
    obj = board_points(square)
    lp, rp = [p[0] for p in pairs], [p[1] for p in pairs]
    objs = [obj] * len(pairs)
    _, K1, D1, _, _ = cv2.calibrateCamera(objs, lp, size, None, None)
    _, K2, D2, _, _ = cv2.calibrateCamera(objs, rp, size, None, None)
    rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        objs, lp, rp, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC, criteria=cam.CRITERIA)
    return dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, rms=np.array(rms), size=np.array(size))


def triangulate(m, pl, pr):
    """Left/right pixel points (N,2) -> 3D points (N,3) in mm."""
    a = cv2.undistortPoints(np.asarray(pl, np.float64).reshape(-1, 1, 2), m["K1"], m["D1"]).reshape(-1, 2).T
    b = cv2.undistortPoints(np.asarray(pr, np.float64).reshape(-1, 1, 2), m["K2"], m["D2"]).reshape(-1, 2).T
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([m["R"], m["T"].reshape(3, 1)])
    X = cv2.triangulatePoints(P1, P2, a, b)
    return (X[:3] / X[3]).T


def table_plane(corners, m, square):
    ok, rvec, tvec = cv2.solvePnP(board_points(square), corners, m["K1"], m["D1"])
    if not ok:
        return None
    return cv2.Rodrigues(rvec)[0][:, 2].copy(), tvec.ravel().copy()


def to_plane(px, m, plane):
    """One-camera method: intersect viewing rays of left-image pixels with the table plane."""
    n, p0 = plane
    xy = cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), m["K1"], m["D1"]).reshape(-1, 2)
    rays = np.hstack([xy, np.ones((len(xy), 1))])
    return rays * ((n @ p0) / (rays @ n))[:, None]


# ------------------------------------------------------------------ drawing / UI
def put(img, s, y, color=(0, 255, 0), scale=0.6):
    cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def get_drags(left, right):
    """6 drags (L,R per edge) as full-res ((x0,y0),(x1,y1)); None if cancelled."""
    half, r, zoom = 0.5, 24, 5
    h, w = left.shape[:2]
    ow = int(w * half)
    base = cv2.resize(np.hstack([left, right]), None, fx=half, fy=half)
    imgs = (left, right)
    drags, st = [], {"s": None, "n": (0, 0)}
    side = lambda: len(drags) % 2

    def full(x, y):
        x = min(max(x - side() * ow, 0), ow - 1)
        return x / half, min(max(y, 0), int(h * half) - 1) / half

    def on_mouse(ev, x, y, *_):
        if len(drags) >= 6:
            return
        in_side = (x >= ow) == bool(side())
        if ev == cv2.EVENT_LBUTTONDOWN and in_side:
            st["s"] = full(x, y)
        if st["s"] is not None or in_side:
            st["n"] = full(x, y)
        if ev == cv2.EVENT_LBUTTONUP and st["s"] is not None:
            a, b = st["s"], full(x, y)
            st["s"] = None
            if np.hypot(b[0] - a[0], b[1] - a[1]) > 4:
                drags.append((a, b))

    disp = lambda p, s: (int(p[0] * half) + s * ow, int(p[1] * half))
    win = "Drag edges"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        img = base.copy()
        for i, (a, b) in enumerate(drags):
            cv2.arrowedLine(img, disp(a, i % 2), disp(b, i % 2), COLORS[i // 2], 2, tipLength=0.05)
            cv2.circle(img, disp(a, i % 2), 5, (0, 0, 255), -1)
        if st["s"] is not None and len(drags) < 6:
            cv2.line(img, disp(st["s"], side()), disp(st["n"], side()), COLORS[len(drags) // 2], 1)
        if len(drags) == 6:
            break
        k = len(drags) // 2
        put(img, f"{EDGES[k]}: drag from the ORIGIN corner to the end of this edge in the "
                 f"{'LEFT' if side() == 0 else 'RIGHT'} image", 25)
        put(img, "U = undo, ESC = cancel", 50)
        cx, cy = (int(v) for v in st["n"])
        crop = cv2.copyMakeBorder(imgs[side()], r, r, r, r, cv2.BORDER_CONSTANT)[cy:cy + 2 * r, cx:cx + 2 * r]
        crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        m = crop.shape[0]
        cv2.line(crop, (m // 2, 0), (m // 2, m), (0, 0, 255), 1)
        cv2.line(crop, (0, m // 2), (m, m // 2), (0, 0, 255), 1)
        img[img.shape[0] - m - 5:img.shape[0] - 5, img.shape[1] - m - 5:img.shape[1] - 5] = crop
        cv2.imshow(win, img)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyWindow(win)
            return None
        if key in (ord("u"), ord("U")) and drags:
            drags.pop()
    cv2.destroyWindow(win)
    return drags


# ------------------------------------------------------------------ main
def main():
    args = parse_args()
    truth = {k: v for k, v in zip(EDGES, (args.length, args.width, args.height)) if v}
    api, sources = cam.camera_sources(args)
    model = None
    if Path(args.cal).exists() and not args.recalibrate:
        d = np.load(args.cal)
        model = {k: d[k] for k in d.files}
        print(f"Loaded {args.cal} (stereo RMS {float(model['rms']):.2f} px). Use --recalibrate to redo.")
    pairs, plane, still_since = [], None, None
    lc = rc = prev = None
    still, last_pts, last_t, focus, sharp = False, None, 0.0, args.focus, (0, 0)
    lines, rows, n_frames, trial = [], [], 0, 0
    msg = ""

    with ExitStack() as stack:
        cams = [cam.open_camera(stack, s, api, args.size, args) for s in sources]
        for _ in range(10):
            left, right = cam.read_pair(cams)
        size = left.shape[1::-1]
        if model is not None and tuple(model["size"]) != tuple(size):
            print("Saved calibration has a different image size; recalibrating.")
            model = None

        while True:
            left, right = cam.read_pair(cams, size)
            n_frames += 1
            fresh = n_frames % 3 == 0
            if fresh and (model is None or plane is None):
                prev = lc
                lc, rc = find_fast(left), find_fast(right)
                if model is None:
                    still = (lc is not None and rc is not None and prev is not None
                             and np.abs(lc - prev).mean() < 1.5)
                    sharp = (sharpness(left), sharpness(right))
                else:   # plane step: only the left camera needs the board
                    still = lc is not None and prev is not None and np.abs(lc - prev).mean() < 1.0
            phase = 1 if model is None else (2 if plane is None else 3)

            halves = []
            for img, c in ((left, lc), (right, rc if phase == 1 else None)):
                half_img = cv2.resize(img, None, fx=0.5, fy=0.5)
                if phase < 3 and c is not None:
                    cv2.drawChessboardCorners(half_img, PATTERN, c * 0.5, True)
                halves.append(half_img)
            view = np.hstack(halves)
            h, w = view.shape[:2]

            if phase == 1:
                put(view, f"STEP 1/3  CALIBRATE: move the board around in BOTH views (tilt, near/far, corners). "
                          f"Pause briefly each time.  {len(pairs)}/{NEEDED}", 25, (0, 255, 255))
                put(view, "HOLD STILL" if lc is not None and rc is not None and not still else
                    ("capturing..." if still else "board must be visible in both cameras"), 52,
                    (0, 165, 255) if not still else (0, 255, 0))
                put(view, f"focus {focus} (F/G = -/+, change only BEFORE capturing)  sharpness L {sharp[0]:.0f} R {sharp[1]:.0f}",
                    h - 12, (255, 255, 255), 0.5)
                cv2.rectangle(view, (10, 62), (10 + int(300 * len(pairs) / NEEDED), 72), (0, 255, 0), -1)
                if still and time.time() - last_t > 1.0 and (last_pts is None or np.abs(lc - last_pts).mean() > 25):
                    fl, fr = find_accurate(left), find_accurate(right)
                    if fl is not None and fr is not None:
                        pairs.append((fl, fr))
                        last_pts, last_t = lc, time.time()
                        print(f"pair {len(pairs)}/{NEEDED}")
                if len(pairs) >= NEEDED:
                    put(view, "Calibrating...", 100, (0, 255, 255))
                    cv2.imshow("Measure", view)
                    cv2.waitKey(1)
                    model = calibrate(pairs, size, args.square)
                    np.savez(args.cal, **model)
                    rms = float(model["rms"])
                    msg = (f"Calibration done: stereo RMS {rms:.2f} px, baseline {np.linalg.norm(model['T']):.0f} mm"
                           + ("  (HIGH - check focus/hold still, press R to redo)" if rms > 1.0 else "  (good)"))
                    print(msg)
                    pairs.clear()
            elif phase == 2:
                put(view, "STEP 2/3  TABLE: lay the board FLAT on the table in the LEFT view and hold it still.", 25, (0, 255, 255))
                put(view, "It locks automatically, then remove the board.", 50, (0, 255, 255))
                if msg:
                    put(view, msg, h - 12, (255, 255, 0), 0.5)
                if still and lc is not None:
                    still_since = still_since or time.time()
                    if time.time() - still_since > 1.0:
                        fl = find_accurate(left)
                        plane = table_plane(fl, model, args.square) if fl is not None else None
                        print("Table plane locked.")
                else:
                    still_since = None
            else:
                for off in (0, w // 2):
                    cv2.rectangle(view, (off + int(w // 2 * .2), int(h * .25)), (off + int(w // 2 * .8), int(h * .92)),
                                  (0, 255, 0), 2)
                put(view, "STEP 3/3  MEASURE: box ON THE TABLE inside the green boxes, origin corner toward the cameras,", 25)
                put(view, "all 3 edges visible in both views.  SPACE = measure   R = recalibrate   T = re-lock table   Q = quit", 50)
                for i, s in enumerate(lines):
                    put(view, s, h - 12 - 24 * (len(lines) - 1 - i), (255, 255, 0))
            cv2.imshow("Measure", view)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("f"), ord("g")) and phase == 1:
                focus = min(max(focus + (20 if key == ord("g") else -20), 0), 1023)
                for s in sources:
                    cam.set_focus(s, focus)
                pairs.clear()
                print(f"focus {focus} (captured pairs discarded)")
            elif key == ord("r"):
                model, plane, lines = None, None, []
                pairs.clear()
            elif key == ord("t") and model is not None:
                plane, still_since = None, None
            elif key == ord(" ") and phase == 3:
                drags = get_drags(left, right)
                if drags is None:
                    continue
                d = np.array(drags)
                est = {"2 cams": {}, "1 cam": {}}
                for k, name in enumerate(EDGES):
                    X = triangulate(model, d[2 * k + 0], d[2 * k + 1])
                    est["2 cams"][name] = float(np.linalg.norm(X[1] - X[0]))
                    if name != "Height":
                        Y = to_plane(d[2 * k], model, plane)  # left-image drag only
                        est["1 cam"][name] = float(np.linalg.norm(Y[1] - Y[0]))
                trial += 1
                lines = [f"Result {trial}:"]
                for name in EDGES:
                    parts = []
                    for method in ("1 cam", "2 cams"):
                        if name not in est[method]:
                            parts.append(f"{method}: n/a (needs 2 cameras)")
                            continue
                        v = est[method][name]
                        t = f"{method}: {v:.1f} mm"
                        if name in truth:
                            e = v - truth[name]
                            t += f" ({e:+.1f}, {100 * e / truth[name]:+.1f}%)"
                            rows.append((name, method, e))
                        parts.append(t)
                    lines.append(f"  {name}" + (f" (true {truth[name]:.0f})" if name in truth else "") + ":  " + "   ".join(parts))
                print("\n".join(lines))
            elif key in (ord("q"), 27):
                break
    cv2.destroyAllWindows()

    if rows:
        print("\n=== Summary: mean absolute error in mm (error = measured - true) ===")
        for name in EDGES:
            for method in ("1 cam", "2 cams"):
                e = np.array([r[2] for r in rows if r[0] == name and r[1] == method])
                if len(e):
                    print(f"{name:<7} {method:<6} n={len(e):<2} mean|err| {np.abs(e).mean():5.2f} mm   "
                          f"bias {e.mean():+5.2f}   spread {e.std():4.2f}   ({100 * np.abs(e).mean() / truth[name]:.2f}%)")


if __name__ == "__main__":
    main()
