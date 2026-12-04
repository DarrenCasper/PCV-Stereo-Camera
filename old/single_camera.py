#!/usr/bin/env python3
"""Single-camera calibration + plane measurement, and a mono-vs-stereo accuracy test.

  python single_camera.py calibrate            # from captures/left_*.png (same images as stereo)
  python single_camera.py measure              # live left camera, measure on a flat surface
  python single_camera.py compare              # live: mono vs stereo error on the checkerboard

How one camera measures: a single image has no depth, so lengths are only valid for
points lying ON A KNOWN PLANE. Lay the checkerboard flat on the table, press P to lock the
table plane, take the board away, put the object on the table, press M and drag along its
bottom edges. Height cannot be measured with one camera (that needs stereo).

`compare` shows the fairest-possible test: for every pair of board corners it computes the
distance with (a) the left camera alone via ray/plane intersection and (b) stereo
triangulation, and reports the error against the true distance printed on the board.
Caveat: the mono plane comes from the board itself, which flatters mono; stereo needs no
such help. Run `calibrate.py` first (stereo model), then `single_camera.py calibrate`.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import time

import cv2
import numpy as np

import calibrate as cal
import main as cam


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("mode", choices=("calibrate", "measure", "compare"))
    p.add_argument("--left", default="/dev/video5", help="camera used for single-camera mode")
    p.add_argument("--right", default="/dev/video3")
    p.add_argument("--backend", default="auto", choices=("auto", "v4l2", "msmf"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--fourcc", default="MJPG")
    p.add_argument("--focus", type=int, default=300, help="fixed focus; must match the value used for calibration")
    p.add_argument("--exposure", type=int, default=None)
    p.add_argument("--still-px", type=float, default=1.5)
    p.add_argument("--cols", type=int, default=9)
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--square", type=float, default=25.0)
    p.add_argument("--from-dir", default="captures")
    p.add_argument("--side", default="left", choices=("left", "right"), help="which saved images to use")
    p.add_argument("--mono", default="mono_calibration.npz")
    p.add_argument("--stereo", default="stereo_calibration.npz")
    return p.parse_args()


def board_points(pattern, square):
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    return obj


# ---------------------------------------------------------------- calibration
def calibrate_mono(args, pattern):
    obj = board_points(pattern, args.square)
    pts, size = [], None
    files = sorted(Path(args.from_dir).glob(f"{args.side}_*.png"))
    if not files:
        raise SystemExit(f"No {args.side}_*.png in {args.from_dir}/. Capture pairs with calibrate.py first.")
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        size = img.shape[1::-1]
        c = cal.find_corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), pattern)
        print(f"{f.name}: {'ok' if c is not None else 'board not found'}")
        if c is not None:
            pts.append(c)
    if len(pts) < 5:
        raise SystemExit(f"Only {len(pts)} usable images; need at least 5.")
    rms, K, D, _, _ = cv2.calibrateCamera([obj] * len(pts), pts, size, None, None)
    print(f"Mono RMS reprojection error: {rms:.3f} px ({len(pts)} images)")
    np.savez(args.mono, image_size=np.array(size), K=K, D=D, rms=rms)
    print(f"Saved {args.mono}")


# ---------------------------------------------------------------- geometry
def plane_from_board(corners, obj, K, D):
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return R[:, 2].copy(), tvec.ravel().copy()  # plane normal and a point on it (camera frame)


def pixels_to_plane(px, K, D, plane):
    """Intersect the viewing rays of pixels (N,2) with the plane -> 3D points (N,3) in mm."""
    n, p0 = plane
    xy = cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    rays = np.hstack([xy, np.ones((len(xy), 1))])
    s = (n @ p0) / (rays @ n)
    return rays * s[:, None]


# ---------------------------------------------------------------- drag UI
def collect_drags(img, labels, title):
    """Return [(start, end)] in full-res pixels, one drag per label."""
    h, w = img.shape[:2]
    scale = min(1.0, 1400 / w)
    base = cv2.resize(img, None, fx=scale, fy=scale)
    drags, state = [], {"s": None, "n": None}
    colors = ((0, 255, 255), (255, 255, 0), (255, 0, 255))

    def on_mouse(ev, x, y, *_):
        if len(drags) >= len(labels):
            return
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["s"] = (x, y)
        state["n"] = (x, y)
        if ev == cv2.EVENT_LBUTTONUP and state["s"] is not None:
            a, b = state["s"], (x, y)
            state["s"] = None
            if np.hypot(b[0] - a[0], b[1] - a[1]) > 3:
                drags.append((a, b))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    while True:
        view = base.copy()
        for i, (a, b) in enumerate(drags):
            cv2.arrowedLine(view, a, b, colors[i % 3], 2, tipLength=0.04)
        if state["s"] is not None and state["n"] is not None:
            cv2.line(view, state["s"], state["n"], colors[len(drags) % 3], 1)
        msg = (f"Drag along: {labels[len(drags)]}  (U = undo, ESC = cancel)"
               if len(drags) < len(labels) else "Done")
        cv2.putText(view, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.imshow(title, view)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyWindow(title)
            return None
        if key in (ord("u"), ord("U")) and drags:
            drags.pop()
        if len(drags) == len(labels):
            cv2.waitKey(150)
            cv2.destroyWindow(title)
            return [((a[0] / scale, a[1] / scale), (b[0] / scale, b[1] / scale)) for a, b in drags]


# ---------------------------------------------------------------- camera helpers
def open_cameras(stack, args, count):
    ns = argparse.Namespace(**vars(args))
    if count == 1:
        ns.right = "/dev/video99" if sys.platform == "linux" else "99"  # placeholder, never opened
        if ns.right == ns.left:
            ns.right = "/dev/video98"
    api, sources = cam.camera_sources(ns)
    cams = [cam.open_camera(stack, s, api, (args.width, args.height), args) for s in sources[:count]]
    return cams


def grab(cams, size=None):
    if len(cams) == 2:
        return cam.read_pair(cams, size)
    for _ in range(3):
        ok, f = cams[0].read()
        if ok and f is not None:
            return f, None
    raise RuntimeError("Could not read the camera.")


# ---------------------------------------------------------------- measure (mono)
def run_measure(args, pattern):
    mono = np.load(args.mono)
    K, D = mono["K"], mono["D"]
    obj = board_points(pattern, args.square)
    plane = None
    print("Lay the board flat on the table, press P to lock the plane, remove it, then press M.")
    with ExitStack() as stack:
        cams = open_cameras(stack, args, 1)
        for _ in range(10):
            frame, _ = grab(cams)
        while True:
            frame, _ = grab(cams)
            c = cal.detect_fast(frame, pattern)
            view = cv2.resize(frame, None, fx=0.7, fy=0.7)
            if c is not None:
                cv2.drawChessboardCorners(view, pattern, c * 0.7, True)
            txt = f"plane {'LOCKED' if plane else 'not set'} | P = lock plane (board visible), M = measure, Q = quit"
            cv2.putText(view, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Single camera", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("p"):
                fc = cal.find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), pattern)
                if fc is None:
                    print("Board not found.")
                else:
                    plane = plane_from_board(fc, obj, K, D)
                    print("Plane locked. Do not move the camera or the table now.")
            elif key == ord("m"):
                if plane is None:
                    print("Lock the plane first (P).")
                    continue
                drags = collect_drags(frame, ("LENGTH edge", "WIDTH edge"), "Measure (one camera)")
                if drags:
                    res = {}
                    for name, (a, b) in zip(("Length", "Width"), drags):
                        X = pixels_to_plane([a, b], K, D, plane)
                        res[name] = float(np.linalg.norm(X[1] - X[0]))
                    print("  ".join(f"{k}: {v:.1f} mm" for k, v in res.items()))
            elif key in (ord("q"), 27):
                break
    cv2.destroyAllWindows()


# ---------------------------------------------------------------- compare (mono vs stereo)
def corner_pair_errors(P, truth_pts):
    """Errors of all corner-to-corner distances: measured P (N,3) vs truth (N,3)."""
    iu = np.triu_indices(len(P), 1)
    dm = np.linalg.norm(P[:, None] - P[None], axis=2)[iu]
    dt = np.linalg.norm(truth_pts[:, None] - truth_pts[None], axis=2)[iu]
    return dm - dt, dt


def summarize(name, errs, dists):
    e, d = np.concatenate(errs), np.concatenate(dists)
    long = d >= 100
    return (f"{name:<7} mean|err| {np.abs(e).mean():.3f} mm   RMS {np.sqrt((e ** 2).mean()):.3f} mm   "
            f"bias {e.mean():+.3f} mm   err on >=100mm: {100 * np.abs(e[long] / d[long]).mean():.2f}%")


def run_compare(args, pattern):
    mono, st = np.load(args.mono), cal.load_model(args.stereo)
    K, D = mono["K"], mono["D"]
    obj = board_points(pattern, args.square)
    store = {"mono": ([], []), "stereo": ([], [])}
    print("Hold the board in view of BOTH cameras. SPACE = record a sample, Q = quit and print summary.")
    with ExitStack() as stack:
        cams = open_cameras(stack, args, 2)
        for _ in range(10):
            left, right = grab(cams)
        size = left.shape[1::-1]
        n, frame_no, prev, still, live_err, lc, rc = 0, 0, None, False, None, None, None
        while True:
            left, right = grab(cams, size)
            frame_no += 1
            if frame_no % 3 == 0:
                lc, rc = cal.detect_fast(left, pattern), cal.detect_fast(right, pattern)
                both = lc is not None and rc is not None
                still = both and prev is not None and np.abs(lc - prev).mean() < args.still_px
                prev = lc
                live_err = None
                if both:  # instant error readout for the current frame
                    pl = plane_from_board(lc, obj, K, D)
                    if pl is not None:
                        em, _ = corner_pair_errors(pixels_to_plane(lc, K, D, pl), obj.astype(np.float64))
                        es, _ = corner_pair_errors(cal.triangulate(st, lc, rc), obj.astype(np.float64))
                        live_err = (np.abs(em).mean(), np.abs(es).mean())
            both = lc is not None and rc is not None
            view = np.hstack([cv2.resize(left, None, fx=0.5, fy=0.5), cv2.resize(right, None, fx=0.5, fy=0.5)])
            if still:
                msg, col = "READY - press SPACE to record", (0, 255, 0)
            elif both:
                msg, col = "HOLD THE BOARD STILL", (0, 165, 255)
            else:
                msg, col = "board not in both cameras", (0, 0, 255)
            cv2.putText(view, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            cv2.putText(view, f"samples: {n}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if live_err and both:
                cv2.putText(view, f"live error  mono {live_err[0]:.2f} mm   stereo {live_err[1]:.2f} mm",
                            (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("Compare", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and not still:
                print("Hold the board still (and in view of both cameras) first.")
            elif key == ord(" ") and both:
                fl, fr = cal.detect_pair(left, right, pattern)
                if fl is None or fr is None:
                    continue
                plane = plane_from_board(fl, obj, K, D)
                if plane is None:
                    continue
                Pm = pixels_to_plane(fl, K, D, plane)
                Ps = cal.triangulate(st, fl, fr)
                for key_, P in (("mono", Pm), ("stereo", Ps)):
                    e, d = corner_pair_errors(P, obj.astype(np.float64))
                    store[key_][0].append(e)
                    store[key_][1].append(d)
                n += 1
                print(f"sample {n}: " + summarize("mono", store["mono"][0][-1:], store["mono"][1][-1:]).split("   bias")[0]
                      + " | " + summarize("stereo", store["stereo"][0][-1:], store["stereo"][1][-1:]).split("   bias")[0])
            elif key in (ord("q"), 27):
                break
    cv2.destroyAllWindows()
    if n:
        print(f"\n=== Summary over {n} samples, true distances from the board ({args.square:g} mm squares) ===")
        print(summarize("mono", *store["mono"]))
        print(summarize("stereo", *store["stereo"]))
    else:
        print("No samples recorded.")


def main():
    args = parse_args()
    pattern = (args.cols, args.rows)
    {"calibrate": calibrate_mono, "measure": run_measure, "compare": run_compare}[args.mode](args, pattern)


if __name__ == "__main__":
    main()
