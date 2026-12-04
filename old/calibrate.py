import argparse
from contextlib import ExitStack
from pathlib import Path
import time

import cv2
import numpy as np

import main as cam


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--backend", default="auto", choices=("auto", "v4l2", "msmf"))
    p.add_argument("--left", default="/dev/video5")
    p.add_argument("--right", default="/dev/video3")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--fourcc", default="MJPG")
    p.add_argument("--cols", type=int, default=9, help="inner corners along the long side")
    p.add_argument("--rows", type=int, default=6, help="inner corners along the short side")
    p.add_argument("--square", type=float, default=25.0, help="square size in mm")
    p.add_argument("--min-pairs", type=int, default=15)
    p.add_argument("--out-dir", default="captures")
    p.add_argument("--from-dir", help="calibrate from left_*.png/right_*.png in this folder")
    p.add_argument("--output", default="stereo_calibration.npz")
    p.add_argument("--measure", action="store_true", help="skip calibration; load --output and measure")
    p.add_argument("--detect-every", type=int, default=3, help="run corner detection every N frames")
    p.add_argument("--focus", type=int, default=300, help="fixed focus 0-1023 (autofocus is turned OFF); tune with F/G keys")
    p.add_argument("--exposure", type=int, default=None, help="manual exposure (units of 0.1 ms); omit for auto")
    p.add_argument("--still-px", type=float, default=1.5, help="max board motion (px) allowed to save a pair")
    return p.parse_args()


def find_corners(gray, pattern):
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags)
    if not ok:
        return None
    return corners.astype(np.float32)


def calibrate(pairs, size, pattern, square, output):
    """pairs: list of (left_corners, right_corners)."""
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    obj = [objp] * len(pairs)
    lp = [p[0] for p in pairs]
    rp = [p[1] for p in pairs]

    rms1, K1, D1, _, _ = cv2.calibrateCamera(obj, lp, size, None, None)
    rms2, K2, D2, _, _ = cv2.calibrateCamera(obj, rp, size, None, None)
    print(f"Mono RMS  left: {rms1:.3f} px   right: {rms2:.3f} px")

    rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj, lp, rp, K1, D1, K2, D2, size,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=cam.CRITERIA)
    print(f"Stereo RMS: {rms:.3f} px (good < ~0.5, acceptable < ~1.0)")
    print(f"Baseline: {np.linalg.norm(T):.1f} mm   T = {T.ravel().round(1)}")
    if rms > 1.0:
        print("WARNING: high error. Use sharper images, a flat board and more varied poses.")

    model = dict(image_size=np.array(size), K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F, rms=rms)
    assert all(k in model for k in cam.MODEL_KEYS)
    np.savez(output, **model)
    print(f"Saved {output}")
    return model


def detect_pair(left, right, pattern):
    lg = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    rg = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    return find_corners(lg, pattern), find_corners(rg, pattern)


def detect_fast(frame, pattern, scale=0.5):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, corners = cv2.findChessboardCornersSB(small, pattern, 0)
    return corners.astype(np.float32) / scale if ok else None


def load_model(path):
    data = np.load(path)
    return {k: data[k] for k in data.files}


def triangulate(model, pt_left, pt_right):
    K1, D1, K2, D2 = (model[k] for k in ("K1", "D1", "K2", "D2"))
    R, T = model["R"], model["T"].reshape(3, 1)
    a = cv2.undistortPoints(np.asarray(pt_left, np.float64).reshape(-1, 1, 2), K1, D1).reshape(-1, 2).T
    b = cv2.undistortPoints(np.asarray(pt_right, np.float64).reshape(-1, 1, 2), K2, D2).reshape(-1, 2).T
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, T])
    X = cv2.triangulatePoints(P1, P2, a, b)
    return (X[:3] / X[3]).T


def sharpness(frame):
    """Focus score: variance of the Laplacian of the centre (higher = sharper)."""
    h, w = frame.shape[:2]
    g = cv2.cvtColor(frame[h // 4:3 * h // 4, w // 4:3 * w // 4], cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(g, cv2.CV_64F).var()


def measure_pair(model, left, right, truth=None):
    """Returns (result, drags). `truth` = {"Length": mm, ...} shows the error on screen."""
    edges = ("Length", "Width", "Height")
    colors = ((0, 255, 255), (255, 255, 0), (255, 0, 255))
    half, loupe_src, loupe_zoom = 0.5, 24, 5
    h, w = left.shape[:2]
    full = (left, right)
    base = cv2.resize(np.hstack([left, right]), None, fx=half, fy=half)
    ow = int(w * half)
    drags = []            # [(p_start, p_end)] full-res px, order: L0,R0,L1,R1,L2,R2
    state = {"start": None, "now": (0, 0)}

    def side():
        return len(drags) % 2  # 0 = left image expected, 1 = right

    def to_full(x, y):
        s = side()
        x = min(max(x - s * ow, 0), ow - 1)
        return x / half, min(max(y, 0), int(h * half) - 1) / half

    def on_mouse(event, x, y, *_):
        if len(drags) >= 6:
            return
        in_side = (x >= ow) == bool(side())
        if event == cv2.EVENT_LBUTTONDOWN and in_side:
            state["start"] = to_full(x, y)
        if state["start"] is not None or in_side:
            state["now"] = to_full(x, y)
        if event == cv2.EVENT_LBUTTONUP and state["start"] is not None:
            a, b = state["start"], to_full(x, y)
            state["start"] = None
            if np.hypot(b[0] - a[0], b[1] - a[1]) > 4:
                drags.append((a, b))

    def disp(pt, s):
        return int(pt[0] * half) + s * ow, int(pt[1] * half)

    win = "Measure"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    result = None
    while True:
        img = base.copy()
        for i, (a, b) in enumerate(drags):
            s, c = i % 2, colors[i // 2]
            cv2.arrowedLine(img, disp(a, s), disp(b, s), c, 2, tipLength=0.05)
            cv2.circle(img, disp(a, s), 5, (0, 0, 255), -1)  # origin
        if state["start"] is not None and len(drags) < 6:
            s = side()
            cv2.line(img, disp(state["start"], s), disp(state["now"], s), colors[len(drags) // 2], 1)

        if len(drags) == 6 and result is None:
            d = np.array(drags)                     
            result = {}
            for k, name in enumerate(edges):
                pl, pr = d[2 * k], d[2 * k + 1]      
                X = triangulate(model, pl, pr)
                result[name] = float(np.linalg.norm(X[1] - X[0]))
            print("  ".join(f"{k}: {v:.1f} mm" for k, v in result.items()))

        if result is None:
            k, s = len(drags) // 2, side()
            lines = [f"{edges[k]}: drag from the ORIGIN corner to the end of the {edges[k]} edge "
                     f"in the {'LEFT' if s == 0 else 'RIGHT'} image",
                     "U = undo last drag, ESC = cancel"]
        else:
            lines = []
            for k, v in result.items():
                t = f"{k}: {v:.1f} mm"
                if truth and k in truth:
                    e = v - truth[k]
                    t += f"  (true {truth[k]:.1f}, error {e:+.1f} mm = {100 * e / truth[k]:+.1f}%)"
                lines.append(t)
            lines.append("Press any key to close")
        for i, t in enumerate(lines):
            cv2.putText(img, t, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

     
        if result is None and len(drags) < 6:
            cx, cy = (int(v) for v in state["now"])
            src = full[side()]
            r = loupe_src
            crop = cv2.copyMakeBorder(src, r, r, r, r, cv2.BORDER_CONSTANT)[cy:cy + 2 * r, cx:cx + 2 * r]
            crop = cv2.resize(crop, None, fx=loupe_zoom, fy=loupe_zoom, interpolation=cv2.INTER_NEAREST)
            m = crop.shape[0]
            cv2.line(crop, (m // 2, 0), (m // 2, m), (0, 0, 255), 1)
            cv2.line(crop, (0, m // 2), (m, m // 2), (0, 0, 255), 1)
            img[img.shape[0] - m - 5:img.shape[0] - 5, img.shape[1] - m - 5:img.shape[1] - 5] = crop

        cv2.imshow(win, img)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            break
        if key in (ord("u"), ord("U")) and drags and result is None:
            drags.pop()
        elif key != 255 and result is not None:
            break
    cv2.destroyWindow(win)
    return result, drags


def from_directory(args, pattern):
    folder = Path(args.from_dir)
    pairs, size = [], None
    for lf in sorted(folder.glob("left_*.png")):
        rf = folder / lf.name.replace("left_", "right_")
        left, right = cv2.imread(str(lf)), cv2.imread(str(rf))
        if left is None or right is None:
            continue
        size = left.shape[1::-1]
        lc, rc = detect_pair(left, right, pattern)
        print(f"{lf.name}: {'ok' if lc is not None and rc is not None else 'board not found'}")
        if lc is not None and rc is not None:
            pairs.append((lc, rc))
    if len(pairs) < 5:
        raise SystemExit(f"Only {len(pairs)} usable pairs; need at least 5 (15+ recommended).")
    calibrate(pairs, size, pattern, args.square, args.output)


def live(args, pattern):
    api, sources = cam.camera_sources(args)
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    pairs, auto, last_t, last_pts = [], False, 0.0, None
    model = load_model(args.output) if args.measure else None
    size = (args.width, args.height)

    with ExitStack() as stack:
        cams = [cam.open_camera(stack, s, api, size, args) for s in sources]
        for _ in range(10):  # warm-up
            left, right = cam.read_pair(cams)
        size = left.shape[1::-1]
        print(f"Frame size {size[0]}x{size[1]}. Move the board to many positions/tilts.")

        frame_no, lc, rc, fps, t0 = 0, None, None, 0.0, time.time()
        focus, sharp, still = args.focus, (0.0, 0.0), False
        while True:
            left, right = cam.read_pair(cams, size)
            frame_no += 1
            fresh = False
            if not args.measure and frame_no % args.detect_every == 0:
                prev = lc
                lc, rc = detect_fast(left, pattern), detect_fast(right, pattern)
                fresh = True
                # The cameras are not synchronised, so only accept a pair when the board is not moving.
                still = (lc is not None and rc is not None and prev is not None
                         and np.abs(lc - prev).mean() < args.still_px)
                sharp = (sharpness(left), sharpness(right))
            both = lc is not None and rc is not None

            if frame_no % 10 == 0:
                fps, t0 = 10 / (time.time() - t0), time.time()
            view = []
            for img, c in ((left, lc), (right, rc)):
                img = cv2.resize(img, None, fx=0.5, fy=0.5)
                if c is not None:
                    cv2.drawChessboardCorners(img, pattern, c * 0.5, True)
                view.append(img)
            canvas = np.hstack(view)
            if args.measure:
                status = f"{fps:.0f} fps  M = measure, Q = quit"
            else:
                state = "READY - press SPACE" if still else ("HOLD STILL" if both else "board not in both")
                status = (f"{fps:.0f} fps  pairs {len(pairs)}/{args.min_pairs}  {state}  "
                          f"auto {'on' if auto else 'off'}")
            cv2.putText(canvas, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0) if still or args.measure else (0, 165, 255) if both else (0, 0, 255), 2)
            cv2.putText(canvas, f"focus {focus} (F/G = -/+)  sharpness L {sharp[0]:.0f} R {sharp[1]:.0f} (higher = sharper)",
                        (10, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow(cam.WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF

            want_save = key == ord(" ")
            if want_save and not still:
                print("Board is moving or not visible in both cameras - hold it still and try again.")
                want_save = False
            if auto and fresh and still and time.time() - last_t > 1.5:
                want_save = want_save or last_pts is None or np.abs(lc - last_pts).mean() > 20
            if key in (ord("f"), ord("g")):
                focus = min(max(focus + (20 if key == ord("g") else -20), 0), 1023)
                for s in sources:
                    cam.set_focus(s, focus)
                print(f"focus {focus}. IMPORTANT: if you change focus, delete old captures and recapture.")
            elif want_save and both:
               
                fl, fr = detect_pair(left, right, pattern)
                if fl is not None and fr is not None:
                    n = len(pairs)
                    cv2.imwrite(str(out / f"left_{n:03d}.png"), left)
                    cv2.imwrite(str(out / f"right_{n:03d}.png"), right)
                    pairs.append((fl, fr))
                    last_t, last_pts = time.time(), lc
                    print(f"Saved pair {len(pairs)}")
                    t0 = time.time()
            elif key == ord("a"):
                auto = not auto
            elif key == ord("c") and not args.measure:
                if len(pairs) < 5:
                    print("Need at least 5 pairs.")
                else:
                    model = calibrate(pairs, size, pattern, args.square, args.output)
                    measure_pair(model, left, right)
                    t0 = time.time()
            elif key == ord("m"):
                if model is None and Path(args.output).exists():
                    model = load_model(args.output)
                if model is None:
                    print("No calibration yet. Press C first.")
                else:
                    measure_pair(model, left, right)
                    t0 = time.time()
            elif key in (ord("q"), 27):
                break
    cv2.destroyAllWindows()


def main():
    args = parse_args()
    pattern = (args.cols, args.rows)
    if args.from_dir:
        from_directory(args, pattern)
    else:
        live(args, pattern)


if __name__ == "__main__":
    main()
