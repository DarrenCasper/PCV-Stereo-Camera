#!/usr/bin/env python3
"""Measure a real box with ONE camera and with STEREO, and show the error instantly.

Measure the box with a ruler first, then e.g.:
    python validate.py --length 200 --width 120 --height 80 --label flat
    python validate.py --length 200 --width 120 --height 80 --label raised   # box on a 3 cm book

Steps (instructions are also printed on the live window):
  1. Lay the checkerboard FLAT on the table in view of the LEFT camera, hold still, press P.
     This locks the table plane for the single-camera method. Then take the board away.
  2. Put the box ON THE TABLE inside the green zones, with the corner you treat as the
     ORIGIN facing the cameras and all three edges (length, width, height) visible in both views.
     Keep it about 40-60 cm from the cameras and away from the image borders.
  3. Press SPACE, then drag origin -> end of each edge in the LEFT then RIGHT image
     (same edge, same direction). The error against your ruler values is shown immediately.
  4. Repeat 5+ times (pick the edges again each time). Press Q for the summary.
Stereo uses your three drags. One camera reuses the SAME left-image drags, but can only do
length and width, and only for edges lying on the locked table plane.
Results are appended to results.csv.
"""
import argparse
from contextlib import ExitStack
import csv
from pathlib import Path

import cv2
import numpy as np

import calibrate as cal
import single_camera as sc

DIMS = ("Length", "Width", "Height")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--length", dest="true_length", type=float, required=True, help="true length in mm (ruler)")
    p.add_argument("--width", dest="true_width", type=float, required=True, help="true width in mm")
    p.add_argument("--height", dest="true_height", type=float, help="true height in mm")
    p.add_argument("--label", default="flat", help="tag for this run, e.g. flat / raised")
    p.add_argument("--csv", default="results.csv")
    p.add_argument("--left", default="/dev/video5")
    p.add_argument("--right", default="/dev/video3")
    p.add_argument("--backend", default="auto", choices=("auto", "v4l2", "msmf"))
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--fourcc", default="MJPG")
    p.add_argument("--focus", type=int, default=300, help="must equal the focus used for calibration")
    p.add_argument("--exposure", type=int, default=None)
    p.add_argument("--cols", type=int, default=9)
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--square", type=float, default=25.0)
    p.add_argument("--mono", default="mono_calibration.npz")
    p.add_argument("--stereo", default="stereo_calibration.npz")
    a = p.parse_args()
    a.width, a.height = 1280, 720  # camera capture size (must match calibration)
    return a


def text(img, s, y, color=(0, 255, 0), scale=0.6):
    cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def summary(rows, label):
    print(f"\n=== Summary for '{label}' (error = measured - true) ===")
    print(f"{'dimension':<8} {'method':<7} {'n':>2} {'mean err':>9} {'mean |err|':>11} {'spread(std)':>12} {'% of true':>10}")
    for dim in DIMS:
        for method in ("mono", "stereo"):
            e = np.array([r["error"] for r in rows if r["dim"] == dim and r["method"] == method])
            t = [r["true"] for r in rows if r["dim"] == dim and r["method"] == method]
            if len(e):
                print(f"{dim:<8} {method:<7} {len(e):>2} {e.mean():>+8.2f}  {np.abs(e).mean():>10.2f}  "
                      f"{e.std():>11.2f}  {100 * np.abs(e).mean() / t[0]:>9.2f}%")
    print("mono Height is not possible with one camera.")


def main():
    args = parse_args()
    pattern = (args.cols, args.rows)
    truth = {"Length": args.true_length, "Width": args.true_width}
    if args.true_height:
        truth["Height"] = args.true_height
    mono, st = np.load(args.mono), cal.load_model(args.stereo)
    K, D = mono["K"], mono["D"]
    obj = sc.board_points(pattern, args.square)
    plane, rows, trial, last_lines = None, [], 0, []

    with ExitStack() as stack:
        cams = sc.open_cameras(stack, args, 2)
        for _ in range(10):
            left, right = sc.grab(cams)
        size = left.shape[1::-1]
        while True:
            left, right = sc.grab(cams, size)
            view = np.hstack([cv2.resize(left, None, fx=0.5, fy=0.5), cv2.resize(right, None, fx=0.5, fy=0.5)])
            h, w = view.shape[:2]
            hw = w // 2
            if plane is not None:  # placement zone for the object
                for off in (0, hw):
                    cv2.rectangle(view, (off + int(hw * .2), int(h * .25)), (off + int(hw * .8), int(h * .92)),
                                  (0, 255, 0), 2)
            if plane is None:
                text(view, "STEP 1: lay the BOARD flat on the table in the LEFT view, hold still, press P", 25, (0, 255, 255))
            else:
                text(view, "STEP 2: board removed. Put the box ON THE TABLE inside the green boxes,", 25)
                text(view, "origin corner facing the cameras, all 3 edges visible in both views. SPACE = measure", 50)
            for i, s in enumerate(last_lines):
                text(view, s, h - 12 - 24 * (len(last_lines) - 1 - i), (255, 255, 0))
            text(view, f"label '{args.label}'  trials {trial}  (P = re-lock plane, Q = finish)", 75 if plane else 50,
                 (255, 255, 255), 0.5)
            cv2.imshow("Validate", view)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("p"):
                c = cal.find_corners(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), pattern)
                if c is None:
                    print("Board not found in the left image.")
                else:
                    plane = sc.plane_from_board(c, obj, K, D)
                    print("Plane locked. Remove the board. Do not move the cameras or the table.")
            elif key == ord(" "):
                if plane is None:
                    print("Lock the plane first (press P with the board flat on the table).")
                    continue
                res, drags = cal.measure_pair(st, left, right, truth)
                if not res or len(drags) < 6:
                    continue
                trial += 1
                est = {"stereo": res, "mono": {}}
                for k, name in enumerate(DIMS[:2]):
                    a, b = drags[2 * k][0], drags[2 * k][1]  # LEFT-image drag of this edge
                    X = sc.pixels_to_plane([a, b], K, D, plane)
                    est["mono"][name] = float(np.linalg.norm(X[1] - X[0]))
                last_lines = [f"Trial {trial}:"]
                for dim in DIMS:
                    if dim not in truth:
                        continue
                    parts = []
                    for method in ("stereo", "mono"):
                        if dim in est[method]:
                            v = est[method][dim]
                            err = v - truth[dim]
                            rows.append(dict(label=args.label, trial=trial, dim=dim, method=method,
                                             measured=v, true=truth[dim], error=err))
                            parts.append(f"{method} {v:.1f} ({err:+.1f} mm, {100 * err / truth[dim]:+.1f}%)")
                        elif method == "mono":
                            parts.append("mono n/a")
                    last_lines.append(f"  {dim} true {truth[dim]:.0f}:  " + "   ".join(parts))
                print("\n".join(last_lines))
            elif key in (ord("q"), 27):
                break
    cv2.destroyAllWindows()
    if rows:
        new = not Path(args.csv).exists()
        with open(args.csv, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                wr.writeheader()
            wr.writerows(rows)
        print(f"Appended {len(rows)} rows to {args.csv}")
        summary(rows, args.label)


if __name__ == "__main__":
    main()
