"""Extract independent observations from the supplied 1280x720, side-on clip.

Usage: python scripts/measure_rotor.py movie.mp4 --output reference
Only derived numeric observations are stored. The flow solver never reads them.
"""

import argparse
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.signal import find_peaks


def observe(path):
    times, profiles, pendants, flames = [], [], [], []
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if (stream.width, stream.height) != (1280, 720):
            raise ValueError("The pixel windows are specific to the supplied 1280×720 recording.")
        stream.thread_type = "AUTO"
        for frame in video.decode(stream):
            image = frame.to_ndarray(format="bgr24")
            times.append(float(frame.time))  # three nonuniform gaps in this recording
            profiles.append(image[67:95, 661:719].astype(np.float32).mean(axis=(0, 2)))
            patch = cv2.cvtColor(image[178:320, 508:804], cv2.COLOR_BGR2GRAY)
            pendants.append(cv2.resize(patch, (74, 36), interpolation=cv2.INTER_AREA).ravel())
            flames.append(image[305:475, 640:715].copy())
    return np.array(times), np.array(profiles), np.array(pendants, float), np.array(flames)


def crossings(times, line, pendants):
    # A bright wire moves right to left across x=690. Remove slow illumination changes.
    contrast = line[:, 5:-5] - 0.5 * (line[:, :-10] + line[:, 10:])
    response = contrast[:, 14:35].max(axis=1)
    peaks = find_peaks(response, height=16, prominence=10, distance=15)[0]
    pendants -= pendants.mean(axis=1, keepdims=True)
    pendants /= np.maximum(1e-9, np.linalg.norm(pendants, axis=1, keepdims=True))
    # Check the complete pendant pattern independently of the wires.
    correlations = [np.median((pendants[peaks[n:]] * pendants[peaks[:-n]]).sum(1)) for n in range(1, 9)]
    if int(np.argmax(correlations)) != 4 or correlations[4] < 0.7:
        raise ValueError("Cannot identify five suspensions per revolution reliably.")
    print("Pattern correlation, lags 1 to 8:", np.round(correlations, 3))
    hits = []
    for p in peaks:
        window = np.arange(max(p - 7, 0), min(p + 8, len(times)))
        x = contrast[window].argmax(1) - 24
        valid = (contrast[window].max(axis=1) > 12) & (abs(x) < 19)
        dx, x0 = np.polyfit(times[window][valid] - times[p], x[valid], 1)
        if dx >= 0 or abs(x0 / dx) > 0.25:
            raise ValueError(f"Unreliable wire crossing at {times[p]:.3f} s")
        hits.append(times[p] - x0 / dx)
    return np.array(hits)


def flame_samples(times, frames):
    # Proxy for the bright core only. Neither heat release nor mass loss is measured.
    for t in np.arange(6.5, times[-1], 1):
        b, g, r = frames[abs(times - t) < 0.25].transpose(3, 0, 1, 2)
        mask = ((r > 249) & (g > 237) & (b > 140)).mean(0) > 0.45
        n, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if n > 1:
            p = 1 + np.argmax(stats[1:, -1])
            yield t, centers[p, 0] + 640, centers[p, 1] + 305, stats[p, 3], stats[p, 4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reference"))
    args = parser.parse_args()
    times, line, pendants, frames = observe(args.video)
    hits = crossings(times, line, pendants)
    turns = np.column_stack([hits[:-5], hits[5:], 60 / (hits[5:] - hits[:-5])])
    args.output.mkdir(exist_ok=True, parents=True)
    np.savetxt(
        args.output / "turns.csv",
        turns,
        delimiter=",",
        fmt="%.5f",
        comments="",
        header="start_video_s,end_video_s,clockwise_rpm",
    )
    np.savetxt(
        args.output / "flame.csv",
        list(flame_samples(times, frames)),
        delimiter=",",
        fmt=["%.1f", "%.2f", "%.2f", "%d", "%d"],
        comments="",
        header="video_s,x_px,y_px,height_px,area_px",
    )
    print(
        f"{len(hits)} crossings, {(len(hits) - 1) / 5:g} turns from {hits[0]:.3f} "
        f"to {hits[-1]:.3f} s. Final revolution {turns[-1, 2]:.2f} rpm."
    )


if __name__ == "__main__":
    main()
