"""Score predicted continuations against the real outcome, and summarise many runs.

score:      one run. Compares each model's video with the real "after" clip, frame by
            frame in time, and writes metrics.json and metrics_per_frame.csv.
summarize:  many runs. Reads DIR/<clip>/seed-<n>/metrics.json and writes summary.csv,
            summary.md and lpips_over_time.png into DIR.

Runs in the Cosmos environment (torch, lpips, scikit-image, OpenCV, PyAV, matplotlib).

Time alignment: the models start from the last frame of the input clip, so their frame
0 is that frame, at t = 0. The real "after" clip starts one frame later: its frame k is
at t = (k + 1) / fps. Each real frame is compared with the prediction frame nearest in
time. Every frame is resized to the real clip's aspect ratio at 512 pixels wide.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

WIDTH = 512
# A pixel counts as background when it moves less than this between real frames.
STATIC_FLOW_PIXELS = 0.5
# Below this share of background pixels (for example a panning camera) the
# background score is left empty.
MIN_STATIC_SHARE = 0.1
EARLY_SECONDS = 1.0
METRICS = ("lpips", "psnr", "ssim", "flow_error", "motion_ratio", "background_l1")
# What a better score looks like, for the tables.
BETTER = {
    "lpips": "lower", "psnr": "higher", "ssim": "higher", "flow_error": "lower",
    "motion_ratio": "closer to 1", "background_l1": "lower",
}


def read_video(path):
    """Return the RGB frames and frame rate of a video."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
    if not frames:
        raise ValueError(f"No frames in {path}")
    return frames, fps


def read_image(path):
    """Return an image as RGB."""
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize(frame, size):
    """Resize a frame to (width, height)."""
    import cv2

    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def flow(first, second):
    """Dense optical flow between two RGB frames, in pixels."""
    import cv2

    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in (first, second)]
    return cv2.calcOpticalFlowFarneback(*gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)


class Lpips:
    """LPIPS (AlexNet) on the GPU when there is one."""

    def __init__(self):
        import lpips
        import torch

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()

    def __call__(self, a, b):
        def tensor(frame):
            t = self.torch.from_numpy(frame).permute(2, 0, 1).float() / 127.5 - 1
            return t.unsqueeze(0).to(self.device)

        with self.torch.no_grad():
            return float(self.model(tensor(a), tensor(b)))


def score(args):
    """Compare each model with the real outcome and write the metrics files."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    real_frames, real_fps = read_video(args.real)
    height = round(WIDTH * real_frames[0].shape[0] / real_frames[0].shape[1] / 2) * 2
    size = (WIDTH, height)
    # Index 0 is the input frame, at t = 0; real frame k follows at t = (k + 1) / fps.
    real = [resize(read_image(args.still), size)] + [resize(f, size) for f in real_frames]
    times = [k / real_fps for k in range(len(real))]

    models = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        frames, fps = read_video(path)
        models[name] = {"frames": frames, "fps": fps, "path": path}

    real_flows = [None] + [flow(real[k - 1], real[k]) for k in range(1, len(real))]
    lpips = Lpips()
    rows = []
    horizon = {}
    for name, model in models.items():
        cache = {}

        def frame_at(k):
            """The prediction frame nearest to real frame k in time, resized."""
            index = round(times[k] * model["fps"])
            if index not in cache:
                cache[index] = resize(model["frames"][index], size)
            return cache[index]

        last = len(model["frames"]) - 1
        steps = [k for k in range(1, len(real)) if round(times[k] * model["fps"]) <= last]
        horizon[name] = len(steps)
        for k in steps:
            predicted, truth = frame_at(k), real[k]
            predicted_flow = flow(frame_at(k - 1), predicted)
            real_flow = real_flows[k]
            real_speed = np.linalg.norm(real_flow, axis=2)
            predicted_speed = np.linalg.norm(predicted_flow, axis=2)
            static = real_speed < STATIC_FLOW_PIXELS
            background = (
                float(np.abs(predicted.astype(float) - truth.astype(float))[static].mean() / 255)
                if static.mean() >= MIN_STATIC_SHARE else None
            )
            rows.append({
                "model": name,
                "real_frame": k - 1,
                "time_s": round(times[k], 4),
                "lpips": lpips(predicted, truth),
                "psnr": float(peak_signal_noise_ratio(truth, predicted, data_range=255)),
                "ssim": float(structural_similarity(truth, predicted, channel_axis=2, data_range=255)),
                "flow_error": float(np.linalg.norm(predicted_flow - real_flow, axis=2).mean()),
                "motion_ratio": float(predicted_speed.mean() / max(real_speed.mean(), 1e-6)),
                "background_l1": background,
                "static_share": float(static.mean()),
            })

    # Averages over the time all clips cover, so both models are judged on the same span.
    shared = min(horizon.values())
    shared_end = times[shared]
    summary = {}
    for name in models:
        mine = [r for r in rows if r["model"] == name]
        summary[name] = {
            "frames_compared": len(mine),
            "seconds_compared": round(times[len(mine)], 3),
            "shared": average([r for r in mine if r["time_s"] <= shared_end]),
            "first_second": average([r for r in mine if r["time_s"] <= EARLY_SECONDS]),
            "all": average(mine),
        }

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps({
        "real": str(args.real),
        "real_fps": real_fps,
        "real_frames": len(real_frames),
        "shared_seconds": round(shared_end, 3),
        "resolution": list(size),
        "better": BETTER,
        "models": {n: {"path": m["path"], "fps": m["fps"], "frames": len(m["frames"])}
                   for n, m in models.items()},
        "summary": summary,
    }, indent=2) + "\n")
    with (output / "metrics_per_frame.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Scored over {shared_end:.2f} s shared by every clip:")
    for name, result in summary.items():
        values = ", ".join(f"{m} {fmt(result['shared'][m])}" for m in METRICS)
        print(f"  {name}: {values}")


def average(rows):
    """Mean of each metric, skipping empty values."""
    means = {}
    for metric in METRICS:
        values = [r[metric] for r in rows if r[metric] is not None]
        means[metric] = float(np.mean(values)) if values else None
    return means


def fmt(value, spread=None):
    """Format a value, optionally with its spread across seeds."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    text = f"{value:.3f}" if abs(value) < 10 else f"{value:.2f}"
    if spread is not None and not math.isnan(spread):
        text += f" ± {spread:.3f}" if abs(spread) < 10 else f" ± {spread:.2f}"
    return text


def summarize(args):
    """Collect every run under DIR into tables and a chart."""
    root = Path(args.dir)
    runs = sorted(root.glob("*/seed-*/metrics.json"))
    if not runs:
        raise SystemExit(f"No */seed-*/metrics.json under {root}")

    records = []
    for path in runs:
        data = json.loads(path.read_text())
        clip, seed = path.parent.parent.name, path.parent.name.removeprefix("seed-")
        for model, result in data["summary"].items():
            for span in ("shared", "first_second"):
                records.append({"clip": clip, "seed": seed, "model": model, "span": span,
                                "shared_seconds": data["shared_seconds"], **result[span]})

    with (root / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    clips = sorted({r["clip"] for r in records})
    models = list(dict.fromkeys(r["model"] for r in records))
    lines = [
        "# Prediction scores against the real outcome",
        "",
        "Mean ± standard deviation across seeds. Scored over the time every clip covers "
        f"(`shared`), and over the first {EARLY_SECONDS:g} s.",
        "",
        "Better: " + ", ".join(f"{m} {b}" for m, b in BETTER.items()) + ".",
        "",
    ]
    for span, title in (("shared", "Shared span"), ("first_second", f"First {EARLY_SECONDS:g} s")):
        lines += [f"## {title}", "", "| clip | model | seeds | " + " | ".join(METRICS) + " |",
                  "|---|---|---|" + "---|" * len(METRICS)]
        for clip in clips + ["**all clips**"]:
            for model in models:
                chosen = [r for r in records if r["span"] == span and r["model"] == model
                          and (clip == "**all clips**" or r["clip"] == clip)]
                if not chosen:
                    continue
                cells = []
                for metric in METRICS:
                    values = [r[metric] for r in chosen if r[metric] is not None]
                    cells.append(fmt(np.mean(values), np.std(values)) if values else "–")
                lines.append(f"| {clip} | {model} | {len({r['seed'] for r in chosen})} | "
                             + " | ".join(cells) + " |")
        lines.append("")
    (root / "summary.md").write_text("\n".join(lines))

    chart(root, runs, clips, models)
    print("\n".join(lines))
    for name in ("summary.csv", "summary.md", "lpips_over_time.png"):
        print(root / name)


def chart(root, runs, clips, models):
    """LPIPS over time, one panel per clip: mean across seeds, band from min to max."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230"]  # categorical slots 1 and 2, in fixed order
    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    columns = min(2, len(clips))
    rows_count = math.ceil(len(clips) / columns)
    figure, axes = plt.subplots(rows_count, columns, figsize=(max(8, 6 * columns), 3.4 * rows_count + 0.9),
                                squeeze=False, sharey=True)
    for axis, clip in zip(axes.flat, clips):
        for color, model in zip(colors, models):
            series = {}
            for path in runs:
                if path.parent.parent.name != clip:
                    continue
                with (path.parent / "metrics_per_frame.csv").open() as file:
                    for row in csv.DictReader(file):
                        if row["model"] == model:
                            series.setdefault(float(row["time_s"]), []).append(float(row["lpips"]))
            if not series:
                continue
            t = sorted(series)
            values = [series[x] for x in t]
            mean = [np.mean(v) for v in values]
            axis.fill_between(t, [min(v) for v in values], [max(v) for v in values],
                              color=color, alpha=0.15, linewidth=0)
            axis.plot(t, mean, color=color, linewidth=2, label=model)
            axis.annotate(model, (t[-1], mean[-1]), xytext=(4, 0), textcoords="offset points",
                          va="center", fontsize=8, color=text)
        axis.set_title(clip, fontsize=10, color=text, loc="left")
        axis.set_xlabel("seconds after the input frame", fontsize=8, color=muted)
        axis.grid(color=grid, linewidth=0.8)
        axis.tick_params(colors=muted, labelsize=8)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(grid)
    for axis in axes[:, 0]:
        axis.set_ylabel("LPIPS (lower = closer)", fontsize=8, color=muted)
    for axis in list(axes.flat)[len(clips):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    top = 1 - 0.9 / figure.get_figheight()
    figure.text(0.01, 1 - 0.15 / figure.get_figheight(), "Perceptual distance from the real outcome",
                fontsize=11, color=text, va="top")
    figure.text(0.01, 1 - 0.42 / figure.get_figheight(),
                "Line: mean across seeds. Band: lowest to highest seed.",
                fontsize=8, color=muted, va="top")
    figure.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 1), frameon=False,
                  fontsize=8, ncol=len(labels), labelcolor=text)
    figure.tight_layout(rect=(0, 0, 0.97, top))
    figure.savefig(root / "lpips_over_time.png", dpi=150, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("score", help="Score one run")
    one.add_argument("--still", type=Path, required=True, help="The model input frame")
    one.add_argument("--real", type=Path, required=True, help="The real outcome video")
    one.add_argument("--model", action="append", required=True, metavar="NAME=VIDEO")
    one.add_argument("--output-dir", type=Path, required=True)
    many = commands.add_parser("summarize", help="Summarise every run under a folder")
    many.add_argument("dir", type=Path)
    args = parser.parse_args()
    score(args) if args.command == "score" else summarize(args)


if __name__ == "__main__":
    main()
