import argparse
import os
import imageio.v2 as imageio
import numpy as np
import rasterio

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from rasterio.enums import Resampling

from src.utils.visualization import CLASS_COLORS

PRED_DIR_DEFAULT = "data/predictions_roi"
OUT_DEFAULT = "figures/inference_video.mp4"
FILENAME = "pred_{year}_{month:02d}.tif"
CLASS_LABELS = ("Low-rise built-up", "High-rise built-up", "Road", "Bare", "Vegetation", "Water")
BUILT_CLASSES = (1, 2)
INVALID_CLASS = 0
NODATA_COLOUR = (1.0, 1.0, 1.0)
MUTED_COLOUR = (0.88, 0.88, 0.88)
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December")
DPI = 100
MACRO_BLOCK = 16
OUTPUT_FPS = 24


def parse_month(text):
    try:
        year, month = (int(part) for part in text.split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected_YYYY-MM_got={text}")
    if not 1 <= month <= 12:
        raise argparse.ArgumentTypeError(f"month_out_of_range={text}")
    return year, month


def month_sequence(start, end, step):
    if step < 1:
        raise ValueError(f"step_must_be_positive={step}")
    first = start[0] * 12 + start[1] - 1
    last = end[0] * 12 + end[1] - 1
    if first > last:
        raise ValueError(f"start_after_end={start}_{end}")
    return [(index // 12, index % 12 + 1) for index in range(first, last + 1, step)]


def split_available(pred_dir, months):
    present, missing = [], []
    for year, month in months:
        path = os.path.join(pred_dir, FILENAME.format(year=year, month=month))
        if os.path.exists(path):
            present.append((year, month, path))
        else:
            missing.append(f"{year}-{month:02d}")
    return present, missing


def read_classes(path, scale):
    with rasterio.open(path) as src:
        shape = (max(src.height // scale, 1), max(src.width // scale, 1))
        classes = src.read(1, out_shape=shape, resampling=Resampling.nearest)
    if classes.max() > len(CLASS_LABELS):
        raise ValueError(f"unexpected_class={int(classes.max())}_in={path}")
    return classes


def build_lut(built_only):
    lut = np.zeros((len(CLASS_LABELS) + 1, 3), dtype=np.float32)
    lut[INVALID_CLASS] = NODATA_COLOUR
    for index in range(len(CLASS_LABELS)):
        klass = index + 1
        muted = built_only and klass not in BUILT_CLASSES
        lut[klass] = MUTED_COLOUR if muted else CLASS_COLORS[index]
    return lut


def legend_handles(built_only):
    handles = []
    for index, label in enumerate(CLASS_LABELS):
        if built_only and index + 1 not in BUILT_CLASSES:
            continue
        handles.append(Patch(facecolor=CLASS_COLORS[index], edgecolor="#9a9a9a", label=label))
    if built_only:
        handles.append(Patch(facecolor=MUTED_COLOUR, edgecolor="#9a9a9a", label="Not built-up"))
    return handles


def render_frame(rgb, year, month, args):
    fig = Figure(figsize=(args.width / DPI, args.height / DPI), dpi=DPI)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0.02, 0.03, 0.66, 0.86))
    ax.imshow(rgb, interpolation="nearest")
    ax.set_axis_off()
    heading = f"{MONTH_NAMES[month - 1]} {year}"
    fig.text(0.02, 0.95, f"{args.title}, {heading}" if args.title else heading,
             fontsize=args.height / 40, fontweight="bold", color="#1f2937", va="center")
    fig.legend(handles=legend_handles(args.built_only), loc="center left",
               bbox_to_anchor=(0.70, 0.5), frameon=False, fontsize=args.height / 60)
    canvas.draw()
    frame = np.asarray(canvas.buffer_rgba())[..., :3].copy()
    if frame.shape[:2] != (args.height, args.width):
        raise RuntimeError(f"frame_shape={frame.shape}_expected={args.height}x{args.width}")
    return frame


def check_size(args):
    for name, value in (("width", args.width), ("height", args.height)):
        if value % MACRO_BLOCK != 0:
            raise ValueError(f"{name}={value}_must_be_divisible_by={MACRO_BLOCK}")
    if not args.out.lower().endswith(".mp4"):
        raise ValueError(f"output_must_be_mp4={args.out}")


def write_video(frames, args):
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    repeat = max(int(round(OUTPUT_FPS / args.fps)), 1)
    hold = max(int(round(args.hold_last * OUTPUT_FPS)), 0)
    writer = imageio.get_writer(args.out, format="FFMPEG", fps=OUTPUT_FPS, codec="libx264",
                                quality=8, pixelformat="yuv420p", macro_block_size=MACRO_BLOCK)
    count = 0
    last = None
    shape = None
    try:
        for frame in frames:
            if shape is None:
                shape = frame.shape
            elif frame.shape != shape:
                raise RuntimeError(f"frame_shape_changed={frame.shape}_first={shape}")
            for _ in range(repeat):
                writer.append_data(frame)
            last = frame
            count += 1
        for _ in range(hold if last is not None else 0):
            writer.append_data(last)
    finally:
        writer.close()
    return count, repeat, hold


def generate_frames(present, lut, args):
    shape = None
    for year, month, path in present:
        classes = read_classes(path, args.scale)
        if shape is None:
            shape = classes.shape
        elif classes.shape != shape:
            raise RuntimeError(f"raster_shape_changed={classes.shape}_first={shape}_at={path}")
        print(f"frame={year}-{month:02d}")
        yield render_frame(lut[classes], year, month, args)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", default=PRED_DIR_DEFAULT)
    parser.add_argument("--start", type=parse_month, required=True)
    parser.add_argument("--end", type=parse_month, required=True)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--hold-last", type=float, default=1.5)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=1200)
    parser.add_argument("--title", default="Hanoi")
    parser.add_argument("--built-only", action="store_true")
    parser.add_argument("--out", default=OUT_DEFAULT)
    return parser.parse_args()


def main():
    args = parse_args()
    check_size(args)
    if args.scale < 1:
        raise ValueError(f"scale_must_be_positive={args.scale}")
    months = month_sequence(args.start, args.end, args.step)
    present, missing = split_available(args.pred_dir, months)
    print(f"requested={len(months)}_found={len(present)}_missing={len(missing)}")
    if missing:
        print(f"missing_months={','.join(missing)}")
    if not present:
        raise FileNotFoundError(f"no_prediction_rasters_in={args.pred_dir}")
    lut = build_lut(args.built_only)
    count, repeat, hold = write_video(generate_frames(present, lut, args), args)
    print(f"written={args.out}_maps={count}_seconds_per_map={repeat / OUTPUT_FPS:.2f}_hold_seconds={hold / OUTPUT_FPS:.2f}")


if __name__ == "__main__":
    main()