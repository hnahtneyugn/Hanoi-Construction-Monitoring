import argparse
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.windows import Window

from src.models import build_model
from src.training.config import load_config, resolve_paths
from src.training.dataset import PatchIndex, finalise_stack
from src.training.train import primary_semantic_head

VALIDITY_GROUPS = {"s1": [(0, 1), (2, 3)], "s2": [(0, 1, 2, 3)]}
INVALID_CLASS = 0
N_CLASSES = 6


def modality_path(cfg, modality, year, month):
    key = "s1_dir" if modality == "s1" else "s2_dir"
    name = cfg["filenames"][modality].format(year=year, month=month)
    return cfg["paths"][key] / name


def read_window(src, window):
    arr = src.read(window=window, boundless=True, fill_value=np.nan).astype(np.float32)
    if src.nodata is not None:
        arr = np.where(arr == src.nodata, np.nan, arr)
    return arr


def tile_plan(size, patch, margin):
    core = patch - 2 * margin
    for start in range(0, size, core):
        core_size = min(core, size - start)
        win_start = min(max(start - margin, 0), max(size - patch, 0))
        yield start, core_size, win_start


def resolve_paths_for_month(cfg, year, month):
    """Return {modality: Path} or (None, missing) if any raster is absent."""
    paths, missing = {}, []
    for modality in cfg["model"]["modalities"]:
        path = modality_path(cfg, modality, year, month)
        if not path.exists():
            missing.append(str(path))
        else:
            paths[modality] = path
    if missing:
        return None, missing
    return paths, []


class TileLoader:
    """Reads and normalises tiles on worker threads.

    rasterio dataset handles are NOT thread-safe, so each thread opens its own
    handle per raster. Handles are registered so they can be closed together.
    """

    def __init__(self, paths, index, cfg, patch):
        self.paths = paths
        self.index = index
        self.cfg = cfg
        self.patch = patch
        self._local = threading.local()
        self._opened = []
        self._lock = threading.Lock()

    def _src(self, modality):
        cache = getattr(self._local, "cache", None)
        if cache is None:
            cache = {}
            self._local.cache = cache
        if modality not in cache:
            src = rasterio.open(self.paths[modality])
            cache[modality] = src
            with self._lock:
                self._opened.append(src)
        return cache[modality]

    def load(self, job):
        row, core_h, win_row, col, core_w, win_col = job
        window = Window(win_col, win_row, self.patch, self.patch)
        stacks, valid = {}, None
        for modality in self.paths:
            arr = read_window(self._src(modality), window)
            stack = finalise_stack(
                arr,
                self.cfg["data"][f"{modality}_bands"],
                self.index.band_stats[modality],
                VALIDITY_GROUPS[modality],
            )
            stacks[modality] = stack
            # Computed on CPU, before upload: avoids a device sync per tile.
            if modality == "s2":
                valid = stack[-1] > 0
        return (row, core_h, win_row, col, core_w, win_col, stacks, valid)

    def close(self):
        with self._lock:
            for src in self._opened:
                try:
                    src.close()
                except Exception:
                    pass
            self._opened.clear()


def ordered_prefetch(load_fn, jobs, workers, depth):
    """Yield load_fn(job) in order, keeping at most `depth` loads in flight."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = deque()
        it = iter(jobs)
        for _ in range(depth):
            try:
                futures.append(ex.submit(load_fn, next(it)))
            except StopIteration:
                break
        while futures:
            yield futures.popleft().result()
            try:
                futures.append(ex.submit(load_fn, next(it)))
            except StopIteration:
                pass


def to_device_batch(pending, modalities, device):
    """Stack CPU tiles into one pinned transfer per modality."""
    inputs = {}
    for modality in modalities:
        batch = np.stack([p[6][modality] for p in pending], axis=0)
        tensor = torch.from_numpy(batch)
        if device.type == "cuda":
            tensor = tensor.pin_memory().to(device, non_blocking=True)
        else:
            tensor = tensor.to(device)
        inputs[f"{modality}_t1"] = tensor
        inputs[f"{modality}_t2"] = tensor
    return inputs


@torch.inference_mode()
def run_batch(model, pending, modalities, device, head, amp_dtype):
    inputs = to_device_batch(pending, modalities, device)
    use_amp = amp_dtype is not None and device.type == "cuda"
    with torch.autocast("cuda", dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
        logits = model(inputs)[f"sem_{head}_t1"]
    preds = logits.argmax(dim=1).to(torch.uint8).cpu().numpy()
    return preds + 1


def run_batch_safe(model, pending, modalities, device, head, amp_dtype):
    """Halve the batch and retry on OOM rather than losing the run."""
    try:
        return run_batch(model, pending, modalities, device, head, amp_dtype)
    except torch.cuda.OutOfMemoryError:
        if len(pending) == 1:
            raise
        torch.cuda.empty_cache()
        mid = len(pending) // 2
        print(f"oom_retry_split={len(pending)}->{mid}")
        first = run_batch_safe(model, pending[:mid], modalities, device, head, amp_dtype)
        second = run_batch_safe(model, pending[mid:], modalities, device, head, amp_dtype)
        return np.concatenate([first, second], axis=0)


def infer_month(model, loader, shape, cfg, device, patch, margin, head,
                mask_invalid, batch_size, workers, amp_dtype):
    height, width = shape
    out = np.zeros((height, width), dtype=np.uint8)
    rows = list(tile_plan(height, patch, margin))
    cols = list(tile_plan(width, patch, margin))
    jobs = [(r, ch, wr, c, cw, wc) for r, ch, wr in rows for c, cw, wc in cols]
    modalities = list(loader.paths)
    total = len(jobs)
    print(f"tiles={total}_rows={len(rows)}_cols={len(cols)}"
          f"_patch={patch}_core={patch - 2 * margin}_batch={batch_size}")

    written = 0
    last_row = -1
    pending = []

    def flush():
        nonlocal written, last_row
        if not pending:
            return
        preds = run_batch_safe(model, pending, modalities, device, head, amp_dtype)
        for i, item in enumerate(pending):
            row, core_h, win_row, col, core_w, win_col, _, valid = item
            pred = preds[i]
            if mask_invalid and valid is not None:
                pred = np.where(valid, pred, INVALID_CLASS).astype(np.uint8)
            top, left = row - win_row, col - win_col
            out[row:row + core_h, col:col + core_w] = pred[
                top:top + core_h, left:left + core_w
            ]
            written += 1
            row_idx = (written - 1) // len(cols)
            if row_idx != last_row:
                last_row = row_idx
                print(f"rowband={row_idx + 1}of{len(rows)}")
        pending.clear()

    for item in ordered_prefetch(loader.load, jobs, workers, max(workers * 2, batch_size * 2)):
        pending.append(item)
        if len(pending) >= batch_size:
            flush()
    flush()
    return out


def write_raster(path, array, profile):
    profile = profile.copy()
    profile.update(count=1, dtype="uint8", nodata=INVALID_CLASS, compress="lzw")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)
        dst.set_band_description(1, "PredictedClass")


def report_counts(tag, array):
    counts = np.bincount(array.ravel(), minlength=N_CLASSES + 1)[:N_CLASSES + 1]
    print(
        f"{tag}_invalid={counts[0]}_c1={counts[1]}_c2={counts[2]}"
        f"_c3={counts[3]}_c4={counts[4]}_c5={counts[5]}_c6={counts[6]}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--months", type=int, nargs="+", default=None)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--out", required=True)
    parser.add_argument("--keep-invalid", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="tiles per forward pass; raise until ~80%% VRAM")
    parser.add_argument("--workers", type=int, default=4,
                        help="threads reading and normalising tiles")
    parser.add_argument("--fp32", action="store_true",
                        help="disable bf16 autocast (slower; use to check parity)")
    parser.add_argument("--overwrite", action="store_true",
                        help="redo months whose output file already exists")
    args = parser.parse_args()

    cfg = resolve_paths(load_config(args.config))
    patch = cfg["data"]["patch_size"]
    label_month = cfg["data"]["label_month"]
    months = args.months if args.months else [label_month]
    annual = len(months) == 1 and months[0] == label_month
    margin = (patch - args.stride) // 2
    if margin < 0:
        raise ValueError(f"stride_exceeds_patch_stride={args.stride}_patch={patch}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None if args.fp32 else torch.bfloat16
    print(
        f"device={device}_patch={patch}_stride={args.stride}_margin={margin}"
        f"_months={months}_annual_naming={annual}"
        f"_batch={args.batch_size}_workers={args.workers}"
        f"_amp={'off' if amp_dtype is None else 'bf16'}"
    )
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"gpu={name}_vram_gb={total_gb:.1f}")

    index = PatchIndex(cfg)
    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()
    head = primary_semantic_head(cfg)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    skipped = []
    done = []

    for year in args.years:
        for month in months:
            name = f"label_{year}.tif" if annual else f"pred_{year}_{month:02d}.tif"
            target = out_dir / name

            if target.exists() and not args.overwrite:
                print(f"skip_existing={target}")
                continue

            paths, missing = resolve_paths_for_month(cfg, year, month)
            if paths is None:
                if annual:
                    raise FileNotFoundError(f"missing_raster={missing}")
                print(f"skip={year}-{month:02d}_missing={missing}")
                skipped.append((year, month))
                continue

            with rasterio.open(next(iter(paths.values()))) as probe:
                shape = probe.shape
                profile = probe.profile

            started = time.time()
            loader = TileLoader(paths, index, cfg, patch)
            try:
                array = infer_month(
                    model, loader, shape, cfg, device, patch, margin, head,
                    not args.keep_invalid, args.batch_size, args.workers, amp_dtype,
                )
            finally:
                loader.close()

            tmp = target.with_suffix(".tif.part")
            write_raster(tmp, array, profile)
            tmp.replace(target)

            elapsed = time.time() - started
            done.append(elapsed)
            print(f"written={target}_seconds={elapsed:.1f}")
            report_counts(f"{year}-{month:02d}", array)
            if device.type == "cuda":
                peak = torch.cuda.max_memory_allocated() / 1e9
                print(f"peak_vram_gb={peak:.2f}")
                torch.cuda.reset_peak_memory_stats()

    if skipped:
        print(f"skipped_months={len(skipped)}_list={skipped}")
    if done:
        print(f"months_done={len(done)}_mean_seconds={sum(done) / len(done):.1f}")
    print(f"done_out={out_dir}")


if __name__ == "__main__":
    main()