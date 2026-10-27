import os
import json
import random
import numpy as np
import pandas as pd
import rasterio
import torch

from itertools import combinations
from rasterio.windows import Window
from torch.utils.data import Dataset

S1_ORBITS = ("S1_ASC", "S1_DESC")
MODALITIES = ("s1", "s2")


class RasterCache:
    def __init__(self, limit=64):
        self.limit = limit
        self.handles = {}
        self.pid = os.getpid()

    def reset_if_forked(self):
        pid = os.getpid()
        if pid != self.pid:
            self.handles = {}
            self.pid = pid

    def get(self, path):
        self.reset_if_forked()
        path = str(path)
        if path not in self.handles:
            if len(self.handles) >= self.limit:
                _, old = self.handles.popitem()
                old.close()
            self.handles[path] = rasterio.open(path)
        return self.handles[path]

    def close(self):
        for h in self.handles.values():
            h.close()
        self.handles.clear()


class PatchIndex:
    def __init__(self, cfg):
        self.cfg = cfg
        paths = cfg["paths"]
        self.patches = pd.read_csv(paths["patches_csv"], dtype={"patch_id": str})
        self.validity = pd.read_csv(paths["validity_csv"], dtype={"patch_id": str})
        self.label_stats = pd.read_csv(paths["label_stats_csv"], dtype={"patch_id": str})
        with open(paths["norm_stats"]) as f:
            self.norm_stats = json.load(f)
        self.build_norm_lookups()
        self.build_lookups()

    def build_norm_lookups(self):
        self.band_stats = {}

        for modality in MODALITIES:
            if modality not in self.norm_stats:
                raise KeyError(f"norm_stats_missing_modality={modality}")

            block = self.norm_stats[modality]
            self.band_stats[modality] = block["stats"]
            configured = list(self.cfg["data"][f"{modality}_bands"])

            # norm_stats is keyed by band name, so a config in a different order
            # would normalise a band with another band's mean and std silently.
            if block["bands"] != configured:
                raise ValueError(
                    f"band_order_mismatch_{modality}_file={block['bands']}_config={configured}"
                )

    def build_lookups(self):
        max_inv = self.cfg["data"]["max_invalid_frac"]
        v = self.validity.copy()
        if "usable" in v.columns:
            v["ok"] = v["usable"].astype(bool) & (v["invalid_frac"] <= max_inv)
        else:
            v["ok"] = v["invalid_frac"] <= max_inv
        self.usable = {}
        for modality, grp in v.groupby("modality"):
            ok = grp[grp["ok"]]
            self.usable[modality] = set(zip(ok["patch_id"], ok["year"], ok["month"]))
        self.split_of = dict(zip(self.patches["patch_id"], self.patches["split"]))
        self.block_of = dict(zip(self.patches["patch_id"], self.patches["block_id"]))
        self.window_of = {
            r.patch_id: (int(r.row_off), int(r.col_off), int(r.size))
            for r in self.patches.itertuples()
        }
        self.stats_of = {
            (r.patch_id, int(r.year)): r for r in self.label_stats.itertuples()
        }

    def blocks_of_split(self, split):
        return sorted(set(self.patches.loc[self.patches["split"] == split, "block_id"]))

    def patch_ids(self, split):
        return list(self.patches.loc[self.patches["split"] == split, "patch_id"])

    def s2_ok(self, patch_id, year, month):
        return (patch_id, year, month) in self.usable.get("S2", set())

    def s1_ok(self, patch_id, year, month, any_orbit=True):
        flags = [(patch_id, year, month) in self.usable.get(o, set()) for o in S1_ORBITS]
        return any(flags) if any_orbit else all(flags)

    def label_ok(self, patch_id, year):
        month = self.cfg["data"]["label_month"]
        return self.s1_ok(patch_id, year, month)

    def both_modalities_ok(self, patch_id, year, month):
        return self.s2_ok(patch_id, year, month) and self.s1_ok(patch_id, year, month)


def normalise(array, band_names, band_stats):
    out = np.empty_like(array, dtype=np.float32)
    for i, name in enumerate(band_names):
        stats = band_stats[name]
        out[i] = (array[i] - stats["mean"]) / stats["std"]
    return out


def finalise_stack(array, band_names, band_stats, validity_groups):
    data = normalise(array, band_names, band_stats)
    finite = np.isfinite(data)
    data = np.where(finite, data, 0.0).astype(np.float32)
    channels = [data]
    for group in validity_groups:
        valid = np.all(finite[list(group)], axis=0).astype(np.float32)
        channels.append(valid[None])
    return np.concatenate(channels, axis=0)


class RasterReader:
    def __init__(self, cfg, cache=None):
        self.cfg = cfg
        self.cache = cache if cache is not None else RasterCache()

    def _window(self, patch_index, patch_id):
        row_off, col_off, size = patch_index.window_of[patch_id]
        return Window(col_off, row_off, size, size)

    def read_s1(self, patch_index, patch_id, year, month):
        cfg = self.cfg
        size = cfg["data"]["patch_size"]
        path = cfg["paths"]["s1_dir"] / cfg["filenames"]["s1"].format(year=year, month=month)
        if not path.exists():
            return np.zeros((6, size, size), dtype=np.float32)
        src = self.cache.get(path)
        arr = src.read(window=self._window(patch_index, patch_id)).astype(np.float32)
        arr = np.where(arr == src.nodata, np.nan, arr) if src.nodata is not None else arr
        return finalise_stack(
            arr, cfg["data"]["s1_bands"], patch_index.band_stats["s1"], [(0, 1), (2, 3)]
        )

    def read_s2(self, patch_index, patch_id, year, month):
        cfg = self.cfg
        size = cfg["data"]["patch_size"]
        path = cfg["paths"]["s2_dir"] / cfg["filenames"]["s2"].format(year=year, month=month)
        if not path.exists():
            return np.zeros((5, size, size), dtype=np.float32)
        src = self.cache.get(path)
        arr = src.read(window=self._window(patch_index, patch_id)).astype(np.float32)
        arr = np.where(arr == src.nodata, np.nan, arr) if src.nodata is not None else arr
        return finalise_stack(
            arr, cfg["data"]["s2_bands"], patch_index.band_stats["s2"], [(0, 1, 2, 3)]
        )

    def read_label(self, patch_index, patch_id, year):
        cfg = self.cfg
        path = cfg["paths"]["label_dir"] / cfg["filenames"]["label"].format(year=year)
        src = self.cache.get(path)
        return src.read(1, window=self._window(patch_index, patch_id)).astype(np.int64)


def build_change_target(label_t1, label_t2, cfg):
    built_classes = cfg["data"]["change_from_classes"]
    ignore = cfg["data"]["label_ignore_index"]
    built1 = np.isin(label_t1, built_classes)
    built2 = np.isin(label_t2, built_classes)
    valid = (label_t1 > 0) & (label_t2 > 0)
    target = (built2 & ~built1).astype(np.int64)
    if cfg["data"]["demolition"] == "ignore":
        valid = valid & ~(built1 & ~built2)
    target[~valid] = ignore
    return target


def remap_semantic(label, cfg):
    ignore = cfg["data"]["label_ignore_index"]
    out = label - 1
    out[label == 0] = ignore
    return out


def apply_augmentation(tensors, cfg, rng):
    if cfg["augment"]["rot90"]:
        k = rng.randint(0, 3)
        if k:
            tensors = [np.rot90(t, k, axes=(-2, -1)).copy() for t in tensors]
    if cfg["augment"]["hflip"] and rng.random() < 0.5:
        tensors = [np.flip(t, axis=-1).copy() for t in tensors]
    if cfg["augment"]["vflip"] and rng.random() < 0.5:
        tensors = [np.flip(t, axis=-2).copy() for t in tensors]
    return tensors

def worker_init(worker_id):
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    seed = info.seed % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)
    if hasattr(info.dataset, "rng"):
        info.dataset.rng = random.Random(seed)


class LabelledPairDataset(Dataset):
    def __init__(self, cfg, patch_index, split, augment=False, epoch_length=None):
        self.cfg = cfg
        self.index = patch_index
        self.split = split
        self.augment = augment
        self.reader = RasterReader(cfg)
        self.rng = random.Random(cfg["train"]["seed"])
        self.modalities = cfg["model"]["modalities"]
        self.samples = self.enumerate_samples()
        if not self.samples:
            raise ValueError(f"no_labelled_samples_for_split={split}")
        self.weights = self.compute_weights()
        self.epoch_length = epoch_length or len(self.samples)

    def selected_blocks(self):
        scfg = self.cfg["sampling"]
        fraction = scfg.get("labelled_block_fraction", 1.0)
        if self.split != "train" or fraction >= 1.0:
            return None
        blocks = self.index.blocks_of_split(self.split)
        rng = random.Random(scfg.get("label_subset_seed", 0))
        rng.shuffle(blocks)
        n = max(1, int(round(fraction * len(blocks))))
        return set(blocks[:n])

    def enumerate_samples(self):
        cfg = self.cfg
        years = cfg["data"]["supervised_years"]
        month = cfg["data"]["label_month"]
        samples = []
        blocks = self.selected_blocks()
        for patch_id in self.index.patch_ids(self.split):
            if blocks is not None and self.index.block_of[patch_id] not in blocks:
                continue
            usable_years = []
            for year in years:
                if not self.index.label_ok(patch_id, year):
                    continue
                if "s2" in self.modalities and not self.index.s2_ok(patch_id, year, month):
                    continue
                usable_years.append(year)
            for y1, y2 in combinations(usable_years, 2):
                samples.append((patch_id, y1, y2))
        return samples

    def compute_weights(self):
        cfg = self.cfg["sampling"]
        primary = cfg["weight_field"]
        secondary = cfg["weight_secondary"]
        scale = cfg["weight_secondary_scale"]
        base = cfg["base_probability"]
        weights = []
        for patch_id, y1, y2 in self.samples:
            w = base
            for year in (y1, y2):
                row = self.index.stats_of.get((patch_id, year))
                if row is None:
                    continue
                w += float(getattr(row, primary, 0.0) or 0.0)
                w += scale * float(getattr(row, secondary, 0.0) or 0.0)
            weights.append(w)
        return np.asarray(weights, dtype=np.float64)

    def sampler_weights(self):
        return self.weights

    def __len__(self):
        return self.epoch_length

    def __getitem__(self, idx):
        patch_id, y1, y2 = self.samples[idx % len(self.samples)]
        return self.load(patch_id, y1, y2)

    def load(self, patch_id, y1, y2):
        cfg = self.cfg
        month = cfg["data"]["label_month"]
        item = {"patch_id": patch_id, "year_t1": y1, "year_t2": y2}
        arrays = []
        keys = []
        for modality in self.modalities:
            reader = self.reader.read_s1 if modality == "s1" else self.reader.read_s2
            for tag, year in (("t1", y1), ("t2", y2)):
                arrays.append(reader(self.index, patch_id, year, month))
                keys.append(f"{modality}_{tag}")
        label_t1 = self.reader.read_label(self.index, patch_id, y1)
        label_t2 = self.reader.read_label(self.index, patch_id, y2)
        change = build_change_target(label_t1, label_t2, cfg)
        sem_t1 = remap_semantic(label_t1, cfg)
        sem_t2 = remap_semantic(label_t2, cfg)
        targets = [sem_t1, sem_t2, change]
        n_arrays = len(arrays)
        if self.augment:
            merged = apply_augmentation(arrays + targets, cfg, self.rng)
            arrays = merged[:n_arrays]
            targets = merged[n_arrays:]
        for key, arr in zip(keys, arrays):
            item[key] = torch.from_numpy(arr)
        item["sem_t1"] = torch.from_numpy(targets[0])
        item["sem_t2"] = torch.from_numpy(targets[1])
        item["change"] = torch.from_numpy(targets[2])
        return item


class UnlabelledPairDataset(Dataset):
    def __init__(self, cfg, patch_index, split="train", epoch_length=None):
        self.cfg = cfg
        self.index = patch_index
        self.split = split
        self.reader = RasterReader(cfg)
        self.rng = random.Random(cfg["train"]["seed"] + 1)
        self.pool = self.enumerate_pool()
        if not self.pool:
            raise ValueError("no_unlabelled_months_available")
        self.epoch_length = epoch_length or len(self.pool)

    def enumerate_pool(self):
        cfg = self.cfg
        label_month = cfg["data"]["label_month"]
        pool = {}
        for patch_id in self.index.patch_ids(self.split):
            months = []
            for year in cfg["data"]["unlabelled_years"]:
                for month in range(1, 13):
                    if month == label_month:
                        continue
                    if self.index.both_modalities_ok(patch_id, year, month):
                        months.append((year, month))
            if len(months) >= 2:
                pool[patch_id] = months
        return list(pool.items())

    def __len__(self):
        return self.epoch_length

    def __getitem__(self, idx):
        patch_id, months = self.pool[idx % len(self.pool)]
        m1, m2 = self.pick_pair(months)
        item = {"patch_id": patch_id}
        for tag, (year, month) in (("t1", m1), ("t2", m2)):
            item[f"s1_{tag}"] = torch.from_numpy(
                self.reader.read_s1(self.index, patch_id, year, month)
            )
            item[f"s2_{tag}"] = torch.from_numpy(
                self.reader.read_s2(self.index, patch_id, year, month)
            )
        return item

    def pick_pair(self, months):
        mode = self.cfg["data"]["unlabelled_pairing"]
        if mode == "random_same_year":
            years = {}
            for year, month in months:
                years.setdefault(year, []).append((year, month))
            candidates = [v for v in years.values() if len(v) >= 2]
            if candidates:
                chosen = self.rng.choice(candidates)
                return tuple(self.rng.sample(chosen, 2))
        m1, m2 = self.rng.sample(months, 2)
        return m1, m2


def assert_train_only(dataset, patch_index):
    bad = [pid for pid, _ in dataset.pool if patch_index.split_of[pid] != "train"]
    if bad:
        raise AssertionError(f"unlabelled_pool_contains_non_train_patches={len(bad)}")