"""CUORE-like bolometer pulses: reader (validation/readers contract) and regression view (validation_regression
contract: ``iter_regression`` yields ``(positions, inputs, {"log_scale", "detector"})``).

* files: ``files.train`` / ``files.test`` glob patterns under the data folder, each sorted lexicographically and
  concatenated (MJD convention);
* selection: CLEAN pulses only (``fields.clean == clean_value``) in every split (user 2026-11-03); pileup never enters;
* split: test = all rows of the test files in order; train/validation = ``default_rng(seed).permutation`` of all rows
  of the train files, first ``round(validation_fraction * N)`` validation, rest train, then the clean selection inside
  each split (canonical order = permutation order, as in readers/mjd.py);
* event_id: ``CUORE::<file>::row=<row>::id=<stored event id>``;
* target: ``fields.energy_keV`` read as float64;
* input: float32 ``[B, 1, n_samples]``, ``preprocessing.normalization``:
  ``file`` -> (W - stored offset) / stored scale (the data provider's normalizationEquation);
  ``max_abs`` -> (W - mean of first baseline_samples) / max |.| (MJD convention);
* log_scale = log(scale) and the channel index go to the regression head only, never to the encoder.

``label`` in the table is 1 for every row (all rows are clean; 1 = the kept class, the readers' convention) and
``group`` is "clean"; both exist only to satisfy the reader contract.
"""
from __future__ import annotations

import numpy as np
import h5py

from validation.readers.common import Reader

from .config import DATASET, data_root, load_benchmark, require


class CUOREReader(Reader):
    name = DATASET
    signal_group = "clean"
    background_group = "pileup"

    def __init__(self, root=None, benchmark: dict | None = None):
        self.benchmark = benchmark or load_benchmark()
        self.spec = self.benchmark["datasets"][DATASET]
        self.fields = self.spec["fields"]
        super().__init__(root if root is not None else data_root(self.spec))
        self.channels = None if not self.fields.get("channel") else np.asarray(self.spec["channels"], dtype=np.int64)
        self._tables = {}

    # ------------------------------------------------------------------------------------ files
    def _files(self, which):
        files = sorted({p for pat in self.spec["files"][which] for p in self.root.glob(pat)})
        if not files:
            raise FileNotFoundError(f"cuore: no {which} files matching {self.spec['files'][which]} in {self.root}")
        return files

    def train_files(self):
        return self._files("train")

    def test_files(self):
        return self._files("test")

    def files_of(self, split):
        return self.test_files() if split == "test" else self.train_files()

    # ------------------------------------------------------------------------------------ table
    def _read_meta(self, files):
        f_ = self.fields
        ids, clean, energy, chan, file_idx, rows, stored = [], [], [], [], [], [], []
        for k, path in enumerate(files):
            with h5py.File(path, "r") as f:
                for key in (f_["waveform"], f_["event_id"], f_["clean"], f_["energy_keV"]) + ((f_["channel"],) if f_.get("channel") else ()):
                    if key not in f:
                        raise KeyError(f"cuore: {path.name} has no dataset {key!r} (benchmark.json fields)")
                n = f[f_["waveform"]].shape[0]
                sid = np.asarray(f[f_["event_id"]][()], dtype=np.int64).reshape(-1)
                clean.append(np.asarray(f[f_["clean"]][()]).reshape(-1) == self.spec["clean_value"])
                energy.append(np.asarray(f[f_["energy_keV"]][()], dtype=np.float64).reshape(-1))
                if f_.get("channel"):
                    chan.append(np.asarray(f[f_["channel"]][()], dtype=np.int64).reshape(-1))
            for arr in (sid, clean[-1], energy[-1]) + ((chan[-1],) if chan else ()):
                if len(arr) != n:
                    raise ValueError(f"cuore: {path.name} field lengths differ from the waveform count {n}")
            stored.append(sid); rows.append(np.arange(n, dtype=np.int64)); file_idx.append(np.full(n, k, dtype=np.int64))
            ids.append(np.array([f"CUORE::{path.name}::row={r}::id={i}" for r, i in zip(range(n), sid)], dtype=str))
        meta = {"event_id": np.concatenate(ids), "clean": np.concatenate(clean), "energy_keV": np.concatenate(energy),
                "file_index": np.concatenate(file_idx), "row": np.concatenate(rows), "stored_event_id": np.concatenate(stored)}
        if chan:
            c = np.concatenate(chan); idx = np.searchsorted(self.channels, c)
            ok = (idx < len(self.channels)) & (self.channels[np.minimum(idx, len(self.channels) - 1)] == c)
            if not ok.all():
                raise ValueError(f"cuore: channel ids not in benchmark.json channels: {np.unique(c[~ok])[:20]}")
            meta["detector"] = idx.astype(np.int64)
        else:
            meta["detector"] = np.zeros(len(meta["event_id"]), dtype=np.int64)
        return meta

    def split_positions(self, split, n_rows):
        """Row positions (into the concatenated files) of ``split`` before the clean selection."""
        if split == "test":
            return np.arange(n_rows)
        sp = self.spec["split"]
        perm = np.random.default_rng(sp["seed"]).permutation(n_rows)
        n_val = int(round(sp["validation_fraction"] * n_rows))
        if split == "validation":
            return perm[:n_val]
        if split == "train":
            return perm[n_val:]
        raise ValueError(split)

    def table(self, split: str) -> dict:
        if split in self._tables:
            return self._tables[split]
        require(self.spec, "table")
        files = self.files_of(split)
        meta = self._read_meta(files)
        sel = self.split_positions(split, len(meta["event_id"]))
        sel = sel[meta["clean"][sel]]
        t = {k: v[sel] for k, v in meta.items() if k != "clean"}
        t["label"] = np.ones(len(sel), dtype=np.int8)
        t["group"] = np.full(len(sel), self.signal_group)
        t["file"] = np.array([f.name for f in files], dtype=str)[t["file_index"]]
        self._tables[split] = self.check_table(t)
        return self._tables[split]

    # ------------------------------------------------------------------------------------ inputs
    def preprocess(self, raw, offset=None, scale=None):
        """raw [B, n_samples] -> (float32 [B, 1, n_samples], scale float64 [B]). ``offset``/``scale`` are the stored
        per-event fields, used when preprocessing.normalization == 'file'."""
        pp = self.spec["preprocessing"]
        w = np.asarray(raw, dtype=np.float64)
        if pp["normalization"] == "file":
            if offset is None or scale is None:
                raise ValueError("normalization 'file' needs the stored offset and scale")
            off = np.asarray(offset, dtype=np.float64).reshape(-1, 1); s = np.asarray(scale, dtype=np.float64).reshape(-1)
        elif pp["normalization"] == "max_abs":
            off = w[:, :pp["baseline_samples"]].mean(axis=1, keepdims=True); s = np.abs(w - off).max(axis=1)
        else:
            raise ValueError(f"unknown preprocessing.normalization {pp['normalization']!r}")
        x = w - off
        x = np.divide(x, s[:, None], out=x, where=s[:, None] > 0)
        return x.astype(np.float32)[:, None, :], s

    def _iter(self, split, batch_size, indices, table):
        t = self.table(split) if table is None else table
        pos = np.arange(len(t["event_id"])) if indices is None else np.asarray(indices)
        files = self.files_of(split); f_ = self.fields
        order = np.lexsort((t["row"][pos], t["file_index"][pos])); pos = pos[order]   # each file once, in row order
        for k in np.unique(t["file_index"][pos]):
            here = pos[t["file_index"][pos] == k]
            with h5py.File(files[k], "r") as f:
                for start in range(0, len(here), batch_size):
                    p = here[start:start + batch_size]; r = t["row"][p]
                    srt = np.argsort(r); inv = np.argsort(srt); rs = r[srt]     # h5py needs increasing indices
                    raw = f[f_["waveform"]][rs][inv]
                    off = f[f_["offset"]][rs][inv] if f_.get("offset") in f else None
                    sc = f[f_["scale"]][rs][inv] if f_.get("scale") in f else None
                    x, scale = self.preprocess(raw, off, sc)
                    yield p, x, scale

    def iter_inputs(self, split: str, batch_size: int = 256, indices=None, table=None):
        for p, x, _ in self._iter(split, batch_size, indices, table):
            yield p, x


def _log_scale(scale):
    s = np.asarray(scale, dtype=np.float64).reshape(-1)
    return np.log(np.where(s > 0, s, 1.0)).astype(np.float32)


class CUORERegression(CUOREReader):
    def iter_regression(self, split, batch_size=256, indices=None, table=None):
        t = self.table(split) if table is None else table
        for p, x, scale in self._iter(split, batch_size, indices, t):
            yield p, x, {"log_scale": _log_scale(scale), "detector": t["detector"][p]}


def get_view(dataset=DATASET, root=None, benchmark=None):
    if dataset != DATASET:
        raise ValueError(f"validation_cuore serves only {DATASET!r}, got {dataset!r}")
    return CUORERegression(root, benchmark)


def n_detectors(spec) -> int:
    return len(spec["channels"]) if spec["fields"].get("channel") else 1
