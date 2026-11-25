"""EEG <-> peripheral physiology: contrastive pre-training (Stage 1) and emotion probes (Stage 2).

Research question (whole project): does a latent space learned *without labels*,
by contrastively aligning EEG with peripheral physiology (ECG, GSR, respiration,
pupil), encode self-reported arousal/valence -- and emotional state rather than
participant or video identity?

CONFIG["stage"] chooses what process() runs:

Stage 2 (current): the run-2 encoders, frozen (checkpoints/run2/encoders.pt, split.json).
  1. loads every emotion-video recording (days 1 and 2) with the checkpoint's own settings;
  2. confirms the checkpoint reproduces run 2's retrieval, then runs artefact checks:
     ECG shifted by half a heartbeat, EEG high-passed at 1 Hz, video-level retrieval;
  3. averages window features per video trial and fits ridge probes for arousal and
     valence: trained on pretrain participants, penalty chosen on selection
     participants, scored on validation participants, also with half the video
     themes held out; baselines = random-weight encoder, EEG band power, body statistics;
  4. identity probes: video theme (new people) and participant (day 1 -> day 2).
  Outputs: config.json, windows_index.csv, stage2_trials.csv, stage2_trial_features.npz,
  stage2_probes.csv, stage2_identity.csv, stage2_results.json, summary.json, run.log.

Stage 1 (GPU runs 1 and 2, produced checkpoints/run2/; code unchanged, not run in Stage 2):
  1. discovers emotion-video (and optional resting-state) recordings,
  2. reads only the needed channels, resamples, robust-normalises, flags defects,
  3. cuts synchronous windows: 4 s EEG / 6 s peripheral, starting together,
  4. trains two small encoders with a symmetric InfoNCE loss whose negatives are
     restricted to the *same participant* and exclude time-overlapping windows,
  5. reports cross-modal retrieval on held-out participants, against chance, a
     >= 20 s misalignment control and an untrained (random-weight) encoder.

Run 2 changes (after run 1 overfitted from about epoch 12 and shipped the
last-epoch weights):
  * a "selection" group of pre-training participants (never trained on) picks
    the checkpoint and stops training early; encoders.pt is the best epoch,
    encoders_last.pt the last one. Validation participants stay untouched;
  * augmentation: shared random time shift of both windows, EEG channel dropout,
    peripheral modality dropout; stronger weight decay;
  * day 2 added (run 1 loaded all of day 1 in 75 s), 64 windows per participant
    block (more negatives per query);
  * ablation diagnostics: retrieval with each body signal / the eye-adjacent EEG
    channels removed, to show what the matching relies on.

No label is used for training. labels_train.csv is read only to (a) exclude the
held-out TESTSUBJECT participants and (b) attach the video identifier to each
window, which Stage 2 needs for its splits.

Stage 1 outputs: config.json, split.json, windows_index.csv, metrics.csv,
training_curves.png, encoders.pt (best epoch), encoders_last.pt, encoders_init.pt, retrieval.json,
retrieval_per_participant.csv, embeddings.npz, summary.json, run.log.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import multiprocessing as mp
import os
import random
import re
import sys
import time
from concurrent.futures import (ProcessPoolExecutor, ThreadPoolExecutor,
                                as_completed)
from concurrent.futures import TimeoutError as FuturesTimeout
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "starting_notebooks"))
from bdf_loader import uV_to_uS  # noqa: E402  (the dataset's own GSR calibration)

# --------------------------------------------------------------------------- #
# Configuration: every tunable value lives here and is saved to config.json.  #
# --------------------------------------------------------------------------- #
CONFIG = {
    # Which stage process() runs. 1 = contrastive pre-training (GPU runs 1 and 2);
    # 2 = probes for arousal / valence on the frozen run-2 encoders. Stage 1 code is
    # kept unchanged below and runs again by setting this back to 1.
    "stage": 2,
    "seed": 0,
    # Data selection
    "source": "PREPROCESSED",          # falls back to CURATED only if absent
    "use_day2": True,                  # run 1 loaded all 580 day-1 files in 75 s (~1 GB/s)
    "use_resting": True,               # resting-state windows are train-only
    "eval_days": [1],                  # retrieval reported on day-1 video windows (comparable to run 1)
    "video_start_marker_min": 10100,   # markers.csv: >= 10100 are video starts
    # The 62 electrodes of the record maps (T9/T10 of the loader fallback are absent).
    "eeg_channels": [
        "Fp1", "Fp2", "F9", "F7", "F3", "Fz", "F4", "F8", "F10", "FC5", "FC1",
        "FC2", "FC6", "T7", "C3", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "P9",
        "P7", "P3", "Pz", "P4", "P8", "P10", "O1", "O2", "AF7", "AF3", "AF4",
        "AF8", "F5", "F1", "F2", "F6", "FC3", "FCz", "FC4", "C5", "C1", "C2",
        "C6", "CP3", "CP4", "P5", "P1", "P2", "P6", "PO5", "PO3", "PO4", "PO6",
        "FT7", "FT8", "TP7", "TP8", "PO7", "PO8", "POz",
    ],
    # Peripheral modalities fed to the model (drop one here for Stage 3 ablations).
    "periph_modalities": ["ECG", "GSR", "Resp", "Pupil"],
    # Resampling (integer up/down factors from 1000 Hz)
    "eeg_fs": 125,
    "periph_fs": 50,
    "pupil_interp_fs": 200,            # gaze samples -> uniform grid -> periph_fs
    "ecg_highpass_hz": 0.5,
    # Windowing
    "eeg_win_s": 4.0,
    "stride_s": 2.0,
    "periph_win_s": 6.0,
    "periph_lag_s": 0.0,
    # Normalisation / quality
    "clip_z": 10.0,
    "eeg_clip_frac": 0.01,             # > 1 % of samples at min/max -> clipped
    "max_bad_eeg_frac": 0.5,           # more bad electrodes -> skip recording
    "bad_window_frac": 0.2,            # > 20 % bad samples -> modality masked
    "min_good_frac_recording": 0.1,    # < 10 % good samples -> modality off
    "report_bad_frac": 0.05,           # log a modality defect above 5 %
    "gsr_calibration_uS": [1.0, 40.0], # uV_to_uS clamps to 1000/1000..1000/25
    "pupil_valid_mm": [0.5, 10.0],
    "pupil_max_gap_s": 0.25,
    # Loading
    "n_workers": 16,
    # Model
    "eeg_F1": 32, "eeg_D": 2, "eeg_F2": 128, "eeg_kernel": 63,
    "periph_widths": [32, 64, 128, 128],
    "feat_dim": 128,
    "proj_dim": 64,
    "dropout": 0.25,
    "temperature_init": 0.07,
    # Optimisation / batching (K participants x M windows per batch)
    "K_participants": 16,
    "M_windows": 64,                   # run 1: 32 -> only ~31 negatives per query vs ~170 at evaluation
    "min_chunk": 8,
    "mask_same_trial": False,          # True: also drop non-overlapping same-video negatives
    "lr": 1e-3,
    "weight_decay": 5e-2,              # run 1: 1e-2, overfitted from about epoch 12
    "warmup_steps": 100,
    "grad_clip": 1.0,
    "max_epochs": 60,
    # Augmentation (training batches only)
    "augment": True,
    "aug_jitter_s": 1.0,               # shift EEG and body windows together by up to +/- 1 s
    "aug_chan_drop": 0.1,              # zero each EEG channel with this probability
    "aug_mod_drop": 0.25,              # mask each body signal with this probability (>= 1 kept)
    # Checkpoint selection / early stopping on "selection" participants (taken from
    # the pre-training side, never trained on; validation participants stay untouched)
    "sel_frac": 0.1,
    "patience_epochs": 10,
    "min_delta": 1e-3,                 # on the mean rank percentile (lower is better)
    # Splits and evaluation
    "val_frac": 0.2,
    "misalign_shift_s": 20.0,
    "recall_ks": [1, 5],
    "save_embeddings": True,
    # Ablation: electrodes nearest the eyes (blink / eye-movement artefacts)
    "ablate_eeg_frontal": ["Fp1", "Fp2", "AF7", "AF3", "AF4", "AF8", "F9", "F10", "F7", "F8"],
    # ---- Stage 2 only -----------------------------------------------------------
    # Committed with the code (habs submit ships the git archive; out/ never reaches the GPU).
    "s2_checkpoint": "checkpoints/run2/encoders.pt",
    "s2_split": "checkpoints/run2/split.json",
    "s2_expected_val_rank_pct": 0.3229,   # run 2 retrieval.json, to confirm the checkpoint loads right
    "s2_targets": ["rating_arousal", "rating_valence"],
    "s2_ridge_alphas": [1.0, 10.0, 100.0, 1e3, 1e4, 1e5],
    "s2_ridge_alpha_default": 100.0,      # used only when there is no selection participant
    "s2_theme_holdout_frac": 0.5,         # video themes held out entirely for the strict test
    "s2_min_trials_per_participant": 5,   # for within-participant correlations
    "s2_bootstrap": 2000,                 # resamples of participants for confidence intervals
    "s2_bands": {"delta": [1, 4], "theta": [4, 8], "alpha": [8, 13], "beta": [13, 30], "gamma": [30, 45]},
    # Artefact checks on the validation windows
    "s2_checks": True,
    "s2_ecg_shift_s": 0.4,                # about half a heartbeat
    "s2_eeg_highpass_hz": 1.0,            # removes slow (sweat) drifts from the EEG
    # Time budget (the GPU job is killed at 1 h)
    "time_budget_s": 50 * 60,
    "load_budget_frac": 0.4,
    "eval_reserve_s": 240,
    # Run mode is inferred from the data: few recordings -> smoke test.
    "smoke_max_recordings": 20,
    "smoke_overrides": {"max_epochs": 2, "K_participants": 2, "M_windows": 32,
                        "warmup_steps": 2, "eval_reserve_s": 0, "n_workers": 4},
}

ALL_MODALITIES = ["ECG", "GSR", "Resp", "Pupil"]   # storage order of peripheral data
TO_UV = {"V": 1e6, "mV": 1e3, "uV": 1.0, "µV": 1.0, "μV": 1.0, "nV": 1e-3}
FILE_RE = re.compile(r"^(P\d+)_day-(\d+)_task-([a-z-]+)_multimodal$")

log = logging.getLogger("stage1")


class Unusable(Exception):
    """A recording that loaded but cannot be used (reason in the message)."""


# --------------------------------------------------------------------------- #
# Small utilities                                                             #
# --------------------------------------------------------------------------- #
def _setup_logging(out_dir: Path) -> None:
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.FileHandler(out_dir / "run.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _n_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _pid_key(pid: str) -> int:
    digits = re.sub(r"\D", "", pid)
    return int(digits) if digits else 0


def _resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    """Anti-aliased integer-ratio resampling (scipy.signal.resample_poly)."""
    from scipy.signal import resample_poly
    g = math.gcd(int(fs_in), int(fs_out))
    return resample_poly(x, int(fs_out) // g, int(fs_in) // g).astype(np.float32)


def _block_frac(mask: np.ndarray, factor: int, n_out: int) -> np.ndarray:
    """Fraction of True per block of `factor` samples, padded to n_out blocks."""
    pad = n_out * factor - len(mask)
    m = np.concatenate([mask, np.ones(pad, bool)]) if pad > 0 else mask[: n_out * factor]
    return m.reshape(n_out, factor).mean(axis=1)


def _bad_samples(x: np.ndarray) -> np.ndarray:
    """Samples that are non-finite, at the recording's min/max, or flat (equal to a neighbour)."""
    bad = ~np.isfinite(x)
    if bad.all():
        return bad
    xf = x[~bad]
    lo, hi = float(xf.min()), float(xf.max())
    tol = 1e-9 * max(hi - lo, 1e-12)
    bad |= (x <= lo + tol) | (x >= hi - tol)
    same = np.diff(x) == 0
    bad[1:] |= same
    bad[:-1] |= same
    return bad


def _robust_z(x: np.ndarray, good: np.ndarray | None, clip: float):
    """Median/IQR z-score using only `good` samples; returns (z, ok). ok=False if flat."""
    v = x if good is None else x[good]
    v = v[np.isfinite(v)]
    if v.size < 10:
        return np.zeros_like(x), False
    med = float(np.median(v))
    q75, q25 = np.percentile(v, [75, 25])
    scale = (q75 - q25) / 1.349
    if not np.isfinite(scale) or scale < 1e-9:
        scale = float(np.std(v))
    if not np.isfinite(scale) or scale < 1e-9:
        return np.zeros_like(x), False
    z = np.clip((x - med) / scale, -clip, clip)
    z[~np.isfinite(z)] = 0.0
    return z.astype(np.float32), True


# --------------------------------------------------------------------------- #
# Tables: test subjects, video lookup, markers                                #
# --------------------------------------------------------------------------- #
def _read_tables(data_dir: Path) -> dict:
    """TESTSUBJECT ids, (participant, day, start_marker) -> video lookup, video end markers."""
    out = {"test_ids": set(), "video_lookup": {}, "end_marker": {}, "notes": []}
    for name in ("labels_train.csv", "participants_train.csv"):
        p = data_dir / name
        if not p.is_file():
            out["notes"].append(f"{name} not found")
            continue
        t = pd.read_csv(p, dtype=str)
        is_test = (t == "TESTSUBJECT").any(axis=1)
        out["test_ids"] |= set(t.loc[is_test, "participant_id"].str.strip())
        if name == "labels_train.csv":
            t = t.dropna(subset=["participant_id", "day", "start_marker"])
            dup = 0
            for row in t.itertuples(index=False):
                try:
                    key = (row.participant_id.strip(), int(float(row.day)), int(float(row.start_marker)))
                except ValueError:
                    continue
                if key in out["video_lookup"]:
                    dup += 1
                    continue
                out["video_lookup"][key] = (row.video, getattr(row, "video_theme", None))
            if dup:
                out["notes"].append(f"labels_train.csv: {dup} duplicate (participant, day, start_marker) keys ignored")
    mk = data_dir / "markers.csv"
    if not mk.is_file():
        mk = REPO / "starting_notebooks" / "markers.csv"
    markers = pd.read_csv(mk)
    out["end_marker"] = {int(s): int(e) for s, e in zip(markers["Start Marker"], markers["End Marker"])}
    out["markers_path"] = str(mk)
    return out


# --------------------------------------------------------------------------- #
# Discovery                                                                   #
# --------------------------------------------------------------------------- #
def discover_recordings(data_dir: Path, cfg: dict, test_ids: set) -> tuple[list[dict], dict]:
    """Glob the multimodal BDFs under data_dir/<source>, keep the selected tasks/days.

    The artefact task is always excluded (deliberate blinks/movements would give
    the contrastive objective a trivial shortcut). Returns recordings sorted by
    participant number, day and task, plus a dict of discovery counts.
    """
    root = data_dir / cfg["source"]
    if not any(root.glob("P*/*_multimodal.bdf")):
        alt = data_dir / ("CURATED" if cfg["source"] != "CURATED" else "PREPROCESSED")
        log.warning("no BDFs under %s; falling back to %s", root, alt)
        root = alt
    days = {1, 2} if cfg["use_day2"] else {1}
    tasks = {"emotion-video"} | ({"resting-state"} if cfg["use_resting"] else set())
    info = {"root": str(root), "all_bdfs": 0, "by_task_day": {}, "excluded": {}}
    recs = []
    for bdf in sorted(root.glob("P*/P*_multimodal.bdf")):
        m = FILE_RE.match(bdf.stem)
        info["all_bdfs"] += 1
        if not m:
            info["excluded"]["unparsed_name"] = info["excluded"].get("unparsed_name", 0) + 1
            continue
        pid, day, task = m.group(1), int(m.group(2)), m.group(3)
        key = f"{task}/day-{day}"
        info["by_task_day"][key] = info["by_task_day"].get(key, 0) + 1
        reason = None
        if task == "artefact":
            reason = "artefact_task"
        elif task not in tasks:
            reason = f"task_not_selected:{task}"
        elif day not in days:
            reason = f"day_not_selected:{day}"
        elif pid in test_ids:
            reason = "TESTSUBJECT"
        elif not bdf.with_suffix(".record_map").is_file():
            reason = "missing_record_map"
        if reason:
            info["excluded"][reason] = info["excluded"].get(reason, 0) + 1
            continue
        meta = [bdf.parent / f"{pid}_day-{day}_metadata.json",
                data_dir / "CURATED" / pid / f"{pid}_day-{day}_metadata.json"]
        recs.append({
            "rec_id": bdf.stem, "participant_id": pid, "day": day, "task": task,
            "bdf": str(bdf), "record_map": str(bdf.with_suffix(".record_map")),
            "metadata": [str(p) for p in meta],
            "size_mb": bdf.stat().st_size / 1e6,
        })
    task_order = {"emotion-video": 0, "resting-state": 1}
    recs.sort(key=lambda r: (_pid_key(r["participant_id"]), r["day"], task_order.get(r["task"], 9)))
    info["selected"] = len(recs)
    info["selected_by_task"] = pd.Series([r["task"] for r in recs]).value_counts().to_dict() if recs else {}
    return recs, info


# --------------------------------------------------------------------------- #
# Loading one recording (runs in a worker process)                            #
# --------------------------------------------------------------------------- #
def _channel_groups(record_map: dict):
    """Record-map groups -> {record_type_lower: [(bdf_index, name)]}, plus the gaze group."""
    groups, gaze = {}, None
    for stream in record_map["stream_map"].values():
        for gname, spec in stream.items():
            if gname.lower() in {"bdf annotations", "edf annotations"}:
                continue
            corr = spec.get("correction", {})
            if "channel_ranges" in spec:
                a, b = spec["channel_ranges"]
                idxs = list(range(int(a), int(b) + 1))
            else:
                idxs = list(spec.get("channel_indices", []))
            names = [c.get("name", "") for c in corr.get("Channels", [])]
            if len(names) != len(idxs):
                names = [""] * len(idxs)
            rtype = str(corr.get("RecordType", gname)).lower()
            if rtype == "oculometry":
                gaze = (idxs, names, corr)
            else:
                groups.setdefault(rtype, []).extend(zip(idxs, names))
    return groups, gaze


def _video_intervals(bdf: str, end_marker: dict, min_code: int) -> list[tuple]:
    """Video (start_s, end_s, start_code) from BDF annotations, as in multimodal_ai.ipynb."""
    import mne
    raw = mne.io.read_raw_bdf(bdf, preload=False, verbose="ERROR")
    ev = pd.DataFrame({"time": raw.annotations.onset - raw.first_time,
                       "code": pd.to_numeric(pd.Series(raw.annotations.description), errors="coerce")})
    try:
        raw.close()
    except Exception:
        pass
    ev = ev.dropna().reset_index(drop=True)
    pairs = []
    for i in range(len(ev) - 1):
        code, nxt = int(ev.code[i]), ev.code[i + 1]
        if code >= min_code and code in end_marker and nxt == end_marker[code] and ev.time[i + 1] > ev.time[i]:
            pairs.append((float(ev.time[i]), float(ev.time[i + 1]), code))
    return pairs


def _metadata_events(rec: dict) -> list[tuple] | None:
    """(marker_id, segment-relative onset, media_file) of emotion-video events, or None."""
    for p in rec["metadata"]:
        p = Path(p)
        if not p.is_file():
            continue
        meta = json.loads(p.read_text(encoding="utf-8"))
        seg = meta.get("dataset_export", {}).get("segments", {}).get(rec["task"])
        if not seg:
            return None
        origin = float(seg["metadata_time_origin_s"])
        return [(int(e["marker_id"]), float(e["onset_s"]) - origin, e.get("media_file"))
                for e in meta.get("events", []) if e.get("trial_type") == "emotion_video"]
    return None


def load_recording(rec: dict, cfg: dict) -> dict:
    """Load one recording into float16 segments + per-window metadata. Never raises.

    Reads the file once (_BDFSinglePass, verified against pyedflib), then decodes
    only the 62 EEG electrodes, ECG, respiration, GSR and the two pupil channels,
    one at a time, resampling each straight away (EEG to
    cfg['eeg_fs'], peripheral to cfg['periph_fs']). Gaze-rate pupil samples are
    placed on the master timeline exactly as bdf_loader.load_bdf does, then
    interpolated. Defects are flagged per channel (EEG) and per sample/window
    (peripheral). Emotion-video: one segment per video, windows inside the
    video; resting-state: one segment, continuous windows.
    """
    t0 = time.time()
    res = {"rec": rec, "ok": False, "reason": None, "reader": None, "defects": [], "segments": [],
           "n_trials": 0, "meta_dt": [], "load_s": None}
    try:
        _load_into(rec, cfg, res)
        res["ok"] = True
    except Exception as exc:  # a bad file is logged and skipped, never fatal
        res["reason"] = f"{type(exc).__name__}: {exc}"
        res["segments"] = []
    res["load_s"] = time.time() - t0
    return res


def _load_job(args):
    return load_recording(*args)


class _BDFSinglePass:
    """Reads a BDF file with ONE sequential read and decodes channels from memory.

    pyedflib.readSignal walks the whole interleaved file once per channel (67
    passes for the channels used here), which dominates loading time and would be
    slow on a network mount. This decodes the standard EDF/BDF layout (24-bit
    little-endian samples; physical = pmin + (digital - dmin) * (pmax - pmin) /
    (dmax - dmin)). Indices are raw header indices, as in the record map.
    _load_into verifies it against pyedflib on two channels and falls back if
    they disagree.
    """

    kind = "single_pass"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._data = None          # release the file bytes

    def __init__(self, path: str):
        raw = np.fromfile(path, dtype=np.uint8)
        head = bytes(raw[:256]).decode("latin-1")
        ns = int(head[252:256])
        rec_dur = float(head[244:252])
        hdr = bytes(raw[256:256 + 256 * ns]).decode("latin-1")
        fields, pos = {}, 0
        for name, w in (("label", 16), ("trans", 80), ("dim", 8), ("pmin", 8), ("pmax", 8),
                        ("dmin", 8), ("dmax", 8), ("pre", 80), ("spr", 8), ("res", 32)):
            fields[name] = [hdr[pos + i * w: pos + (i + 1) * w].strip() for i in range(ns)]
            pos += ns * w
        self.spr = np.array([int(s) for s in fields["spr"]])
        rec_bytes = int(3 * self.spr.sum())
        hlen = 256 * (ns + 1)
        n_rec = (len(raw) - hlen) // rec_bytes
        self.labels = fields["label"]
        self.units = fields["dim"]
        self.rates = list(self.spr / rec_dur)
        self.nsamp = list(self.spr * n_rec)
        pmin, pmax = (np.array([float(v) for v in fields[k]]) for k in ("pmin", "pmax"))
        dmin, dmax = (np.array([float(v) for v in fields[k]]) for k in ("dmin", "dmax"))
        self._gain = (pmax - pmin) / (dmax - dmin)
        self._pmin, self._dmin = pmin, dmin
        self._off = np.concatenate([[0], np.cumsum(3 * self.spr)])
        self._data = raw[hlen: hlen + n_rec * rec_bytes].reshape(n_rec, rec_bytes)

    def readSignal(self, i: int, start: int = 0, n: int | None = None) -> np.ndarray:
        b = self._data[:, self._off[i]: self._off[i + 1]].reshape(-1, 3)
        stop = len(b) if n is None else min(len(b), start + n)
        b = b[start:stop].astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= (1 << 23), v - (1 << 24), v)
        return self._pmin[i] + (v - self._dmin[i]) * self._gain[i]


def _open_reader(path: str, check_idx: list[int]):
    """Single-pass reader, verified against pyedflib on `check_idx`; pyedflib if not equal."""
    import pyedflib
    fast = _BDFSinglePass(path)
    with pyedflib.EdfReader(path) as ref:
        ref_labels = ref.getSignalLabels()
        for i in check_idx:
            j = ref_labels.index(fast.labels[i]) if fast.labels[i] in ref_labels else None
            if j is None:
                break
            a, b = fast.readSignal(i, 0, 5000), ref.readSignal(j, 0, 5000)
            tol = 1e-6 * max(1.0, float(np.max(np.abs(b))))
            if a.shape != b.shape or not np.allclose(a, b, rtol=1e-7, atol=tol):
                break
        else:
            return fast
    del fast
    return _PyEDFReader(path)


class _PyEDFReader:
    """pyedflib fallback with the same interface (indices mapped by label)."""

    kind = "pyedflib_fallback"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._r.close()

    def __init__(self, path: str):
        import pyedflib
        self._r = pyedflib.EdfReader(path)
        self.labels = self._r.getSignalLabels()
        self.units = [self._r.getPhysicalDimension(i).strip() for i in range(self._r.signals_in_file)]
        self.rates = [self._r.getSampleFrequency(i) for i in range(self._r.signals_in_file)]
        self.nsamp = list(self._r.getNSamples())

    def readSignal(self, i, start=0, n=None):
        return self._r.readSignal(i, start, n)


def _load_into(rec: dict, cfg: dict, res: dict) -> None:
    import warnings
    from scipy.signal import butter, sosfiltfilt

    rmap = json.loads(Path(rec["record_map"]).read_text(encoding="utf-8"))
    groups, gaze = _channel_groups(rmap)
    defects = res["defects"]
    eeg_fs, per_fs, clip = cfg["eeg_fs"], cfg["periph_fs"], cfg["clip_z"]

    check = [groups["eeg"][0][0]] if groups.get("eeg") else []
    check += [groups["gsr"][0][0]] if groups.get("gsr") else []
    with _open_reader(rec["bdf"], check) as r:
        res["reader"] = r.kind
        labels = r.labels
        nsamp = r.nsamp
        rates = r.rates
        units = [u.strip() for u in r.units]

        eeg_map = {}
        for idx, name in groups.get("eeg", []):
            eeg_map[name or labels[idx]] = idx
            eeg_map.setdefault(labels[idx], idx)
        if not eeg_map:
            raise Unusable("no EEG group in record map")
        first = next(iter(eeg_map.values()))
        sfreq = int(round(rates[first]))
        total = rmap.get("TotalSamples")
        n_master = int(min(nsamp[first], total) if isinstance(total, int) and total > 0 else nsamp[first])
        dur_s = n_master / sfreq
        n_eeg = math.ceil(n_master * eeg_fs / sfreq)
        n_per = math.ceil(n_master * per_fs / sfreq)

        # ---- EEG: read channel by channel, decimate, robust z-score ----------
        chans = cfg["eeg_channels"]
        eeg = np.zeros((len(chans), n_eeg), np.float32)
        n_bad = 0
        for c, ch in enumerate(chans):
            idx = eeg_map.get(ch)
            if idx is None:
                defects.append({"channel": ch, "issue": "missing"}); n_bad += 1
                continue
            if units[idx] not in TO_UV:
                raise Unusable(f"unknown EEG unit {units[idx]!r} on {ch}")
            x = r.readSignal(idx, 0, n_master) * TO_UV[units[idx]]
            finite = np.isfinite(x)
            at_ext = np.mean((x <= np.nanmin(x)) | (x >= np.nanmax(x))) if finite.any() else 1.0
            x = np.where(finite, x, 0.0)
            z, ok = _robust_z(_resample(x - np.median(x), sfreq, eeg_fs)[:n_eeg], None, clip)
            if not ok:
                defects.append({"channel": ch, "issue": "flat"}); n_bad += 1
                continue
            if at_ext > cfg["eeg_clip_frac"]:
                defects.append({"channel": ch, "issue": "clipped", "frac": round(float(at_ext), 4)}); n_bad += 1
                continue
            eeg[c] = z
        if n_bad > cfg["max_bad_eeg_frac"] * len(chans):
            raise Unusable(f"{n_bad}/{len(chans)} EEG channels missing/flat/clipped")

        # ---- ECG / Resp / GSR at the master rate -----------------------------
        per = np.zeros((len(ALL_MODALITIES), n_per), np.float32)
        bad = np.ones((len(ALL_MODALITIES), n_per), bool)
        usable = np.zeros(len(ALL_MODALITIES), bool)
        factor = sfreq // per_fs

        def single(rtype):
            lst = groups.get(rtype, [])
            return lst[0][0] if lst else None

        for mod, rtype in [("ECG", "ecg"), ("Resp", "respiration"), ("GSR", "gsr")]:
            mi = ALL_MODALITIES.index(mod)
            idx = single(rtype)
            if idx is None or not np.isclose(rates[idx], sfreq):
                defects.append({"channel": mod, "issue": "missing"})
                continue
            x = r.readSignal(idx, 0, min(n_master, int(nsamp[idx])))
            x = np.pad(x, (0, n_master - len(x)), constant_values=np.nan)
            if mod == "GSR":
                x = uV_to_uS(x * TO_UV.get(units[idx], 1.0))
                lo, hi = cfg["gsr_calibration_uS"]
                b = _bad_samples(x) | (x <= lo + 1e-9) | (x >= hi - 1e-9)
            else:
                b = _bad_samples(x)
            fill = np.nanmedian(x[~b]) if (~b).any() else 0.0
            x = np.where(np.isfinite(x), x, fill) - fill
            if mod == "ECG":
                sos = butter(2, cfg["ecg_highpass_hz"], btype="highpass", fs=sfreq, output="sos")
                x = sosfiltfilt(sos, x)
            bad[mi] = _block_frac(b, factor, n_per) > 0.5
            per[mi] = _resample(x, sfreq, per_fs)[:n_per]

        # ---- Pupil: gaze-rate samples placed as in bdf_loader.load_bdf --------
        mi = ALL_MODALITIES.index("Pupil")
        pupil_idx = [i for i, nm in zip(*gaze[:2]) if "pupil" in (nm or labels[i]).lower()] if gaze else []
        if pupil_idx:
            corr = gaze[2]
            g_rate = float(corr.get("EffectiveSamplingFrequency", corr.get("SamplingFrequency", 0)))
            onset = float(corr.get("OnsetSeconds", 0.0))
            native = round(n_master * g_rate / sfreq)
            filler = round(onset * g_rate)
            onset_idx = min(max(round(onset * sfreq), 0), n_master - 1)
            if not (0 < g_rate < sfreq and 0 < native < n_master and filler < native):
                raise Unusable("inconsistent gaze rate/onset in record map")
            t_nat = np.linspace(onset_idx, n_master - 1, native - filler) / sfreq
            lo_mm, hi_mm = cfg["pupil_valid_mm"]
            eyes = []
            for idx in pupil_idx:
                v = r.readSignal(idx, 0, min(native, int(nsamp[idx])))
                v = np.pad(v, (0, native - len(v)), constant_values=np.nan)[filler:]
                ok = np.isfinite(v) & (v > lo_mm) & (v < hi_mm) & ~_bad_samples(v)
                eyes.append(np.where(ok, v, np.nan))
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # both eyes invalid -> NaN
                p = np.nanmean(np.vstack(eyes), axis=0)
            valid = np.isfinite(p)
            if valid.sum() > 10:
                fs_i = cfg["pupil_interp_fs"]
                n_i = math.ceil(n_master * fs_i / sfreq)
                t_i = np.arange(n_i) / fs_i
                tv, pv = t_nat[valid], p[valid]
                xi = np.interp(t_i, tv, pv)
                pos = np.clip(np.searchsorted(tv, t_i), 1, len(tv) - 1)
                gap = np.minimum(np.abs(t_i - tv[pos - 1]), np.abs(tv[pos] - t_i))
                b = gap > cfg["pupil_max_gap_s"]
                med = float(np.median(pv))
                bad[mi] = _block_frac(b, fs_i // per_fs, n_per) > 0.5
                per[mi] = _resample(xi - med, fs_i, per_fs)[:n_per]
            else:
                defects.append({"channel": "Pupil", "issue": "no valid samples"})
        else:
            defects.append({"channel": "Pupil", "issue": "missing"})

    # ---- Robust z per modality (good samples only), modality-level usability --
    for mi, mod in enumerate(ALL_MODALITIES):
        good = ~bad[mi]
        frac_bad = 1.0 - good.mean()
        if good.mean() < cfg["min_good_frac_recording"]:
            if frac_bad < 1.0 or mod not in {d["channel"] for d in defects}:
                defects.append({"channel": mod, "issue": "unusable_recording",
                                "bad_frac": round(float(frac_bad), 3)})
            per[mi] = 0.0
            continue
        z, ok = _robust_z(per[mi], good, clip)
        if not ok:
            defects.append({"channel": mod, "issue": "flat"})
            per[mi] = 0.0
            continue
        z[~good] = 0.0
        per[mi] = z
        usable[mi] = True
        if frac_bad > cfg["report_bad_frac"]:
            defects.append({"channel": mod, "issue": "flat/clipped samples (window-masked)",
                            "bad_frac": round(float(frac_bad), 3)})
    if not usable.any():
        raise Unusable("no usable peripheral modality")

    # ---- Windows ----------------------------------------------------------------
    We, Wp, lag, stride = cfg["eeg_win_s"], cfg["periph_win_s"], cfg["periph_lag_s"], cfg["stride_s"]
    Le, Lp = int(round(We * eeg_fs)), int(round(Wp * per_fs))

    def window(t):
        """Window starting at recording time t, or None if it leaves the recording."""
        if t + lag < 0 or t + We > dur_s or t + lag + Wp > dur_s:
            return None
        e0, p0 = int(round(t * eeg_fs)), int(round((t + lag) * per_fs))
        if e0 + Le > n_eeg or p0 + Lp > n_per:
            return None
        bad_frac = bad[:, p0:p0 + Lp].mean(axis=1)
        mask = usable & (bad_frac <= cfg["bad_window_frac"])
        if not mask.any():
            return None
        return {"e0": e0, "p0": p0, "te": e0 / eeg_fs, "tp": p0 / per_fs, "mask": mask}

    def add_segment(wins, **meta):
        wins = [w for w in wins if w is not None]
        if not wins:
            return
        es, ee = min(w["e0"] for w in wins), max(w["e0"] for w in wins) + Le
        ps, pe = min(w["p0"] for w in wins), max(w["p0"] for w in wins) + Lp
        for w in wins:
            w["e_off"], w["p_off"] = w.pop("e0") - es, w.pop("p0") - ps
        res["segments"].append({"eeg": eeg[:, es:ee].astype(np.float16),
                                "per": per[:, ps:pe].astype(np.float16),
                                "windows": wins, **meta})

    if rec["task"] == "emotion-video":
        pairs = _video_intervals(rec["bdf"], cfg["_end_marker"], cfg["video_start_marker_min"])
        if not pairs:
            raise Unusable("no video start/end marker pairs in annotations")
        res["n_trials"] = len(pairs)
        try:
            meta_ev = _metadata_events(rec)
        except Exception:
            meta_ev = None
        for k, (ts, te_, code) in enumerate(pairs):
            offs = []
            off = 0.0
            while off + We <= (te_ - ts) + 1e-6:
                offs.append(off)
                off += stride
            wins = []
            for off in offs:
                w = window(ts + off)
                if w is not None:
                    w["win_offset_s"] = off
                wins.append(w)
            meta_video, dt = None, None
            if meta_ev:
                cand = [(abs(on - ts), mf) for mid, on, mf in meta_ev if mid == code]
                if cand:
                    dt, mf = min(cand, key=lambda c: c[0])
                    meta_video = mf if dt < 1.0 else None
                    res["meta_dt"].append(dt)
            add_segment(wins, trial_idx=k, start_marker=code, trial_onset_s=ts,
                        trial_end_s=te_, meta_video=meta_video)
    else:
        wins, t = [], 0.0
        while t + max(We, lag + Wp) <= dur_s + 1e-9:
            w = window(t)
            if w is not None:
                w["win_offset_s"] = t
            wins.append(w)
            t += stride
        add_segment(wins, trial_idx=-1, start_marker=-1, trial_onset_s=0.0,
                    trial_end_s=dur_s, meta_video=None)
    if not res["segments"]:
        raise Unusable("no valid windows")


# --------------------------------------------------------------------------- #
# Parallel loading with a time budget and a deterministic loaded prefix       #
# --------------------------------------------------------------------------- #
def load_all(recs: list[dict], cfg: dict, deadline: float) -> tuple[list[dict], dict]:
    """Load recordings in parallel (process pool, thread-pool fallback).

    Files are submitted in sorted participant order. If the loading deadline is
    hit, pending files are cancelled and only the *contiguous prefix* of the
    sorted list is kept (files completed beyond the first gap are discarded),
    so the loaded subset is reproducible: "the first N recordings".
    """
    results: dict[int, dict] = {}
    n = len(recs)
    t_start = time.time()
    budget_hit = False
    n_workers = max(1, min(cfg["n_workers"], _n_cpus(), n))

    def record(k, res):
        results[k] = res
        r = res["rec"]
        if res["ok"]:
            nw = sum(len(s["windows"]) for s in res["segments"])
            dfx = [d for d in res["defects"]]
            log.info("[%d/%d] %s: %d windows, %.1f s, %.0f MB, %s%s", k + 1, n, r["rec_id"], nw,
                     res["load_s"], r["size_mb"], res.get("reader"),
                     (" | defects: " + "; ".join(f"{d['channel']}:{d['issue']}" +
                                                (f"({d.get('bad_frac', d.get('frac'))})" if ('bad_frac' in d or 'frac' in d) else "")
                                                for d in dfx)) if dfx else "")
        else:
            log.warning("[%d/%d] %s: SKIPPED (%s) after %.1f s", k + 1, n, r["rec_id"], res["reason"], res["load_s"])

    for kind in ("process", "thread"):
        todo = [k for k in range(n) if k not in results]
        if not todo or budget_hit:
            break
        try:
            if kind == "process":
                ctx = mp.get_context("spawn" if sys.platform == "win32" else "fork")
                ex = ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx)
            else:
                ex = ThreadPoolExecutor(max_workers=min(4, n_workers))
        except Exception as exc:
            log.warning("could not start %s pool: %s", kind, exc)
            continue
        log.info("loading %d recording(s) with a %s pool of %d worker(s)", len(todo), kind, ex._max_workers)
        futs = {ex.submit(_load_job, (recs[k], cfg)): k for k in todo}
        broken = False
        try:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise FuturesTimeout()
            for fut in as_completed(futs, timeout=remaining):
                k = futs[fut]
                try:
                    record(k, fut.result())
                except BrokenProcessPool:
                    raise
                except Exception as exc:
                    record(k, {"rec": recs[k], "ok": False, "reason": f"worker error: {exc}",
                               "defects": [], "segments": [], "n_trials": 0, "meta_dt": [], "load_s": 0.0})
        except FuturesTimeout:
            budget_hit = True
            log.warning("LOADING BUDGET HIT after %.0f s: cancelling pending files", time.time() - t_start)
        except BrokenProcessPool as exc:
            broken = True
            log.warning("process pool broke (%s); retrying the rest with threads", exc)
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
            for fut, k in futs.items():  # files that finished while shutting down
                if k in results or not fut.done() or fut.cancelled():
                    continue
                try:
                    record(k, fut.result())
                except Exception:
                    pass
        if not broken:
            break

    prefix = 0
    while prefix < n and prefix in results:
        prefix += 1
    kept = [results[k] for k in range(prefix)]
    discarded = sorted(k for k in results if k >= prefix)
    stats = {
        "budget_hit": budget_hit,
        "wall_s": time.time() - t_start,
        "n_workers": n_workers,
        "n_found": n,
        "n_attempted": len(results),
        "n_in_prefix": prefix,
        "n_discarded_beyond_prefix": len(discarded),
        "n_not_attempted": n - len(results),
    }
    if discarded:
        log.warning("%d completed file(s) beyond the contiguous prefix discarded for reproducibility", len(discarded))
    return kept, stats


# --------------------------------------------------------------------------- #
# In-memory window store                                                      #
# --------------------------------------------------------------------------- #
class WindowStore:
    """float16 segments + flat per-window arrays; builds batches and candidate masks."""

    def __init__(self, results: list[dict], tables: dict, cfg: dict):
        self.cfg = cfg
        self.Le = int(round(cfg["eeg_win_s"] * cfg["eeg_fs"]))
        self.Lp = int(round(cfg["periph_win_s"] * cfg["periph_fs"]))
        self.cols = [ALL_MODALITIES.index(m) for m in cfg["periph_modalities"]]
        self.seg_eeg, self.seg_per, rows = [], [], []
        self.video_conflicts = 0
        for res in results:
            if not res["ok"]:
                continue
            rec = res["rec"]
            for seg in res["segments"]:
                s = len(self.seg_eeg)
                self.seg_eeg.append(seg["eeg"])
                self.seg_per.append(seg["per"])
                video, theme, src = None, None, None
                if seg["start_marker"] >= 0:
                    hit = tables["video_lookup"].get((rec["participant_id"], rec["day"], seg["start_marker"]))
                    if hit:
                        video, theme, src = hit[0], hit[1], "labels_train"
                        if seg["meta_video"] and seg["meta_video"] != video:
                            self.video_conflicts += 1
                    elif seg["meta_video"]:
                        video, src = seg["meta_video"], "metadata_json"
                    else:
                        video, src = f"marker_{seg['start_marker']}", "marker_code"
                for w in seg["windows"]:
                    rows.append({
                        "participant_id": rec["participant_id"], "day": rec["day"],
                        "recording": rec["rec_id"], "task": rec["task"],
                        "trial_idx": seg["trial_idx"], "start_marker": seg["start_marker"],
                        "video": video, "video_theme": theme, "video_source": src,
                        "trial_onset_s": round(seg["trial_onset_s"], 4),
                        "win_offset_s": w["win_offset_s"],
                        "eeg_onset_s": round(w["te"], 4), "periph_onset_s": round(w["tp"], 4),
                        **{f"mask_{m}": bool(w["mask"][i]) for i, m in enumerate(ALL_MODALITIES)},
                        "_seg": s, "_e_off": w["e_off"], "_p_off": w["p_off"],
                    })
        idx = pd.DataFrame(rows)
        if len(idx):
            sel = idx[[f"mask_{m}" for m in cfg["periph_modalities"]]].any(axis=1)
            idx = idx.loc[sel].reset_index(drop=True)
        idx.insert(0, "window_id", np.arange(len(idx)))
        self.index = idx
        self.N = len(idx)
        if self.N == 0:
            return
        self.w_seg = idx["_seg"].to_numpy(np.int64)
        self.w_eoff = idx["_e_off"].to_numpy(np.int64)
        self.w_poff = idx["_p_off"].to_numpy(np.int64)
        self.w_mask = idx[[f"mask_{m}" for m in ALL_MODALITIES]].to_numpy(bool)
        self.w_te = idx["eeg_onset_s"].to_numpy(float)
        self.w_tp = idx["periph_onset_s"].to_numpy(float)
        self.w_pid = pd.factorize(idx["participant_id"])[0]
        self.w_rec = pd.factorize(idx["recording"])[0]
        self.w_video_task = (idx["task"] == "emotion-video").to_numpy()
        self.w_trial_onset = idx["trial_onset_s"].to_numpy(float)
        self.w_offset = idx["win_offset_s"].to_numpy(float)
        # Common time grid of the two rates (1/25 s for 125 / 50 Hz): a shift of k grid
        # steps moves EEG by k*se and peripheral by k*sp samples, keeping them aligned.
        self.g = math.gcd(int(cfg["eeg_fs"]), int(cfg["periph_fs"]))
        self.se, self.sp = int(cfg["eeg_fs"]) // self.g, int(cfg["periph_fs"]) // self.g

    def batch(self, idx: np.ndarray, rng=None, drop_mods=None, drop_ch=None, shift_mods=None,
              eeg_highpass=None):
        """float32 arrays (EEG [B,C,Le], peripheral [B,M,Lp] zeroed where masked,
        mask [B,M]) and the per-window time shift in seconds.

        rng (training only) enables augmentation: both windows shifted by the same
        random amount, kept inside the trial's stored segment (so EEG stays inside the
        video); EEG channel dropout; body-signal dropout keeping at least one signal.
        drop_mods / drop_ch (evaluation ablations): body signals / EEG channel indices
        removed from every window.
        shift_mods (Stage 2 check): {body signal: seconds} moves only that signal by the
        given time inside its segment (the opposite way if it would leave the segment).
        eeg_highpass (Stage 2 check): scipy SOS filter applied to each EEG window."""
        cfg = self.cfg
        B = len(idx)
        eeg = np.empty((B, len(cfg["eeg_channels"]), self.Le), np.float32)
        per = np.empty((B, len(self.cols), self.Lp), np.float32)
        shift = np.zeros(B)
        kj = int(round(cfg["aug_jitter_s"] * self.g)) if rng is not None else 0
        for b, i in enumerate(idx):
            s, e, p = self.w_seg[i], self.w_eoff[i], self.w_poff[i]
            if kj:
                lo = max(-kj, -(e // self.se), -(p // self.sp))
                hi = min(kj, (self.seg_eeg[s].shape[1] - self.Le - e) // self.se,
                         (self.seg_per[s].shape[1] - self.Lp - p) // self.sp)
                if hi > lo:
                    k = int(rng.integers(lo, hi + 1))
                    e, p = e + k * self.se, p + k * self.sp
                    shift[b] = k / self.g
            eeg[b] = self.seg_eeg[s][:, e:e + self.Le]
            per[b] = self.seg_per[s][self.cols, p:p + self.Lp]
            for m, ds in (shift_mods or {}).items():
                if m not in cfg["periph_modalities"]:
                    continue
                c = cfg["periph_modalities"].index(m)
                d, L = int(round(ds * cfg["periph_fs"])), self.seg_per[s].shape[1]
                q = p + d if 0 <= p + d <= L - self.Lp else p - d
                if 0 <= q <= L - self.Lp:
                    per[b, c] = self.seg_per[s][self.cols[c], q:q + self.Lp]
        if eeg_highpass is not None:
            from scipy.signal import sosfiltfilt
            eeg = sosfiltfilt(eeg_highpass, eeg, axis=-1).astype(np.float32)
        mask = self.w_mask[idx][:, self.cols].copy()
        for m in drop_mods or []:
            if m in cfg["periph_modalities"]:
                mask[:, cfg["periph_modalities"].index(m)] = False
        if rng is not None and cfg["aug_mod_drop"] > 0:
            keep = mask & (rng.random(mask.shape) >= cfg["aug_mod_drop"])
            empty = ~keep.any(axis=1)
            keep[empty] = mask[empty]
            mask = keep
        if rng is not None and cfg["aug_chan_drop"] > 0:
            eeg *= rng.random((B, eeg.shape[1], 1)) >= cfg["aug_chan_drop"]
        if drop_ch:
            eeg[:, drop_ch, :] = 0.0
        maskf = mask.astype(np.float32)
        per *= maskf[:, :, None]
        return eeg, per, maskf, shift

    def valid(self, idx: np.ndarray, shift: np.ndarray | None = None) -> np.ndarray:
        """Candidate matrix [EEG i, peripheral j]: same participant, and not a
        time-overlapping window of the same recording (false negatives). Diagonal True.
        `shift` (seconds) are the augmentation shifts actually applied to each window."""
        We, Wp = self.cfg["eeg_win_s"], self.cfg["periph_win_s"]
        pid, rec = self.w_pid[idx], self.w_rec[idx]
        te, tp = self.w_te[idx], self.w_tp[idx]
        if shift is not None:
            te, tp = te + shift, tp + shift
        same_p = pid[:, None] == pid[None, :]
        overlap = (rec[:, None] == rec[None, :]) & (te[:, None] < tp[None, :] + Wp) & (tp[None, :] < te[:, None] + We)
        if self.cfg["mask_same_trial"]:      # optional: no negatives from the same video
            seg, vid = self.w_seg[idx], self.w_video_task[idx]
            overlap |= (seg[:, None] == seg[None, :]) & vid[:, None]
        v = same_p & ~overlap
        np.fill_diagonal(v, True)
        return v

    def misaligned_targets(self, idx: np.ndarray, shift_s: float) -> np.ndarray:
        """For each window (positions in idx), the position of the window at the same
        offset in the nearest trial of the same recording starting >= shift_s later
        (else earlier); -1 if none."""
        out = np.full(len(idx), -1)
        rec, on, off = self.w_rec[idx], self.w_trial_onset[idx], self.w_offset[idx]
        for a in range(len(idx)):
            same = np.flatnonzero((rec == rec[a]) & (off == off[a]))
            after = same[on[same] >= on[a] + shift_s]
            before = same[on[same] <= on[a] - shift_s]
            if len(after):
                out[a] = after[np.argmin(on[after])]
            elif len(before):
                out[a] = before[np.argmax(on[before])]
        return out


# --------------------------------------------------------------------------- #
# Model                                                                       #
# --------------------------------------------------------------------------- #
class EEGEncoder(nn.Module):
    """EEGNet-style encoder: temporal conv -> depthwise spatial conv over all
    electrodes -> separable conv -> pooling -> linear feature vector."""

    def __init__(self, n_ch: int, F1: int = 32, D: int = 2, F2: int = 128, kernel: int = 63,
                 feat_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel), padding=(0, kernel // 2), bias=False), nn.BatchNorm2d(F1))
        self.spatial = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout))
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 15), padding=(0, 7), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(dropout))
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.fc = nn.Linear(F2 * 4, feat_dim)

    def forward(self, x):                        # x: [B, C, T]
        h = self.separable(self.spatial(self.temporal(x.unsqueeze(1))))   # [B, F2, 1, T']
        return self.fc(self.pool(h.squeeze(2)).flatten(1))


class PeriphEncoder(nn.Module):
    """Small 1D CNN over the stacked peripheral channels. Masked channels are
    zeroed and the binary mask is appended as extra constant input channels, so
    "absent" is distinguishable from "flat at the median"."""

    def __init__(self, n_mod: int, widths=(32, 64, 128, 128), feat_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        layers, c = [], 2 * n_mod
        for i, w in enumerate(widths):
            k, s = (7, 1) if i == 0 else ((7, 2) if i == 1 else (5, 2))
            layers += [nn.Conv1d(c, w, k, stride=s, padding=k // 2, bias=False), nn.BatchNorm1d(w), nn.ELU()]
            c = w
        layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.fc = nn.Linear(c * 4, feat_dim)

    def forward(self, x, mask):                  # x: [B, M, T], mask: [B, M]
        x = x * mask[:, :, None]
        h = self.net(torch.cat([x, mask[:, :, None].expand_as(x)], dim=1))
        return self.fc(self.pool(h).flatten(1))


def _head(feat_dim: int, proj_dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.GELU(), nn.Linear(feat_dim, proj_dim))


class ContrastiveModel(nn.Module):
    """Both encoders, their 2-layer projection heads (-> L2-normalised proj_dim) and
    the learnable InfoNCE temperature (stored as log(1/T))."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.eeg_encoder = EEGEncoder(len(cfg["eeg_channels"]), cfg["eeg_F1"], cfg["eeg_D"], cfg["eeg_F2"],
                                      cfg["eeg_kernel"], cfg["feat_dim"], cfg["dropout"])
        self.periph_encoder = PeriphEncoder(len(cfg["periph_modalities"]), tuple(cfg["periph_widths"]),
                                            cfg["feat_dim"])
        self.eeg_head = _head(cfg["feat_dim"], cfg["proj_dim"])
        self.periph_head = _head(cfg["feat_dim"], cfg["proj_dim"])
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / cfg["temperature_init"])))

    def forward(self, eeg, per, mask):
        fe, fp = self.eeg_encoder(eeg), self.periph_encoder(per, mask)
        ze = F.normalize(self.eeg_head(fe).float(), dim=-1)
        zp = F.normalize(self.periph_head(fp).float(), dim=-1)
        return fe, fp, ze, zp


def info_nce_masked(ze: torch.Tensor, zp: torch.Tensor, logit_scale: torch.Tensor,
                    valid: torch.Tensor) -> torch.Tensor:
    """Symmetric (CLIP-style) InfoNCE restricted to `valid` candidates.

    valid[i, j] is True if peripheral window j is an admissible candidate for EEG
    window i: same participant (block diagonal) and not time-overlapping with i.
    The same matrix, transposed, serves peripheral -> EEG.
    """
    logits = logit_scale.exp().clamp(max=100.0) * (ze.float() @ zp.float().t())
    logits = logits.masked_fill(~valid, float("-inf"))
    target = torch.arange(len(ze), device=ze.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def _n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# --------------------------------------------------------------------------- #
# Batching, embedding and retrieval                                           #
# --------------------------------------------------------------------------- #
def make_batches(idx_by_pid: dict, K: int, M: int, min_chunk: int, rng) -> list[np.ndarray]:
    """K participants x M windows: chunk each participant's shuffled windows into
    groups of M, shuffle chunks, concatenate K chunks per batch. Two chunks of the
    same participant in one batch simply merge into one bigger block."""
    chunks = []
    for pid in sorted(idx_by_pid):
        perm = rng.permutation(idx_by_pid[pid])
        chunks += [perm[s:s + M] for s in range(0, len(perm), M) if len(perm[s:s + M]) >= min_chunk]
    chunks = [chunks[i] for i in rng.permutation(len(chunks))]
    return [np.concatenate(chunks[i:i + K]) for i in range(0, len(chunks), K)]


def _to_dev(store: WindowStore, idx, device, **batch_kw):
    eeg, per, mask, shift = store.batch(idx, **batch_kw)
    return (torch.from_numpy(eeg).to(device), torch.from_numpy(per).to(device),
            torch.from_numpy(mask).to(device), shift)


@torch.no_grad()
def embed(model: ContrastiveModel, store: WindowStore, idx: np.ndarray, device, bs: int = 512,
          **batch_kw) -> dict:
    """Encoder features and L2-normalised projections for windows `idx` (eval mode).
    batch_kw: drop_mods / drop_ch ablations (see WindowStore.batch)."""
    model.eval()
    out = {k: [] for k in ("fe", "fp", "ze", "zp")}
    amp = device.type == "cuda"
    for s in range(0, len(idx), bs):
        eeg, per, mask, _ = _to_dev(store, idx[s:s + bs], device, **batch_kw)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            fe, fp, ze, zp = model(eeg, per, mask)
        for k, v in zip(("fe", "fp", "ze", "zp"), (fe, fp, ze, zp)):
            out[k].append(v.float().cpu().numpy())
    return {k: (np.concatenate(v) if v else np.zeros((0, 1), np.float32)) for k, v in out.items()}


def _recall(S: np.ndarray, target: np.ndarray, cand: np.ndarray, ks) -> dict:
    """Recall@k of S[i, target[i]] among cand[i] (rows with target<0 skipped) + chance."""
    rows = np.flatnonzero(target >= 0)
    if len(rows) == 0:
        return {}
    pos = S[rows, target[rows]]
    rank = ((S[rows] > pos[:, None]) & cand[rows]).sum(axis=1)
    n = cand[rows].sum(axis=1)
    # Rank percentile: 0 = target always first, 0.5 = chance. More sensitive than
    # R@1 to a temporal-proximity shortcut (nearer windows can win the top slot).
    pct = np.where(n > 1, rank / np.maximum(n - 1, 1), 0.5)
    out = {"n_queries": int(len(rows)), "mean_candidates": float(n.mean()),
           "rank_pct": float(pct.mean()), "chance_rank_pct": 0.5}
    for k in ks:
        out[f"R@{k}"] = float(np.mean(rank < k))
        out[f"chance_R@{k}"] = float(np.mean(np.minimum(k, n) / n))
    return out


def evaluate_retrieval(store: WindowStore, idx: np.ndarray, emb: dict, cfg: dict,
                       misaligned: bool = True) -> tuple[dict, pd.DataFrame]:
    """Within-participant cross-modal retrieval on windows `idx` (emotion-video only).

    For each participant the candidate pool is that participant's own windows,
    minus windows overlapping the query in time. Reports recall@k EEG->periph and
    periph->EEG with per-query chance. Misalignment control: the "positive" is the
    same-offset window of the nearest trial >= misalign_shift_s away (the true
    partner is removed from the pool); a model without a temporal-drift shortcut
    should sit at chance. Metrics are averaged over participants (equal weight).
    """
    ks = cfg["recall_ks"]
    pids = store.w_pid[idx]
    rows = []
    for p in np.unique(pids):
        sel = np.flatnonzero(pids == p)
        if len(sel) < 2:
            continue
        S = emb["ze"][sel] @ emb["zp"][sel].T
        V = store.valid(idx[sel])
        diag = np.arange(len(sel))
        row = {"participant_id": store.index["participant_id"].iloc[idx[sel[0]]], "n_windows": len(sel)}
        for name, r in (("e2p", _recall(S, diag, V, ks)), ("p2e", _recall(S.T, diag, V.T, ks))):
            row.update({f"{name}_{k}": v for k, v in r.items()})
        if misaligned:
            tgt = store.misaligned_targets(idx[sel], cfg["misalign_shift_s"])
            cand = V.copy()
            np.fill_diagonal(cand, False)          # remove the true partner
            for name, r in (("mis_e2p", _recall(S, tgt, cand, ks)), ("mis_p2e", _recall(S.T, tgt, cand.T, ks))):
                row.update({f"{name}_{k}": v for k, v in r.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    summary = {"n_participants": int(len(df))}
    if len(df):
        for c in df.columns:
            if c not in ("participant_id",):
                summary[c] = float(df[c].mean())
    return summary, df


# --------------------------------------------------------------------------- #
# Training                                                                    #
# --------------------------------------------------------------------------- #
def _save_checkpoint(model: ContrastiveModel, cfg: dict, path: Path, epoch: int, extra: dict | None = None):
    ckpt = {
        "epoch": epoch,
        "eeg_encoder": model.eeg_encoder.state_dict(),
        "periph_encoder": model.periph_encoder.state_dict(),
        "eeg_head": model.eeg_head.state_dict(),
        "periph_head": model.periph_head.state_dict(),
        "logit_scale": model.logit_scale.detach().cpu(),
        "config": cfg,
        "eeg_channels": cfg["eeg_channels"],
        "periph_modalities": cfg["periph_modalities"],
        "eeg_input": [len(cfg["eeg_channels"]), int(round(cfg["eeg_win_s"] * cfg["eeg_fs"]))],
        "periph_input": [len(cfg["periph_modalities"]), int(round(cfg["periph_win_s"] * cfg["periph_fs"]))],
        "torch_version": torch.__version__,
        **(extra or {}),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)        # atomic: a killed job never leaves a half-written file


def _mean_rank(r: dict):
    """Mean of the two directions' rank percentiles (lower is better), or None."""
    v = [r[k] for k in ("e2p_rank_pct", "p2e_rank_pct") if r.get(k) is not None]
    return float(np.mean(v)) if v else None


def train(model: ContrastiveModel, store: WindowStore, train_by_pid: dict, val_by_pid: dict,
          val_video_idx: np.ndarray, sel_video_idx: np.ndarray, cfg: dict, device, out_dir: Path,
          deadline: float) -> dict:
    """AdamW + warmup/cosine, bf16 autocast on CUDA, K x M participant batches,
    optional augmentation.

    The cosine horizon is max_epochs until epoch 1 has been timed, then shrunk to
    the number of epochs that fit before `deadline`. Each epoch logs validation
    loss/recall and the selection participants' rank percentile to metrics.csv.
    encoders_last.pt is rewritten every epoch; encoders.pt only when the selection
    score improves (every epoch if there are no selection participants). Training
    stops after `patience_epochs` epochs without improvement.
    """
    rng = np.random.default_rng(cfg["seed"])
    aug_rng = np.random.default_rng(cfg["seed"] + 2) if cfg["augment"] else None
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"])
    amp = device.type == "cuda"
    K, M = cfg["K_participants"], cfg["M_windows"]
    val_batches = make_batches(val_by_pid, K, M, cfg["min_chunk"], np.random.default_rng(cfg["seed"] + 1))
    steps_per_epoch = len(make_batches(train_by_pid, K, M, cfg["min_chunk"], np.random.default_rng(0)))
    planned_epochs = cfg["max_epochs"]
    total_steps = max(1, planned_epochs * steps_per_epoch)
    step, history, stopped, early = 0, [], False, False
    best_score, best_epoch, best_state = float("inf"), 0, None
    t_train = time.time()
    log.info("training: %d steps/epoch, up to %d epochs, %d val batches, %d selection windows, augment=%s",
             steps_per_epoch, planned_epochs, len(val_batches), len(sel_video_idx), cfg["augment"])

    def lr_at(s):
        warm = min(1.0, (s + 1) / max(1, cfg["warmup_steps"]))
        return cfg["lr"] * warm * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))

    for epoch in range(1, cfg["max_epochs"] + 1):
        if epoch > planned_epochs or time.time() > deadline:
            break
        t_ep = time.time()
        model.train()
        losses = []
        for idx in make_batches(train_by_pid, K, M, cfg["min_chunk"], rng):
            if time.time() > deadline:
                stopped = True
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            eeg, per, mask, shift = _to_dev(store, idx, device, rng=aug_rng)
            valid = torch.from_numpy(store.valid(idx, shift)).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                _, _, ze, zp = model(eeg, per, mask)
            loss = info_nce_masked(ze, zp, model.logit_scale, valid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            with torch.no_grad():
                model.logit_scale.clamp_(0.0, math.log(100.0))
            losses.append(float(loss.item()))
            step += 1

        # ---- validation --------------------------------------------------------
        model.eval()
        with torch.no_grad():
            vl = []
            for idx in val_batches:
                eeg, per, mask, _ = _to_dev(store, idx, device)
                valid = torch.from_numpy(store.valid(idx)).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    _, _, ze, zp = model(eeg, per, mask)
                vl.append(float(info_nce_masked(ze, zp, model.logit_scale, valid).item()))
        ret, sel = {}, {}
        if len(val_video_idx):
            ret, _ = evaluate_retrieval(store, val_video_idx, embed(model, store, val_video_idx, device), cfg,
                                        misaligned=False)
        if len(sel_video_idx):
            sel, _ = evaluate_retrieval(store, sel_video_idx, embed(model, store, sel_video_idx, device), cfg,
                                        misaligned=False)
        score = _mean_rank(sel)
        improved = score is None or score < best_score - cfg["min_delta"]
        if improved:
            best_score = score if score is not None else best_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        row = {"epoch": epoch, "partial_epoch": stopped, "steps": step,
               "train_loss": float(np.mean(losses)) if losses else float("nan"),
               "val_loss": float(np.mean(vl)) if vl else float("nan"),
               "val_R@1_e2p": ret.get("e2p_R@1"), "val_R@5_e2p": ret.get("e2p_R@5"),
               "val_R@1_p2e": ret.get("p2e_R@1"), "val_R@5_p2e": ret.get("p2e_R@5"),
               "val_chance_R@1": ret.get("e2p_chance_R@1"), "val_chance_R@5": ret.get("e2p_chance_R@5"),
               "val_rank_pct": _mean_rank(ret), "sel_rank_pct": score,
               "sel_R@1_e2p": sel.get("e2p_R@1"), "best_epoch": best_epoch,
               "temperature": float(1.0 / model.logit_scale.exp().item()),
               "lr": lr_at(max(0, step - 1)), "epoch_s": time.time() - t_ep,
               "elapsed_train_s": time.time() - t_train}
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "metrics.csv", index=False)
        _save_checkpoint(model, cfg, out_dir / "encoders_last.pt", epoch)
        if improved:
            _save_checkpoint(model, cfg, out_dir / "encoders.pt", epoch,
                             {"selected_by": "selection-participant mean rank percentile" if score is not None
                              else "last epoch (no selection participants)", "selection_rank_pct": score})
        fmt = lambda v: f"{v:.3f}" if v is not None else "n/a"
        log.info("epoch %d: train %.4f | val %.4f | val R@1 e2p %s p2e %s (chance %s) rank%% %s | "
                 "selection rank%% %s%s | T=%.3f | %.1f s",
                 epoch, row["train_loss"], row["val_loss"], fmt(row["val_R@1_e2p"]), fmt(row["val_R@1_p2e"]),
                 fmt(row["val_chance_R@1"]), fmt(row["val_rank_pct"]), fmt(score),
                 " (best)" if improved and score is not None else "", row["temperature"], row["epoch_s"])
        if epoch == 1 and not stopped:
            fit = int((deadline - time.time()) // max(row["epoch_s"], 1e-3))
            planned_epochs = max(1, min(cfg["max_epochs"], 1 + fit))
            total_steps = max(1, planned_epochs * steps_per_epoch)
            log.info("epoch 1 took %.1f s -> cosine horizon set to %d epochs", row["epoch_s"], planned_epochs)
        if stopped:
            log.warning("time budget reached during epoch %d: stopping training", epoch)
            break
        if score is not None and epoch - best_epoch >= cfg["patience_epochs"]:
            early = True
            log.info("early stopping: no selection improvement for %d epochs (best epoch %d, rank%% %.4f)",
                     cfg["patience_epochs"], best_epoch, best_score)
            break
    return {"history": history, "epochs_done": len(history), "stopped_by_budget": stopped or
            (not early and len(history) < cfg["max_epochs"] and time.time() > deadline),
            "early_stopped": early, "best_epoch": best_epoch,
            "best_selection_rank_pct": best_score if np.isfinite(best_score) else None,
            "best_state": best_state,
            "planned_epochs": planned_epochs, "steps": step, "train_s": time.time() - t_train}


def _plot_curves(history: list[dict], out_dir: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        log.info("matplotlib unavailable: skipping training_curves.png")
        return False
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    ax[0].plot(h.epoch, h.train_loss, "o-", label="train")
    ax[0].plot(h.epoch, h.val_loss, "o-", label="validation")
    ax[0].set(xlabel="epoch", ylabel="masked InfoNCE", title="Loss")
    ax[0].legend()
    for col, lab in (("val_R@1_e2p", "R@1 EEG→periph"), ("val_R@1_p2e", "R@1 periph→EEG"),
                     ("val_R@5_e2p", "R@5 EEG→periph")):
        if h[col].notna().any():
            ax[1].plot(h.epoch, h[col], "o-", label=lab)
    for col, lab in (("val_chance_R@1", "chance R@1"), ("val_chance_R@5", "chance R@5")):
        if h[col].notna().any():
            ax[1].plot(h.epoch, h[col], "--", color="gray", label=lab)
    ax[1].set(xlabel="epoch", ylabel="recall (validation participants)", title="Within-participant retrieval")
    if ax[1].get_legend_handles_labels()[0]:
        ax[1].legend(fontsize="small")
    for col, lab in (("sel_rank_pct", "selection (picks checkpoint)"), ("val_rank_pct", "validation")):
        if col in h and h[col].notna().any():
            ax[2].plot(h.epoch, h[col], "o-", label=lab)
    ax[2].axhline(0.5, ls="--", color="gray", label="chance")
    best = int(h["best_epoch"].iloc[-1]) if "best_epoch" in h and len(h) else 0
    if best:
        ax[2].axvline(best, ls=":", color="black", label=f"saved epoch {best}")
    ax[2].set(xlabel="epoch", ylabel="rank percentile (lower = better)", title="Retrieval rank")
    ax[2].legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=120)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Stage 2: probes for arousal / valence on the frozen run-2 encoders           #
# --------------------------------------------------------------------------- #
# Everything that decides what the encoders see (preprocessing, windows, model
# sizes) is taken from the checkpoint's own config, never from CONFIG, so the
# frozen encoders get exactly the inputs they were trained on.
S2_FROM_CHECKPOINT = (
    "source", "eval_days", "video_start_marker_min", "eeg_channels", "periph_modalities", "eeg_fs",
    "periph_fs", "pupil_interp_fs", "ecg_highpass_hz", "eeg_win_s", "stride_s", "periph_win_s",
    "periph_lag_s", "clip_z", "eeg_clip_frac", "max_bad_eeg_frac", "bad_window_frac",
    "min_good_frac_recording", "report_bad_frac", "gsr_calibration_uS", "pupil_valid_mm",
    "pupil_max_gap_s", "eeg_F1", "eeg_D", "eeg_F2", "eeg_kernel", "periph_widths", "feat_dim", "proj_dim",
    "dropout", "temperature_init", "mask_same_trial", "misalign_shift_s", "recall_ks", "seed")


def _finite(x):
    """float, or None for NaN / inf / None (keeps the JSON outputs valid)."""
    return float(x) if x is not None and np.isfinite(x) else None


def _load_checkpoint(cfg: dict) -> dict:
    """Read the frozen Stage 1 checkpoint and copy its input and model settings into cfg."""
    path = REPO / cfg["s2_checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: commit checkpoints/run2/ together with process.py")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)   # our own file, holds a config dict
    missing = [k for k in S2_FROM_CHECKPOINT if k not in ckpt["config"]]
    if missing:
        raise KeyError(f"checkpoint config lacks {missing}")
    cfg.update({k: copy.deepcopy(ckpt["config"][k]) for k in S2_FROM_CHECKPOINT})
    return ckpt


def _model_from_checkpoint(ckpt: dict, cfg: dict, device) -> ContrastiveModel:
    model = ContrastiveModel(cfg)
    for part in ("eeg_encoder", "periph_encoder", "eeg_head", "periph_head"):
        getattr(model, part).load_state_dict(ckpt[part])
    with torch.no_grad():
        model.logit_scale.copy_(ckpt["logit_scale"])
    return model.to(device).eval()


def handcrafted_features(store: WindowStore, idx: np.ndarray, cfg: dict, bs: int = 512):
    """Baselines per window: EEG log band power per electrode and band [N, C * bands], and
    body statistics per signal (mean, SD, slope of the z-scored 6 s window) + its mask [N, 4M]."""
    freqs = np.fft.rfftfreq(store.Le, 1.0 / cfg["eeg_fs"])
    in_band = [(freqs >= lo) & (freqs < hi) for lo, hi in cfg["s2_bands"].values()]
    taper = np.hanning(store.Le).astype(np.float32)
    t = np.arange(store.Lp, dtype=np.float32) / cfg["periph_fs"]
    t -= t.mean()
    bp, body = [], []
    for s in range(0, len(idx), bs):
        eeg, per, mask, _ = store.batch(idx[s:s + bs])
        P = np.abs(np.fft.rfft(eeg * taper, axis=-1)) ** 2
        bp.append(np.stack([np.log(P[:, :, m].mean(-1) + 1e-6) for m in in_band], -1).reshape(len(eeg), -1))
        slope = (per * t).sum(-1) / (t ** 2).sum()
        body.append(np.concatenate([per.mean(-1), per.std(-1), slope, mask], axis=1))
    return np.concatenate(bp).astype(np.float32), np.concatenate(body).astype(np.float32)


def video_level_retrieval(store: WindowStore, idx: np.ndarray, emb: dict) -> dict:
    """How often the top-ranked candidate comes from the query's own video (any window of
    that trial), EEG->body and body->EEG, against chance. Averaged over participants."""
    pids = store.w_pid[idx]
    acc = {"e2p": [], "p2e": [], "e2p_chance": [], "p2e_chance": []}
    for p in np.unique(pids):
        sel = np.flatnonzero(pids == p)
        if len(sel) < 2:
            continue
        S = emb["ze"][sel] @ emb["zp"][sel].T
        V = store.valid(idx[sel])
        seg = store.w_seg[idx[sel]]
        same = seg[:, None] == seg[None, :]
        for name, SS, VV in (("e2p", S, V), ("p2e", S.T, V.T)):
            top = np.where(VV, SS, -np.inf).argmax(axis=1)
            acc[name].append(float(np.mean(seg[top] == seg)))
            acc[f"{name}_chance"].append(float(np.mean((VV & same).sum(1) / VV.sum(1))))
    mean = lambda v: float(np.mean(v)) if v else None
    return {"e2p_R@1": mean(acc["e2p"]), "e2p_chance_R@1": mean(acc["e2p_chance"]),
            "p2e_R@1": mean(acc["p2e"]), "p2e_chance_R@1": mean(acc["p2e_chance"]),
            "n_participants": len(acc["e2p"])}


def _read_ratings(data_dir: Path) -> pd.DataFrame:
    """labels_train.csv, one row per (participant, day, start marker); TESTSUBJECT -> missing."""
    p = data_dir / "labels_train.csv"
    cols = ["participant_id", "day", "start_marker"]
    if not p.is_file():
        log.warning("labels_train.csv not found: no ratings, probes will be empty")
        return pd.DataFrame(columns=cols)
    t = pd.read_csv(p, na_values=["TESTSUBJECT"]).dropna(subset=cols)
    t["participant_id"] = t["participant_id"].astype(str).str.strip()
    t["day"], t["start_marker"] = t["day"].astype(int), t["start_marker"].astype(int)
    keep = cols + ["cohort", "rating_arousal", "rating_valence", "rating_dominance", "final_emotion_label"]
    return t.drop_duplicates(cols)[[c for c in keep if c in t.columns]]


def _group_mean(X: np.ndarray, g: np.ndarray, G: int) -> np.ndarray:
    """Mean of the rows of X per group id g (ids 0..G-1, all present)."""
    order = np.argsort(g, kind="stable")
    gs = g[order]
    starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
    sums = np.add.reduceat(X[order].astype(np.float64), starts, axis=0)
    counts = np.diff(np.r_[starts, len(gs)])
    assert len(starts) == G
    return (sums / counts[:, None]).astype(np.float32)


def _standardize(Xtr: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    return [(X - mu) / sd for X in (Xtr, *others)]


def _ridge_path(Xtr: np.ndarray, Ytr: np.ndarray, alphas) -> tuple[dict, np.ndarray]:
    """Ridge regression on standardised X for several penalties from one eigendecomposition:
    {alpha: weights}, and the intercept (training mean of Y)."""
    ym = Ytr.mean(0)
    lam, V = np.linalg.eigh(Xtr.T @ Xtr)
    VtXtY = V.T @ (Xtr.T @ (Ytr - ym))
    shape = (-1,) + (1,) * (VtXtY.ndim - 1)
    return {a: V @ (VtXtY / (lam + a).reshape(shape)) for a in alphas}, ym


def _person_center(X: np.ndarray, pids: np.ndarray) -> np.ndarray:
    """Subtract each participant's mean feature vector (features only, no labels used)."""
    out = X.astype(np.float64, copy=True)
    for p in np.unique(pids):
        m = pids == p
        out[m] -= out[m].mean(0)
    return out


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def ridge_probe(X, y, tr, se, te, cfg):
    """Fit on trials tr, choose alpha by pooled r on selection trials se, predict trials te."""
    Xtr, Xse, Xte = _standardize(X[tr], X[se], X[te])
    Ws, b = _ridge_path(Xtr, y[tr], [*cfg["s2_ridge_alphas"], cfg["s2_ridge_alpha_default"]])
    alpha, best = cfg["s2_ridge_alpha_default"], -np.inf
    if se.sum() >= 3:
        for a in cfg["s2_ridge_alphas"]:
            r = _pearson(y[se], Xse @ Ws[a] + b)
            if np.isfinite(r) and r > best:
                best, alpha = r, a
    return Xte @ Ws[alpha] + b, alpha


def ridge_classifier(X, labels, tr, se, te, cfg):
    """One-vs-rest ridge classifier (argmax of ridge on one-hot targets); alpha chosen by
    accuracy on se when there are selection trials, else the default."""
    classes = np.unique(labels[tr])
    Y = (labels[tr][:, None] == classes[None, :]).astype(np.float64)
    Xtr, Xse, Xte = _standardize(X[tr], X[se], X[te])
    Ws, b = _ridge_path(Xtr, Y, [*cfg["s2_ridge_alphas"], cfg["s2_ridge_alpha_default"]])

    def predict(a, Xq):
        return classes[np.argmax(Xq @ Ws[a] + b, axis=1)]

    alpha = cfg["s2_ridge_alpha_default"]
    if se.sum() >= 3:
        alpha = max((float(np.mean(predict(a, Xse) == labels[se])), a) for a in cfg["s2_ridge_alphas"])[1]
    return predict(alpha, Xte), alpha


def _regression_scores(y: np.ndarray, yhat: np.ndarray, pids: np.ndarray, cfg: dict) -> dict:
    """Pooled r and R^2, and the mean within-participant r with a bootstrap 95 % CI over
    participants. The within-participant r ignores differences in each person's average
    rating, so it measures tracking of state from trial to trial."""
    rs = []
    for p in np.unique(pids):
        m = pids == p
        if m.sum() >= cfg["s2_min_trials_per_participant"]:
            r = _pearson(y[m], yhat[m])
            if np.isfinite(r):
                rs.append(r)
    rs = np.array(rs)
    lo = hi = None
    if len(rs) >= 2:
        rng = np.random.default_rng(cfg["seed"])
        boot = rs[rng.integers(0, len(rs), (cfg["s2_bootstrap"], len(rs)))].mean(axis=1)
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    sst = float(((y - y.mean()) ** 2).sum())
    return {"n_test_trials": int(len(y)), "n_test_participants": int(len(rs)),
            "within_r": _finite(rs.mean()) if len(rs) else None, "within_r_ci95_low": lo, "within_r_ci95_high": hi,
            "n_participants_r_positive": int((rs > 0).sum()), "pooled_r": _finite(_pearson(y, yhat)),
            "r2": _finite(1 - float(((y - yhat) ** 2).sum()) / sst) if sst > 0 else None}


def _run_stage2(data_dir: Path, out_dir: Path, cfg: dict, t_start: float, summary: dict) -> None:
    """Stage 2: does the frozen run-2 space encode arousal and valence?

    1. load encoders.pt and the participant split from checkpoints/run2/;
    2. load every emotion-video recording (days 1 and 2) with the checkpoint's settings;
    3. confirm the checkpoint reproduces run 2's retrieval, then run the artefact checks;
    4. average window features per video trial and fit ridge probes on pretrain trials,
       choose the penalty on selection trials, test on validation trials (new people),
       and on validation trials of held-out video themes (new people and new videos);
    5. identity probes: video theme (new people) and participant (day 1 -> day 2)."""
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    ckpt = _load_checkpoint(cfg)
    cfg["use_resting"] = False          # resting state has no ratings
    log.info("Stage 2 | %s (epoch %s, selection rank%% %s) | torch %s | data %s", cfg["s2_checkpoint"],
             ckpt.get("epoch"), ckpt.get("selection_rank_pct"), torch.__version__, data_dir)

    # ---- discovery and the Stage 1 split ------------------------------------------
    tables = _read_tables(data_dir)
    for note in tables["notes"]:
        log.warning(note)
    recs, disc = discover_recordings(data_dir, cfg, tables["test_ids"])
    log.info("discovery: %d BDFs under %s; selected %d %s; excluded %s", disc["all_bdfs"], disc["root"],
             disc["selected"], disc["selected_by_task"], disc["excluded"])
    if not recs:
        raise RuntimeError(f"no recordings selected under {disc['root']}")
    mode = "smoke" if len(recs) <= cfg["smoke_max_recordings"] else "full"
    if mode == "smoke":
        cfg["n_workers"] = cfg["smoke_overrides"]["n_workers"]
    cfg["_end_marker"] = tables["end_marker"]
    saved_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    saved_cfg.update({"mode": mode, "torch_version": torch.__version__, "checkpoint_epoch": ckpt.get("epoch")})
    _write_json(out_dir / "config.json", saved_cfg)
    summary.update({"mode": mode, "discovery": disc,
                    "checkpoint": {"path": cfg["s2_checkpoint"], "epoch": ckpt.get("epoch"),
                                   "selection_rank_pct": ckpt.get("selection_rank_pct")}})

    split = json.loads((REPO / cfg["s2_split"]).read_text(encoding="utf-8"))
    split_of = {p: k for k in ("pretrain", "selection", "validation") for p in split.get(k, [])}
    unassigned = sorted({r["participant_id"] for r in recs} - set(split_of), key=_pid_key)
    if unassigned:
        log.warning("%d participant(s) not in %s, left out of the probes: %s", len(unassigned), cfg["s2_split"],
                    unassigned)

    # ---- loading and windows (same code and settings as Stage 1) -------------------
    results, lstats = load_all(recs, cfg, t_start + cfg["load_budget_frac"] * cfg["time_budget_s"])
    ok = [r for r in results if r["ok"]]
    lstats.update({"n_loaded_ok": len(ok),
                   "skipped": [{"recording": r["rec"]["rec_id"], "reason": r["reason"]} for r in results if not r["ok"]]})
    log.info("loading: %d/%d recordings ok in %.0f s", len(ok), lstats["n_found"], lstats["wall_s"])
    summary["loading"] = lstats
    store = WindowStore(results, tables, cfg)
    del results
    if store.N == 0:
        raise RuntimeError("no usable windows after loading")
    store.index.insert(1, "split", store.index["participant_id"].map(split_of).fillna("unassigned"))
    store.index.drop(columns=[c for c in store.index.columns if c.startswith("_")]).to_csv(
        out_dir / "windows_index.csv", index=False)
    log.info("windows: %d %s", store.N, store.index["split"].value_counts().to_dict())

    # ---- frozen encoders and embeddings ---------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device: %s%s", device, f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    model = _model_from_checkpoint(ckpt, cfg, device)
    _seed_everything(cfg["seed"])
    random_model = ContrastiveModel(cfg).to(device).eval()   # same seed and order as Stage 1's baseline
    all_idx = np.arange(store.N)
    emb_tr, emb_rd = embed(model, store, all_idx, device), embed(random_model, store, all_idx, device)
    summary.update({"device": str(device), "windows": int(store.N)})

    # ---- 1. does the checkpoint reproduce run 2? ------------------------------------
    split_w = store.index["split"].to_numpy()
    in_eval = store.index["day"].isin(cfg["eval_days"]).to_numpy() & store.w_video_task
    val_idx = np.flatnonzero(in_eval & (split_w == "validation"))
    sel_idx = np.flatnonzero(in_eval & (split_w == "selection"))
    check: dict = {}
    for name, emb in (("trained", emb_tr), ("random_init", emb_rd)):
        check[name], _ = evaluate_retrieval(store, val_idx, {k: v[val_idx] for k, v in emb.items()}, cfg)
    s_sel, _ = evaluate_retrieval(store, sel_idx, {k: v[sel_idx] for k, v in emb_tr.items()}, cfg, misaligned=False)
    check.update({"validation_rank_pct": _mean_rank(check["trained"]),
                  "validation_rank_pct_run2": cfg["s2_expected_val_rank_pct"],
                  "selection_rank_pct": _mean_rank(s_sel),
                  "selection_rank_pct_in_checkpoint": ckpt.get("selection_rank_pct")})
    log.info("checkpoint check: validation rank%% %s (run 2: %s) | selection rank%% %s (checkpoint: %s)%s",
             check["validation_rank_pct"], check["validation_rank_pct_run2"], check["selection_rank_pct"],
             check["selection_rank_pct_in_checkpoint"],
             "" if mode == "full" else " -- only comparable on the full dataset")

    # ---- 2. artefact checks on the validation windows -------------------------------
    checks: dict = {}
    base = check["validation_rank_pct"]
    if cfg["s2_checks"] and len(val_idx) and base is not None:
        from scipy.signal import butter
        sos = butter(4, cfg["s2_eeg_highpass_hz"], btype="highpass", fs=cfg["eeg_fs"], output="sos")
        variants = {"ecg_removed": {"drop_mods": ["ECG"]},
                    "ecg_shifted": {"shift_mods": {"ECG": cfg["s2_ecg_shift_s"]}},
                    "gsr_removed": {"drop_mods": ["GSR"]},
                    "eeg_highpass": {"eeg_highpass": sos},
                    "eeg_highpass_gsr_removed": {"eeg_highpass": sos, "drop_mods": ["GSR"]}}
        for name, kw in variants.items():
            s, _ = evaluate_retrieval(store, val_idx, embed(model, store, val_idx, device, **kw), cfg, misaligned=False)
            r = _mean_rank(s)
            checks[name] = {"rank_pct": r, "delta_vs_full": (r - base) if r is not None else None}
            log.info("check %-25s rank%% %.4f (full model %.4f, change %+.4f)", name, r or np.nan, base,
                     (r - base) if r is not None else np.nan)
        d_drop, d_shift = checks["ecg_removed"]["delta_vs_full"], checks["ecg_shifted"]["delta_vs_full"]
        hp, hp_gsr = checks["eeg_highpass"]["rank_pct"], checks["eeg_highpass_gsr_removed"]["rank_pct"]
        checks["heartbeat_ratio"] = _finite(d_shift / d_drop) if d_drop and d_drop > 0.002 else None
        checks["gsr_contribution"] = checks["gsr_removed"]["delta_vs_full"]
        checks["gsr_contribution_after_highpass"] = (hp_gsr - hp) if None not in (hp, hp_gsr) else None
        for name, emb in (("video_level", emb_tr), ("video_level_random_init", emb_rd)):
            checks[name] = video_level_retrieval(store, val_idx, {k: v[val_idx] for k, v in emb.items()})
        checks["note"] = (
            "Rank percentiles on validation day-1 video windows (lower is better, 0.5 = chance). heartbeat_ratio = "
            f"loss from shifting ECG by {cfg['s2_ecg_shift_s']} s / loss from removing ECG: near 1 = the match is "
            "locked to individual heartbeats (cardiac artefact or heartbeat-evoked potential), near 0 = it uses "
            "slower heart information. gsr_contribution_after_highpass << gsr_contribution = the GSR link came "
            f"from slow EEG drifts below {cfg['s2_eeg_highpass_hz']} Hz (sweat artefact). The encoder never saw "
            "high-passed EEG, so eeg_highpass also measures that input change. video_level: top match from the "
            "query's own video.")
        log.info("heartbeat ratio %s | GSR contribution %.4f -> %s after high-pass | video-level R@1 e2p %s "
                 "(chance %s)", checks["heartbeat_ratio"], checks["gsr_contribution"] or np.nan,
                 checks["gsr_contribution_after_highpass"], checks["video_level"]["e2p_R@1"],
                 checks["video_level"]["e2p_chance_R@1"])

    # ---- 3. one row per video trial: labels + averaged window features --------------
    vid = np.flatnonzero(store.w_video_task & (split_w != "unassigned"))
    if not len(vid):
        raise RuntimeError("no emotion-video windows from participants in the split")
    sub = store.index.iloc[vid]
    g = sub.groupby(["participant_id", "day", "trial_idx"], sort=True).ngroup().to_numpy()
    G = int(g.max()) + 1
    trials = (sub.assign(_g=g).groupby("_g", sort=True)
              .agg(participant_id=("participant_id", "first"), split=("split", "first"), day=("day", "first"),
                   trial_idx=("trial_idx", "first"), start_marker=("start_marker", "first"),
                   video=("video", "first"), video_theme=("video_theme", "first"),
                   n_windows=("window_id", "size"))
              .reset_index(drop=True))
    trials = trials.merge(_read_ratings(data_dir), on=["participant_id", "day", "start_marker"], how="left")
    bp, body = handcrafted_features(store, vid, cfg)
    feats = {"eeg_trained": _group_mean(emb_tr["fe"][vid], g, G),
             "eeg_random": _group_mean(emb_rd["fe"][vid], g, G),
             "eeg_bandpower": _group_mean(bp, g, G),
             "body_trained": _group_mean(emb_tr["fp"][vid], g, G),
             "body_stats": _group_mean(body, g, G)}
    feats["eeg+body_trained"] = np.hstack([feats["eeg_trained"], feats["body_trained"]])
    trials.to_csv(out_dir / "stage2_trials.csv", index=False)
    np.savez_compressed(out_dir / "stage2_trial_features.npz",
                        **{k.replace("+", "_"): v.astype(np.float16) for k, v in feats.items()})
    n_rated = {t: int(trials[t].notna().sum()) for t in cfg["s2_targets"] if t in trials}
    log.info("trials: %d (%s), rated %s; features %s", len(trials), trials["split"].value_counts().to_dict(),
             n_rated, {k: v.shape[1] for k, v in feats.items()})

    # ---- 4. arousal / valence probes --------------------------------------------------
    n = len(trials)
    pids_t, split_t = trials["participant_id"].to_numpy(), trials["split"].to_numpy()
    themes = trials["video_theme"]
    uniq = sorted(themes.dropna().unique())
    perm = np.random.default_rng(cfg["seed"] + 3).permutation(len(uniq))
    held = {uniq[i] for i in perm[:int(round(cfg["s2_theme_holdout_frac"] * len(uniq)))]}
    has_theme, is_held = themes.notna().to_numpy(), themes.isin(held).to_numpy()
    protocols = {"new_people": (np.ones(n, bool), np.ones(n, bool)),
                 "new_people_new_themes": (has_theme & ~is_held, has_theme & is_held)}
    rows = []
    for target in cfg["s2_targets"]:
        if target not in trials:
            continue
        y = trials[target].to_numpy(dtype=float)
        has = np.isfinite(y)
        for proto, (tr_ok, te_ok) in protocols.items():
            tr = has & tr_ok & (split_t == "pretrain")
            se = has & te_ok & (split_t == "selection")
            te = has & te_ok & (split_t == "validation")
            for centring in ("raw", "person_centred"):
                for name, X in feats.items():
                    row = {"target": target, "protocol": proto, "centring": centring, "features": name,
                           "n_train_trials": int(tr.sum()), "n_selection_trials": int(se.sum())}
                    if tr.sum() < 10 or te.sum() < 3:
                        rows.append(row | {"note": "too few trials"})
                        continue
                    Xc = _person_center(X, pids_t) if centring == "person_centred" else X.astype(np.float64)
                    yhat, alpha = ridge_probe(Xc, y, tr, se, te, cfg)
                    rows.append(row | {"alpha": alpha} | _regression_scores(y[te], yhat, pids_t[te], cfg))
    probes = pd.DataFrame(rows)
    probes.to_csv(out_dir / "stage2_probes.csv", index=False)
    def fmt(x):
        try:
            return f"{float(x):+.3f}" if np.isfinite(float(x)) else "n/a"
        except (TypeError, ValueError):
            return "n/a"

    for (target, proto, centring), grp in probes.groupby(["target", "protocol", "centring"], sort=False):
        log.info("probe %s | %s | %s", target, proto, centring)
        for r in grp.to_dict("records"):
            if fmt(r.get("within_r")) == "n/a":
                log.info("    %-17s %s", r["features"], r.get("note") or "no score")
                continue
            log.info("    %-17s within-person r %s [%s, %s] (%d/%d people r>0) | pooled r %s | alpha %g",
                     r["features"], fmt(r["within_r"]), fmt(r["within_r_ci95_low"]), fmt(r["within_r_ci95_high"]),
                     r["n_participants_r_positive"], r["n_test_participants"], fmt(r["pooled_r"]), r["alpha"])

    # ---- 5. what else the space encodes: video theme and participant identity -------
    ident = []
    lab_theme = themes.fillna("").to_numpy()
    tr = has_theme & (split_t == "pretrain")
    se = has_theme & (split_t == "selection")
    if tr.sum() >= 10:
        classes = np.unique(lab_theme[tr])
        te = has_theme & (split_t == "validation") & np.isin(lab_theme, classes)
        major = pd.Series(lab_theme[tr]).value_counts().index[0]
        for name, X in feats.items():
            if te.sum() < 3:
                break
            pred, alpha = ridge_classifier(X.astype(np.float64), lab_theme, tr, se, te, cfg)
            ident.append({"probe": "video_theme (new people)", "features": name, "alpha": alpha,
                          "n_classes": int(len(classes)), "n_test_trials": int(te.sum()),
                          "accuracy": float(np.mean(pred == lab_theme[te])), "chance_uniform": 1.0 / len(classes),
                          "chance_majority": float(np.mean(lab_theme[te] == major))})
    day_t = trials["day"].to_numpy()
    both = [p for p in np.unique(pids_t[split_t == "validation"])
            if ((pids_t == p) & (day_t == 1)).any() and ((pids_t == p) & (day_t == 2)).any()]
    if len(both) >= 2:
        inb = np.isin(pids_t, both)
        tr, te = inb & (day_t == 1), inb & (day_t == 2)
        for name, X in feats.items():
            pred, alpha = ridge_classifier(X.astype(np.float64), pids_t, tr, np.zeros(n, bool), te, cfg)
            ident.append({"probe": "participant (day 1 -> day 2)", "features": name, "alpha": alpha,
                          "n_classes": len(both), "n_test_trials": int(te.sum()),
                          "accuracy": float(np.mean(pred == pids_t[te])), "chance_uniform": 1.0 / len(both),
                          "chance_majority": None})
    ident_df = pd.DataFrame(ident)
    ident_df.to_csv(out_dir / "stage2_identity.csv", index=False)
    for r in ident:
        log.info("identity %-29s %-17s accuracy %.3f (chance %.3f, %d classes)", r["probe"], r["features"],
                 r["accuracy"], r["chance_uniform"], r["n_classes"])

    _write_json(out_dir / "stage2_results.json", {
        "checkpoint_check": check, "artefact_checks": checks,
        "probes": json.loads(probes.to_json(orient="records")),
        "identity": json.loads(ident_df.to_json(orient="records")),
        "trials": {"n": n, "per_split": trials["split"].value_counts().to_dict(), "rated": n_rated},
        "theme_split": {"n_themes": len(uniq), "held_out": sorted(held)},
        "note": ("Trial features = mean of the window features of each video (EEG 4 s windows, body 6 s windows). "
                 "Probes: ridge on standardised features, fit on pretrain trials, penalty chosen on selection "
                 "trials, scored on validation trials (people never trained on). new_people_new_themes also "
                 "holds out half the video themes. person_centred: each participant's mean feature vector removed. "
                 "within_r: mean over validation participants of the per-person correlation between predicted "
                 "and reported rating (95 % bootstrap CI over participants); compare eeg_trained with "
                 "eeg_random and eeg_bandpower.")})
    summary.update({"trials": int(n), "rated": n_rated, "unassigned_participants": unassigned})
    log.info("Stage 2 done in %.0f s", time.time() - t_start)


# --------------------------------------------------------------------------- #
# Entry point                                                                 #
# --------------------------------------------------------------------------- #
def process(data_dir: Path, out_dir: Path) -> None:
    """Runs the stage chosen by CONFIG["stage"]. Stage 1: discover -> load -> window ->
    contrastive pre-training -> retrieval sanity checks. Stage 2: load the frozen run-2
    encoders -> embed every video trial -> probes for arousal / valence + checks.
    All artefacts are written to out_dir."""
    t_start = time.time()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(out_dir)
    cfg = copy.deepcopy(CONFIG)
    summary: dict = {"status": "started", "stage": cfg["stage"]}
    try:
        if cfg["stage"] == 1:
            _run_stage1(data_dir, out_dir, cfg, t_start, summary)
        elif cfg["stage"] == 2:
            _run_stage2(data_dir, out_dir, cfg, t_start, summary)
        else:
            raise ValueError(f"CONFIG['stage'] must be 1 or 2, not {cfg['stage']!r}")
        summary["status"] = "ok"
    except Exception as exc:
        summary["status"] = f"failed: {type(exc).__name__}: {exc}"
        log.exception("Stage %s failed", cfg["stage"])
        raise
    finally:
        summary["elapsed_s"] = round(time.time() - t_start, 1)
        _write_json(out_dir / "summary.json", summary)
        log.info("summary.json written (status: %s, %.0f s)", summary["status"], summary["elapsed_s"])


def _run_stage1(data_dir: Path, out_dir: Path, cfg: dict, t_start: float, summary: dict) -> None:
    """Stage 1 (not run while CONFIG["stage"] == 2). Produced checkpoints/run2/."""
    # CUDA is not touched until loading is done: the loader forks worker processes.
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    log.info("Stage 1 | torch %s | numpy %s | python %s | data %s", torch.__version__, np.__version__,
             sys.version.split()[0], data_dir)

    # ---- tables, discovery, mode ----------------------------------------------
    tables = _read_tables(data_dir)
    for note in tables["notes"]:
        log.warning(note)
    log.info("%d TESTSUBJECT participant(s) excluded; markers from %s", len(tables["test_ids"]), tables["markers_path"])
    recs, disc = discover_recordings(data_dir, cfg, tables["test_ids"])
    log.info("discovery: %d BDFs under %s; selected %d %s; excluded %s", disc["all_bdfs"], disc["root"],
             disc["selected"], disc["selected_by_task"], disc["excluded"])
    if not recs:
        raise RuntimeError(f"no recordings selected under {disc['root']}")
    mode = "smoke" if len(recs) <= cfg["smoke_max_recordings"] else "full"
    if mode == "smoke":
        cfg.update(cfg["smoke_overrides"])
    log.info("run mode: %s (%d recordings; threshold %d)", mode, len(recs), cfg["smoke_max_recordings"])
    cfg["_end_marker"] = tables["end_marker"]
    saved_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    saved_cfg.update({"mode": mode, "torch_version": torch.__version__})
    _write_json(out_dir / "config.json", saved_cfg)
    summary.update({"mode": mode, "torch_version": torch.__version__, "discovery": disc})

    # ---- participant split (before loading, from discovered participants) -----
    # Split over participants with eval-day recordings, exactly as in run 1 (day 1 only),
    # so the validation list does not change when day 2 is added; participants seen only
    # on other days have no evaluation windows and go to pre-training.
    pids = sorted({r["participant_id"] for r in recs if r["day"] in cfg["eval_days"]}, key=_pid_key)
    extra_ids = sorted({r["participant_id"] for r in recs} - set(pids), key=_pid_key)
    perm = np.random.default_rng(cfg["seed"]).permutation(len(pids))
    n_val = max(1, int(round(cfg["val_frac"] * len(pids)))) if len(pids) > 1 else 0
    val_ids = sorted((pids[i] for i in perm[:n_val]), key=_pid_key)     # identical to run 1
    pool = sorted((pids[i] for i in perm[n_val:]), key=_pid_key)
    n_sel = int(round(cfg["sel_frac"] * len(pids)))
    n_sel = max(0, min(n_sel, len(pool) - 1))                          # keep >= 1 training participant
    perm2 = np.random.default_rng(cfg["seed"] + 1).permutation(len(pool))
    sel_ids = sorted((pool[i] for i in perm2[:n_sel]), key=_pid_key)
    train_ids = sorted([pool[i] for i in perm2[n_sel:]] + extra_ids, key=_pid_key)
    if extra_ids:
        log.info("%d participant(s) without day %s recordings added to pretrain", len(extra_ids), cfg["eval_days"])
    _write_json(out_dir / "split.json", {
        "seed": cfg["seed"], "val_frac": cfg["val_frac"], "sel_frac": cfg["sel_frac"],
        "pretrain": train_ids, "selection": sel_ids, "validation": val_ids,
        "excluded_testsubject": sorted(tables["test_ids"], key=_pid_key),
        "note": ("Participants split before loading. pretrain: encoder trained on them. selection: never "
                 "trained on, used only to pick the checkpoint / stop early. validation: untouched by "
                 "training and by checkpoint choice. Stage 2 must reuse these lists.")})
    log.info("split: %d pretrain / %d selection / %d validation participants",
             len(train_ids), len(sel_ids), len(val_ids))

    # ---- loading -----------------------------------------------------------------
    load_deadline = t_start + cfg["load_budget_frac"] * cfg["time_budget_s"]
    results, lstats = load_all(recs, cfg, load_deadline)
    ok = [r for r in results if r["ok"]]
    skipped = [{"recording": r["rec"]["rec_id"], "reason": r["reason"]} for r in results if not r["ok"]]
    load_times = [r["load_s"] for r in results]
    mb = sum(r["rec"]["size_mb"] for r in results)
    lstats.update({
        "n_loaded_ok": len(ok), "n_skipped": len(skipped), "skipped": skipped,
        "mean_load_s_per_file": float(np.mean(load_times)) if load_times else None,
        "median_load_s_per_file": float(np.median(load_times)) if load_times else None,
        "max_load_s_per_file": float(np.max(load_times)) if load_times else None,
        "mb_read": round(mb, 1),
        "effective_mb_per_s": round(mb / max(lstats["wall_s"], 1e-6), 1),
    })
    meta_dt = [d for r in ok for d in r["meta_dt"]]
    lstats["reader"] = pd.Series([r.get("reader") for r in results]).value_counts().to_dict()
    lstats["annotation_vs_metadata_onset_max_abs_s"] = float(np.max(meta_dt)) if meta_dt else None
    log.info("loading: %d/%d attempted, %d ok, %d skipped, %d not attempted, %.0f s wall, %.1f s/file mean, %.0f MB/s",
             lstats["n_attempted"], lstats["n_found"], len(ok), len(skipped), lstats["n_not_attempted"],
             lstats["wall_s"], lstats["mean_load_s_per_file"] or 0, lstats["effective_mb_per_s"])
    if meta_dt:
        log.info("annotation vs metadata-JSON onsets: max |diff| = %.4f s over %d trials", max(meta_dt), len(meta_dt))
    defects = [{"recording": r["rec"]["rec_id"], **d} for r in ok for d in r["defects"]]
    pd.DataFrame(defects).to_csv(out_dir / "defects.csv", index=False)
    summary.update({"loading": lstats, "defects": defects})

    # ---- window store ------------------------------------------------------------
    store = WindowStore(results, tables, cfg)
    del results
    if store.N == 0:
        raise RuntimeError("no usable windows after loading")
    split_of = ({p: "pretrain" for p in train_ids} | {p: "selection" for p in sel_ids}
                | {p: "validation" for p in val_ids})
    store.index.insert(1, "split", store.index["participant_id"].map(split_of))
    store.index.drop(columns=[c for c in store.index.columns if c.startswith("_")]).to_csv(
        out_dir / "windows_index.csv", index=False)
    if store.video_conflicts:
        log.warning("%d trials: labels_train video != metadata media_file", store.video_conflicts)
    per_task = store.index["task"].value_counts().to_dict()
    per_pid = store.index.groupby(["participant_id", "task"]).size().unstack(fill_value=0)
    log.info("windows: %d total %s", store.N, per_task)
    log.info("windows per participant:\n%s", per_pid.to_string())
    summary["windows"] = {"total": store.N, "per_task": per_task,
                          "per_participant": {p: row.to_dict() for p, row in per_pid.iterrows()},
                          "per_split": store.index["split"].value_counts().to_dict(),
                          "video_source": store.index["video_source"].value_counts().to_dict()}

    is_train = store.index["split"].eq("pretrain").to_numpy()
    # Evaluation (validation loss, retrieval, checkpoint selection) uses eval_days only,
    # so pools and chance levels stay comparable across runs with and without day 2.
    in_eval = store.index["day"].isin(cfg["eval_days"]).to_numpy()
    is_val = store.index["split"].eq("validation").to_numpy() & in_eval
    is_sel = store.index["split"].eq("selection").to_numpy() & in_eval
    pid_arr = store.index["participant_id"].to_numpy()
    train_by_pid = {p: np.flatnonzero(is_train & (pid_arr == p))
                    for p in store.index.loc[is_train, "participant_id"].unique()}
    val_by_pid = {p: np.flatnonzero(is_val & (pid_arr == p))
                  for p in store.index.loc[is_val, "participant_id"].unique()}
    val_video_idx = np.flatnonzero(is_val & store.w_video_task)
    sel_video_idx = np.flatnonzero(is_sel & store.w_video_task)
    if not train_by_pid:
        raise RuntimeError("no pre-training windows (all loaded participants are in validation)")
    if not len(val_video_idx):
        log.warning("no validation emotion-video windows: retrieval metrics will be empty")
    if not len(sel_video_idx):
        log.warning("no selection participants: encoders.pt will be the last epoch, no early stopping")

    # ---- model -------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    log.info("device: %s%s", device, f" ({gpu})" if gpu else "")
    saved_cfg.update({"device": str(device), "gpu": gpu})
    _write_json(out_dir / "config.json", saved_cfg)
    summary.update({"device": str(device), "gpu": gpu})
    _seed_everything(cfg["seed"])
    model = ContrastiveModel(cfg).to(device)
    init_state = copy.deepcopy(model.state_dict())
    _save_checkpoint(model, cfg, out_dir / "encoders_init.pt", 0, {"note": "random-init baseline weights"})
    n_par = {"eeg_encoder": _n_params(model.eeg_encoder), "periph_encoder": _n_params(model.periph_encoder),
             "eeg_head": _n_params(model.eeg_head), "periph_head": _n_params(model.periph_head)}
    log.info("parameters: %s", n_par)
    summary["parameters"] = n_par

    train_deadline = t_start + cfg["time_budget_s"] - cfg["eval_reserve_s"]
    tr = train(model, store, train_by_pid, val_by_pid, val_video_idx, sel_video_idx, cfg, device, out_dir,
               train_deadline)
    if tr["best_state"] is not None:
        model.load_state_dict(tr["best_state"])     # everything below uses the selected epoch
    summary["training"] = {k: v for k, v in tr.items() if k not in ("history", "best_state")}
    summary["training"]["final_epoch"] = tr["history"][-1] if tr["history"] else None
    summary["training"]["saved_epoch"] = tr["history"][tr["best_epoch"] - 1] if tr["best_epoch"] else None
    summary["training"]["checkpoints"] = {"encoders.pt": f"epoch {tr['best_epoch']} (selected)",
                                          "encoders_last.pt": f"epoch {tr['epochs_done']} (last)"}
    log.info("using epoch %d for evaluation and embeddings (%s)", tr["best_epoch"],
             "best selection rank%" if len(sel_video_idx) else "last epoch")
    _plot_curves(tr["history"], out_dir) if tr["history"] else None

    # ---- final sanity checks (trained vs random-init, aligned vs misaligned) ------
    random_model = ContrastiveModel(cfg).to(device)
    random_model.load_state_dict(init_state)
    all_idx = np.arange(store.N)
    emb_tr, emb_rd = embed(model, store, all_idx, device), embed(random_model, store, all_idx, device)
    retrieval, per_part = {}, []
    for name, emb in (("trained", emb_tr), ("random_init", emb_rd)):
        sub = {k: v[val_video_idx] for k, v in emb.items()}
        s, df = evaluate_retrieval(store, val_video_idx, sub, cfg, misaligned=True)
        retrieval[name] = s
        if len(df):
            df.insert(0, "model", name)
            per_part.append(df)
    # Ablations (trained model, validation windows): remove one body signal, or the
    # eye-adjacent EEG channels, from every window. A large loss of retrieval means the
    # matching relies on that input; losing it with both Pupil and frontal EEG removed
    # points to blink / eye-movement artefacts rather than brain-body coupling.
    ablations = {}
    base = _mean_rank(retrieval["trained"])
    if len(val_video_idx) and base is not None:
        ch = [cfg["eeg_channels"].index(c) for c in cfg["ablate_eeg_frontal"] if c in cfg["eeg_channels"]]
        variants = [(f"drop_{m}", {"drop_mods": [m]}) for m in cfg["periph_modalities"]]
        variants.append(("drop_eeg_frontal", {"drop_ch": ch}))
        for name, kw in variants:
            if time.time() > t_start + cfg["time_budget_s"]:
                log.warning("time budget reached: skipping remaining ablations")
                break
            s, _ = evaluate_retrieval(store, val_video_idx, embed(model, store, val_video_idx, device, **kw),
                                      cfg, misaligned=False)
            ablations[name] = {k: s.get(k) for k in ("e2p_R@1", "e2p_R@5", "p2e_R@1", "p2e_R@5",
                                                     "e2p_rank_pct", "p2e_rank_pct")}
            ablations[name]["mean_rank_pct"] = _mean_rank(s)
            ablations[name]["delta_rank_pct_vs_full"] = (_mean_rank(s) - base) if _mean_rank(s) is not None else None
            log.info("ablation %-17s rank%% %.3f (full model %.3f, chance 0.5) | R@1 e2p %.3f",
                     name, ablations[name]["mean_rank_pct"] or np.nan, base, s.get("e2p_R@1", np.nan))
    retrieval["ablations"] = ablations
    retrieval["evaluated_epoch"] = tr["best_epoch"]
    retrieval["note"] = (f"Validation participants, day {cfg['eval_days']} emotion-video windows, within-participant "
                         "pools, time-overlapping windows excluded. e2p = EEG->peripheral, p2e = peripheral->EEG, "
                         f"mis_* = misalignment control (target >= {cfg['misalign_shift_s']} s away, "
                         "true partner removed). Averaged over participants. 'trained' = the selected epoch "
                         "(encoders.pt). ablations: the trained model with one input removed from every window.")
    _write_json(out_dir / "retrieval.json", retrieval)
    if per_part:
        pd.concat(per_part).to_csv(out_dir / "retrieval_per_participant.csv", index=False)
    summary["retrieval"] = retrieval
    for name in ("trained", "random_init"):
        r = retrieval[name]
        if r.get("n_participants"):
            log.info("%-11s R@1 e2p %.3f p2e %.3f | R@5 e2p %.3f | rank%% e2p %.3f | misaligned: R@1 %.3f R@5 %.3f "
                     "rank%% %.3f | chance R@1 %.3f R@5 %.3f (mis %.3f / %.3f), rank%% 0.5",
                     name, r.get("e2p_R@1", np.nan), r.get("p2e_R@1", np.nan), r.get("e2p_R@5", np.nan),
                     r.get("e2p_rank_pct", np.nan), r.get("mis_e2p_R@1", np.nan), r.get("mis_e2p_R@5", np.nan),
                     r.get("mis_e2p_rank_pct", np.nan), r.get("e2p_chance_R@1", np.nan),
                     r.get("e2p_chance_R@5", np.nan), r.get("mis_e2p_chance_R@1", np.nan),
                     r.get("mis_e2p_chance_R@5", np.nan))

    if cfg["save_embeddings"]:
        np.savez_compressed(
            out_dir / "embeddings.npz", window_id=store.index["window_id"].to_numpy(),
            eeg_feat_trained=emb_tr["fe"].astype(np.float16), periph_feat_trained=emb_tr["fp"].astype(np.float16),
            eeg_proj_trained=emb_tr["ze"].astype(np.float16), periph_proj_trained=emb_tr["zp"].astype(np.float16),
            eeg_feat_random=emb_rd["fe"].astype(np.float16), periph_feat_random=emb_rd["fp"].astype(np.float16))
        log.info("embeddings.npz written (%d windows; rows follow windows_index.csv)", store.N)
