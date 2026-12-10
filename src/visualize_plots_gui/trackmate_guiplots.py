"""
Collagen 3D Quantification Viewer
==================================

A Tkinter GUI for exploring per-cell 3D texture-analysis output alongside the
raw microscopy images they were computed from.

WHAT IT DOES
------------
1. Asks you to pick THREE folders (mask folder, raw channel folder,
   dataframe folder) plus matching keywords (collagen channel, cell channel,
   position, radii). All of these are editable on the loading screen and saved
   to collagen_viewer_settings.json.
2. Handles positionless datasets, 1-indexed / 0-indexed timepoints, and padded
   cell IDs (e.g. cell_0000 vs cell 0) seamlessly.
3. Renders 2D slices across Z and T for raw channel stacks and cell mask overlays.
4. Plots feature values over time for selected cells and radii.
"""

import faulthandler
# Native crashes (access violation, out-of-memory in a C library) kill Python without a
# traceback. faulthandler writes the Python stack at the moment of the crash to this file.
_FAULT_LOG = open("gui_crash_faulthandler.log", "w")
faulthandler.enable(file=_FAULT_LOG, all_threads=True)
import math
import os
import sys
import re
import traceback
import threading
import queue
import json

import numpy as np
import pandas as pd
import tifffile as tiff

import tkinter as tk
from tkinter import ttk, filedialog
from collections import defaultdict

from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# =====================================================================
# CONFIG -- edit these to match your actual file-naming conventions
# =====================================================================

DEFAULT_POSITION_KEYWORDS = ["Pos"]

# Radius labels must match the suffix used by trackmate_shell_masks.py, i.e.
# "r{outer}um" for a solid sphere (inner_radius_um = 0) or
# "r{inner}to{outer}um" for a shell/doughnut mask.
DEFAULT_RADII = ["r200um", "r150to200um", "r200to250um", "r250to350um"]
CELL_REGEX = re.compile(r'cell_(\d+)', re.IGNORECASE)

# Radius label is already the full folder suffix (e.g. "r200um" or
# "r150to200um") produced by trackmate_shell_masks.py, so it is NOT modified
# here -- do not append "um" again.
MASK_FOLDER_TEMPLATE = "masks3d_per_cell_{pos}_{radius}"

SETTINGS_FILE = "collagen_viewer_settings.json"

DEFAULT_CHANNEL_KEYWORDS = {
    "collagen": "C1",
    "cell": "C2",
    "texture": "autoc,contr,corrm,corrp,cprom,cshad,denth,dissi,dvarh,energ,entro,homom,homop,idmnc,indnc,inf1h,inf2h,maxpr,savgh,senth,sosvh,svarh",
}

# {stem}_{feature}_3D_D{d}_R{r}_Q{q}[_raw].tif   (the GPU script writes N instead of R)
TEXTURE_NAME = re.compile(
    r'^(?P<stem>.+)_(?P<prop>[A-Za-z0-9]+)_3D_D(?P<d>\d+)_[RN](?P<r>\d+)_Q(?P<q>\d+)'
    r'(?:_raw)?\.tiff?$', re.IGNORECASE)

# Texture parameters: (dataframe column, short label)
TEXTURE_PARAMS = [("distance3d", "D"), ("neighbor3d", "R"), ("bin_num3d", "Q")]
PARAM_COLS = [col for col, _ in TEXTURE_PARAMS]

DATAFRAME_MUST_CONTAIN = ["dataframe_wholemask_pos", "trackmate"]

DROP_COLS = ['TotalImageArea', 'roi', 'type']

FEATURE_PREFIXES = (
    "texture", "fibercount", "mean_", "median_", "std_", "n_", "z_depth",
    "Area", "Lacunarity", "Alignment", "Total",
    'Endpoints', 'HGU (microns)', 'Branchpoints',
    'Box-Counting Fractal Dimension', '% High Density Matrix',
)

RADIUS_PALETTE = [
    (1.0, 0.15, 0.15),  # Red
    (0.15, 1.0, 0.15),  # Green
    (0.15, 0.45, 1.0),  # Blue
    (1.0, 0.8, 0.1),   # Yellow/Orange
    (0.8, 0.2, 1.0),   # Purple
]
OVERLAY_ALPHA = 0.45


def parse_keyword_field(text):
    """Splits a comma-separated keyword field into a clean list of
    non-empty, stripped keywords. Returns [] if empty/whitespace."""
    if not text:
        return []
    return [kw.strip() for kw in text.split(",") if kw.strip()]


def natural_key(text):
    """Sorts D2 before D10."""
    return [int(p) if p.isdigit() else p for p in re.split(r'(\d+)', str(text))]


def find_position_in_text(text, position_keywords):
    """Searches `text` for position keywords followed by a number.
    If position_keywords is empty, defaults to assuming single position 'Pos0'."""
    if not position_keywords:
        return "Pos0"
    for keyword in position_keywords:
        pattern = re.compile(rf'{re.escape(keyword)}[_\- ]*(\d+)', re.IGNORECASE)
        match = pattern.search(text)
        if match:
            return f"{keyword}{match.group(1)}"
    return None


def clean_cell_id(value):
    """Normalizes cell identifiers so '0000', 'cell_0', 0, and '0.0' all evaluate to '0'."""
    if pd.isna(value) or value is None:
        return ""
    s = str(value).strip()
    m = re.search(r'\d+', s)
    if m:
        return str(int(m.group()))
    return s


def extract_timepoint_from_filename(filename):
    """Robustly parses timepoint integers from filenames."""
    #0. Match timepoint after channel tag
    m = re.search(r'CH\d{2}_(\d+)', filename,re.IGNORECASE)
    if m:
        return int(m.group(1))

    # 1. Match standard patterns like _t44, _t044, tp44, frame44, t=44
    m = re.search(r'(?:_t|[\-_b]t|timepoint|tp|frame|t=)[_\- ]*(\d+)', filename, re.IGNORECASE)
    if m:
        return int(m.group(1))

    # 2. Match isolated 't' followed by digits: e.g. t01, T001
    m = re.search(r'(?:^|[_\-\s/])t(\d+)', filename, re.IGNORECASE)
    if m:
        return int(m.group(1))

    # 3. Strip Z-slice tags so Z index does not get confused for timepoint
    clean_name = re.sub(r'(?:_z|[\-_b]z|zslice|z=)[_\- ]*\d+', '', filename, flags=re.IGNORECASE)
    name_no_ext = re.sub(r'\.[^.]+$', '', clean_name)
    numbers = re.findall(r'\d+', name_no_ext)
    if numbers:
        return int(numbers[-1])

    return None


# =====================================================================
# SLICE EXTRACTOR HELPER
# =====================================================================

def extract_2d_slice(stack, t_idx, z_idx, expected_t=1, expected_z=1):
    """Safely extracts a 2D (Y, X) numpy slice from 2D, 3D, 4D, or flattened stacks."""
    if stack is None:
        return None

    arr = np.squeeze(np.asarray(stack))

    if arr.ndim == 2:
        return arr

    elif arr.ndim == 3:
        d0 = arr.shape[0]
        # Flattened 3D stack (T*Z, Y, X)
        if expected_z > 1 and expected_t > 1 and d0 == expected_z * expected_t:
            flat_idx = int(t_idx) * int(expected_z) + int(z_idx)
            flat_idx = min(max(0, flat_idx), d0 - 1)
            return arr[flat_idx, :, :]
        elif expected_z > 1 and d0 == expected_z:
            z_c = min(max(0, int(z_idx)), d0 - 1)
            return arr[z_c, :, :]
        elif expected_t > 1 and d0 == expected_t:
            t_c = min(max(0, int(t_idx)), d0 - 1)
            return arr[t_c, :, :]
        else:
            idx = min(max(0, int(z_idx)), d0 - 1)
            return arr[idx, :, :]

    elif arr.ndim == 4:
        d0, d1 = arr.shape[0], arr.shape[1]
        if d0 == expected_t or (d0 != expected_z and d1 == expected_z):
            # Format (T, Z, Y, X)
            t_c = min(max(0, int(t_idx)), d0 - 1)
            z_c = min(max(0, int(z_idx)), d1 - 1)
            return arr[t_c, z_c, :, :]
        else:
            # Format (Z, T, Y, X)
            z_c = min(max(0, int(z_idx)), d0 - 1)
            t_c = min(max(0, int(t_idx)), d1 - 1)
            return arr[z_c, t_c, :, :]

    elif arr.ndim > 4:
        arr_flat = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
        idx = min(max(0, int(z_idx)), arr_flat.shape[0] - 1)
        return arr_flat[idx, :, :]

    return arr


# =====================================================================
# DATA LOADING (dataframes)
# =====================================================================

def _norm_radius(label):
    """Lower-case a radius label and drop a trailing unit ('um' or 'px'),
    so 'r200um', 'dil10to20px' and 'dil10to20' compare equal to their bare forms."""
    return re.sub(r'(?:um|px)$', '', str(label).lower())


def get_mask_from_colname(col, radii):
    """Extracts the radius mask group from column names safely.

    Recognizes old sphere/shell labels ("r200um", "r150to200um") and the dilated
    Cellpose labels ("dil10px", "dil10to20px"), with or without the unit suffix.
    """
    col_lower = col.lower()

    # 1. Match against user-specified radii (longest first so e.g. dil10 can't match
    #    inside dil100). The unit suffix (um/px) is optional on both sides.
    sorted_radii = sorted(radii, key=lambda r: len(_norm_radius(r)), reverse=True)
    for r in sorted_radii:
        pattern = rf'(?:^|_){re.escape(_norm_radius(r))}(?:um|px)?(?:_|$)'
        if re.search(pattern, col_lower):
            return r

    # 2. Auto-detect a radius tag in the column name and match it against user radii.
    m = re.search(r'(?:^|_)((?:r|dil)\d+(?:to\d+)?)(?:um|px)?(?:_|$)', col_lower)
    if m:
        detected = m.group(1)
        for r in radii:
            if _norm_radius(r) == detected:
                return r
        return None  # Radius tag present but not one of the user's radii

    if "full" in col_lower:
        return "full"
    else:
        print(f"Warning: Could not determine radius mask for column '{col}'. Defaulting to 'full'.")

    return radii[0] if radii else "full"


STATISTICS = ["mean", "median", "std"]

def split_feature_and_statistic(col, radii, texture_keywords=None):
    text = str(col).lower()
    parts = text.split('_')

    stat_terms = {"mean", "median", "std"}
    statistic = next((p for p in parts if p in stat_terms), "mean")

    radius_terms = {_norm_radius(r) for r in radii}
    # Matches "r200um", "r150to200um", "dil10px", "dil10to20px" style tags.
    radius_pattern = re.compile(r'^(?:r|dil)\d+(?:to\d+)?(?:um|px)?$')

    # Only strip generic structural tags — NOT the property name itself
    boilerplate = {"texture", "texture3d", "masked"}

    kept = []
    for p in parts:
        if not p or p in stat_terms or p in boilerplate:
            continue
        if _norm_radius(p) in radius_terms or radius_pattern.match(p):
            continue
        kept.append(p)

    cleaned = "_".join(kept)
    return statistic, cleaned or text

def build_long_dataframe(df_folder, position_keywords=None, radii=None, texture_keywords=None):
    if position_keywords is None:
        position_keywords = DEFAULT_POSITION_KEYWORDS
    radii = radii or DEFAULT_RADII
    texture_keywords = texture_keywords or [kw for kw in DEFAULT_CHANNEL_KEYWORDS["texture"].split(",") if kw]

    filelist = [
        f for f in os.listdir(df_folder)
        if f.lower().endswith(".csv")
        and all(k.lower() in f.lower() for k in DATAFRAME_MUST_CONTAIN)
    ]
    if not filelist:
        raise ValueError(
            f"No CSVs matching {DATAFRAME_MUST_CONTAIN} found in {df_folder}"
        )

    all_frames = []
    for f in filelist:
        df = pd.read_csv(os.path.join(df_folder, f))
        df = df.drop(DROP_COLS, axis=1, errors='ignore')

        assigned = find_position_in_text(f, position_keywords)
        if assigned is None:
            assigned = "Pos0" if not position_keywords else os.path.splitext(f)[0]

        df["position"] = assigned
        all_frames.append(df)

    combined = pd.concat(all_frames, ignore_index=True)
    combined["position"] = combined["position"].astype(str)

    # Always carry D, R and Q so different combinations are never averaged together
    for col in PARAM_COLS:
        if col not in combined.columns:
            combined[col] = "-"
        combined[col] = combined[col].fillna("-").astype(str)

    id_candidates = ["image_name", "position", "timepoint", "concentration", "cell"] + PARAM_COLS
    id_vars = [c for c in id_candidates if c in combined.columns]

    # Use defaultdict to dynamically register any radius without triggering KeyErrors
    mask_groups = defaultdict(list)
    mask_groups["full"] = []
    for r in radii:
        mask_groups[r] = []

    unmatched_cols = []
    for col in combined.columns:
        if col in id_vars:
            continue
        if not col.startswith(FEATURE_PREFIXES):
            continue
        mask_type = get_mask_from_colname(col, radii)
        if mask_type is None:
            unmatched_cols.append(col)
            continue
        if mask_type == "full":
            continue
        mask_groups[mask_type].append(col)

    long_frames = []
    for mask_type, cols in mask_groups.items():
        if not cols:
            continue
        temp = combined[id_vars + cols].melt(
            id_vars=id_vars, value_vars=cols,
            var_name="feature", value_name="value",
        )
        temp["mask_type"] = mask_type
        long_frames.append(temp)

    if not long_frames:
        tags = sorted({m.group(1) for c in unmatched_cols
                       for m in [re.search(r'(?:^|_)((?:r|dil)\d+(?:to\d+)?(?:um|px)?)(?:_|$)', c.lower())] if m})
        raise ValueError(
            "No recognizable feature columns found in the CSVs.\n"
            f"Radius labels you entered: {list(radii)}\n"
            f"Radius tags found in column names: {tags or 'none'}\n"
            f"Example columns: {list(combined.columns)[:12]}\n"
            f"({len(unmatched_cols)} columns had a radius tag that matches none of your labels.) "
            "Set the 'Radius label(s)' field to the tags shown above.")

    long = pd.concat(long_frames, ignore_index=True)
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long = long.dropna(subset=["value"])

    unique_cols = long["feature"].unique()
    mapping = {
        col: split_feature_and_statistic(col, radii, texture_keywords=texture_keywords)
        for col in unique_cols
    }
    feature_stat = long["feature"].map(mapping)
    long[["statistic", "feature"]] = pd.DataFrame(feature_stat.tolist(), index=long.index)

    group_cols = [c for c in ["position", "timepoint", "mask_type", "cell", "feature", "statistic"] + PARAM_COLS if c in long.columns]
    grouped = long.groupby(group_cols, as_index=False).agg(value=("value", "mean"))

    if "position" in grouped.columns:
        grouped["position"] = grouped["position"].astype(str)
    if "cell" in grouped.columns:
        grouped["cell"] = grouped["cell"].apply(clean_cell_id)
    if "timepoint" in grouped.columns:
        grouped["timepoint"] = pd.to_numeric(grouped["timepoint"], errors="coerce")

    return grouped

# =====================================================================
# IMAGE / MASK LOADING
# =====================================================================

class ImageLibrary:
    def __init__(self, mask_folder, channel_folder, user_z, user_t,
                 channel_keywords=None, position_keywords=None, radii=None,texture_folder=None):
        self.mask_folder_root = mask_folder
        self.channel_folder_root = channel_folder
        self.texture_folder = texture_folder
        self.user_z = user_z
        self.user_t = user_t
        self.position_keywords = (position_keywords if position_keywords is not None 
                                  else DEFAULT_POSITION_KEYWORDS)
        self.radii = (radii or DEFAULT_RADII)

        self.channel_keywords = channel_keywords or {
            "collagen": [DEFAULT_CHANNEL_KEYWORDS["collagen"]],
            "cell": [DEFAULT_CHANNEL_KEYWORDS["cell"]],
        }

        self.mask_files = []
        for root, _, files in os.walk(mask_folder):
            for fn in files:
                if fn.lower().endswith((".tif", ".tiff")):
                    self.mask_files.append(os.path.join(root, fn))

        self.channel_files = []
        for root, _, files in os.walk(channel_folder):
            for fn in files:
                if fn.lower().endswith((".tif", ".tiff")):
                    self.channel_files.append(os.path.join(root, fn))

        # Texture maps are indexed separately, so a raw-channel keyword such as
        # "C1" can never pick up a texture map computed from a C1 image.
        candidates = list(self.channel_files)
        if texture_folder and os.path.isdir(texture_folder):
            for root, _, files in os.walk(texture_folder):
                for fn in files:
                    candidates.append(os.path.join(root, fn))

        self.texture_files = []
        for path in sorted(set(candidates)):
            m = TEXTURE_NAME.match(os.path.basename(path))
            if m:
                self.texture_files.append({
                    "path": path,
                    "stem": m["stem"],
                    "feature": m["prop"].lower(),
                    "distance3d": f"D{int(m['d'])}",
                    "neighbor3d": f"R{int(m['r'])}",
                    "bin_num3d": f"Q{int(m['q'])}",
                })
        self.channel_files = [p for p in self.channel_files
                              if not TEXTURE_NAME.match(os.path.basename(p))]

        self._mask_dirs = []
        for root, dirs, _ in os.walk(self.mask_folder_root):
            for d in dirs:
                self._mask_dirs.append(os.path.join(root, d))

        self._cache = {}
        self._mask_folder_cache = {}

    def positions(self):
        if not self.position_keywords:
            return ["Pos0"]
        found = set()
        for path in self.channel_files:
            pos = find_position_in_text(path, self.position_keywords)
            if pos:
                found.add(pos)
        for path in self.mask_files + [t["path"] for t in self.texture_files]:
            pos = find_position_in_text(path, self.position_keywords)
            if pos:
                found.add(pos)
        return sorted(found) if found else ["Pos0"]

    def mask_folder(self, pos, radius):
        cache_key = (pos, radius)
        if cache_key in self._mask_folder_cache:
            return self._mask_folder_cache[cache_key]

        candidate = os.path.join(
            self.mask_folder_root,
            MASK_FOLDER_TEMPLATE.format(pos=pos, radius=radius),
        )
        if os.path.isdir(candidate):
            self._mask_folder_cache[cache_key] = candidate
            return candidate

        radius_l = radius.lower()
        pos_l = pos.lower() if pos else ""

        # Substring match on folder basenames. Since radius labels like "r200um"
        # and "r150to200um" are matched as full substrings (not prefixes), a
        # solid-sphere label like "r200um" will not incorrectly match a shell
        # folder such as "r200to250um" (the literal text "r200um" does not
        # appear inside "r200to250um").
        radius_matches = [d for d in self._mask_dirs if radius_l in os.path.basename(d).lower()]
        pos_and_radius = [d for d in radius_matches if pos_l in os.path.basename(d).lower()]

        if pos_and_radius and self.position_keywords:
            result = pos_and_radius[0]
        elif radius_matches:
            result = radius_matches[0]
        else:
            result = None

        self._mask_folder_cache[cache_key] = result
        return result

    def cells_for_position(self, pos):
        cells = set()
        for radius in self.radii:
            folder = self.mask_folder(pos, radius)
            if not folder:
                continue
            for fn in os.listdir(folder):
                m = CELL_REGEX.search(fn)
                if m:
                    cells.add(clean_cell_id(m.group(1)))
        return sorted(cells, key=lambda x: int(x) if x.isdigit() else x)

    def find_texture_file(self, pos, timepoint, feature, params):
        """Exact match on feature, D, R, Q, position and timepoint, else None.
        `params` maps dataframe columns to labels such as "D1"; "-" matches any."""
        in_pos = [
            t for t in self.texture_files
            if not self.position_keywords
            or find_position_in_text(t["path"], self.position_keywords) in (None, pos)
        ]
        matches = [
            t for t in in_pos
            if t["feature"] == feature.lower()
            and all(params[c] in ("-", t[c]) for c in PARAM_COLS)
        ]
        # Prefer unnormalised maps if both "x" and "norm_x" exist
        matches.sort(key=lambda t: t["stem"].startswith("norm_"))
        if not matches:
            return None

        def tp_of(t):
            return extract_timepoint_from_filename(t["stem"] + ".tif")

        all_tps = [tp for tp in map(tp_of, in_pos) if tp is not None]
        if len({t["stem"] for t in in_pos}) == 1 or not all_tps:
            return matches[0]["path"]
        target = int(timepoint) + (1 if min(all_tps) == 1 else 0)
        return next((t["path"] for t in matches if tp_of(t) == target), None)

    def find_channel_file(self, channel, pos, timepoint):
        keywords = list(self.channel_keywords.get(channel, []))

        print(f"Final search keywords: {keywords}")

        target_t = int(timepoint)

        def _kw_in(base_l, kw):
            pattern = rf'(?:^|[_\-\.]){re.escape(str(kw).lower())}(?:[_\-\.]|$)'
            return re.search(pattern, base_l) is not None

        valid_paths = []

        for path in self.channel_files:
            if self.position_keywords:
                found_pos = find_position_in_text(
                    path,
                    self.position_keywords
                )

                # Only exclude on a conflicting position tag
                if found_pos is not None and found_pos != pos:
                    continue

            base_l = os.path.basename(path).lower()

            if any(_kw_in(base_l, k) for k in keywords):
                valid_paths.append(path)

        if not valid_paths:
            print("no valid path")
            return None

        # target_t is the 0-based slider index. If the filenames start at 1
        # (_t1, _t2, ...), slider 0 is file t1, slider 11 is file t12, etc.
        by_tp = {}
        for path in valid_paths:
            tp = extract_timepoint_from_filename(os.path.basename(path))
            if tp is not None:
                by_tp.setdefault(tp, path)

        # A single file (or unnumbered files) is treated as a whole time stack.
        if len(valid_paths) == 1 or not by_tp:
            return valid_paths[0]

        offset = 1 if min(by_tp) == 1 else 0
        return by_tp.get(target_t + offset)


    def find_mask_file(self, pos, radius, cell):
        folder = self.mask_folder(pos, radius)
        if not folder:
            return None

        pos_l = pos.lower() if pos else ""
        target_cell = clean_cell_id(cell)

        cell_matches = []
        for fn in os.listdir(folder):
            m = CELL_REGEX.search(fn)
            if m and clean_cell_id(m.group(1)) == target_cell:
                cell_matches.append(fn)

        if not cell_matches:
            return None

        if self.position_keywords:
            pos_and_cell = [fn for fn in cell_matches if pos_l in fn.lower()]
            chosen = pos_and_cell[0] if pos_and_cell else cell_matches[0]
        else:
            chosen = cell_matches[0]

        return os.path.join(folder, chosen)

    # Max stacks kept in the cache. Memory-mapped stacks cost almost no RAM, but a
    # stack that had to be read fully (compressed TIFF) can be several GB, so the
    # cache is bounded and the oldest entries are dropped first.
    CACHE_MAX_ENTRIES = 8

    def _read_cached(self, path, reader):
        if path in self._cache:
            self._cache[path] = self._cache.pop(path)   # mark as most recently used
            return self._cache[path]
        value = reader(path)
        self._cache[path] = value
        while len(self._cache) > self.CACHE_MAX_ENTRIES:
            self._cache.pop(next(iter(self._cache)))
        return value

    @staticmethod
    def _open_stack(path):
        """Memory-map the TIFF when possible so only the slices that are displayed are
        read from disk (a full T x Z x Y x X mask can be several GB). Falls back to a
        normal read for compressed / non-contiguous files."""
        try:
            return np.squeeze(tiff.memmap(path, mode="r"))
        except Exception:
            return np.squeeze(np.asarray(tiff.imread(path)))

    def load_channel_stack(self, path):
        return self._read_cached(path, self._open_stack)

    def load_mask_stack(self, path):
        return self._read_cached(path, self._open_stack)


# =====================================================================
# IMAGE HELPERS
# =====================================================================

def find_background_value(img2d):
    """Returns the fill value of a masked texture map: the single value covering
    more than 20% of the slice, or None if there is no such value."""
    values, counts = np.unique(img2d[np.isfinite(img2d)], return_counts=True)
    if values.size and counts.max() > 0.2 * img2d.size:
        return values[counts.argmax()]
    return None


def contrast_limits(img2d, p_low=2, p_high=98, ignore_background=False):
    """Returns (pixels used, lo, hi, background mask) for one slice."""
    img2d = img2d.astype(float)
    background = ~np.isfinite(img2d)
    if ignore_background:
        bg_value = find_background_value(img2d)
        if bg_value is not None:
            background |= img2d == bg_value
    pixels = img2d[~background]
    if pixels.size == 0:
        return pixels, 0.0, 1.0, background
    lo, hi = np.percentile(pixels, [p_low, p_high])
    if hi <= lo:
        hi = lo + 1
    return pixels, lo, hi, background


def normalize_for_display(img2d, p_low=2, p_high=98, ignore_background=False):
    if img2d is None:
        return np.zeros((100, 100))
    img2d = img2d.astype(float)
    _, lo, hi, background = contrast_limits(img2d, p_low, p_high, ignore_background)
    out = np.clip((img2d - lo) / (hi - lo), 0, 1)
    if ignore_background:
        # Keep the lowest foreground values distinguishable from the background
        out = 0.15 + 0.85 * out
    out[background] = 0
    return out


def build_overlay_rgb(background2d, masks_by_radius, radii_order, color_map,
                      p_low=2, p_high=98, ignore_background=False):
    if background2d is None:
        mask_shape = next(
            (mask.shape for mask in masks_by_radius.values() if mask is not None),
            None
        )
        if mask_shape is None:
            return np.zeros((100, 100, 3))
        bg = np.zeros(mask_shape, dtype=float)
    else:
        bg = normalize_for_display(background2d, p_low, p_high, ignore_background)

    rgb = np.stack([bg, bg, bg], axis=-1)

    for radius in reversed(list(radii_order)):
        mask = masks_by_radius.get(radius)
        if mask is None or mask.shape != rgb.shape[:2]:
            continue
        m = mask > 0
        if not m.any():
            continue
        color = np.array(color_map.get(radius, (1.0, 1.0, 1.0)))
        for c in range(3):
            rgb[..., c] = np.where(
                m,
                rgb[..., c] * (1 - OVERLAY_ALPHA) + color[c] * OVERLAY_ALPHA,
                rgb[..., c]
            )
    return rgb


# =====================================================================
# GUI
# =====================================================================

class CollagenViewerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Collagen 3D Quantification Viewer")
        self.geometry("1500x950")

        self.grouped_df = None
        self.image_lib = None
        self.current_pos = tk.StringVar()
        self.current_feature = tk.StringVar()
        self.current_statistic = tk.StringVar(value="mean")
        self.param_vars = {col: tk.StringVar() for col in PARAM_COLS}
        self.param_all_vars = {col: tk.BooleanVar(value=False) for col in PARAM_COLS}
        self.param_combos = {}
        self.radius_enabled = {}
        self.all_cells_var = tk.BooleanVar(value=False)
        self.z_var = tk.IntVar(value=0)
        self.t_var = tk.IntVar(value=0)
        self.plot_selection_var = tk.StringVar(value="")
        self._plot_point_rows = {}
        self._plot_hover_annotation = None
        self.user_z = tk.IntVar(value=46)
        self.user_t = tk.IntVar(value=25)
        self.radii = list(DEFAULT_RADII)
        self.radius_colors = {r: RADIUS_PALETTE[i % len(RADIUS_PALETTE)]
                              for i, r in enumerate(self.radii)}
        self.contrast_values = {
            "collagen": {"low": 2, "high": 98},
            "cell": {"low": 2, "high": 98},
            "texture": {"low": 2, "high": 98},
        }
        self.contrast_channel_var = tk.StringVar(value="Collagen")
        self.contrast_low_var = tk.DoubleVar(value=2)
        self.contrast_high_var = tk.DoubleVar(value=98)

        self._build_setup_frame()

    def _load_all_settings_file(self):
        if not os.path.exists(SETTINGS_FILE):
            return {"experiments": {}, "last_used": None}
        with open(SETTINGS_FILE, "r") as f:
            data = json.load(f)
        data.setdefault("experiments", {})
        data.setdefault("last_used", None)
        return data

    def _settings_snapshot(self):
        return {
            "mask_folder": self.mask_folder_var.get(),
            "channel_folder": self.channel_folder_var.get(),
            "texture_folder": self.texture_folder_var.get(),
            "dataframe_folder": self.df_folder_var.get(),
            "z_slices": self.user_z.get(),
            "timepoints": self.user_t.get(),
            "collagen_keyword": self.collagen_keyword_var.get(),
            "cell_keyword": self.cell_keyword_var.get(),
            "position_keywords": self.position_keyword_var.get(),
            "radii": self.radius_var.get(),
            "texture_keyword": self.texture_keyword_var.get(),
        }

    def _apply_settings(self, settings):
        self.mask_folder_var.set(settings.get("mask_folder", ""))
        self.channel_folder_var.set(settings.get("channel_folder", ""))
        self.texture_folder_var.set(settings.get("texture_folder", ""))
        self.df_folder_var.set(settings.get("dataframe_folder", ""))
        self.user_z.set(settings.get("z_slices", 46))
        self.user_t.set(settings.get("timepoints", 26))
        self.collagen_keyword_var.set(settings.get("collagen_keyword", DEFAULT_CHANNEL_KEYWORDS["collagen"]))
        self.cell_keyword_var.set(settings.get("cell_keyword", DEFAULT_CHANNEL_KEYWORDS["cell"]))
        self.position_keyword_var.set(settings.get("position_keywords", "Pos"))
        self.radius_var.set(settings.get("radii", ",".join(DEFAULT_RADII)))
        self.texture_keyword_var.set(settings.get("texture_keyword", DEFAULT_CHANNEL_KEYWORDS["texture"]))

    def load_settings(self):
        data = self._load_all_settings_file()
        names = sorted(data["experiments"].keys())
        self.experiment_combo["values"] = names

        last_used = data.get("last_used")
        if last_used and last_used in data["experiments"]:
            self.experiment_name_var.set(last_used)
            self._apply_settings(data["experiments"][last_used])
        elif names:
            self.experiment_name_var.set(names[0])
            self._apply_settings(data["experiments"][names[0]])

    def save_settings(self):
        data = self._load_all_settings_file()
        name = self.experiment_name_var.get().strip() or "Default"
        data["experiments"][name] = self._settings_snapshot()
        data["last_used"] = name
        with open(SETTINGS_FILE, "w") as f:
            json.dump(data, f, indent=4)
        self.experiment_combo["values"] = sorted(data["experiments"].keys())

    def delete_current_experiment(self):
        data = self._load_all_settings_file()
        name = self.experiment_name_var.get().strip()
        if name in data["experiments"]:
            del data["experiments"][name]
            if data.get("last_used") == name:
                data["last_used"] = None
            with open(SETTINGS_FILE, "w") as f:
                json.dump(data, f, indent=4)
            self.experiment_combo["values"] = sorted(data["experiments"].keys())
            self.setup_status.config(foreground="black", text=f"Deleted experiment '{name}'.")

    def _on_experiment_selected(self, event=None):
        data = self._load_all_settings_file()
        name = self.experiment_name_var.get()
        if name in data["experiments"]:
            self._apply_settings(data["experiments"][name])
    def _build_setup_frame(self):
        self.setup_frame = ttk.Frame(self, padding=20)
        self.setup_frame.pack(fill="both", expand=True)

        ttk.Label(self.setup_frame, text="Collagen 3D Quantification Viewer",
                  font=("Segoe UI", 16, "bold")).pack(pady=(0, 20))
        

        self.experiment_name_var = tk.StringVar(value="Default")
        self.mask_folder_var = tk.StringVar()
        self.channel_folder_var = tk.StringVar()
        self.texture_folder_var = tk.StringVar()
        self.df_folder_var = tk.StringVar()
        self.collagen_keyword_var = tk.StringVar(value=DEFAULT_CHANNEL_KEYWORDS["collagen"])
        self.cell_keyword_var = tk.StringVar(value=DEFAULT_CHANNEL_KEYWORDS["cell"])
        self.position_keyword_var = tk.StringVar(value="Pos")
        self.texture_keyword_var = tk.StringVar(value=DEFAULT_CHANNEL_KEYWORDS["texture"])
        self.radius_var = tk.StringVar(value=",".join(DEFAULT_RADII))

        exp_frame = ttk.Frame(self.setup_frame)
        exp_frame.pack(fill="x", pady=(0, 12))
        ttk.Label(exp_frame, text="Experiment name:", width=22).pack(side="left")
        self.experiment_combo = ttk.Combobox(
            exp_frame, textvariable=self.experiment_name_var, width=30
        )
        self.experiment_combo.pack(side="left", padx=5)
        self.experiment_combo.bind("<<ComboboxSelected>>", self._on_experiment_selected)
        ttk.Button(exp_frame, text="Delete", command=self.delete_current_experiment).pack(side="left", padx=(5, 0)) 


        def make_row(label_text, var, browse_title):
            row = ttk.Frame(self.setup_frame)
            row.pack(fill="x", pady=8)
            ttk.Label(row, text=label_text, width=22).pack(side="left")
            ttk.Entry(row, textvariable=var, width=65).pack(side="left", padx=5)
            ttk.Button(row, text="Browse...",
                       command=lambda: self._browse_into(var, browse_title)).pack(side="left")

        make_row("Mask folder:", self.mask_folder_var,
                 "Select folder containing mask subfolders")
        make_row("Raw channel folder:", self.channel_folder_var,
                 "Select folder containing raw channel images")
        make_row("Texture folder:", self.texture_folder_var,
                 "Select folder containing texture images")
        make_row("Dataframe folder:", self.df_folder_var,
                 "Select folder containing the trackmate CSVs")

        def make_keyword_row(label_text, var, hint):
            row = ttk.Frame(self.setup_frame)
            row.pack(fill="x", pady=8)
            ttk.Label(row, text=label_text, width=22).pack(side="left")
            ttk.Entry(row, textvariable=var, width=20).pack(side="left", padx=5)
            ttk.Label(row, text=hint, foreground="gray").pack(side="left", padx=(10, 0))

        make_keyword_row(
            "Collagen keyword(s):", self.collagen_keyword_var,
            "filename must contain this (case-insensitive; comma-separate for multiple)",
        )
        make_keyword_row(
            "Cell keyword(s):", self.cell_keyword_var,
            "filename must contain this (case-insensitive; comma-separate for multiple)",
        )
        make_keyword_row(
            "Position keyword(s):", self.position_keyword_var,
            "searched in path (e.g. Pos); LEAVE BLANK if only 1 position exists",
        )
        make_keyword_row(
            "Radius label(s):", self.radius_var,
            "comma-separated, matching mask folder suffix exactly, "
            "e.g. r200um (solid sphere) or r150to200um (shell, inner-to-outer)",
        )
        make_keyword_row(
            "Texture keyword(s):", self.texture_keyword_var,
            "filename must contain this (case-insensitive; comma-separate for multiple)",
        )

        zt_frame = ttk.Frame(self.setup_frame)
        zt_frame.pack(pady=10)

        ttk.Label(zt_frame, text="Z slices").grid(row=0, column=0)
        ttk.Entry(zt_frame, textvariable=self.user_z, width=6).grid(row=0, column=1, padx=5)
        ttk.Label(zt_frame, text="Time points").grid(row=0, column=2)
        ttk.Entry(zt_frame, textvariable=self.user_t, width=6).grid(row=0, column=3, padx=5)

        self.load_button = ttk.Button(self.setup_frame, text="Load", command=self._load_everything)
        self.load_button.pack(pady=20)

        self.setup_status = ttk.Label(self.setup_frame, text="", foreground="red")
        self.setup_status.pack()
        self.load_settings()

    def _browse_into(self, var, title):
        folder = filedialog.askdirectory(title=title)
        if folder:
            var.set(folder)

    def _load_everything(self):
        mask_folder = self.mask_folder_var.get().strip()
        channel_folder = self.channel_folder_var.get().strip()
        texture_folder = self.texture_folder_var.get().strip()
        df_folder = self.df_folder_var.get().strip()

        collagen_keywords = parse_keyword_field(self.collagen_keyword_var.get())
        cell_keywords = parse_keyword_field(self.cell_keyword_var.get())
        position_keywords = parse_keyword_field(self.position_keyword_var.get())
        texture_keywords = parse_keyword_field(self.texture_keyword_var.get())
        radius_keywords = parse_keyword_field(self.radius_var.get())
        if not mask_folder or not os.path.isdir(mask_folder):
            self.setup_status.config(text="Please choose a valid mask folder.")
            return
        if not channel_folder or not os.path.isdir(channel_folder):
            self.setup_status.config(text="Please choose a valid raw channel folder.")
            return
        if not df_folder or not os.path.isdir(df_folder):
            self.setup_status.config(text="Please choose a valid dataframe folder.")
            return
        if not collagen_keywords:
            self.setup_status.config(text="Please enter at least one collagen keyword.")
            return
        if not cell_keywords:
            self.setup_status.config(text="Please enter at least one cell keyword.")
            return
        if not radius_keywords:
            self.setup_status.config(text="Please enter at least one radius label (e.g. r200um,r150to200um).")
            return
        if not texture_keywords:
            self.setup_status.config(text="Please enter at least one texture keyword.")
            return
        self.save_settings()
        self.load_button.config(state="disabled")
        self.setup_status.config(foreground="black", text="Loading... this can take a while for large folders.")
        self.update_idletasks()
        self._load_result_queue = queue.Queue()
        worker = threading.Thread(
            target=self._load_worker,
            args=(mask_folder, channel_folder, texture_folder, df_folder,
                  collagen_keywords, cell_keywords,
                  position_keywords, radius_keywords, texture_keywords),
            daemon=True,
        )
        worker.start()
        self.after(100, self._poll_load_queue)

    def _load_worker(self, mask_folder, channel_folder, texture_folder, df_folder,
                     collagen_keywords, cell_keywords,
                     position_keywords, radius_keywords, texture_keywords):
        
        try:
            grouped_df = build_long_dataframe(
                df_folder, position_keywords=position_keywords, radii=radius_keywords, texture_keywords=texture_keywords
            )
        except Exception as e:
            traceback.print_exc()
            self._load_result_queue.put(("error", f"Error loading dataframes: {e}"))
            return
        try:
            image_lib = ImageLibrary(
                mask_folder, channel_folder, self.user_z.get(), self.user_t.get(),
                channel_keywords={
                    "collagen": collagen_keywords,
                    "cell": cell_keywords,
                    "texture": texture_keywords,
                },
                position_keywords=position_keywords,
                radii=radius_keywords,
                texture_folder=texture_folder
            )
        except Exception as e:
            traceback.print_exc()
            self._load_result_queue.put(("error", f"Error scanning image folders: {e}"))
            return
        self._load_result_queue.put(("ok", grouped_df, image_lib, radius_keywords))

    def _poll_load_queue(self):
        try:
            result = self._load_result_queue.get_nowait()
        except queue.Empty:
            self.after(100, self._poll_load_queue)
            return

        self.load_button.config(state="normal")

        if result[0] == "error":
            self.setup_status.config(foreground="red", text=result[1])
            return

        _, grouped_df, image_lib, radii = result
        self.grouped_df = grouped_df
        self.image_lib = image_lib
        self.radii = radii
        self.radius_colors = {r: RADIUS_PALETTE[i % len(RADIUS_PALETTE)]
                              for i, r in enumerate(self.radii)}

        self.setup_frame.destroy()
        self._build_main_ui()

    def _build_main_ui(self):
        self.main_container = ttk.Frame(self, padding=8)
        self.main_container.pack(fill="both", expand=True)

        controls = ttk.Frame(self.main_container)
        controls.pack(fill="x", pady=(0, 5))

        ttk.Label(controls, text="Position:").grid(row=0, column=0, sticky="w")
        self.pos_combo = ttk.Combobox(controls, textvariable=self.current_pos,
                                      state="readonly", width=12)
        self.pos_combo.grid(row=0, column=1, padx=5)
        self.pos_combo.bind("<<ComboboxSelected>>", self._on_position_change)

        ttk.Label(controls, text="Feature:").grid(row=0, column=2, sticky="w", padx=(20, 0))
        self.feature_combo = ttk.Combobox(controls, textvariable=self.current_feature,
                                          state="readonly", width=28)
        self.feature_combo.grid(row=0, column=3, padx=5)
        self.feature_combo.bind("<<ComboboxSelected>>", self._on_feature_change)
        

        ttk.Label(controls, text="Statistic:").grid(row=0, column=4, sticky="w", padx=(20, 0))
        self.stat_combo = ttk.Combobox(controls, textvariable=self.current_statistic,
                                       values=[s.title() for s in STATISTICS],
                                       state="readonly", width=10)
        self.stat_combo.grid(row=0, column=5, padx=5)
        self.stat_combo.bind("<<ComboboxSelected>>", self._refresh_plots)

        ttk.Label(controls, text="Cell(s):").grid(row=0, column=9, sticky="w", padx=(20, 0))
        cell_frame = ttk.Frame(controls)
        cell_frame.grid(row=0, column=10, padx=5)
        self.cell_listbox = tk.Listbox(cell_frame, selectmode="extended",
                                       height=4, exportselection=False, width=10)
        self.cell_listbox.pack(side="left")
        cell_scroll = ttk.Scrollbar(cell_frame, orient="vertical",
                                    command=self.cell_listbox.yview)
        cell_scroll.pack(side="left", fill="y")
        self.cell_listbox.config(yscrollcommand=cell_scroll.set)
        self.cell_listbox.bind("<<ListboxSelect>>", self._on_cell_selection_change)

        self.all_cells_check = ttk.Checkbutton(
            controls, text="All cells", variable=self.all_cells_var,
            command=self._on_all_cells_toggle,
        )
        self.all_cells_check.grid(row=0, column=11, padx=(10, 0))

        ttk.Button(controls, text="Change folders...", command=self._reset_folders).grid(
            row=0, column=12, padx=(30, 0)
        )

        param_frame = ttk.Frame(self.main_container, padding=(0, 4))
        param_frame.pack(fill="x")
        ttk.Label(param_frame, text="Texture parameters:").pack(side="left", padx=(0, 10))
        self.param_combos = {}
        for col, short in TEXTURE_PARAMS:
            ttk.Label(param_frame, text=f"{short}:").pack(side="left")
            combo = ttk.Combobox(param_frame, textvariable=self.param_vars[col],
                                 state="readonly", width=6)
            combo.pack(side="left", padx=(3, 3))
            combo.bind("<<ComboboxSelected>>", self._on_param_change)
            self.param_combos[col] = combo
            ttk.Checkbutton(param_frame, text=f"Plot all {short}",
                            variable=self.param_all_vars[col],
                            command=self._refresh_plots).pack(side="left", padx=(0, 20))

        ttk.Label(param_frame, text="Mask radius r:").pack(side="left", padx=(10, 5))
        self.radius_enabled = {r: tk.BooleanVar(value=True) for r in self.radii}
        for r in self.radii:
            ttk.Checkbutton(param_frame, text=r, variable=self.radius_enabled[r],
                            command=self._on_param_change).pack(side="left", padx=3)

        slider_frame = ttk.Frame(self.main_container, padding=(0, 4))
        slider_frame.pack(fill="x")

        ttk.Label(slider_frame, text="Timepoint:").pack(side="left")
        self.t_scale = ttk.Scale(
            slider_frame, from_=0, to=max(0, self.user_t.get() - 1), orient="horizontal",
            variable=self.t_var, command=lambda v: self._on_scale_change(v, self.t_var, self.t_label)
        )
        self.t_scale.pack(side="left", fill="x", expand=True, padx=5)
        self.t_label = ttk.Label(slider_frame, text="0")
        self.t_label.pack(side="left", padx=(0, 20))

        ttk.Label(slider_frame, text="Z-slice:").pack(side="left")
        self.z_scale = ttk.Scale(
            slider_frame, from_=0, to=max(0, self.user_z.get() - 1), orient="horizontal",
            variable=self.z_var, command=lambda v: self._on_scale_change(v, self.z_var, self.z_label)
        )
        self.z_scale.pack(side="left", fill="x", expand=True, padx=5)
        self.z_label = ttk.Label(slider_frame, text="0")
        self.z_label.pack(side="left")

        contrast_frame = ttk.Frame(self.main_container, padding=(0, 4))
        contrast_frame.pack(fill="x")

        ttk.Label(contrast_frame, text="Contrast Settings:").pack(side="left", padx=(0, 10))
        ttk.Label(contrast_frame, text="Channel:").pack(side="left")
        contrast_combo = ttk.Combobox(contrast_frame, textvariable=self.contrast_channel_var,
                                      values=["Collagen", "Cell", "Texture"], state="readonly", width=10)
        contrast_combo.pack(side="left", padx=5)
        contrast_combo.bind("<<ComboboxSelected>>", self._on_contrast_channel_change)

        ttk.Label(contrast_frame, text="Low %:").pack(side="left", padx=(10, 0))
        low_scale = ttk.Scale(
            contrast_frame, from_=0, to=50, orient="horizontal",
            variable=self.contrast_low_var, command=self._on_contrast_value_change,
        )
        low_scale.pack(side="left", fill="x", expand=True, padx=5)
        self.contrast_low_label = ttk.Label(
            contrast_frame, text=f"{self.contrast_low_var.get():.1f}"
        )
        self.contrast_low_label.pack(side="left", padx=(5, 10))

        ttk.Label(contrast_frame, text="High %:").pack(side="left", padx=(10, 0))
        high_scale = ttk.Scale(
            contrast_frame, from_=50, to=100, orient="horizontal",
            variable=self.contrast_high_var, command=self._on_contrast_value_change,
        )
        high_scale.pack(side="left", fill="x", expand=True, padx=5)
        self.contrast_high_label = ttk.Label(
            contrast_frame, text=f"{self.contrast_high_var.get():.1f}"
        )
        self.contrast_high_label.pack(side="left", padx=(5, 0))

        # Matplotlib visualization panes
        main_paned = ttk.PanedWindow(self.main_container, orient="vertical")
        main_paned.pack(fill="both", expand=True, pady=5)

        img_frame = ttk.Frame(main_paned)
        main_paned.add(img_frame, weight=2)

        self.fig_img = Figure(figsize=(12, 4), dpi=100)
        self.canvas_img = FigureCanvasTkAgg(self.fig_img, master=img_frame)
        self.canvas_img.get_tk_widget().pack(fill="both", expand=True)

        plot_frame = ttk.Frame(main_paned)
        main_paned.add(plot_frame, weight=1)

        self.fig_plot = Figure(figsize=(12, 3), dpi=100)
        self.canvas_plot = FigureCanvasTkAgg(self.fig_plot, master=plot_frame)
        ttk.Label(plot_frame, textvariable=self.plot_selection_var).pack(fill="x", padx=5)
        self.canvas_plot.get_tk_widget().pack(fill="both", expand=True)
        self.canvas_plot.mpl_connect("pick_event", self._on_plot_point_pick)
        self.canvas_plot.mpl_connect("motion_notify_event", self._on_plot_hover)

        # Setup combo items
        positions = self.image_lib.positions() if self.image_lib else ["Pos0"]
        self.pos_combo["values"] = positions
        if positions:
            self.pos_combo.current(0)

        if self.grouped_df is not None and "feature" in self.grouped_df.columns:
            features = sorted(self.grouped_df["feature"].unique())
            self.feature_combo["values"] = features
            if features:
                self.feature_combo.current(0)
        
        self._on_position_change()

    def _on_position_change(self, event=None):
        if not self.image_lib:
            return
        pos = self.current_pos.get()
        cells = self.image_lib.cells_for_position(pos)

        self.cell_listbox.delete(0, tk.END)
        for c in cells:
            self.cell_listbox.insert(tk.END, c)

        if cells:
            self.cell_listbox.select_set(0)

        self._update_param_choices()
        self._refresh_images()
        self._refresh_plots()

    def _on_cell_selection_change(self, event=None):
        if self.cell_listbox.curselection():
            self.all_cells_var.set(False)
        self._refresh_images()
        self._refresh_plots()

    def _on_feature_change(self, event=None):
        self._update_param_choices()
        self._refresh_images()
        self._refresh_plots()

    def _on_param_change(self, event=None):
        self._refresh_images()
        self._refresh_plots()

    def _update_param_choices(self):
        """Offer only the D, R and Q values present for this position and feature."""
        df = self.grouped_df
        df = df[(df["position"] == self.current_pos.get())
                & (df["feature"] == self.current_feature.get())]
        for col, combo in self.param_combos.items():
            values = sorted(df[col].unique(), key=natural_key)
            combo["values"] = values
            if self.param_vars[col].get() not in values:
                self.param_vars[col].set(values[0] if values else "")

    def _on_all_cells_toggle(self):
        if self.all_cells_var.get():
            self.cell_listbox.selection_clear(0, tk.END)
        self._refresh_images()
        self._refresh_plots()

    def _on_scale_change(self, val, var, label):
        v = int(float(val))
        var.set(v)
        label.config(text=str(v))
        self._refresh_images()


    def _on_contrast_channel_change(self, event=None):
        """Switches the spinbox values when changing channels in the dropdown."""
        ch = self.contrast_channel_var.get().lower()
        if ch in self.contrast_values:
            # Temporarily unbind/disable live updates while loading channel values
            self.contrast_low_var.set(self.contrast_values[ch]["low"])
            self.contrast_high_var.set(self.contrast_values[ch]["high"])
            self._refresh_images()

    def _on_contrast_value_change(self, event=None):
        """Safely reads the contrast fields and redraws the images."""
        ch = self.contrast_channel_var.get().lower()
        if ch not in self.contrast_values:
            return

        try:
            low_val = float(self.contrast_low_var.get())
            high_val = float(self.contrast_high_var.get())
        except (tk.TclError, ValueError):
            # Ignore intermediate states while the user is actively backspacing/typing
            return

        # Ensure low percentile stays below high percentile
        if low_val < high_val:
            self.contrast_values[ch]["low"] = low_val
            self.contrast_values[ch]["high"] = high_val
            self._refresh_images()

    def _reset_folders(self):
        if hasattr(self, "main_container"):
            self.main_container.destroy()
        self._build_setup_frame()

    def _get_selected_cells(self):
        if self.all_cells_var.get():
            return [self.cell_listbox.get(i) for i in range(self.cell_listbox.size())]
        sel_indices = self.cell_listbox.curselection()
        if not sel_indices:
            if self.cell_listbox.size() > 0:
                return [self.cell_listbox.get(0)]
            return []
        return [self.cell_listbox.get(i) for i in sel_indices]

    def _selected_radii(self):
        return [r for r in self.radii if self.radius_enabled[r].get()]

    def _selected_param_values(self, col):
        if self.param_all_vars[col].get():
            return list(self.param_combos[col]["values"])
        return [self.param_vars[col].get()]

    def _param_label(self, params):
        return " ".join(params[c] for c in PARAM_COLS if params[c] != "-")

    def _filter_data(self):
        """Rows for the current position, feature, statistic and D/R/Q selection."""
        df = self.grouped_df
        keep = ((df["position"] == self.current_pos.get())
                & (df["feature"] == self.current_feature.get())
                & (df["statistic"] == self.current_statistic.get().lower()))
        for col in PARAM_COLS:
            keep &= df[col].isin(self._selected_param_values(col))
        return df[keep]

    def _build_masks(self, pos, t, z, selected_cells):
        masks_by_radius = {}
        for r in self._selected_radii():
            combined_mask = None
            for c in selected_cells:
                mf = self.image_lib.find_mask_file(pos, r, c)
                if not mf:
                    continue
                m_stack = self.image_lib.load_mask_stack(mf)
                m_slice = extract_2d_slice(m_stack, t, z, self.user_t.get(), self.user_z.get())
                if m_slice is None:
                    continue
                m = (m_slice > 0)
                combined_mask = m if combined_mask is None else np.logical_or(combined_mask, m)
            if combined_mask is not None:
                masks_by_radius[r] = combined_mask.astype(np.uint8)
        return masks_by_radius

    def _refresh_images(self):
        print("Refreshing images...", flush=True)
        if not self.image_lib:
            print("Image refresh skipped: image library is not initialized.", flush=True)
            return
        pos = self.current_pos.get()
        t = self.t_var.get()
        z = self.z_var.get()
        current_feature = self.current_feature.get()
        params = {col: self.param_vars[col].get() for col in PARAM_COLS}

        selected_cells = self._get_selected_cells()
        print(
            f"Image refresh state: position={pos!r}, timepoint={t}, z={z}, "
            f"feature={current_feature!r}, params={params}, "
            f"selected_cells={len(selected_cells)}",
            flush=True,
        )
        print("Building cell-mask overlays...", flush=True)
        masks_by_radius = self._build_masks(pos, t, z, selected_cells)
        print(f"Mask overlays built for radii: {list(masks_by_radius)}", flush=True)

        imgs, norms, overlays = {}, {}, {}
        self._loaded_files = {}
        for ch in ("collagen", "cell", "texture"):
            if ch == "texture":
                f = self.image_lib.find_texture_file(pos, t, current_feature, params)
            else:
                f = self.image_lib.find_channel_file(ch, pos, t)
            print(f"Selected file for channel '{ch}': {f!r}", flush=True)
            self._loaded_files[ch] = f
            img = None
            if f:
                print(f"  [{ch}] opening stack...", flush=True)
                stack = self.image_lib.load_channel_stack(f)
                print(f"  [{ch}] stack: shape={getattr(stack, 'shape', None)}, "
                      f"dtype={getattr(stack, 'dtype', None)}, "
                      f"memmap={isinstance(stack, np.memmap)}", flush=True)
                #print(f"Loaded channel '{ch}' stack with shape {stack.shape}", flush=True)
                img = extract_2d_slice(stack, t, z, self.user_t.get(), self.user_z.get())
                #print(f"Extracted channel '{ch}' slice with shape {getattr(img, 'shape', None)}", flush=True)
            print(f"  [{ch}] slice: shape={getattr(img, 'shape', None)}", flush=True)
            c = self.contrast_values[ch]
            imgs[ch] = img
            is_texture = ch == "texture"
            norms[ch] = normalize_for_display(img, c["low"], c["high"], is_texture)
            print(f"  [{ch}] normalized", flush=True)
            overlays[ch] = build_overlay_rgb(img, masks_by_radius, self.radii, self.radius_colors,
                                            p_low=c["low"], p_high=c["high"],
                                            ignore_background=is_texture)

        print("  channels done; drawing figure...", flush=True)
        self.fig_img.clear()
        grid = self.fig_img.add_gridspec(2, 6, height_ratios=[3, 1])
        axes = [self.fig_img.add_subplot(grid[0, i]) for i in range(6)]
        panels = [
            (norms["collagen"], "Collagen Raw", False),
            (norms["cell"], "Cell Raw", False),
            (norms["texture"], "Texture Raw", False),
            (overlays["collagen"], "Collagen Overlay", True),
            (overlays["cell"], "Cell Overlay", True),
            (overlays["texture"], "Texture Overlay", True),
        ]
        for ax, (data, title, _) in zip(axes, panels):
            print(f"  imshow '{title}': shape={getattr(data, 'shape', None)}, "
                  f"dtype={getattr(data, 'dtype', None)}, "
                  f"min={np.nanmin(data):.4g}, max={np.nanmax(data):.4g}", flush=True)
            # Fixed vmin/vmax so matplotlib does not re-stretch the contrast
            ax.imshow(data, cmap=None if _ else "gray", vmin=0, vmax=1)
            ax.set_title(title, fontsize=10)
            ax.axis("off")

        for i, ch in enumerate(("collagen", "cell", "texture")):
            print(f"  histogram '{ch}'...", flush=True)
            try:
                self._draw_histogram(self.fig_img.add_subplot(grid[1, i]), ch, imgs[ch])
            except Exception:
                print(f"  histogram '{ch}' FAILED:", flush=True)
                traceback.print_exc(file=sys.stdout)
                sys.stdout.flush()

        print("  panels + histograms drawn; layout...", flush=True)
        self.fig_img.tight_layout()
        self.canvas_img.draw_idle()
        print("  image figure done; updating status...", flush=True)
        self._update_status()
        print("  image refresh complete.", flush=True)
        #print("Image refresh complete.", flush=True)

    def _draw_histogram(self, ax, channel, img):
        """Intensity histogram of the displayed slice with the contrast limits."""
        def step(msg):
            print(f"    hist[{channel}] {msg}", flush=True)

        # If anything below hangs, dump every thread's Python stack to the crash log
        faulthandler.dump_traceback_later(20, repeat=False, file=_FAULT_LOG)
        try:
            selected = channel == self.contrast_channel_var.get().lower()
            c = self.contrast_values[channel]
            title = f"{channel.title()}: {c['low']:.1f}-{c['high']:.1f}%"
            ax.set_title(title, fontsize=8, fontweight="bold" if selected else "normal")
            ax.tick_params(labelsize=7)
            step("title/ticks set")
            if img is None:
                ax.text(0.5, 0.5, "no file", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8)
                return

            pixels, lo, hi, _ = contrast_limits(
                img, c["low"], c["high"], ignore_background=channel == "texture"
            )
            step(f"contrast limits: {pixels.size} px, lo={lo:.4g}, hi={hi:.4g}")
            if pixels.size == 0:
                return

            # Bin with numpy and draw one step line: much lighter than ax.hist(), which
            # creates one bar patch per bin, and immune to log-scale bar-bottom issues.
            pixels = np.ascontiguousarray(pixels, dtype=np.float64)
            counts, edges = np.histogram(pixels, bins=128)
            step("binned")
            # Plain-Python log (128 values) and a simple Line2D instead of numpy's log ufunc
            # and a filled patch: both crashed natively on some Windows/numpy builds.
            step(f"max count {int(counts.max())}")
            heights = [math.log1p(float(cnt)) for cnt in counts]
            step("log computed")
            centers = [0.5 * (float(edges[i]) + float(edges[i + 1])) for i in range(len(heights))]
            ax.plot(centers, heights, drawstyle="steps-mid", color="0.4", linewidth=1.0)
            ax.set_ylim(0, max(heights) * 1.05 if heights and max(heights) > 0 else 1)
            ax.set_ylabel("log(1+count)", fontsize=7)
            step("drawn")
            ax.axvline(lo, color="tab:blue", linewidth=1.2)
            ax.axvline(hi, color="tab:red", linewidth=1.2)
            ax.set_xlabel(f"min shown {lo:.3g} | max shown {hi:.3g}", fontsize=7)
            step("done")
        finally:
            faulthandler.cancel_dump_traceback_later()

    def _data_timepoint_offset(self):
        """1 if the dataframe timepoints for this position start at 1, else 0."""
        timepoints = pd.to_numeric(
            self.grouped_df.loc[
                self.grouped_df["position"] == self.current_pos.get(), "timepoint"
            ],
            errors="coerce",
        ).dropna()
        return int(not timepoints.empty and timepoints.min() == 1)

    def _update_status(self):
        """Rebuilds the status line from the current state of every control."""
        if self.grouped_df is None or self.grouped_df.empty:
            return
        df = self.grouped_df
        t = self.t_var.get()
        data_t = t + self._data_timepoint_offset()
        feat = self.current_feature.get()
        stat = self.current_statistic.get().lower()
        cells = self._get_selected_cells()
        shown = {col: self.param_vars[col].get() for col in PARAM_COLS}
        plotted = " ".join(
            "/".join(v for v in self._selected_param_values(col) if v != "-")
            for col in PARAM_COLS
        )

        text = (f"{self.current_pos.get()} | t index {t} (dataframe t {data_t}) | "
                f"z {self.z_var.get()} | {feat} {stat} | ")
        single = not any(len(self._selected_param_values(c)) > 1 for c in PARAM_COLS)
        if len(cells) == 1 and single:
            rows = self._filter_data()
            rows = rows[(rows["cell"] == str(cells[0])) & (rows["timepoint"] == data_t)]
            values = dict(zip(rows["mask_type"], rows["value"]))
            text += f"cell {cells[0]} | plot {plotted} | " + ", ".join(
                f"{r}: {values[r]:.4g}" if r in values else f"{r}: no data"
                for r in self._selected_radii()
            )
        else:
            text += f"{len(cells)} cell(s) | plot {plotted}"

        texture_file = getattr(self, "_loaded_files", {}).get("texture")
        name = os.path.basename(texture_file) if texture_file else "none found"
        text += f"\nTexture image ({self._param_label(shown)}): {name}"
        self.plot_selection_var.set(text)

    def _on_plot_point_pick(self, event):
        if self.grouped_df is None or self.grouped_df.empty:
            return
        point_rows = self._plot_point_rows.get(event.artist)
        if point_rows is None or not len(event.ind):
            return

        point_index = int(event.ind[0])
        if point_index >= len(point_rows):
            return
        row = point_rows.iloc[point_index]
        if pd.isna(row["timepoint"]):
            return

        data_timepoint = float(row["timepoint"])
        image_timepoint = int(round(data_timepoint)) - self._data_timepoint_offset()
        image_timepoint = max(0, min(image_timepoint, self.user_t.get() - 1))

        cell_id = clean_cell_id(row["cell"])
        self.all_cells_var.set(False)
        self.cell_listbox.selection_clear(0, tk.END)
        for index in range(self.cell_listbox.size()):
            if clean_cell_id(self.cell_listbox.get(index)) == cell_id:
                self.cell_listbox.selection_set(index)
                self.cell_listbox.see(index)
                break

        # Show the texture map belonging to the clicked line
        for col in PARAM_COLS:
            self.param_vars[col].set(row[col])

        self.t_var.set(image_timepoint)
        self.t_label.config(text=str(image_timepoint))
        self._refresh_images()
        self._refresh_plots()

    def _on_plot_hover(self, event):
        annotation = self._plot_hover_annotation
        if annotation is None:
            return

        hovered_row = None
        for artist, point_rows in self._plot_point_rows.items():
            if artist.axes is not event.inaxes:
                continue
            ax = artist.axes
            contains, details = artist.contains(event)
            indices = details.get("ind", [])
            if not contains or not len(indices):
                continue

            indices = np.asarray(indices, dtype=int)
            x_data = np.asarray(artist.get_xdata())[indices]
            y_data = np.asarray(artist.get_ydata())[indices]
            xy = np.column_stack((x_data, y_data))
            display_xy = ax.transData.transform(xy)
            mouse_xy = np.array([event.x, event.y])
            point_index = int(indices[np.argmin(np.sum((display_xy - mouse_xy) ** 2, axis=1))])
            if point_index < len(point_rows):
                hovered_row = point_rows.iloc[point_index]
                break

        if hovered_row is None or pd.isna(hovered_row["timepoint"]):
            if annotation.get_visible():
                annotation.set_visible(False)
                self.canvas_plot.draw_idle()
            return

        timepoint = hovered_row["timepoint"]
        display_timepoint = (
            str(int(timepoint))
            if float(timepoint).is_integer()
            else str(timepoint)
        )
        tooltip_text = (
            f"Timepoint: {display_timepoint}\n"
            f"Cell: {clean_cell_id(hovered_row['cell'])}\n"
            f"Radius: {hovered_row['mask_type']} | {self._param_label(hovered_row)}\n"
            f"Value: {hovered_row['value']:.6g}"
        )
        figure_x, figure_y = self.fig_plot.transFigure.inverted().transform(
            (event.x, event.y)
        )
        figure_x = min(max(figure_x + 0.015, 0.01), 0.76)
        figure_y = min(max(figure_y + 0.015, 0.02), 0.88)
        changed = (
            not annotation.get_visible()
            or annotation.get_text() != tooltip_text
            or annotation.get_position() != (figure_x, figure_y)
        )
        annotation.set_position((figure_x, figure_y))
        annotation.set_text(tooltip_text)
        annotation.set_visible(True)
        if changed:
            self.canvas_plot.draw_idle()

    def _refresh_plots(self, event=None):
        if self.grouped_df is None or self.grouped_df.empty:
            return
        print("Refreshing plots...", flush=True)

        feat = self.current_feature.get()
        df_selected = self._filter_data()

        self.fig_plot.clear()
        self._plot_point_rows = {}
        self._plot_hover_annotation = self.fig_plot.text(
            0,
            0,
            "",
            transform=self.fig_plot.transFigure,
            verticalalignment="bottom",
            fontsize=8,
            zorder=1000,
            clip_on=False,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "alpha": 0.95},
        )
        self._plot_hover_annotation.set_visible(False)

        radii = self._selected_radii()
        if not radii:
            self.canvas_plot.draw_idle()
            self._update_status()
            return

        axes = self.fig_plot.subplots(1, len(radii), sharey=True, squeeze=False)[0]

        selected_cells = self._get_selected_cells()
        combos = sorted(
            set(df_selected[PARAM_COLS].itertuples(index=False, name=None)),
            key=lambda c: [natural_key(v) for v in c],
        )
        linestyles = ['-', '--', ':', '-.']
        markers = ['.', 'x', '^', 's', '+']
        handles = {}

        for idx, r in enumerate(radii):
            ax = axes[idx]
            df_r = df_selected[df_selected["mask_type"] == r]

            for combo_idx, combo in enumerate(combos):
                params = dict(zip(PARAM_COLS, combo))
                df_combo = df_r
                for col, value in params.items():
                    df_combo = df_combo[df_combo[col] == value]
                for cell_idx, cell_id in enumerate(selected_cells):
                    df_cell = df_combo[df_combo["cell"] == str(cell_id)].sort_values("timepoint")
                    if df_cell.empty:
                        continue
                    label = f"Cell {cell_id}"
                    if len(combos) > 1:
                        label += f" ({self._param_label(params)})"
                    # One cell: colour shows the D/R/Q combination.
                    # Several cells: colour shows the cell, line style the combination.
                    color_idx = combo_idx if len(selected_cells) == 1 else cell_idx
                    line, = ax.plot(
                        df_cell["timepoint"],
                        df_cell["value"],
                        color=f"C{color_idx % 10}",
                        marker=markers[(combo_idx // len(linestyles)) % len(markers)],
                        linewidth=1.5,
                        linestyle=linestyles[combo_idx % len(linestyles)],
                        label=label,
                        picker=5,
                    )
                    handles.setdefault(label, line)
                    self._plot_point_rows[line] = df_cell.reset_index(drop=True)

            ax.set_title(f"Radius: {r}", fontsize=10)
            ax.set_xlabel("Timepoint")
            if idx == 0:
                ax.set_ylabel(feat, fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.6)

        right = 1.0
        if 1 < len(handles) <= 24:
            self.fig_plot.legend(handles.values(), handles.keys(),
                                 fontsize="x-small", loc="center right")
            right = 0.87
        elif len(handles) > 24:
            self.fig_plot.suptitle(
                f"{len(handles)} lines: legend hidden, hover a point to identify it",
                fontsize=9)

        self.fig_plot.tight_layout(rect=(0, 0, right, 1))
        self.canvas_plot.draw_idle()
        self._update_status()


if __name__ == "__main__":
    app = CollagenViewerApp()
    app.mainloop()