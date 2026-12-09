import os
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
import json
import numpy as np
import tifffile
import pandas as pd
import re
import matplotlib
matplotlib.use('Agg')  # non-interactive backend — avoids popping up windows during batch runs
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import distance_transform_edt, find_objects
from collections import defaultdict
from scipy.optimize import curve_fit  # noqa: F401  (unused; kept so DLLs load in the same order as the original script)
from sklearn.mixture import GaussianMixture

# =============================================================================
# PARAMETERS — loaded from shared JSON config
# =============================================================================

CONFIG_PATH = os.environ.get(
    'MASK_CONFIG_PATH',
    r"C:\Users\hwilson23\Documents\GitHub\collagen_3D_quantification\config.json")  # <-- point this at your config.json

with open(CONFIG_PATH, 'r') as f:
    _cfg = json.load(f)

_mask_cfg   = _cfg['mask']
_params_cfg = _cfg['params']

csv_dir    = _mask_cfg['csv_path']    # folder containing per-position TrackMate CSVs
image_dir  = _mask_cfg['image_path']  # folder containing per-position cell-channel TIFF stacks
out_dir    = _mask_cfg['out_dir']
cellprefix = _mask_cfg['cellprefix']  # prefix for cell channel images (e.g. 'C1-' or 'C2-')

# folder with the per-position Cellpose label TIFFs (same T/Z/Y/X shape as the cell image)
cellpose_dir    = _mask_cfg['cellpose_path']
cellpose_prefix = _mask_cfg.get('cellpose_prefix')   # optional filename prefix filter (None = no filter)

xy_pixel_um = _params_cfg['xy_pixel_um']   # microns per XY pixel
z_step_um   = _params_cfg['z_step']        # microns per Z slice
stacks      = _params_cfg['stacks']        # e.g. ["Pos0", "Pos1", "Pos2", "Pos4", "Pos5", "Pos6"]

csv_units = _mask_cfg.get('csv_units', 'um')
csv_um_per_px = xy_pixel_um if csv_units == 'um' else 1.0

# ---------------------------------------------------------------------------
# DILATION SETTINGS (replaces shell_radii_um)
# ---------------------------------------------------------------------------
# config.json -> mask.dilation_px is a list. Each entry is either
#   N          -> the Cellpose cell mask dilated by N pixels (N = 0 -> the cell itself)
#   [inner, N] -> a ring: dilated by N pixels, minus the region within `inner`
#                 pixels of the cell (inner = 0 means solid, like the old spheres)
# Example: "dilation_px": [0, 5, 10, [5, 10]]
#
# Distances are measured in XY pixels. With dilate_isotropic = true (default) the
# same physical distance is used in Z (N XY pixels = N * xy_pixel_um microns, which is
# N * xy_pixel_um / z_step_um slices). With false, N is used as a plain voxel count
# in X, Y and Z.
def _parse_dilation(entry):
    if isinstance(entry, (list, tuple)):
        inner, outer = entry
    else:
        inner, outer = 0, entry
    inner, outer = float(inner), float(outer)
    if inner < 0 or outer < 0 or (inner > 0 and inner >= outer):
        raise ValueError(f"Invalid dilation entry {entry!r}: need 0 <= inner < outer")
    return inner, outer

dilation_settings = [_parse_dilation(e) for e in _mask_cfg['dilation_px']]
dilate_isotropic  = _mask_cfg.get('dilate_isotropic', True)

z_profile_disk_px = _mask_cfg['z_profile_disk_px']  # XY disk radius (pixels) used to compute Z intensity profile

# If the Cellpose mask is 0 at the spot centre (at every candidate Z), look in this
# neighbourhood for the most common non-zero label instead.
lookup_search_xy_px   = _mask_cfg.get('lookup_search_xy_px', 2)
lookup_search_z_slices = _mask_cfg.get('lookup_search_z_slices', 2)


# =============================================================================
# RESOLVE PER-POSITION FILES
# =============================================================================

def find_position_file(directory, pos_tag, extension, prefix=None):
    """
    Find the single file in `directory` whose name contains `pos_tag`
    (e.g. 'Pos0') as a standalone token, not as a prefix of 'Pos10'/'Pos1' etc.,
    with the given extension.

    The (?!\\d) negative lookahead means 'Pos0' matches when followed by
    '-', '.', '_', or end-of-string, but NOT when followed by another digit —
    so searching for 'Pos1' won't accidentally match inside 'Pos10', and
    'Pos0' still matches an oddly-named file like '..._Pos0-1.tif'.

    If `prefix` is given, only filenames starting with that exact prefix are
    considered — e.g. prefix='C2-' selects 'C2-flucol..._Pos0.tif' while
    excluding 'C1-flucol..._Pos0.tif' and 'sub7000C1-flucol..._Pos0.tif'
    (the latter doesn't start with 'C1-', but this keeps channel selection
    explicit and safe regardless of naming variants).
    """
    candidates = [
        f for f in os.listdir(directory)
        if f.lower().endswith(extension.lower())
        and re.search(rf'{pos_tag}(?!\d)', f)
        and (prefix is None or f.startswith(prefix))
    ]
    if not candidates:
        prefix_note = f" with prefix '{prefix}'" if prefix else ""
        raise FileNotFoundError(
            f"No {extension} file matching '{pos_tag}'{prefix_note} in {directory}")
    if len(candidates) > 1:
        raise ValueError(f"Multiple {extension} files matching '{pos_tag}' in {directory}: {candidates}")
    return os.path.join(directory, candidates[0])


# =============================================================================
# LOAD CELLPOSE LABELS
# =============================================================================

def load_labels_tzyx(path):
    """Load a label TIFF and return it as a (T, Z, Y, X) array, adding missing axes
    and squeezing singleton extra axes (based on the TIFF's own axis metadata)."""
    with tifffile.TiffFile(path) as f:
        series = f.series[0]
        img = series.asarray()
        axes = list(series.axes)

    for i in range(len(axes) - 1, -1, -1):
        if axes[i] not in "TZYX":
            if img.shape[i] != 1:
                raise ValueError(f"Unsupported axis '{axes[i]}' (size {img.shape[i]}) in {path}")
            img = np.squeeze(img, axis=i)
            axes.pop(i)

    for a in "TZYX":
        if a not in axes:
            img = np.expand_dims(img, axis=0)
            axes.insert(0, a)

    return np.transpose(img, [axes.index(a) for a in "TZYX"])


# =============================================================================
# PARSE TRACKMATE CSV
# =============================================================================

def parse_spots_csv(csv_path):
    """Parse TrackMate spots CSV (auto-detected separator, 4 header rows).
    Returns list of per-particle dicts: [{frame: (x_um, y_um)}, ...]
    """
    df = pd.read_csv(csv_path, sep=None, engine='python', header=0, skiprows=[1, 2, 3])
    df = df[pd.to_numeric(df['TRACK_ID'], errors='coerce').notna()].copy()
    df = df.astype({'TRACK_ID': int, 'FRAME': int,
                    'POSITION_X': float, 'POSITION_Y': float})
    particles = defaultdict(dict)
    # Explicit casts: iterrows() can upcast ints to floats when all columns are numeric
    for tid, fr, x, y in zip(df['TRACK_ID'], df['FRAME'], df['POSITION_X'], df['POSITION_Y']):
        particles[int(tid)][int(fr)] = (float(x), float(y))
    return [particles[k] for k in sorted(particles.keys())]


# =============================================================================
# INTERPOLATE TRACKS
# =============================================================================

def interpolate_tracks(particles):
    """Linearly interpolate XY positions for gap frames within each track."""
    interpolated = []
    for track in particles:
        if not track:
            continue
        ts = sorted(track.keys())
        full_track = {}
        for i in range(len(ts) - 1):
            t0, t1 = ts[i], ts[i + 1]
            x0, y0 = track[t0]
            x1, y1 = track[t1]
            for t in range(t0, t1):
                alpha = (t - t0) / (t1 - t0)
                full_track[t] = (x0 + alpha * (x1 - x0),
                                 y0 + alpha * (y1 - y0))
        full_track[ts[-1]] = track[ts[-1]]
        interpolated.append(full_track)
    return interpolated


# =============================================================================
# Z PROFILE: find best focal Z slice for a cell
# =============================================================================

def find_z_peaks(z_profile, max_components=3):
    """
    Fit a 1- or 2-component GMM to the Z profile.
    Returns list of (z_center, weight) sorted by weight descending.
    Automatically selects number of components by BIC.
    """
    z = np.arange(len(z_profile))

    # Normalise profile to use as a probability-like weight
    p = z_profile - z_profile.min()
    p = p / p.sum() if p.sum() > 0 else np.ones(len(z)) / len(z)

    # Weighted sample: repeat each z index proportional to its intensity
    samples = np.repeat(z, np.round(p * 1000).astype(int))[:, None]

    best_bic = np.inf
    best_gmm = None

    for n in range(1, max_components + 1):
        if len(samples) < n:
            break
        gmm = GaussianMixture(n_components=n, random_state=0)
        gmm.fit(samples)
        bic = gmm.bic(samples)
        if bic < best_bic:
            best_bic = bic
            best_gmm = gmm

    if best_gmm is None:  # flat/empty profile — fall back to the brightest slice
        return [(float(np.argmax(z_profile)), 1.0)]

    centers = best_gmm.means_.flatten()
    weights = best_gmm.weights_.flatten()
    return sorted(zip(centers.tolist(), weights.tolist()),
                  key=lambda x: -x[1])


def find_z_center(image_tzyx, t, center_row, center_col,
                  disk_radius_px, n_z, label="", two_peak_pdf=None):
    H, W = image_tzyx.shape[2], image_tzyx.shape[3]
    rows, cols = np.ogrid[:H, :W]
    disk = ((rows - center_row)**2 + (cols - center_col)**2) <= disk_radius_px**2
    z_profile = np.array([
        image_tzyx[t, z][disk].mean() if disk.any() else 0.0
        for z in range(n_z)])

    peaks = find_z_peaks(z_profile, max_components=2)
    z_center = int(round(float(peaks[0][0])))

    if len(peaks) > 1 and peaks[1][1] > 0.2:  # only warn if second peak is substantial
        print(f"    {label} ⚠ Two Z peaks at t={t}: "
              f"z={peaks[0][0]:.1f} (w={peaks[0][1]:.2f}), "
              f"z={peaks[1][0]:.1f} (w={peaks[1][1]:.2f})")

        if two_peak_pdf is not None:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(z_profile, marker='o', markersize=3, label='Z profile')
            colors = ['tab:red', 'tab:orange', 'tab:green']
            for i, (center, weight) in enumerate(peaks):
                ax.axvline(center, color=colors[i % len(colors)], linestyle='--',
                           label=f'peak {i+1}: z={center:.1f}, w={weight:.2f}')
            ax.set_xlabel('Z slice')
            ax.set_ylabel('Mean intensity')
            ax.set_title(f'Two Z peaks — particle {label}, frame t={t}')
            ax.legend(fontsize=8)
            fig.tight_layout()
            two_peak_pdf.savefig(fig)
            plt.close(fig)

    return z_center, z_profile, peaks


# =============================================================================
# STEP 1: LINK TRACKED SPOTS TO CELLPOSE LABELS
# =============================================================================

def lookup_mask_id(cp_t, z_candidates, z_ref, row, col, r_xy, r_z):
    """Cellpose label belonging to a spot.

    1. Try the label at the spot's XY position at each candidate Z (best Z peak first).
    2. If all of those are background, take the most common non-zero label in a small
       neighbourhood (±r_xy pixels, ±r_z slices) around the best Z.
    Returns 0 if nothing is found.
    """
    n_z = cp_t.shape[0]
    for z in z_candidates:
        if 0 <= z < n_z:
            m = cp_t[z, row, col]
            if m != 0:
                return int(m)

    z0, z1 = max(z_ref - r_z, 0), min(z_ref + r_z + 1, n_z)
    patch = cp_t[z0:z1,
                 max(row - r_xy, 0):row + r_xy + 1,
                 max(col - r_xy, 0):col + r_xy + 1]
    nz = patch[patch != 0]
    if nz.size == 0:
        return 0
    vals, counts = np.unique(nz, return_counts=True)
    return int(vals[np.argmax(counts)])


def assign_cellpose_labels(image_tzyx, cellpose_tzyx, particles, z_profile_disk_px,
                           two_peak_pdf=None):
    """For every (interpolated) track position, find the Cellpose label it sits in.

    This is the slow part (Z-profile fitting) and does not depend on the dilation
    setting, so it is done once per position.

    Returns:
        assignments  {frame: [(particle_id, cellpose_label), ...]}
        t_min, t_max frame range covered by the tracks
        n_missed     number of spot positions with no Cellpose label
    """
    n_t, n_z, H, W = image_tzyx.shape
    interpolated = interpolate_tracks(particles)

    all_frames = [t for track in particles for t in track.keys()]
    t_min, t_max = min(all_frames), max(all_frames)
    if t_max >= n_t:
        print(f"  WARNING: tracks reach frame {t_max} but the image only has {n_t} frames; "
              f"later frames are skipped.")

    assignments = defaultdict(list)
    n_missed = n_dup = 0

    for t_abs in range(t_min, min(t_max, n_t - 1) + 1):
        print(f"  Locating cells: frame {t_abs}  ({t_abs - t_min + 1}/{t_max - t_min + 1})", end='\r')
        cp_t = cellpose_tzyx[t_abs]
        seen = {}

        for particle_id, track in enumerate(interpolated):
            if t_abs not in track:
                continue
            x_um, y_um = track[t_abs]
            col = int(round(x_um / csv_um_per_px))
            row = int(round(y_um / csv_um_per_px))
            if not (0 <= row < H and 0 <= col < W):
                continue

            z_center, _, peaks = find_z_center(
                image_tzyx, t_abs, row, col, z_profile_disk_px, n_z, particle_id,
                two_peak_pdf=two_peak_pdf)

            z_candidates = [int(round(c)) for c, _ in peaks]  # best peak first
            mask_id = lookup_mask_id(cp_t, z_candidates, z_center, row, col,
                                     lookup_search_xy_px, lookup_search_z_slices)
            if mask_id == 0:
                print(f"\n    No Cellpose mask for particle {particle_id}, t={t_abs} "
                      f"(row={row}, col={col}, z={z_center})")
                n_missed += 1
                continue

            if mask_id in seen:
                print(f"\n    Particles {seen[mask_id]} and {particle_id} both fall in "
                      f"Cellpose label {mask_id} at t={t_abs}")
                n_dup += 1
            else:
                seen[mask_id] = particle_id
            assignments[t_abs].append((particle_id, mask_id))

    print()
    if n_dup:
        print(f"  WARNING: {n_dup} spot(s) shared a Cellpose label with another track in the same frame.")
    return assignments, t_min, t_max, n_missed


# =============================================================================
# STEP 2: DILATE THE CELLPOSE MASKS
# =============================================================================

def create_3d_dilated_masks(cellpose_tzyx, assignments, t_min, t_max,
                            inner_px, outer_px, xy_pixel_um, z_step_um,
                            isotropic=True):
    """
    Build the combined label volume and per-cell volumes from the Cellpose masks,
    each dilated by `outer_px` pixels (and, if inner_px > 0, hollowed out so only the
    ring between inner_px and outer_px remains).

    In the combined volume, where dilated cells overlap each voxel goes to the cell
    whose mask is nearest. The per-cell volumes are independent (they can overlap).

    Returns:
        label_ztyx  (Z, T, Y, X) uint16 — particle_id + 1 (0 = background)
        per_cell    {particle_id: (Z, T, Y, X) uint16}, only for cells that were painted
    """
    n_t, n_z, H, W = cellpose_tzyx.shape
    n_frames = t_max - t_min + 1

    # Z voxels are z_scale XY-pixels apart when working in physical (isotropic) units
    z_scale = (z_step_um / xy_pixel_um) if isotropic else 1.0
    pad_xy = int(np.ceil(outer_px)) + 1
    pad_z  = int(np.ceil(outer_px / z_scale)) + 1

    label_ztyx = np.zeros((n_z, n_frames, H, W), dtype=np.uint16)
    per_cell = {}

    for t_abs in range(t_min, t_max + 1):
        t_rel = t_abs - t_min
        pairs = assignments.get(t_abs, [])
        print(f"  Dilating: frame {t_abs}  ({t_rel + 1}/{n_frames}, {len(pairs)} cells)", end='\r')
        if not pairs:
            continue

        cp_t = cellpose_tzyx[t_abs]
        bboxes = find_objects(cp_t)
        best = np.full((n_z, H, W), np.inf, dtype=np.float32)
        lab_t = label_ztyx[:, t_rel]          # (Z, Y, X) view

        for particle_id, mask_id in pairs:
            if mask_id > len(bboxes) or bboxes[mask_id - 1] is None:
                continue
            sz, sy, sx = bboxes[mask_id - 1]
            crop = (slice(max(sz.start - pad_z, 0),  min(sz.stop + pad_z, n_z)),
                    slice(max(sy.start - pad_xy, 0), min(sy.stop + pad_xy, H)),
                    slice(max(sx.start - pad_xy, 0), min(sx.stop + pad_xy, W)))

            obj = cp_t[crop] == mask_id
            dist = distance_transform_edt(~obj, sampling=(z_scale, 1.0, 1.0)).astype(np.float32)

            region = dist <= outer_px
            if inner_px > 0:
                region &= dist > inner_px

            # Combined volume: nearest cell wins where dilated regions overlap
            best_c = best[crop]
            lab_c  = lab_t[crop]
            win = region & (dist < best_c)
            lab_c[win]  = particle_id + 1
            best_c[win] = dist[win]

            # Per-cell volume
            if particle_id not in per_cell:
                per_cell[particle_id] = np.zeros((n_z, n_frames, H, W), dtype=np.uint16)
            pc_c = per_cell[particle_id][:, t_rel][crop]
            pc_c[region] = particle_id + 1
    print()
    return label_ztyx, per_cell


# =============================================================================
# MAIN
# =============================================================================

def _rad_tag(inner_px, outer_px):
    fmt = lambda v: f"{v:g}"
    if inner_px > 0:
        return f"dil{fmt(inner_px)}to{fmt(outer_px)}px"
    return f"dil{fmt(outer_px)}px"


if __name__ == '__main__':

    os.makedirs(out_dir, exist_ok=True)

    for pos_tag in stacks:

        # ── Resolve this position's CSV, cell image and Cellpose file ──
        try:
            csv_path      = find_position_file(csv_dir, pos_tag, '.csv')
            image_path    = find_position_file(image_dir, pos_tag, '.tif', cellprefix)
            cellpose_path = find_position_file(cellpose_dir, pos_tag, '.tif', cellpose_prefix)
        except (FileNotFoundError, ValueError) as e:
            print(f"\n=== {pos_tag} === SKIPPED: {e}")
            continue

        print(f"\n=== {pos_tag} ===")
        print(f"  CSV:      {csv_path}")
        print(f"  Image:    {image_path}")
        print(f"  Cellpose: {cellpose_path}")

        # ── Load images (once per position) ─────────────────────────────────
        print("Loading images...")
        image_tzyx = tifffile.imread(image_path)   # assumed (T, Z, Y, X)
        cellpose_tzyx = load_labels_tzyx(cellpose_path)
        print(f"  Cell image (T, Z, Y, X): {image_tzyx.shape}")
        print(f"  Cellpose   (T, Z, Y, X): {cellpose_tzyx.shape}")

        if image_tzyx.ndim != 4:
            print(f"  SKIPPED: expected a 4D (T, Z, Y, X) cell image, got {image_tzyx.shape}")
            continue
        if image_tzyx.shape != cellpose_tzyx.shape:
            print("  SKIPPED: cell image and Cellpose mask shapes differ")
            continue

        # ── Parse CSV ───────────────────────────────────────────────────────
        print("Parsing TrackMate CSV...")
        particles = parse_spots_csv(csv_path)
        n_particles = len(particles)
        print(f"CONFIG: {CONFIG_PATH}")
        print(f"csv_units={csv_units!r}, csv_um_per_px={csv_um_per_px}, xy_pixel_um={xy_pixel_um}")
        print(f"  {n_particles} tracks loaded")
        if n_particles == 0:
            print("  SKIPPED: no tracks")
            continue

        # ── Link spots to Cellpose labels (independent of dilation) ─────────
        two_peak_pdf_path = os.path.join(out_dir, f"z_profile_two_peaks_{pos_tag}.pdf")
        with PdfPages(two_peak_pdf_path) as two_peak_pdf:
            assignments, t_min, t_max, n_missed = assign_cellpose_labels(
                image_tzyx, cellpose_tzyx, particles, z_profile_disk_px,
                two_peak_pdf=two_peak_pdf)
            n_two_peak_pages = two_peak_pdf.get_pagecount()

        n_assigned = sum(len(v) for v in assignments.values())
        print(f"  Frame range: {t_min}–{t_max}; {n_assigned} spot positions matched to Cellpose "
              f"labels, {n_missed} without a mask")

        if n_two_peak_pages == 0:
            os.remove(two_peak_pdf_path)
            print("  No two-peak Z profiles detected — no PDF saved.")
        else:
            print(f"  Saved {n_two_peak_pages} two-peak Z profile plot(s) → {two_peak_pdf_path}")

        # ── One output set per dilation setting ─────────────────────────────
        for inner_px, outer_px in dilation_settings:
            rad_tag = _rad_tag(inner_px, outer_px)
            if inner_px > 0:
                print(f"Dilation: ring {inner_px:g} -> {outer_px:g} px")
            else:
                print(f"Dilation: {outer_px:g} px (solid)")
            print(f"  {'Isotropic (physical distance in Z)' if dilate_isotropic else 'Voxel dilation (same px count in Z)'}")

            label_ztyx, per_cell = create_3d_dilated_masks(
                cellpose_tzyx, assignments, t_min, t_max,
                inner_px, outer_px, xy_pixel_um, z_step_um,
                isotropic=dilate_isotropic)

            # ── Save per-cell masks ─────────────────────────────────────────
            cell_dir = os.path.join(out_dir, f"masks3d_per_cell_{pos_tag}_{rad_tag}")
            os.makedirs(cell_dir, exist_ok=True)
            print(f"Saving {len(per_cell)} per-cell masks → {cell_dir}/")

            for pid, cell_vol in per_cell.items():
                cell_path = os.path.join(cell_dir, f"{pos_tag}_{rad_tag}_cell_{pid:04d}.tif")
                cell_vol = np.transpose(cell_vol, (1, 0, 2, 3))  # (Z, T, Y, X) → (T, Z, Y, X)
                tifffile.imwrite(cell_path, cell_vol, imagej=True,
                                 metadata={'axes': 'TZYX'})

            # ── Save combined label volume ──────────────────────────────────
            label_path = os.path.join(out_dir, f"masks3d_combined_{pos_tag}_{rad_tag}.tif")
            label_tzyx = np.transpose(label_ztyx, (1, 0, 2, 3))  # (Z, T, Y, X) → (T, Z, Y, X)
            tifffile.imwrite(label_path, label_tzyx, imagej=True,
                             metadata={'axes': 'TZYX'})

            print(f"Done. {len(per_cell)} / {n_particles} cells saved.")