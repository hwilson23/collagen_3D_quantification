import numpy as np
import pandas as pd
import tifffile as tif

# ============== EDIT THESE ==============
cellpose_file = r"G:\FluorescentCollagen\20261111_flucol_fbstreated\flucol_fastprot_2mg_fbstreated\trackmate_cellpose_231s\CH1_nlm_trimaskapplied.tif_Cellpose-SAM.tif"
trackmate_csv = r"G:\FluorescentCollagen\20261111_flucol_fbstreated\flucol_fastprot_2mg_fbstreated\trackmate_cellpose_231s\CH1_nlm_trimaskapplied.tif_spots.csv"      # TrackMate spots table exported to CSV
output_file   = r"G:\FluorescentCollagen\20261111_flucol_fbstreated\flucol_fastprot_2mg_fbstreated\trackmate_cellpose_231s\CH1_nlm_trimaskapplied_TrackMateCellposeLabels.tif"  # Output label image

# The CSV positions are in physical units (microns); give the voxel size of the
# Cellpose image in the same units. (Check Image > Properties in Fiji.)
PIXEL_SIZE_X = 1
PIXEL_SIZE_Y = 1
PIXEL_SIZE_Z = 1

# If a spot centre lands on background, look this many pixels around it (XY)
# for the nearest-majority mask. Set to 0 to disable.
SEARCH_RADIUS_PX = 0
# ========================================

# ---------- Load Cellpose image and convert to TZYX ----------
with tif.TiffFile(cellpose_file) as f:
    series = f.series[0]
    img = series.asarray()
    axes = list(series.axes)

for i in range(len(axes) - 1, -1, -1):
    if axes[i] not in "TZYX":
        if img.shape[i] != 1:
            raise ValueError(f"Unsupported image axis: {axes[i]} (size {img.shape[i]})")
        img = np.squeeze(img, axis=i)
        axes.pop(i)

for a in "TZYX":
    if a not in axes:
        img = np.expand_dims(img, axis=0)
        axes.insert(0, a)

img = np.transpose(img, [axes.index(a) for a in "TZYX"])
print("Image shape (TZYX):", img.shape)

# ---------- Read TrackMate CSV ----------
# The export has 3 extra header rows (long name, short name, units) under the
# column names. Reading everything as numbers and dropping rows that fail to
# convert removes them without depending on the exact row count.
df = pd.read_csv(trackmate_csv, low_memory=False)

needed = ["ID", "TRACK_ID", "FRAME", "POSITION_X", "POSITION_Y", "POSITION_Z"]
missing = [c for c in needed if c not in df.columns]
if missing:
    raise ValueError(f"CSV is missing columns: {missing}")

for c in needed:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(subset=["ID", "FRAME", "POSITION_X", "POSITION_Y"])
n_untracked = int(df["TRACK_ID"].isna().sum())
df = df.dropna(subset=["TRACK_ID"])          # spots not part of any track
df["POSITION_Z"] = df["POSITION_Z"].fillna(0)  # 2D data
print(f"{len(df)} tracked spots ({n_untracked} untracked spots ignored)")

# Simple labels 1..N (0 is background)
unique_tracks = np.sort(df["TRACK_ID"].astype(int).unique())
if len(unique_tracks) > np.iinfo(np.uint16).max:
    raise ValueError("Too many tracks for a uint16 label image.")
track_labels = {int(tid): i + 1 for i, tid in enumerate(unique_tracks)}

if df["FRAME"].max() >= img.shape[0]:
    print(f"WARNING: CSV has frame {int(df['FRAME'].max())} but image only has "
          f"{img.shape[0]} frames.")


def find_mask(vol, z, y, x, r):
    """Mask label at (z, y, x); if background, majority non-zero label nearby."""
    m = vol[z, y, x]
    if m != 0 or r <= 0:
        return m
    dz = 1 if vol.shape[0] > 1 else 0
    patch = vol[max(z - dz, 0):z + dz + 1,
                max(y - r, 0):y + r + 1,
                max(x - r, 0):x + r + 1]
    nz = patch[patch != 0]
    if nz.size == 0:
        return 0
    vals, counts = np.unique(nz, return_counts=True)
    return vals[np.argmax(counts)]


# ---------- Build output label image ----------
out = np.zeros(img.shape, dtype=np.uint16)
n_oob = n_nomask = n_conflict = n_ok = 0

for row in df.itertuples(index=False):
    sid = int(row.ID)
    t = int(round(row.FRAME))
    x = int(round(row.POSITION_X / PIXEL_SIZE_X))
    y = int(round(row.POSITION_Y / PIXEL_SIZE_Y))
    z = int(round(row.POSITION_Z / PIXEL_SIZE_Z))

    if not (0 <= t < img.shape[0] and 0 <= z < img.shape[1] and
            0 <= y < img.shape[2] and 0 <= x < img.shape[3]):
        print(f"Out of bounds: spot {sid} (t={t}, z={z}, y={y}, x={x})")
        n_oob += 1
        continue

    mask_id = find_mask(img[t], z, y, x, SEARCH_RADIUS_PX)
    if mask_id == 0:
        print(f"No mask found at spot {sid}, frame {t}, z {z}")
        n_nomask += 1
        continue

    track_id = track_labels[int(row.TRACK_ID)]

    # Whole 3D object (all z-planes) with this Cellpose label in this frame
    region = img[t] == mask_id
    existing = out[t][region]
    if np.any((existing != 0) & (existing != track_id)):
        print(f"Conflict: spot {sid}, frame {t} overlaps another track; skipped")
        n_conflict += 1
        continue

    out[t][region] = track_id
    n_ok += 1

# ---------- Save ----------
tif.imwrite(output_file, out, imagej=True, metadata={"axes": "TZYX"})

print("Finished!")
print(f"Labelled: {n_ok} | out of bounds: {n_oob} | no mask: {n_nomask} | conflicts: {n_conflict}")
print("Output:", output_file)
print("Tracks (TrackMate ID -> label):", track_labels)