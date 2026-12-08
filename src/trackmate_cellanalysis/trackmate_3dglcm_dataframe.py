import os
import sys
from pathlib import Path
import numpy as np
from numpy.f2py import main
import pandas as pd
import tifffile as tiff
import itertools
import re
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import PATHS, PARAMS, MASK_RADII_UM, EXPERIMENT

datasetname = EXPERIMENT

# {stem}_{feature}_3D_D{d}_R{r}_Q{q}[_raw].tif   (the GPU script writes N instead of R)
TEXTURE_NAME = re.compile(
    r'^(?P<stem>.+)_(?P<prop>[A-Za-z0-9]+)_3D_D(?P<d>\d+)_[RN](?P<r>\d+)_Q(?P<q>\d+)'
    r'(?:_raw)?\.tiff?$', re.IGNORECASE)


@lru_cache(maxsize=1)
def open_collagen_stack(path):
    """
    Open the collagen mask stack, memory-mapped when the file allows it.
    is_ome=False reads the pages of this file itself, ignoring OME metadata
    that may still describe the original acquisition.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Collagen mask image not found: {path}")
    with tiff.TiffFile(path, is_ome=False) as tf:
        series = tf.series[0]
        if series.dataoffset is None:   # compressed or non-contiguous
            stack = series.asarray()
        else:
            stack = np.memmap(path, dtype=tf.byteorder + series.dtype.char, mode="r",
                              offset=series.dataoffset, shape=series.shape)
    print(f"Collagen mask stack {os.path.basename(path)}: shape {stack.shape}")
    return stack


@lru_cache(maxsize=2)
def load_collagen_foreground(path, timepoint, zyx_shape):
    """
    Boolean (Y, X, Z) array for one 0-based timepoint: True where the collagen
    mask image is > 0. Accepts a (T, Z, Y, X) stack or a (T*Z, Y, X) page stack.
    """
    stack = open_collagen_stack(path)
    z, y, x = zyx_shape
    if stack.ndim == 4 and stack.shape[1:] == zyx_shape:
        frames = stack
    elif stack.ndim == 3 and stack.shape[1:] == (y, x) and stack.shape[0] % z == 0:
        frames = stack.reshape(-1, z, y, x)
    else:
        raise ValueError(
            f"Collagen mask shape {stack.shape} does not fit texture maps of "
            f"shape (Z, Y, X) = {zyx_shape}")
    if not 0 <= timepoint < frames.shape[0]:
        raise ValueError(
            f"Texture map needs timepoint index {timepoint}, but the collagen "
            f"mask has {frames.shape[0]} timepoints")
    return np.moveaxis(np.asarray(frames[timepoint]) > 0, 0, -1)


def radius_tag(inner_radius_um, outer_radius_um):
    """
    Reproduce the exact folder/tag naming used by trackmate_shell_masks.py:
        r{outer}um           for a solid sphere (inner_radius_um == 0)
        r{inner}to{outer}um  for a shell/doughnut mask
    """
    if inner_radius_um and inner_radius_um > 0:
        return f"r{int(inner_radius_um)}to{int(outer_radius_um)}um"
    return f"r{int(outer_radius_um)}um"


def build_mask_paths(pos, masks_root, shell_radii_um):
    """
    Build the {radius_tag: folder_path} dict for a given position from
    config.MASK_RADII_UM, matching the per-cell mask folders written by
    trackmate_shell_masks.py (masks3d_per_cell_{pos}_{radius_tag}).
    """
    mask_paths = {}
    for inner_um, outer_um in shell_radii_um:
        tag = radius_tag(inner_um, outer_um)
        mask_paths[tag] = str(masks_root / f"masks3d_per_cell_{pos}_{tag}")
    return mask_paths


def reshape_texture(df):
    # Columns that are true metadata: constant per (image, slice, position, cell)
    # regardless of mask_type/texture_type -- these should NOT be pivoted, just
    # kept as a single column.
    metadata_cols = [
        "concentration",
        "type",
        "roi",
    ]
    metadata_cols = [col for col in metadata_cols if col in df.columns]

    # Columns that are genuinely computed per mask_type + texture_type -- these
    # SHOULD be pivoted and keep the suffix.
    stat_cols = [
        "texture_mean",
        "texture_median",
        "texture_std",
        "texture3d_mean",
        "texture3d_median",
        "texture3d_std",
    ]
    stat_cols = [col for col in stat_cols if col in df.columns]

    index_cols = ["image_name", "position", "cell","timepoint","distance3d","neighbor3d","bin_num3d"]

    if not stat_cols:
        return df

    # --- Sanity check: confirm metadata cols are actually constant per index ---
    # If a "metadata" column secretly varies by mask_type/texture_type for the
    # same index group, collapsing it to one value would silently lose data.
    # Warn instead of guessing.
    safe_metadata_cols = []
    for col in metadata_cols:
        nunique_per_group = df.groupby(index_cols)[col].nunique(dropna=False)
        if (nunique_per_group <= 1).all():
            safe_metadata_cols.append(col)
        else:
            print(f"WARNING: '{col}' varies within an index group "
                  f"(image_name/slice/position/cell) -- leaving it out of "
                  f"collapse and it will NOT appear in the pivoted output. "
                  f"Inspect this column manually.")

    # --- Metadata: one row per index, no mask/texture suffix ---
    if safe_metadata_cols:
        meta_df = (
            df.groupby(index_cols)[safe_metadata_cols]
            .first()
            .reset_index()
        )
    else:
        meta_df = df[index_cols].drop_duplicates()

    # --- Real stats: pivot on mask_type + texture_type, keep suffix ---
    stat_df = df.pivot(
        index=index_cols,
        columns=["mask_type", "texture_type"],
        values=stat_cols,
    )
    stat_df.columns = [f"{stat}_{mask}_{tex}" for stat, mask, tex in stat_df.columns]
    stat_df = stat_df.reset_index()

    pivotdf = meta_df.merge(stat_df, on=index_cols, how="right")

    return pivotdf

def compute_stats(pixels):
    # The caller selects voxels with the collagen mask, so zeros and negative
    # texture values are real data and are kept.
    pixels = pixels[np.isfinite(pixels)]

    if len(pixels) == 0:
        return {
            "texture3d_mean": np.nan,
            "texture3d_median": np.nan,
            "texture3d_std": np.nan,
        }

    return {
        "texture3d_mean": np.mean(pixels),
        "texture3d_median": np.median(pixels),
        "texture3d_std": np.std(pixels),
    }

def image_stats_glcm3D(pos, imagepath, mask_paths_dict, stackstats, collagen_path):
    
    filename = os.path.basename(imagepath)
    parsed = TEXTURE_NAME.match(filename)
    nospace_name = filename.replace(" ", "")
    texture_info = {
        "image_name": parsed["stem"].replace(" ", ""),
        "texture_type": parsed["prop"],
        "distance3d": f"D{parsed['d']}",
        "neighbor3d": f"R{parsed['r']}",
        "bin_num3d": f"Q{parsed['q']}",
    }

    img = tiff.imread(imagepath, out='memmap')
    img = np.moveaxis(img, 0, -1)
    timepoint = int(re.search(r'_t(\d+)', nospace_name).group(1))-1  # Adjusted for zero-based indexing
    #timepoint= int(re.search(r'CH01_(\d+)', nospace_name).group(1))-1

    y, x, z = img.shape
    collagen = load_collagen_foreground(collagen_path, timepoint, (z, y, x))

    # The GLCM code writes 0 outside its input mask, so nonzero texture outside
    # the collagen mask means the mask or timepoint does not match this map.
    nonzero = np.count_nonzero(img)
    if nonzero:
        outside = np.count_nonzero(img[~collagen]) / nonzero
        if outside > 0.01:
            print(f"WARNING: {filename}: {outside:.1%} of nonzero texture voxels are "
                  f"outside the collagen mask (timepoint index {timepoint})")

    # Load masks
    masks = {}
    for mask_name, folder_path in mask_paths_dict.items():
        masks[mask_name] = {}
        for fname in os.listdir(folder_path):
            if (pos in fname) and (mask_name in fname):
                full_path = os.path.join(folder_path, fname)
                mask_img = tiff.imread(full_path, out='memmap')
                mask_img = np.transpose(mask_img,(2,3,1,0))
                if timepoint >= mask_img.shape[3]:
                    continue
                mask_img = mask_img[:,:,:,timepoint]

                if re.search(r'cell_(\d+)', fname) is not None:
                    cell_num = re.search(r'cell_(\d+)', fname).group(1)
                else: 
                    cell_num = ""
                masks[mask_name][cell_num] = {
                    'mask_stack': mask_img,
                    'timepoint': timepoint,
                    'cell': cell_num
                }
    #print(masks)
    #for z in range(img.shape[2]):
        #print(f"Loading mask: {fname} for position: {pos} and mask type: {mask_name}, timepoint is {timepoint}, z is {z}, cell number is {re.search(r'cell_(\d+)', fname).group(1)}")

     #   currentim = img[:, :, z]

        # -----------------------------------
        # Whole image stats
        # -----------------------------------
    #stats = compute_stats(currentim)
    stats = compute_stats(img[collagen])

    imgstats = {
        #"slice": z + 1,
        "timepoint": timepoint,
        #"timepoint": int(re.search(r'CH01_(\d+)', nospace_name).group(1))-1,
        "mask_type": "full",
        #"position": re.search(r'Pos(\d+)',pos).group(1),
        **texture_info,
        "cell": "full",
        **stats
    }

    stackstats.append(imgstats)

        # -----------------------------------
        # Masked stats
        # -----------------------------------
    for mask_type, cells in masks.items():
        for cell_num, data in cells.items():
            #current_mask = data["mask_stack"][:, :, z]
            current_mask = data["mask_stack"]
            #masked_pixels = currentim[current_mask > 0]
            #print("FILE:", imgstats["image_name"], "| img:", img.shape, img.dtype, "| mask:", current_mask.shape)
            masked_pixels = img[collagen & (current_mask > 0)]
            stats = compute_stats(masked_pixels)

            if re.search(r'Pos(\d+)', pos) is not None:
                positiontag = re.search(r'Pos(\d+)', pos).group(1)
            else:
                positiontag = ""
            imgstats = {
                #"slice": z + 1,
                "cell": data["cell"],
                "timepoint": data["timepoint"],
                "mask_type": mask_type,
                "position": positiontag,
                **texture_info,
                **stats
            }

            stackstats.append(imgstats)
            

    return stackstats

def process_img_folder(pos, folder, mask_paths, is_3d, collagen_path):
    stackstats = []
    if is_3d ==0:
        print("3d glcm required")
        stats = None
    elif is_3d ==1:
        stats = None
        # sorted: maps from the same input stack are adjacent, so its mask is reused
        for file in sorted(os.listdir(folder)):
            if pos in file and file.endswith((".tif",".tiff")):
                if not TEXTURE_NAME.match(file):
                    print(f"Skipping {file}: not a texture map filename")
                    continue
                full = os.path.join(folder,file)
                stats = image_stats_glcm3D(
                                    pos,
                                    full,
                                    mask_paths,
                                    stackstats,
                                    collagen_path
                                )
        if stats is None:
            print(f"No matching files found for position {pos} in folder {folder}.")
            #print(stats)
    return pd.DataFrame(stats)

def find_identical_columns(df):
    identical_groups = []
    checked = set()
    
    # Never collapse texture columns: two features or radii can have equal values
    candidates = [c for c in df.columns if not str(c).startswith("texture")]
    for col1, col2 in itertools.combinations(candidates, 2):
        if col1 in checked or col2 in checked:
            continue
        # Compare row-by-row, ignoring NaNs
        if df[col1].equals(df[col2]):
            # Check if these are already part of a group
            added = False
            for group in identical_groups:
                if col1 in group or col2 in group:
                    group.add(col1)
                    group.add(col2)
                    added = True
                    break
            if not added:
                identical_groups.append({col1, col2})
            checked.add(col2)  # mark col2 as a duplicate
    
    return identical_groups


def collapse_identical_columns(df, groups):
    df = df.copy()
    dropped = []
    renamed = []

    for group in groups:
        keep = min(group, key=len)          # the name to keep
        dupes = group - {keep}              # all others to drop

        # Rename the kept column to your chosen base name (optional)
        base_name = keep  # or define your own logic here
        df = df.rename(columns={keep: base_name})

        # Drop the duplicates
        df = df.drop(columns=list(dupes))
        dropped.extend(dupes)
        renamed.append((keep, base_name, dupes))

    # Summary
    print("Collapsed columns:")
    for kept, new_name, dupes in renamed:
        print(f"  Kept '{new_name}', dropped: {dupes}")

    return df

if __name__ == "__main__":
    dftexture3D = pd.DataFrame()

    for pos in PARAMS["stacks"]: 
        print(f"Processing position: {pos}")

        mask_paths = build_mask_paths(pos, PATHS["masks"], MASK_RADII_UM)

        # For several positions, write {pos} in place of "Pos0" in collagen_mask_path
        collagen_path = PATHS["collagen_mask"].replace("{pos}", pos)
        if len(PARAMS["stacks"]) > 1 and "{pos}" not in PATHS["collagen_mask"]:
            raise ValueError("collagen_mask_path needs {pos} when there are several positions")

        dftexture3D = pd.concat([dftexture3D, process_img_folder(pos, str(PATHS["texture3d"]), mask_paths, is_3d=1, collagen_path=collagen_path)], ignore_index=True)
        
    dftexture3D = reshape_texture(dftexture3D)

    groups = find_identical_columns(dftexture3D)
    if groups:
        print(f"Found {len(groups)} group(s) of identical columns:")
        for g in groups:
            print(" ", g)
        collapseddf = collapse_identical_columns(dftexture3D, groups)
        print(collapseddf.columns.values)
    else:
        collapseddf = dftexture3D
        print("No exactly identical columns found.")


    if any(col.startswith("n_") for col in collapseddf.columns):
        collapseddf = collapseddf.rename(columns={col: col.replace(col, "fibercount") for col in collapseddf.columns if col.startswith("n")})
    if any(col.startswith("z_depth_") for col in collapseddf.columns):
        collapseddf = collapseddf.rename(columns={col: col.replace(col, "z_depth") for col in collapseddf.columns if col.startswith("z_depth")})

    # Split into position dataframes if any type-like column exists
    unique_pos = collapseddf['position'].unique()
    for pos in unique_pos:
        pos_df = collapseddf[collapseddf['position'] == pos]
        
        pos_df.to_csv(f"{datasetname}_dataframe_wholemask_pos_{pos}_3Dtrackmate.csv", index=False)
        
        print("Saved position dataframes separately")

    # Also save the combined dataframe
    collapseddf.to_csv(f"{datasetname}_finalcollapsed_dataframe_wholemask_trackmate.csv", index=False)