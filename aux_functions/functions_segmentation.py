
from cellpose import models
import numpy as np
from scipy.ndimage import label, median_filter
from skimage.morphology import skeletonize, disk as skdisk, binary_erosion as sk_binary_erosion
from scipy.ndimage import binary_closing, generate_binary_structure, binary_erosion, binary_dilation
from skimage.segmentation import expand_labels

def label_3d_from_slice_labels(volume_slicewise):
    """
    Assigns consistent 3D labels to a volume that was labeled independently
    slice by slice (e.g. by Cellpose).

    Strategy:
      1. Remap every slice to globally unique IDs (avoids collisions between slices).
      2. Union-Find: objects in adjacent slices that share at least one overlapping
         voxel are the same 3D object and get the same label.
      3. Objects that Cellpose separated within the SAME slice remain separate,
         because they never share voxels in the same z-plane.

    volume_slicewise : (H, W, D) int array, Z is the last axis.
                       Each slice has its own independent labeling (1..N_z).
    Returns a relabeled (H, W, D) int32 array with consecutive 3D labels.
    """
    H, W, D = volume_slicewise.shape

    # ── Step 1: globally unique per-slice labels ──────────────────────────────
    global_vol = np.zeros((H, W, D), dtype=np.int32)
    offset = 0
    for z in range(D):
        slc     = volume_slicewise[:, :, z]
        max_lbl = int(slc.max())
        if max_lbl > 0:
            mask = slc > 0
            global_vol[:, :, z][mask] = slc[mask] + offset
            offset += max_lbl

    if offset == 0:
        return global_vol   # empty volume

    # ── Step 2: Union-Find over adjacent-slice overlaps ───────────────────────
    parent = np.arange(offset + 1, dtype=np.int32)   # index 0 = background

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]   # path compression (halving)
            x = parent[x]
        return x

    for z in range(D - 1):
        a = global_vol[:, :, z    ].ravel()
        b = global_vol[:, :, z + 1].ravel()
        overlap = (a > 0) & (b > 0)
        if not overlap.any():
            continue
        pairs = np.unique(np.column_stack([a[overlap], b[overlap]]), axis=0)
        for la, lb in pairs:
            ra, rb = find(int(la)), find(int(lb))
            if ra != rb:
                parent[ra] = rb

    # ── Step 3: remap roots to consecutive labels ─────────────────────────────
    roots        = np.array([find(i) for i in range(offset + 1)], dtype=np.int32)
    unique_roots = np.unique(roots[1:])              # skip 0 (background)
    root_to_new  = np.zeros(offset + 1, dtype=np.int32)
    for new_lbl, root in enumerate(unique_roots, start=1):
        root_to_new[root] = new_lbl

    return root_to_new[roots[global_vol]]            # vectorised remap

def fill_missing_slices_binary(binary_volume, use_or=False):
    """
    Fills empty Z-slices (all zeros) that are bracketed by non-empty slices on
    both sides.  Non-empty slices are never modified.

    use_or=False (default) : filled slice = AND of the nearest non-empty neighbours.
                             Conservative — only pixels present on both sides.
    use_or=True            : filled slice = OR of the nearest non-empty neighbours.
                             Permissive — pixels present on either side.
                             Useful when the object drifts between slices.

    binary_volume : (H, W, D) array, Z is the last axis.
    Returns a filled boolean volume (same shape).
    """
    D      = binary_volume.shape[2]
    filled = binary_volume.astype(bool).copy()

    is_nonempty = np.array([filled[:, :, z].any() for z in range(D)])

    for z in range(D):
        if is_nonempty[z]:
            continue

        z_prev = z - 1
        while z_prev >= 0 and not is_nonempty[z_prev]:
            z_prev -= 1

        z_next = z + 1
        while z_next < D and not is_nonempty[z_next]:
            z_next += 1

        if z_prev >= 0 and z_next < D:
            if use_or:
                filled[:, :, z] = filled[:, :, z_prev] | filled[:, :, z_next]
            else:
                filled[:, :, z] = filled[:, :, z_prev] & filled[:, :, z_next]

    return filled


def default_segment_slice(model, volume, z, diameter):
    """Default per-slice segmentation: single greyscale channel, classic Cellpose call
    with channels=[0,0]. Pass a different segment_slice_fn to segment_slice_by_slice
    to support e.g. 2-channel slices, or Cellpose-SAM (no channels kwarg)."""
    slice_volume = volume[:,:,z]
    masks_nuclei, _, _ = model.eval(slice_volume, channels=[0,0], diameter=diameter, normalize=True)
    return masks_nuclei

def segment_slice_by_slice(volume, cellpose_model_path, diameter, flag_gpu, erosion=-1, flag_closing = False,\
                            flag_fill_missing_slices = False, flag_fill_use_or = False,\
                            flag_preserve_2d_separation = False,\
                            flag_projection_segmentation = False,\
                            flag_filter_by_size = False, size_min = 100,\
                            segment_slice_fn = default_segment_slice, H = -1, W = -1, Z = -1):
    if (H<0 or W<0 or Z<0):
        Z = volume.shape[2]
        H = volume.shape[0]
        W = volume.shape[1]

    volume_segmented = np.zeros((H, W, Z), dtype=np.uint16)
    model_trained_nuclei = models.CellposeModel(pretrained_model=cellpose_model_path, gpu=flag_gpu)
    n_objs_in_slice_for_debug = 0
    # iterations = 1
    for z in range(0,Z):
        masks_nuclei = segment_slice_fn(model_trained_nuclei, volume, z, diameter)
        if erosion > 0:
            footprint = skdisk(erosion)
            eroded = np.zeros_like(masks_nuclei)
            for lbl in np.unique(masks_nuclei):
                if lbl == 0:
                    continue
                obj_mask = sk_binary_erosion(masks_nuclei == lbl, footprint)
                eroded[obj_mask] = lbl
            masks_nuclei = eroded

        volume_segmented[:,:,z] = masks_nuclei # > 0
        # print('shape slice mask',np.shape(masks_nuclei),' shape volume',np.shape(volume_segmented))
        # For debug only
        n_obj_in_slice_debug_temp = np.max(masks_nuclei)
        n_objs_in_slice_for_debug = n_objs_in_slice_for_debug + n_obj_in_slice_debug_temp
    
    # volume_segmented = propagate_labels_by_max_overlap(volume_segmented)
    if flag_preserve_2d_separation:
        if flag_fill_missing_slices:
            binary = volume_segmented > 0
            binary = fill_missing_slices_binary(binary, use_or=flag_fill_use_or)
            for z in range(binary.shape[2]):
                if volume_segmented[:, :, z].max() == 0 and binary[:, :, z].any():
                    slice_labeled, _ = label(binary[:, :, z])
                    volume_segmented[:, :, z] = slice_labeled
        volume_segmented = label_3d_from_slice_labels(volume_segmented)
    else:
        volume_segmented = volume_segmented > 0
        if flag_fill_missing_slices:
            volume_segmented = fill_missing_slices_binary(volume_segmented, use_or=flag_fill_use_or)
        volume_segmented, _ = label(volume_segmented)

    if flag_closing:
        structure = generate_binary_structure(rank=3, connectivity=1)
        closed_array = binary_closing(volume_segmented, structure=structure, iterations=1)
        # The closing generates in scipy leaves the top and bottom as black. I could not find a parameter as "mirror" or "reflect" as in scikit-image
        closed_array[:,:,0] = volume_segmented[:,:,0]>0
        closed_array[:,:,-1] = volume_segmented[:,:,-1]>0
        volume_segmented = closed_array
        volume_segmented, _ = label(volume_segmented)

    if flag_projection_segmentation:
        # Max projection on Z -> shape (X, Y)
        volume_segmented = volume_segmented>0
        max_proj = volume_segmented.max(axis=2)
        
        # Restore to 3D by repeating along Z -> shape (X, Y, Z)
        volume_segmented = np.repeat(max_proj[:, :, np.newaxis], volume.shape[2], axis=2)
        volume_segmented, _ = label(volume_segmented)
        
    if erosion > 0:
        for z in range(volume_segmented.shape[2]):
            volume_segmented[:, :, z] = expand_labels(volume_segmented[:, :, z], distance=erosion)

    if flag_filter_by_size:
        list_labels = np.unique(volume_segmented)
        for label_object in list_labels:
            if label_object > 0: # 0 is background
                size_object = np.count_nonzero(volume_segmented == label_object)
                if size_object < size_min:
                    volume_segmented[volume_segmented == label_object] = 0

    n_objects = len(np.unique(volume_segmented)) - 1 #0 is not an object, is the background
    return volume_segmented, n_objects, n_objs_in_slice_for_debug

def segment_cellpose_3d(volume, cellpose_model_path, diameter, flag_gpu, flag_closing = False, flag_filter_by_size = False, size_min = 100):
    model_trained_nuclei = models.CellposeModel(pretrained_model=cellpose_model_path, gpu=flag_gpu)
    masks, flows, styles = model_trained_nuclei.eval(volume, channels=[0,0], diameter=diameter, do_3D = True, normalize=True)
    masks = np.uint16(masks)
    
    if flag_filter_by_size:
        list_labels = np.unique(masks)
        for label_object in list_labels:
            if label_object > 0: # 0 is background
                size_object = np.count_nonzero(masks == label_object)
                if size_object < size_min:
                    masks[masks == label_object] = 0
    
    return masks
    
    
def vanilla_instance_segmentation(volume, th = 50, kernel = 3):
    filtered_volume = volume # median_filter(volume, kernel)
    binary_volume = filtered_volume > th
    del filtered_volume
    labeled_volume, _ = label(binary_volume)
    return labeled_volume
