#!/usr/bin/env python3
# -*- coding: utf-8 -*-
###################################   PARAMETERS   #########################

folder_input = '' #Path to folders with czi files #In Windows, place an r before the ''

path_model_cellposeSAM_trained_pericytes_on_vessel = '' # Path to cellpose_1792441741.8590775 #In Windows, place an r before the ''
path_model_fpn_exclusion = '' # Path to best_model.pt #In Windows, place an r before the ''

ending_segmentation_binary = '_pericytes_segmentation_binary.tiff'
ending_segmentation = '_pericytes_segmentation.tiff'
ending_csv_properties = '_pericytes_properties.csv'
ending_volume_pericytes = '_volume_pericytes.tiff'
ending_volume_vessel = '_volume_vessel.tiff'
ending_vessel_anisotropic = '_volume_vessel_anisotropic.tiff'
ending_maxproj_seg_fpn = '_maxproj_seg_fpn.png'
ending_seg_exclusion_3d = '_seg_exclusion_3d.tiff'
ending_maxproj_segmentation = '_maxproj_pericytes_segmentation.png'

flag_gpu = True

channel_pericytes_in_czi = 2
channel_vessel_in_czi = 1
dilation_pericytes_in_vessel = 5
channels_pericytes_in_vessel = [channel_pericytes_in_czi,channel_vessel_in_czi]

n_bins_debug = 10
th_volume = 400

# Volume filter of the segmented pericytes (voxels, inclusive): objects outside [min, max] are removed.
# The unfiltered outputs are kept; the filtered ones get suffix_volume_filter in their names.
volume_min_pericytes = 1500
volume_max_pericytes = 30000
suffix_volume_filter = '_volumeFiltered_' + str(volume_min_pericytes) + '_' + str(volume_max_pericytes)

# The Cellpose-SAM model was trained on 2D images at 0.3x0.3 um/px (Z spacing always 1 in the
# source czi metadata). Scans with a different XY pixel size are rescaled in X/Y to simulate
# that resolution before segmentation (e.g. a 0.6 um/px scan is zoomed by 2x). The margin is
# kept small so that all samples end up at (near enough) the same XY voxel size - it only
# skips the (lossy) resample for near-exact matches, it is not meant as a "close enough" tolerance.
pixel_size_um_target = 0.3
pixel_size_um_margin = 0.01

# Z spacing is assumed constant across samples (not rescaled by this script) - only checked
# against this expected value and logged/warned if it differs.
pixel_size_z_um_expected = 1.0

#subfolder_output = 'segmentations_20261113_withExclusion_' + str(dilation_pericytes_in_vessel) + '_' + str(volume_min_pericytes) + '_' + str(volume_max_pericytes)
subfolder_output = 'segmentations'

##########################################################################################################

from cellpose import models
import os
import sys
# root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
# sys.path.append(root_path)

import numpy as np
import time
from PIL import Image
import cv2
from aux_functions.functionSaveTIFFMultipage import functionSaveTIFFMultipage
from aux_functions.functions_volume_analysis import get_objects_properties, plot_save_sphericity_histogram, plot_save_length_histogram, plot_save_volume_histogram
from aux_functions.template_paraview_python_script import TEMPLATE_HEAD
from aux_functions.segment_max_proj_2channel_fpn import segment_rgb
from scipy.ndimage import grey_dilation, zoom
from aux_functions.perona_malik_3D import perona_malik_3d_original
import czifile
from tifffile import xml2dict
from aux_functions.functions_segmentation import segment_slice_by_slice
from aux_functions.functionPercNorm import functionPercNorm

class Tee:
    """Writes to several streams at once - used to mirror every print() into a per-sample log file."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
    def flush(self):
        for s in self.streams:
            s.flush()

original_stdout = sys.stdout
original_stderr = sys.stderr

def get_pixel_size_xy_um(metadata):
    """Reads the XY pixel size (in um) from czifile's xml2dict metadata
    (metadata['ImageDocument']['Metadata']['Scaling']['Items']['Distance'], values in meters)."""
    distances = metadata['ImageDocument']['Metadata']['Scaling']['Items']['Distance']
    values_um = {d['Id']: d['Value'] * 1e6 for d in distances}
    return values_um['X'], values_um['Y']

def get_pixel_size_z_um(metadata):
    """Reads the Z spacing (in um) from the same metadata structure as get_pixel_size_xy_um."""
    distances = metadata['ImageDocument']['Metadata']['Scaling']['Items']['Distance']
    values_um = {d['Id']: d['Value'] * 1e6 for d in distances}
    return values_um['Z']

def dilate_channel_in_volume(vol_4d, channel_to_dilate, kernel_size):
    vol_4d_dilated = vol_4d.copy()
    channel_1 = vol_4d_dilated[:, channel_to_dilate, :, :]

    # Define a 3D structuring element (e.g., 3x3x3 cube)
    struct = np.ones((kernel_size, kernel_size, kernel_size), dtype=bool)
    
    # Apply 3D dilation
    dilated_channel = grey_dilation(channel_1, footprint=struct)
    
    # If needed, convert back to the same dtype as original
    dilated_channel = dilated_channel.astype(vol_4d_dilated.dtype)
    
    # Replace the original second channel with the dilated version
    vol_4d_dilated[:, channel_to_dilate, :, :] = dilated_channel
    
    return vol_4d_dilated

def max_proj_vessel_pericytes(channel_vessel_np, channel_pericytes_np, flag_percNorm=True):
    """Percentile-normalises (optional) and max-Z-projects the vessel/pericytes channels,
    and builds an RGB composite (R=empty, G=vessel, B=pericytes).

    channel_vessel_np, channel_pericytes_np : (Z, H, W) arrays, already at the desired
                                               XY resolution (rescaling is the caller's job).

    Returns (vessel_u8, pericytes_u8, rgb).
    """
    if flag_percNorm:
        vessel_norm    = np.stack([functionPercNorm(channel_vessel_np[z])    for z in range(channel_vessel_np.shape[0])],    axis=0)
        pericytes_norm = np.stack([functionPercNorm(channel_pericytes_np[z]) for z in range(channel_pericytes_np.shape[0])], axis=0)
        vessel_u8    = np.uint8(vessel_norm.max(axis=0)    * 255.0)
        pericytes_u8 = np.uint8(pericytes_norm.max(axis=0) * 255.0)
    else:
        vessel_u8    = channel_vessel_np.max(axis=0).astype(np.uint8)
        pericytes_u8 = channel_pericytes_np.max(axis=0).astype(np.uint8)

    Y, X = vessel_u8.shape
    rgb = np.zeros((Y, X, 3), dtype=np.uint8)
    rgb[:, :, 0] = pericytes_u8
    rgb[:, :, 1] = vessel_u8

    return vessel_u8, pericytes_u8, rgb

def segment_slice_2ch(model, volume, z, diameter = None):
    slice_volume = volume[z, :, :, :]
    slice_volume = np.squeeze(slice_volume)
    # print('original shape slice:',np.shape(slice_volume),flush=True)
    _, H, W = slice_volume.shape
    rgb = np.zeros((H, W, 3), dtype=slice_volume.dtype)
    # rgb[..., 1] = np.squeeze(slice_volume[0,:,:])  # G
    # rgb[..., 2] = np.squeeze(slice_volume[1,:,:])  # B
    rgb[..., 1] = np.squeeze(slice_volume[1,:,:])  # G
    rgb[..., 2] = np.squeeze(slice_volume[0,:,:])  # B
    # print('segmenting shape:',np.shape(rgb),flush=True)
    masks_nuclei, _, _ = model.eval(rgb, normalize=True)
    del slice_volume
    return masks_nuclei

def save_properties_outputs(df, output_name):
    """Histograms (sphericity, length, volume) and csv of the per-object properties df."""
    plot_save_sphericity_histogram(df, os.path.join(folder_output_sample,output_name + '_sphericity_histogram_pericytes_on_vessel.png'), bins = n_bins_debug)
    plot_save_length_histogram(df, os.path.join(folder_output_sample,output_name + '_length_histogram_pericytes_on_vessel.png'), bins = n_bins_debug)
    plot_save_volume_histogram(df, os.path.join(folder_output_sample,output_name + '_volume_histogram_pericytes_on_vessel.png'), bins = n_bins_debug)
    df.to_csv(os.path.join(folder_output_sample,output_name + '_pericytes_on_vessel_' + ending_csv_properties))

def save_segmentation_outputs(masks_pericytes_on_vessel, output_name):
    """Saves the labeled 3D segmentation (tiff), its binary version (tiff, good for visualization) and its
    labeled max-Z-projection (png). Returns the path of the binary tiff."""
    #Emma data
    #functionSaveTIFFMultipage(np.transpose(masks_pericytes_on_vessel.copy(), (2, 1, 0)), os.path.join(folder_output_sample,output_name + ending_segmentation), 8)
    functionSaveTIFFMultipage(np.transpose(masks_pericytes_on_vessel.copy(), (0, 1, 2)), os.path.join(folder_output_sample,output_name + ending_segmentation), 8)

    # Save binary volume (good for visualization)
    fullpath_tiff_pericytes_segmentation_binary = os.path.join(folder_output_sample,output_name + ending_segmentation_binary)
    #Emma data
    #functionSaveTIFFMultipage(np.transpose(np.uint8(masks_pericytes_on_vessel.copy()>0) * 255, (2, 1, 0)), fullpath_tiff_pericytes_segmentation_binary, 8)
    functionSaveTIFFMultipage(np.transpose(np.uint8(masks_pericytes_on_vessel.copy()>0) * 255, (0, 1, 2)), fullpath_tiff_pericytes_segmentation_binary, 8)

    # Max-Z-projection of the 3D segmentation, keeping the pericyte's label at each pixel
    # (to roughly compare against the manual marks, which were drawn on the max-projection
    # itself). If two objects project to the same pixel, whichever has the higher label wins.
    masks_maxproj = masks_pericytes_on_vessel.max(axis=2)
    path_maxproj_segmentation = os.path.join(folder_output_sample, output_name + ending_maxproj_segmentation)
    cv2.imwrite(path_maxproj_segmentation, masks_maxproj)
    
    composite = maxproj_rgb.copy()
    MASK_COLOR = (0, 0, 255)
    composite[masks_maxproj>0] = MASK_COLOR
    path_composite_segmentation = os.path.join(folder_output_sample, output_name + '_maxproj_rgb_segmentation.png')
    
    Image.fromarray(composite, mode='RGB').save(path_composite_segmentation)
    
    del masks_maxproj
    return fullpath_tiff_pericytes_segmentation_binary

def filter_by_volume(masks_pericytes_on_vessel, df, volume_min, volume_max, output_name):
    """Keeps only the objects with volume_min <= Volume <= volume_max (the others are set to 0 in the
    masks and removed from df). Saves the filtered df (csv + histograms), the filtered segmentation
    (labeled and binary tiffs, labeled max-projection png) and a stats txt, all named output_name.
    Returns (masks_filtered, df_filtered)."""
    print('--Filtering pericytes by volume: [' + str(volume_min) + ', ' + str(volume_max) + ']--')
    df_filtered = df[(df['Volume'] >= volume_min) & (df['Volume'] <= volume_max)]
    masks_filtered = np.where(np.isin(masks_pericytes_on_vessel, df_filtered['Label'].values), masks_pericytes_on_vessel, 0)
    masks_filtered = np.uint16(masks_filtered)
    print('Number of cell bodies after volume filtering: ' + str(len(df_filtered)) + ' (of ' + str(len(df)) + ')')

    save_properties_outputs(df_filtered, output_name)
    save_segmentation_outputs(masks_filtered, output_name)
    with open(os.path.join(folder_output_sample, output_name + "_stats.txt"), "w") as f:
        f.write('Number of cell bodies (pericytes in vessel) with volume in [' + str(volume_min) + ', ' + str(volume_max) + ']: '
                + str(len(df_filtered)) + '\n')
        f.write('Number of cell bodies before the volume filter: ' + str(len(df)) + '\n')
    return masks_filtered, df_filtered

def pericytes_stats(masks_pericytes_on_vessel, channel_vessel_np, fullpath_tiff_vessel_channel, fullpath_tiff_pericytes_channel, fullpath_tiff_seg_exclusion, output_name = '', rescale_info = ''):
        """Stats, outputs and Paraview script of the (unfiltered) segmentation. Returns df, the per-object
        properties (Label, Volume, Sphericity, Length), to filter by volume afterwards."""

        ############# Analysis of pericytes segmentation #############
        print('--Analysis of pericytes segmentation--')
        masks_pericytes_on_vessel = np.uint16(masks_pericytes_on_vessel)
        n_bodies = len(np.unique(masks_pericytes_on_vessel)) - 1 #0 is the background
        print('Number of cell bodies: ' + str(n_bodies))
        df = get_objects_properties(masks_pericytes_on_vessel)
        save_properties_outputs(df, output_name)
        fullpath_tiff_pericytes_segmentation_binary = save_segmentation_outputs(masks_pericytes_on_vessel, output_name)

        del masks_pericytes_on_vessel
        
        ########### Vessel channel anisotropic diffusion ###########
        anitropic_vessels = perona_malik_3d_original(channel_vessel_np, num_iter=20, delta_t=1/7, kappa=5, option=2)
        # Save binary volume (good for visualization)
        # anitropic_vessels keeps channel_vessel_np's (Z, H, W) shape - transpose to (H, W, Z) for functionSaveTIFFMultipage
        fullpath_tiff_vessel_anisotropic = os.path.join(folder_output_sample,output_name + ending_vessel_anisotropic)
        functionSaveTIFFMultipage(np.uint8(anitropic_vessels).transpose(1, 2, 0), fullpath_tiff_vessel_anisotropic, 8)
        del channel_vessel_np, anitropic_vessels
        ############### Outputs in txt #############
        
        output_stats_path = os.path.join(folder_output_sample, output_name + "_stats.txt")
        with open(output_stats_path, "w") as f:
            f.write('Number of cell bodies (pericytes in vessel): ' + str(n_bodies) + '\n')
            f.write(rescale_info)
        
        ################ Paraview Script #############
        
        print("It took: %s seconds" % round((time.time() - start_time),1))
        print("Generating Paraview Python Script")
        
        colormap_vessel_channel = "Cool to Warm"
        colormap_pericytes_channel = "Viridis (matplotlib)"
        colormap_pericytes_segmentation = "X Ray"
        colormap_all_positives = "Black, Blue and White"
        volume_list = [
            (fullpath_tiff_vessel_channel, 'vessel_channel', colormap_vessel_channel),
            (fullpath_tiff_pericytes_channel, 'pericytes_channel', colormap_pericytes_channel),
            (fullpath_tiff_pericytes_segmentation_binary, 'pericytes_segmentation', colormap_pericytes_segmentation),
            (fullpath_tiff_vessel_anisotropic, 'vessel_anisotropic', colormap_vessel_channel),
            (fullpath_tiff_seg_exclusion, 'seg_exclusion', colormap_vessel_channel)
        ]
        
        output_script_path = os.path.join(folder_output_sample, output_name + "_render_volumes.py")
        
        load_calls = ""
        for tiff_path, registration_name, colormap in volume_list:
            tiff_escaped = tiff_path.replace("\\", "\\\\")  # escape backslashes for Windows
            load_calls += f"load_volume('{tiff_escaped}', '{registration_name}', '{colormap}')\n"
        
        # Combine all parts
        final_script = TEMPLATE_HEAD + load_calls
        
        # Write the generated script to a file
        with open(output_script_path, "w") as f:
            f.write(final_script)
        
        
        del n_bodies, fullpath_tiff_pericytes_channel, fullpath_tiff_vessel_channel, fullpath_tiff_seg_exclusion
        del fullpath_tiff_pericytes_segmentation_binary #, fullpath_tiff_pericytes_all_positives_binary
        # del anitropic_vessels
        return df

folder_output = os.path.join(folder_input, subfolder_output)

if not os.path.exists(folder_output):
    os.makedirs(folder_output)

file_images = []
for file in os.listdir(folder_input):
    if file.endswith(".czi"):
        file_images.append(file)

print('---- Files to segment ----')
for file_image in file_images:
    print(file_image)
print('--------------------------')

for file_image in file_images:
    
    print('---- Segmenting: ' + file_image + ' ----')
    start_time = time.time()
    
    path_image = os.path.join(folder_input, file_image)
    
    # For user convenience, the results after filtering are in the main folder, everything else in intermediate
    folder_output_sample_main = os.path.join(folder_output, file_image + '_pericytesInVessel' + str(channels_pericytes_in_vessel))
    
    if not os.path.exists(folder_output_sample_main):
        os.makedirs(folder_output_sample_main)
        
    folder_output_sample = os.path.join(folder_output_sample_main, 'intermediate')
    if not os.path.exists(folder_output_sample):
        os.makedirs(folder_output_sample)

    path_log = os.path.join(folder_output_sample, 'processing_log.txt')
    log_file = open(path_log, 'w')
    sys.stdout = Tee(original_stdout, log_file)
    sys.stderr = Tee(original_stderr, log_file)

    czi = czifile.CziFile(path_image)
    # Extract metadata
    # metadata = czi.metadata(raw=False)
    xml = czi.metadata()
    metadata = xml2dict(xml)
    image_data = czi.asarray()
    print('Original czi: ' + str(image_data.shape))
    image_data = np.squeeze(image_data)
    print('Squeezed czi: ' + str(image_data.shape))
    shape = image_data.shape
    n_images = shape[0]
    
    channel_pericytes_np = image_data[channels_pericytes_in_vessel[0]-1,:,:,:]
    channel_vessel_np =  image_data[channels_pericytes_in_vessel[1]-1,:,:,:]
    del image_data, czi
    print('channel_pericytes_np: ' + str(channel_pericytes_np.shape))
    print('channel_vessel_np: ' + str(channel_vessel_np.shape))

    # Images come in 8-bit or 16-bit; normalize with functionPercNorm (same preprocessing
    # used for the images the Cellpose model was trained on) and convert to uint8.
    channel_pericytes_np = np.uint8(functionPercNorm(np.single(channel_pericytes_np)) * 255.)
    channel_vessel_np = np.uint8(functionPercNorm(np.single(channel_vessel_np)) * 255.)

    # Rescale X/Y if this scan's pixel size is not close to the 0.3 um/px the model was trained on.
    pixel_size_x_um, pixel_size_y_um = get_pixel_size_xy_um(metadata)
    pixel_size_xy_um = (pixel_size_x_um + pixel_size_y_um) / 2
    rescale_info = f'Pixel size: X={pixel_size_x_um:.4f} um, Y={pixel_size_y_um:.4f} um\n'
    if abs(pixel_size_xy_um - pixel_size_um_target) > pixel_size_um_margin:
        zoom_factor = pixel_size_xy_um / pixel_size_um_target
        rescale_info += (f'Outside trained range ({pixel_size_um_target - pixel_size_um_margin:.3f}-'
                          f'{pixel_size_um_target + pixel_size_um_margin:.3f} um) - rescaled X/Y by '
                          f'{zoom_factor:.4f}x to simulate {pixel_size_um_target} um/px\n')
        channel_pericytes_np = zoom(channel_pericytes_np, (1, zoom_factor, zoom_factor), order=1)
        channel_vessel_np = zoom(channel_vessel_np, (1, zoom_factor, zoom_factor), order=1)
        rescale_info += f'channel_pericytes_np shape after rescale: {channel_pericytes_np.shape}\n'
        rescale_info += f'channel_vessel_np shape after rescale: {channel_vessel_np.shape}\n'
    else:
        rescale_info += 'Within trained range - no rescaling applied\n'

    # Z spacing is not rescaled by this script - just checked/logged so an inconsistent
    # sample doesn't silently end up with a different Z voxel size than the rest.
    pixel_size_z_um = get_pixel_size_z_um(metadata)
    rescale_info += f'Pixel size: Z={pixel_size_z_um:.4f} um\n'
    if abs(pixel_size_z_um - pixel_size_z_um_expected) > pixel_size_um_margin:
        warning_z = (f'WARNING: Z spacing is {pixel_size_z_um:.4f} um, expected ~{pixel_size_z_um_expected} um '
                     f'- this sample is NOT rescaled in Z and may not match the voxel size of the others')
        print(warning_z)
        rescale_info += warning_z + '\n'
    # Now it is the name of the output
    
    output_name = file_image
    
    # Z x nchan x Y x X.
    fullpath_tiff_pericytes_channel = os.path.join(folder_output_sample,output_name + ending_volume_pericytes)
    fullpath_tiff_vessel_channel = os.path.join(folder_output_sample,output_name + ending_volume_vessel)
    # channel_pericytes_np / channel_vessel_np are (Z, H, W); functionSaveTIFFMultipage
    # expects (H, W, Z) (it writes volume[:,:,i] as page i) - transpose before saving.
    functionSaveTIFFMultipage(channel_pericytes_np.transpose(1, 2, 0), fullpath_tiff_pericytes_channel, 8)
    functionSaveTIFFMultipage(channel_vessel_np.transpose(1, 2, 0), fullpath_tiff_vessel_channel, 8)

    # Max-Z-projection RGB (R=empty, G=vessel, B=pericytes) - already percNorm'd above, so flag_percNorm=False here.
    _, _, maxproj_rgb = max_proj_vessel_pericytes(channel_vessel_np, channel_pericytes_np, flag_percNorm=False)
    path_maxproj_rgb = os.path.join(folder_output_sample, output_name + '_maxproj_rgb.png')
    Image.fromarray(maxproj_rgb, mode='RGB').save(path_maxproj_rgb)

    # Segment the RGB max-projection with the FPN exclusion-mask model and save the binary mask.
    seg_exclusion = segment_rgb(maxproj_rgb, path_model_fpn_exclusion)
    path_maxproj_seg_fpn = os.path.join(folder_output_sample, output_name + ending_maxproj_seg_fpn)
    Image.fromarray(seg_exclusion * 255).save(path_maxproj_seg_fpn)
    # del maxproj_rgb

    # Replicate the 2D exclusion mask across Z and zero out the excluded voxels in both channels.
    seg_exclusion_3d = np.repeat(seg_exclusion[np.newaxis, :, :], channel_pericytes_np.shape[0], axis=0)  # (Z, H, W)
    exclusion_mask_3d = seg_exclusion_3d > 0
    channel_pericytes_np[exclusion_mask_3d] = 0
    channel_vessel_np[exclusion_mask_3d] = 0
    del seg_exclusion, exclusion_mask_3d

    fullpath_tiff_seg_exclusion = os.path.join(folder_output_sample, output_name + ending_seg_exclusion_3d)
    # seg_exclusion_3d is (Z, H, W) - transpose to (H, W, Z) for functionSaveTIFFMultipage.
    functionSaveTIFFMultipage(np.uint8(seg_exclusion_3d * 255).transpose(1, 2, 0), fullpath_tiff_seg_exclusion, 8)
    del seg_exclusion_3d

    # Stack along a new axis to create a (X, Y, Z, nchannels) array
    vol_4d = np.stack([channel_pericytes_np, channel_vessel_np], axis=-1)  # Shape: (X, Y, Z, 2)
    del channel_pericytes_np
    print('vol_4d.shape stacked 2 channels')
    print(vol_4d.shape)
    # Transpose to get the desired shape: (Z, nchannels, Y, X)
    # vol_4d = vol_4d.transpose(2, 3, 1, 0)  # Shape: (Z, 2, Y, X) # EMMA DATA
    vol_4d = vol_4d.transpose(0, 3, 1, 2)  # Shape: (Z, 2, Y, X) # EMMA DATA
    print('vol_4d.shape trasposed')
    print(vol_4d.shape)
    Z,_,H,W = vol_4d.shape
    vol_4d_dilated_vessel_channel = dilate_channel_in_volume(vol_4d, 1, kernel_size = dilation_pericytes_in_vessel)
    del vol_4d

    if not os.path.isfile(path_model_cellposeSAM_trained_pericytes_on_vessel):
        print(f"Error: no se encontró el modelo de Cellpose en {path_model_cellposeSAM_trained_pericytes_on_vessel}", file=sys.stderr)
        sys.exit(1)

    model_trained_pericytes_on_vessel = models.CellposeModel(pretrained_model=path_model_cellposeSAM_trained_pericytes_on_vessel, gpu=flag_gpu)

    output_name = file_image + '_sliceBySlice'

    masks_pericytes_on_vessel,_,_ = segment_slice_by_slice(vol_4d_dilated_vessel_channel, path_model_cellposeSAM_trained_pericytes_on_vessel, diameter = None, flag_gpu = flag_gpu, erosion=-1, flag_closing = False,\
                            flag_fill_missing_slices = False, flag_fill_use_or = False,\
                            flag_preserve_2d_separation = False,\
                            flag_projection_segmentation = False,\
                            flag_filter_by_size = False, size_min = 100,\
                            segment_slice_fn = segment_slice_2ch, H=H, W=W, Z=Z)

    df_pericytes = pericytes_stats(masks_pericytes_on_vessel, channel_vessel_np = channel_vessel_np,\
                     fullpath_tiff_vessel_channel = fullpath_tiff_vessel_channel, fullpath_tiff_pericytes_channel = fullpath_tiff_pericytes_channel,\
                          fullpath_tiff_seg_exclusion = fullpath_tiff_seg_exclusion,\
                          output_name = output_name, rescale_info = rescale_info)
                          
    # For user convenience, the results after filtering are in the main folder, everything else in intermediate
    folder_output_sample = folder_output_sample_main

    # Volume filter: same outputs as the unfiltered ones (csv, histograms, tiffs, max-projection, stats), with suffix_volume_filter
    masks_pericytes_on_vessel, df_pericytes = filter_by_volume(masks_pericytes_on_vessel, df_pericytes,
                                                               volume_min_pericytes, volume_max_pericytes,
                                                               output_name + suffix_volume_filter)
    del df_pericytes


    del folder_output_sample_main, folder_output_sample, channel_vessel_np, masks_pericytes_on_vessel
    del fullpath_tiff_vessel_channel, fullpath_tiff_pericytes_channel, fullpath_tiff_seg_exclusion, output_name

    sys.stdout = original_stdout
    sys.stderr = original_stderr
    log_file.close()
