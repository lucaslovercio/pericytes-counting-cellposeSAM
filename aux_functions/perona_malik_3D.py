#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  4 11:46:42 2024

@author: lucas
"""

import numpy as np
# from ManualCorrection.TIFFMultipage import functionReadTIFFMultipage, functionSaveTIFFMultipage

def perona_malik_3d_original(image, num_iter=10, delta_t=1/7, kappa=50, option=2):
    """
    Perform Perona-Malik anisotropic diffusion on a 3D image.

    Parameters:
    image (ndarray): 3D input image.
    num_iter (int): Number of iterations.
    delta_t (float): Integration constant (usually <= 1/7).
    kappa (float): Conduction coefficient, controls sensitivity to edges.
    option (int): 1 for the first diffusion equation, 2 for the second.

    Returns:
    ndarray: Diffused image.
    """
    # Initialize output array
    diffused_image = image.astype(np.float32)
    

    for _ in range(num_iter):
        # Compute gradients in x, y, z directions
        grad_north = np.pad(diffused_image[:-1, :, :], ((1, 0), (0, 0), (0, 0)), mode='edge') - diffused_image
        grad_south = np.pad(diffused_image[1:, :, :], ((0, 1), (0, 0), (0, 0)), mode='edge') - diffused_image
        grad_east = np.pad(diffused_image[:, :-1, :], ((0, 0), (1, 0), (0, 0)), mode='edge') - diffused_image
        grad_west = np.pad(diffused_image[:, 1:, :], ((0, 0), (0, 1), (0, 0)), mode='edge') - diffused_image
        grad_up = np.pad(diffused_image[:, :, :-1], ((0, 0), (0, 0), (1, 0)), mode='edge') - diffused_image
        grad_down = np.pad(diffused_image[:, :, 1:], ((0, 0), (0, 0), (0, 1)), mode='edge') - diffused_image

        # Compute conductance
        if option == 1:
            c_north = np.exp(-(grad_north / kappa) ** 2)
            c_south = np.exp(-(grad_south / kappa) ** 2)
            c_east = np.exp(-(grad_east / kappa) ** 2)
            c_west = np.exp(-(grad_west / kappa) ** 2)
            c_up = np.exp(-(grad_up / kappa) ** 2)
            c_down = np.exp(-(grad_down / kappa) ** 2)
        elif option == 2:
            c_north = 1. / (1. + (grad_north / kappa) ** 2)
            c_south = 1. / (1. + (grad_south / kappa) ** 2)
            c_east = 1. / (1. + (grad_east / kappa) ** 2)
            c_west = 1. / (1. + (grad_west / kappa) ** 2)
            c_up = 1. / (1. + (grad_up / kappa) ** 2)
            c_down = 1. / (1. + (grad_down / kappa) ** 2)

        # Update the image
        diffused_image += delta_t * (
            c_north * grad_north + c_south * grad_south +
            c_east * grad_east + c_west * grad_west +
            c_up * grad_up + c_down * grad_down
        )
    
    return diffused_image