"""
Demo script for NOVIFAST image-based T1 mapping.

This script replicates the MATLAB demo_novifast_image.m functionality.
It loads a 3D FSE SPGR dataset and estimates T1 maps using the vectorized
NOVIFAST algorithm.

Author: Based on original MATLAB code by Gabriel Ramos Llordén
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import time
import os

# Import novifast from local module
from novifast import novifast_image, NoviOptions


def main():
    # Data path
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    data_file = os.path.join(data_dir, 'volume3DFSE.mat')
    
    print("="*60)
    print("NOVIFAST Image Demo - T1 Mapping")
    print("="*60)
    
    # Load 3D FSE SPGR dataset (1.5 T) used in in vivo experiment
    print(f"\nLoading data from: {data_file}")
    mat_data = loadmat(data_file)
    
    # Extract image and flip angles
    im = mat_data['im']  # Shape: (rows, cols, slices, N_flip_angles)
    alpha = mat_data['alpha'].flatten()  # Flip angles in degrees
    
    print(f"Image shape: {im.shape}")
    print(f"Flip angles: {alpha} degrees")
    
    # NOVIFAST parameter definition
    TR = 9  # Repetition time [ms]
    ini = (0.2, 500)  # K [] and T1 [ms] initial constant maps for NOVIFAST
    
    # If field 'direct' is given, NOVIFAST runs in blind mode (no convergence criterion)
    # Just N iterations are done
    options = NoviOptions(direct=2)
    
    # Alternative: use convergence criterion
    # options = NoviOptions(tol=1e-5, max_iter=20)
    
    print(f"\nNOVIFAST Parameters:")
    print(f"  TR = {TR} ms")
    print(f"  Initial K = {ini[0]}, Initial T1 = {ini[1]} ms")
    print(f"  Mode: Direct ({options.direct} iterations)" if options.direct else f"  Mode: Convergence (tol={options.tol}, max_iter={options.max_iter})")
    
    # Call NOVIFAST
    print("\nRunning NOVIFAST...")
    start_time = time.time()
    K, T1 = novifast_image(im, alpha, TR, options, initial_values=ini)
    elapsed_time = time.time() - start_time
    print(f"Computation time: {elapsed_time:.3f} s")
    
    # Visualization
    print("\nGenerating visualization...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Determine which slice to visualize
    if len(im.shape) == 4:  # Volume
        nslice = 17  # Middle slice (0-indexed, corresponds to MATLAB's 18)
        T1_display = T1[:, :, nslice]
        K_display = K[:, :, nslice]
        slice_text = f"slice nz = {nslice + 1}"
    else:  # Single slice
        nslice = 0
        T1_display = T1
        K_display = K
        slice_text = "2D image"
    
    # T1 map
    ax1 = axes[0]
    im1 = ax1.imshow(T1_display, cmap='hot', vmin=500, vmax=5000)
    ax1.set_title('Estimated in vivo T₁ map [ms]', fontsize=14)
    ax1.text(0.02, 0.98, slice_text, transform=ax1.transAxes, fontsize=12, 
             color='red', verticalalignment='top')
    ax1.text(0.02, 0.02, f'Computation time = {elapsed_time:.3f} s', 
             transform=ax1.transAxes, fontsize=12, color='green', verticalalignment='bottom')
    plt.colorbar(im1, ax=ax1, label='T₁ [ms]')
    ax1.axis('off')
    
    # K map
    ax2 = axes[1]
    # Determine reasonable K display range
    K_valid = K_display[np.isfinite(K_display) & (K_display > 0)]
    if len(K_valid) > 0:
        k_vmin, k_vmax = np.percentile(K_valid, [2, 98])
    else:
        k_vmin, k_vmax = 0, 1
    im2 = ax2.imshow(K_display, cmap='viridis', vmin=k_vmin, vmax=k_vmax)
    ax2.set_title('Estimated K map', fontsize=14)
    ax2.text(0.02, 0.98, slice_text, transform=ax2.transAxes, fontsize=12, 
             color='red', verticalalignment='top')
    plt.colorbar(im2, ax=ax2, label='K [a.u.]')
    ax2.axis('off')
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(os.path.dirname(__file__), 'demo_novifast_result.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Figure saved to: {output_path}")
    
    plt.show()
    
    # Print some statistics
    print("\n" + "="*60)
    print("T1 Map Statistics (within mask):")
    T1_valid = T1[np.isfinite(T1) & (T1 > 0) & (T1 < 10000)]
    if len(T1_valid) > 0:
        print(f"  Min:    {np.min(T1_valid):.1f} ms")
        print(f"  Max:    {np.max(T1_valid):.1f} ms")
        print(f"  Mean:   {np.mean(T1_valid):.1f} ms")
        print(f"  Median: {np.median(T1_valid):.1f} ms")
        print(f"  Std:    {np.std(T1_valid):.1f} ms")
    print("="*60)


if __name__ == "__main__":
    main()
