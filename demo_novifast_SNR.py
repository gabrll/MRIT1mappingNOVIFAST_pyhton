"""
Demo script for NOVIFAST SNR analysis.

This script replicates the MATLAB demo_novifast_SNR.m functionality.
It analyzes NOVIFAST performance across different SNR levels and iterations
using a phantom dataset.

Author: Based on original MATLAB code by Gabriel Ramos Llordén
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import os

# Import novifast from local module
from novifast import novifast_image, NoviOptions


def main():
    # Data path
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    data_file = os.path.join(data_dir, 'slicePhantom.mat')
    
    print("="*60)
    print("NOVIFAST SNR Analysis Demo")
    print("="*60)
    
    # Load phantom data
    print(f"\nLoading data from: {data_file}")
    mat_data = loadmat(data_file)
    
    # Extract variables
    Kgt = mat_data['Kgt'].astype(np.float64)          # Ground truth K map
    T1gt = mat_data['T1gt'].astype(np.float64)        # Ground truth T1 map
    alpha = mat_data['alpha'].flatten().astype(np.float64)  # Flip angles
    TR = float(mat_data['TR'].flatten()[0])           # Repetition time
    mask = mat_data['mask'].astype(bool)              # ROI mask
    sigma_map = mat_data['sigma_map'].astype(np.float64)  # Noise map
    
    print(f"Phantom shape: {Kgt.shape}")
    print(f"Flip angles: {alpha} degrees")
    print(f"TR: {TR} ms")
    print(f"Mask voxels: {np.sum(mask)}")
    
    # Define SNR range
    SNR90 = [200, 300, 400, 600, 700, 1000, np.inf]
    itermax = 15
    
    print(f"\nSNR levels: {SNR90}")
    print(f"Max iterations: {itermax}")
    
    # Generate clean signal using SPGR equation
    # S = K * (1 - E1) * sin(alpha) / (1 - E1 * cos(alpha))
    nrows, ncols = Kgt.shape
    nalpha = len(alpha)
    S = np.zeros((nrows, ncols, nalpha))
    
    E1 = np.exp(-TR / T1gt)
    for n in range(nalpha):
        alpha_rad = np.deg2rad(alpha[n])
        S[:, :, n] = Kgt * (1 - E1) * np.sin(alpha_rad) / (1 - E1 * np.cos(alpha_rad))
    
    # Handle NaN/Inf in signal (where T1gt is 0 or very small)
    S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
    
    print("\nRunning SNR analysis...")
    
    # Initialize arrays
    Errarray = np.zeros((len(SNR90), itermax + 1))
    T1array = np.zeros((nrows, ncols, len(SNR90), itermax + 1))
    
    # Loop over SNR levels
    for snr_idx, snr_val in enumerate(SNR90):
        print(f"  Processing SNR = {snr_val}...")
        
        for iter_idx in range(itermax + 1):
            # Add noise
            if np.isinf(snr_val):
                # No noise case
                im = S.copy()
            else:
                # Calculate noise scaling
                K_scale = np.mean(Kgt[mask] / (snr_val * sigma_map[mask]))
                sigma_map2 = K_scale * sigma_map
                sigma = np.repeat(sigma_map2[:, :, np.newaxis], nalpha, axis=2)
                
                # Complex Gaussian noise
                W = sigma * (np.random.randn(*S.shape) + 1j * np.random.randn(*S.shape))
                
                # Magnitude image
                im = np.abs(S + W)
            
            # NOVIFAST parameter definition
            ini = (0.2, 1000)  # K and T1 initial values
            
            if iter_idx == 0:
                # Iteration 0: just use initial T1 value
                T1 = ini[1] * mask.astype(np.float64)
            else:
                # Run NOVIFAST with 'iter_idx' direct iterations
                options = NoviOptions(direct=iter_idx)
                K, T1 = novifast_image(im, alpha, TR, options, initial_values=ini, mask=mask)
            
            # Calculate relative error
            T1_masked = T1[mask]
            T1gt_masked = T1gt[mask]
            rel_error = 100 * np.mean(np.abs(T1gt_masked - T1_masked) / T1gt_masked)
            
            Errarray[snr_idx, iter_idx] = rel_error
            T1array[:, :, snr_idx, iter_idx] = T1
    
    print("\nGenerating visualizations...")
    
    # Create T1 array for visualization (concatenate all iterations horizontally, all SNRs vertically)
    T1array2 = []
    for snr_idx in range(len(SNR90)):
        T1_snr_row = np.concatenate([T1array[:, :, snr_idx, k] for k in range(itermax + 1)], axis=1)
        T1array2.append(T1_snr_row)
    T1array3 = np.concatenate(T1array2, axis=0)
    
    # Create ground truth array for error calculation
    T1gtarray3 = np.tile(T1gt * mask, (len(SNR90), itermax + 1))
    
    # Add margins for labels
    margin_left = 70
    margin_top = 50
    T1array3_margin = np.pad(T1array3, ((margin_top, 0), (margin_left, 0)), mode='constant', constant_values=0)
    
    # Figure 1: T1 maps
    fig1, ax1 = plt.subplots(figsize=(16, 10))
    im1 = ax1.imshow(T1array3_margin, cmap='hot', vmin=0, vmax=5000)
    ax1.set_title('Estimated T₁ maps [ms] for several SNRs and iterations', fontsize=14)
    plt.colorbar(im1, ax=ax1, label='T₁ [ms]')
    
    # Add SNR labels
    for n, snr_val in enumerate(SNR90):
        y_pos = margin_top + nrows // 2 + n * nrows
        ax1.text(5, y_pos - 10, 'SNR₉₀', fontsize=10, color='cyan')
        ax1.text(5, y_pos + 10, str(snr_val), fontsize=10, color='cyan')
    
    # Add iteration labels
    for k in range(itermax + 1):
        x_pos = margin_left + ncols // 2 + k * ncols
        ax1.text(x_pos - 15, margin_top // 2 - 10, 'k =', fontsize=10, color='cyan')
        ax1.text(x_pos - 5, margin_top // 2 + 10, str(k), fontsize=10, color='cyan')
    
    ax1.axis('off')
    plt.tight_layout()
    fig1.savefig(os.path.join(os.path.dirname(__file__), 'demo_snr_T1maps.png'), dpi=150, bbox_inches='tight')
    
    # Figure 2: Error maps
    Error_map = 100 * np.abs(T1array3 - T1gtarray3) / np.where(T1gtarray3 > 0, T1gtarray3, 1)
    Error_map_margin = np.pad(Error_map, ((margin_top, 0), (margin_left, 0)), mode='constant', constant_values=0)
    
    fig2, ax2 = plt.subplots(figsize=(16, 10))
    im2 = ax2.imshow(Error_map_margin, cmap='hot', vmin=0, vmax=50)
    ax2.set_title('Relative error T₁ maps [%] for several SNRs and iterations', fontsize=14)
    plt.colorbar(im2, ax=ax2, label='Error [%]')
    
    # Add SNR labels
    for n, snr_val in enumerate(SNR90):
        y_pos = margin_top + nrows // 2 + n * nrows
        ax2.text(5, y_pos - 10, 'SNR₉₀', fontsize=10, color='lime')
        ax2.text(5, y_pos + 10, str(snr_val), fontsize=10, color='lime')
    
    # Add iteration labels
    for k in range(itermax + 1):
        x_pos = margin_left + ncols // 2 + k * ncols
        ax2.text(x_pos - 15, margin_top // 2 - 10, 'k =', fontsize=10, color='lime')
        ax2.text(x_pos - 5, margin_top // 2 + 10, str(k), fontsize=10, color='lime')
    
    ax2.axis('off')
    plt.tight_layout()
    fig2.savefig(os.path.join(os.path.dirname(__file__), 'demo_snr_error_maps.png'), dpi=150, bbox_inches='tight')
    
    # Figure 3: Error vs iterations
    fig3, ax3 = plt.subplots(figsize=(10, 7))
    iterations = np.arange(itermax + 1)
    
    for snr_idx, snr_val in enumerate(SNR90):
        label = f'SNR₉₀ = {snr_val}'
        ax3.plot(iterations, Errarray[snr_idx, :], 'o-', label=label, linewidth=2, markersize=4)
    
    ax3.set_xlabel('k (iterations)', fontsize=12)
    ax3.set_ylabel('|T1_gt - T1^k| / T1_gt [%]', fontsize=12)
    ax3.set_title('Relative error T₁ [%] for several SNRs and iterations', fontsize=14)
    ax3.legend(loc='upper right', fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim([0, itermax])
    ax3.set_ylim([0, max(50, np.max(Errarray) * 1.1)])
    
    plt.tight_layout()
    fig3.savefig(os.path.join(os.path.dirname(__file__), 'demo_snr_convergence.png'), dpi=150, bbox_inches='tight')
    
    plt.show()
    
    # Print summary
    print("\n" + "="*60)
    print("Summary: Mean Relative Error [%] at final iteration")
    print("="*60)
    for snr_idx, snr_val in enumerate(SNR90):
        print(f"  SNR₉₀ = {snr_val:>6}: {Errarray[snr_idx, -1]:.2f}%")
    print("="*60)
    
    print(f"\nFigures saved to:")
    print(f"  - demo_snr_T1maps.png")
    print(f"  - demo_snr_error_maps.png")
    print(f"  - demo_snr_convergence.png")


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    main()
