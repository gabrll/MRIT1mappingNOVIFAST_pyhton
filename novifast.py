"""
NOVIFAST: A novel, fast, NLLS-based algorithm specifically tailored to VFA SPGR T1 mapping.

By exploiting the particular structure of the SPGR model, a computationally efficient,
yet accurate and precise T1 map estimator is derived.

This code is the 1D version of the original NOVIFAST implementation [1]. It is meant
to estimate the T1 value from a SPGR signal.

Authors: Gabriel Ramos Llordén (Gabriel.Ramos-Llorden@uantwerpen.be ; gabrll@gmail.com)
Copyright (c) 2018 University of Antwerp

REFERENCES:
[1] Ramos-Llordén, G., Vegas-Sánchez-Ferrero, G., Björk, M., Vanhevel, F.,
    Parizel, P. M., San José Estépar, R., den Dekker, A. J., and Sijbers, J.
    NOVIFAST: a fast algorithm for accurate and precise VFA MRI T1 mapping.
    IEEE Trans. Med. Imag., early access, doi:10.1109/TMI.2018.2833288

Permission is hereby granted, free of charge, to any non-commercial entity
('Recipient') obtaining a copy of this software and associated
documentation files (the 'Software'), to the Software solely for
non-commercial research, including the rights to use, copy and modify the
Software, subject to the following conditions:

  1. The above copyright notice and this permission notice shall be
included by Recipient in all copies or substantial portions of the Software.

  2. THE SOFTWARE IS PROVIDED 'AS IS', WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.

  3. In no event shall University of Antwerp be liable for direct, indirect,
special, incidental or consequential damages in connection with the Software.

  4. The Software may only be used for non-commercial research and may not
be used for clinical care.

  5. Any publication by Recipient of research involving the Software shall
cite the references listed above.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class NoviOptions:
    """Configuration options for NOVIFAST algorithm.
    
    Attributes:
        max_iter: Maximum number of iterations (1-200). Default: 10.
        tol: Convergence tolerance for relative l2 norm difference. Default: 1e-6.
        direct: If set, run this many iterations without convergence criterion.
    """
    max_iter: int = 10
    tol: float = 1e-6
    direct: Optional[int] = None
    
    def __post_init__(self):
        if self.direct is None:
            if not (1 <= self.max_iter <= 200):
                raise ValueError("max_iter should be set to a value between 1 and 200")
            if not (0 <= self.tol <= 1e-2):
                raise ValueError("tol should be set to a value between 0 and 1e-2")
        else:
            if not (1 <= self.direct <= 200):
                raise ValueError("direct should be set to a value between 1 and 200")


def novifast_1d(
    y: NDArray[np.floating],
    alpha: NDArray[np.floating],
    TR: float,
    options: Optional[NoviOptions] = None,
    initial_values: Optional[Tuple[float, float]] = None
) -> Tuple[float, float]:
    """
    NOVIFAST 1D algorithm for VFA SPGR T1 mapping.
    
    Parameters
    ----------
    y : ndarray
        Column vector with N SPGR samples acquired with varying flip angles.
    alpha : ndarray
        Column vector with selected flip angles (in degrees).
    TR : float
        Repetition time of the VFA T1-weighted image set.
    options : NoviOptions, optional
        Structure with convergence settings. If None, uses defaults.
    initial_values : tuple of (K_ini, T1_ini), optional
        Initial values for K and T1 estimation. Default: (0.5, 500).
    
    Returns
    -------
    K : float
        Estimated K (linear parameter) value.
    T1 : float
        Estimated T1 value.
    
    Examples
    --------
    >>> import numpy as np
    >>> y = np.array([100, 150, 180, 170, 140])
    >>> alpha = np.array([5, 10, 15, 20, 25])  # flip angles in degrees
    >>> TR = 5.0  # ms
    >>> K, T1 = novifast_1d(y, alpha, TR)
    """
    # Ensure arrays are 1D numpy arrays
    y = np.asarray(y, dtype=np.float64).ravel()
    alpha = np.asarray(alpha, dtype=np.float64).ravel()
    
    # Set default options
    if options is None:
        options = NoviOptions()
    
    # Set default initial values
    if initial_values is None:
        print("User did not provide initial values. Using default parameters...")
        K_ini, T1_ini = 0.5, 500.0
    else:
        K_ini, T1_ini = initial_values
    
    # Determine mode
    mode_direct = options.direct is not None
    
    # Pre-computing (sind and cosd in MATLAB use degrees)
    p = np.sin(np.deg2rad(alpha))
    q = np.cos(np.deg2rad(alpha))
    yq = y * q
    
    # Initialization
    c1 = K_ini * (1 - np.exp(-TR / T1_ini))
    c2 = np.exp(-TR / T1_ini)
    k = 0
    done = False
    
    # Iterative process
    while not done:
        c1_old = c1
        c2_old = c2
        
        # Definition of vectors
        Denom = 1.0 / (1.0 - c2 * q)
        s = c1 * p * Denom
        a = yq * Denom
        ahat = s * q * Denom
        b = p * Denom
        yvec = y * Denom
        
        # Definition of inner products
        yvecb = np.dot(yvec, b)
        ba = np.dot(b, a)
        yvecahat = np.dot(yvec, ahat)
        aahat = np.dot(a, ahat)
        bb = np.dot(b, b)
        bahat = np.dot(b, ahat)
        
        # Calculation of c1m and c2m
        detc1 = yvecb * aahat - ba * yvecahat
        detc2 = bb * yvecahat - yvecb * bahat
        detA = bb * aahat - bahat * ba
        
        # Definition of function g(c)
        c1 = detc1 / detA
        c2 = detc2 / detA
        k += 1
        
        # Stopping criterion
        if mode_direct:
            # Mode with no convergence criterion
            if k == options.direct:
                done = True
        else:
            # Mode with convergence criterion
            rel_err = np.linalg.norm([c1 - c1_old, c2 - c2_old], 2) / np.linalg.norm([c1_old, c2_old], 2)
            if rel_err < options.tol or k >= options.max_iter:
                done = True
    
    # Compute final K and T1
    K = c1 / (1.0 - c2)
    T1 = -TR / np.log(c2)
    
    return K, T1


def novifast_image(
    Im: NDArray[np.floating],
    alpha: NDArray[np.floating],
    TR: float,
    options: Optional[NoviOptions] = None,
    initial_values: Optional[Tuple[float, float]] = None,
    mask: Optional[NDArray[np.bool_]] = None
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Vectorized NOVIFAST for VFA SPGR T1 mapping on 2D/3D images.
    
    This is a vectorized version of the original NOVIFAST implementation.
    It works on the VFA T1-weighted image set and provides the estimated T1 map
    (NLLS sense) directly. It is NOT a voxel-wise, for-loop implementation.
    This is the recommended code for fast VFA T1 mapping.
    
    Parameters
    ----------
    Im : ndarray
        2D or 3D VFA T1-weighted image set.
        Shape: (rows, cols, N) for 2D or (rows, cols, slices, N) for 3D
        where N is the number of flip angles.
    alpha : ndarray
        Column vector with selected flip angles (in degrees).
    TR : float
        Repetition time of the VFA T1-weighted image set.
    options : NoviOptions, optional
        Structure with convergence settings. If None, uses defaults.
    initial_values : tuple of (K_ini, T1_ini), optional
        Initial values for K and T1 estimation. Default: (0.5, 500).
    mask : ndarray, optional
        Mask to apply NOVIFAST in a pre-selected region of interest.
        Dimensions should match the spatial dimensions of Im.
    
    Returns
    -------
    K : ndarray
        Estimated K (linear parameter) map. Shape: (rows, cols) or (rows, cols, slices).
    T1 : ndarray
        Estimated T1 map. Shape: (rows, cols) or (rows, cols, slices).
    """
    Im = np.asarray(Im, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64).ravel()
    
    # Determine dimensions
    sizeim = Im.shape
    nrows = sizeim[0]
    ncols = sizeim[1]
    
    if len(sizeim) == 3:
        nslices = 1
        nalpha = sizeim[2]
    else:
        nslices = sizeim[2]
        nalpha = sizeim[3]
    
    N = len(alpha)
    
    if nalpha != N:
        raise ValueError(f"Dimensions do not match: image has {nalpha} flip angles, but alpha has {N}")
    
    # Set default options
    if options is None:
        options = NoviOptions()
    
    mode_direct = options.direct is not None
    
    # Handle initial values and mask
    if initial_values is None:
        print("User did not provide initial values. Using default parameters...")
        K_ini, T1_ini = 0.5, 500.0
    else:
        K_ini, T1_ini = initial_values
    
    if mask is None:
        print("User did not provide a mask. Using default parameters...")
        # Intensity values smaller than 5% of the maximum are left out
        th = 0.05 * np.max(Im)
        if nslices == 1:
            mask = Im[:, :, 0] > th
        else:
            mask = Im[:, :, :, 0] > th
    
    # Find masked pixels
    pm = np.where(mask.ravel())[0]
    M = len(pm)
    
    if M == 0:
        print("Warning: No voxels in mask. Returning zeros.")
        if nslices == 1:
            return np.zeros((nrows, ncols)), np.zeros((nrows, ncols))
        else:
            return np.zeros((nrows, ncols, nslices)), np.zeros((nrows, ncols, nslices))
    
    # Initialize output maps
    K = np.zeros((nrows, ncols, nslices)).squeeze()
    T1 = np.zeros((nrows, ncols, nslices)).squeeze()
    
    # Pre-computing
    # alphanm: (N, M) - flip angles replicated for all masked voxels
    alphanm = np.tile(alpha.reshape(-1, 1), (1, M))
    
    # Reshape image and extract masked voxels
    # y: (nrows*ncols*nslices, N)
    y = Im.reshape(nrows * ncols * nslices, N)
    # ynm: (N, M) - signal values for masked voxels
    ynm = y[pm, :].T
    
    # pnm, qnm: (N, M)
    pnm = np.sin(np.deg2rad(alphanm))
    qnm = np.cos(np.deg2rad(alphanm))
    
    # Initialization
    c1m = K_ini * (1 - np.exp(-TR / T1_ini)) * np.ones(M)
    c2m = np.exp(-TR / T1_ini) * np.ones(M)
    k = 0
    done = False
    
    # Iterative process
    while not done:
        c2m_old = c2m.copy()
        
        # Replicate c1m and c2m for all flip angles: (N, M)
        c1m_rep = np.tile(c1m, (N, 1))
        c2m_rep = np.tile(c2m, (N, 1))
        
        # denm: (N, M)
        denm = 1.0 - c2m_rep * qnm
        snm = c1m_rep * pnm / denm
        
        # Definition of vectors (all shape: N, M)
        A = ynm * qnm / denm
        Ahat = snm * qnm / denm
        B = pnm / denm
        Z = ynm / denm
        
        # Definition of inner products (sum over flip angles, result: M)
        BB = np.sum(B ** 2, axis=0)
        AAhat = np.sum(A * Ahat, axis=0)
        BAhat = np.sum(B * Ahat, axis=0)
        BA = np.sum(B * A, axis=0)
        BZ = np.sum(B * Z, axis=0)
        ZAhat = np.sum(Z * Ahat, axis=0)
        
        # Calculation of c1m and c2m
        detm = BB * AAhat - BAhat * BA
        c1m = (BZ * AAhat - ZAhat * BA) / detm
        c2m = (BB * ZAhat - BAhat * BZ) / detm
        k += 1
        
        # Stopping criterion
        if mode_direct:
            if k == options.direct:
                done = True
        else:
            # Relative l1 norm for c2 (convergence controlled by c2 only)
            valid = np.isfinite(c2m) & np.isfinite(c2m_old)
            if np.sum(valid) > 0:
                rel_err = np.linalg.norm(c2m[valid] - c2m_old[valid], 1) / np.linalg.norm(c2m[valid], 1)
            else:
                rel_err = 0
            if rel_err < options.tol or k >= options.max_iter:
                done = True
    
    # Compute K and T1
    Km = c1m / (1.0 - c2m)
    T1m = -TR / np.log(c2m)
    
    # Fill K and T1 maps
    K_flat = K.ravel()
    T1_flat = T1.ravel()
    K_flat[pm] = Km
    T1_flat[pm] = T1m
    
    if nslices == 1:
        K = K_flat.reshape(nrows, ncols)
        T1 = T1_flat.reshape(nrows, ncols)
    else:
        K = K_flat.reshape(nrows, ncols, nslices)
        T1 = T1_flat.reshape(nrows, ncols, nslices)
    
    return K, T1


if __name__ == "__main__":
    # Example usage
    print("NOVIFAST - Example Usage")
    print("=" * 50)
    
    # Generate synthetic SPGR data
    # True parameters
    K_true = 1.0
    T1_true = 1000.0  # ms
    TR = 5.0  # ms
    alpha = np.array([2, 5, 10, 15, 20, 25, 30])  # degrees
    
    # Generate signal using SPGR equation: S = K * sin(alpha) * (1 - E1) / (1 - E1 * cos(alpha))
    E1 = np.exp(-TR / T1_true)
    alpha_rad = np.deg2rad(alpha)
    y = K_true * np.sin(alpha_rad) * (1 - E1) / (1 - E1 * np.cos(alpha_rad))
    
    # Add some noise
    np.random.seed(42)
    y_noisy = y + 0.01 * np.random.randn(len(y))
    
    print(f"True K: {K_true}, True T1: {T1_true} ms")
    print(f"Flip angles: {alpha} degrees")
    print(f"TR: {TR} ms")
    print(f"Signal (clean): {y}")
    print(f"Signal (noisy): {y_noisy}")
    print()
    
    # Run NOVIFAST
    options = NoviOptions(max_iter=20, tol=1e-8)
    K_est, T1_est = novifast_1d(y_noisy, alpha, TR, options, initial_values=(0.5, 500))
    
    print(f"Estimated K: {K_est:.4f} (error: {abs(K_est - K_true) / K_true * 100:.2f}%)")
    print(f"Estimated T1: {T1_est:.2f} ms (error: {abs(T1_est - T1_true) / T1_true * 100:.2f}%)")
