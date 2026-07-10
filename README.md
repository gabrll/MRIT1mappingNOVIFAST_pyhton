# NOVIFAST Python Package

**NOVIFAST**: A novel, fast, NLLS-based algorithm specifically tailored to Variable Flip Angle (VFA) SPGR T1 mapping.

By exploiting the particular structure of the SPGR model, a computationally efficient, yet accurate and precise MRI T1 map estimator is derived.


![NOVIFAST](https://github.com/gabrll/MRIT1mappingNOVIFAST/assets/49204215/472cf823-1e9e-4586-8b53-cce67d0f8da7)



Ramos-Llordén, G., Vegas-Sánchez-Ferrero, G., Björk, M., Vanhevel, F., Parizel, P. M., San José Estépar, R., den Dekker, A. J., and Sijbers, J. NOVIFAST: a fast algorithm for accurate and precise VFA MRI T1 mapping. IEEE Trans. Med. Imag., 2018. doi:10.1109/TMI.2018.2833288

---

## Table of Contents

1. [Installation](#installation)
2. [Package Structure](#package-structure)
3. [Core Functions](#core-functions)
   - [novifast_1d](#novifast_1d)
   - [novifast_image](#novifast_image)
4. [Configuration Options](#configuration-options)
5. [Demo Scripts](#demo-scripts)
   - [demo_novifast_image.py](#demo_novifast_imagepy)
   - [demo_novifast_SNR.py](#demo_novifast_snrpy)
6. [Examples](#examples)
7. [References](#references)

---

## Installation

### Requirements

```bash
pip install numpy scipy matplotlib
```

### Usage

Simply import the functions from `novifast.py`:

```python
from novifast import novifast_1d, novifast_image, NoviOptions
```

---

## Package Structure

```
MRIT1mappingNOVIFAST-main/
├── novifast.py              # Core module with novifast_1d and novifast_image
├── demo_novifast_image.py   # Demo: T1 mapping on 3D MRI volume
├── demo_novifast_SNR.py     # Demo: SNR analysis with phantom data
└── data/
    ├── volume3DFSE.mat      # In vivo 3D FSE SPGR dataset (1.5T)
    └── slicePhantom.mat     # Phantom dataset with ground truth
```

---

## Core Functions

The `novifast.py` module provides two main functions:

### novifast_1d

Estimates T1 for a **single voxel** from VFA SPGR measurements.

```python
from novifast import novifast_1d, NoviOptions

K, T1 = novifast_1d(y, alpha, TR, options=None, initial_values=None)
```

#### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `y` | ndarray | 1D array with N SPGR samples acquired with varying flip angles |
| `alpha` | ndarray | 1D array with N flip angles (in **degrees**) |
| `TR` | float | Repetition time [ms] |
| `options` | NoviOptions | Convergence settings (optional) |
| `initial_values` | tuple | (K_ini, T1_ini) initial values (optional, default: (0.5, 500)) |

#### Returns

| Return | Type | Description |
|--------|------|-------------|
| `K` | float | Estimated K (linear parameter) value |
| `T1` | float | Estimated T1 value [ms] |

#### Example

```python
import numpy as np
from novifast import novifast_1d, NoviOptions

# Signal from a single voxel at different flip angles
y = np.array([100, 150, 180, 170, 140])
alpha = np.array([5, 10, 15, 20, 25])  # degrees
TR = 5.0  # ms
K_true = 1.0
T1_true = 1000.0  # ms
# Generate signal using SPGR equation: S = K * sin(alpha) * (1 - E1) / (1 - E1 * cos(alpha))
E1 = np.exp(-TR / T1_true)
alpha_rad = np.deg2rad(alpha)
y = K_true * np.sin(alpha_rad) * (1 - E1) / (1 - E1 * np.cos(alpha_rad))    
np.random.seed(42)
y = y + 0.01 * np.random.randn(len(y))

# Run with default options
K, T1 = novifast_1d(y, alpha, TR)
print(f"Estimated K: {K:.4f}, T1: {T1:.2f} ms")

# Run with custom options
options = NoviOptions(max_iter=20, tol=1e-8)
K, T1 = novifast_1d(y, alpha, TR, options, initial_values=(0.5, 1000))
```

---

### novifast_image

**Vectorized** implementation for estimating T1 maps from **2D or 3D** VFA image sets. This is the recommended function for fast T1 mapping.

```python
from novifast import novifast_image, NoviOptions

K, T1 = novifast_image(Im, alpha, TR, options=None, initial_values=None, mask=None)
```

#### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `Im` | ndarray | 3D `(rows, cols, N)` or 4D `(rows, cols, slices, N)` VFA image set, where N is the number of flip angles |
| `alpha` | ndarray | 1D array with N flip angles (in **degrees**) |
| `TR` | float | Repetition time [ms] |
| `options` | NoviOptions | Convergence settings (optional) |
| `initial_values` | tuple | (K_ini, T1_ini) initial values (optional, default: (0.5, 500)) |
| `mask` | ndarray | Boolean mask for ROI (optional, auto-generated if not provided) |

#### Returns

| Return | Type | Description |
|--------|------|-------------|
| `K` | ndarray | Estimated K map (same spatial dimensions as input) |
| `T1` | ndarray | Estimated T1 map [ms] (same spatial dimensions as input) |

#### Example

```python
import numpy as np
from scipy.io import loadmat
from novifast import novifast_image, NoviOptions

# Load VFA image set
data = loadmat('volume3DFSE.mat')
im = data['im']       # Shape: (256, 256, 30, 11)
alpha = data['alpha'].flatten()  # 11 flip angles

# NOVIFAST parameters
TR = 9  # ms
options = NoviOptions(direct=2)  # 2 iterations, no convergence check
ini = (0.2, 500)

# Run NOVIFAST
K, T1 = novifast_image(im, alpha, TR, options, initial_values=ini)

print(f"T1 map shape: {T1.shape}")
print(f"T1 range: {T1[T1 > 0].min():.1f} - {T1[T1 > 0].max():.1f} ms")
```

---

## Configuration Options

The `NoviOptions` dataclass controls the algorithm's convergence behavior:

```python
from novifast import NoviOptions

# Option 1: Direct mode (fixed number of iterations, no convergence check)
options = NoviOptions(direct=5)  # Run exactly 5 iterations

# Option 2: Convergence mode (stop when converged or max iterations reached)
options = NoviOptions(max_iter=20, tol=1e-6)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `direct` | int or None | None | If set, run exactly this many iterations (1-200) |
| `max_iter` | int | 10 | Maximum iterations (1-200), used when `direct` is None |
| `tol` | float | 1e-6 | Convergence tolerance (0 to 1e-2), used when `direct` is None |

**Note:** If `direct` is specified, `max_iter` and `tol` are ignored.

---

## Demo Scripts

### demo_novifast_image.py

Demonstrates T1 mapping on a real **3D in vivo MRI volume**.

```bash
python demo_novifast_image.py
```

**What it does:**
1. Loads `volume3DFSE.mat` (256×256×30 volume, 11 flip angles)
2. Runs `novifast_image` with TR=9ms and 2 direct iterations
3. Displays T1 and K maps for slice 18
4. Saves result to `demo_novifast_result.png`

**Expected output:**
```
Image shape: (256, 256, 30, 11)
Flip angles: [ 2  3  4  5  7  9 11 14 17 19 22] degrees
Computation time: ~0.3 s
T1 median: ~1000 ms (typical for brain at 1.5T)
```

---

### demo_novifast_SNR.py

Analyzes NOVIFAST performance across different **SNR levels and iterations** using phantom data with known ground truth.

```bash
python demo_novifast_SNR.py
```

**What it does:**
1. Loads `slicePhantom.mat` (111×93 phantom with ground truth T1)
2. Generates SPGR signal using the SPGR equation
3. Adds complex Gaussian noise at SNR levels: 200, 300, 400, 600, 700, 1000, ∞
4. Runs NOVIFAST for 0-15 iterations at each SNR
5. Calculates relative error vs ground truth
6. Generates 3 figures:
   - `demo_snr_T1maps.png` - T1 maps grid (SNR × iterations)
   - `demo_snr_error_maps.png` - Error maps grid
   - `demo_snr_convergence.png` - Error vs iterations curves

**Expected output:**
```
Summary: Mean Relative Error [%] at final iteration
  SNR₉₀ =    200: ~15%
  SNR₉₀ =    300: ~10%
  SNR₉₀ =    400: ~8%
  SNR₉₀ =    600: ~5%
  SNR₉₀ =    700: ~4%
  SNR₉₀ =   1000: ~3%
  SNR₉₀ =    inf: 0%
```

---

## Examples

### Basic T1 Estimation (Single Voxel)

```python
import numpy as np
from novifast import novifast_1d

# Simulate SPGR signal
K_true, T1_true, TR = 1.0, 1000.0, 5.0
alpha = np.array([2, 5, 10, 15, 20, 25, 30])

E1 = np.exp(-TR / T1_true)
alpha_rad = np.deg2rad(alpha)
y = K_true * np.sin(alpha_rad) * (1 - E1) / (1 - E1 * np.cos(alpha_rad))

# Estimate T1
K_est, T1_est = novifast_1d(y, alpha, TR)
print(f"True T1: {T1_true} ms, Estimated T1: {T1_est:.2f} ms")
```

### Full Volume T1 Mapping

```python
import numpy as np
from scipy.io import loadmat
from novifast import novifast_image, NoviOptions
import matplotlib.pyplot as plt

# Load data
data = loadmat('data/volume3DFSE.mat')
im = data['im']
alpha = data['alpha'].flatten()
TR = 9

# Fast T1 mapping (2 iterations)
options = NoviOptions(direct=2)
K, T1 = novifast_image(im, alpha, TR, options, initial_values=(0.2, 500))

# Visualize middle slice
plt.imshow(T1[:, :, 15], cmap='hot', vmin=0, vmax=3000)
plt.colorbar(label='T1 [ms]')
plt.title('T1 Map')
plt.show()
```

### Custom Mask

```python
import numpy as np
from novifast import novifast_image, NoviOptions

# Create custom mask (e.g., only process voxels with signal > threshold)
mask = im[:, :, :, 0] > 100  # Threshold on first flip angle image

options = NoviOptions(direct=3)
K, T1 = novifast_image(im, alpha, TR, options, mask=mask)
```

---

## References

If you use NOVIFAST in your research, please cite:

> Ramos-Llordén, G., Vegas-Sánchez-Ferrero, G., Björk, M., Vanhevel, F., Parizel, P. M., San José Estépar, R., den Dekker, A. J., and Sijbers, J.
> **NOVIFAST: a fast algorithm for accurate and precise VFA MRI T1 mapping.**
> *IEEE Trans. Med. Imag.*, 2018. doi:10.1109/TMI.2018.2833288

---

## License

This software is provided for **non-commercial research use only**. See `license.txt` for full terms.

**Authors:** Gabriel Ramos Llordén  
**Copyright:** © 2018 University of Antwerp
