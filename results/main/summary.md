Held-out evaluation: objects [1, 2, 3, 4, 5], seeds [0, 1, 2], 500 epochs. Mean ± std over objects × seeds.

### Gap 10° between training views (36 held-out views per object)

| Method | Interp. | PSNR (dB) ↑ | SSIM ↑ | L1 ↓ | Sharpness (→1) | Train L1 | Jump ratio ↓ |
|---|---|---|---|---|---|---|---|
| nearest | nearest | 29.16 ± 2.07 | 0.971 ± 0.013 | 0.0066 ± 0.0022 | 1.00 ± 0.00 | 0.0000 ± 0.0000 | 12.8 ± 0.6 |
| pixel_lerp | linear | 33.84 ± 2.83 | 0.984 ± 0.008 | 0.0039 ± 0.0015 | 0.78 ± 0.06 | 0.0000 ± 0.0000 | 1.3 ± 0.1 |
| optical_flow | warp | 39.10 ± 1.29 | 0.994 ± 0.004 | 0.0023 ± 0.0006 | 0.79 ± 0.03 | 0.0000 ± 0.0000 | 1.5 ± 0.2 |
| pca_cnn | linear | 30.31 ± 2.04 | 0.969 ± 0.016 | 0.0069 ± 0.0024 | 0.70 ± 0.12 | 0.0059 ± 0.0017 | 4.2 ± 3.6 |
| pca_cnn | polar | 30.30 ± 2.02 | 0.969 ± 0.016 | 0.0069 ± 0.0024 | 0.70 ± 0.12 | 0.0059 ± 0.0017 | 4.3 ± 3.5 |
| ae_mlp | linear | 21.51 ± 1.33 | 0.902 ± 0.034 | 0.0181 ± 0.0052 | 0.84 ± 0.20 | 0.0178 ± 0.0051 | 5.6 ± 2.9 |
| ae_mlp | polar | 21.50 ± 1.34 | 0.902 ± 0.034 | 0.0182 ± 0.0052 | 0.84 ± 0.20 | 0.0178 ± 0.0051 | 7.3 ± 3.1 |
| ae_cnn | linear | 29.20 ± 2.71 | 0.965 ± 0.015 | 0.0081 ± 0.0031 | 0.63 ± 0.11 | 0.0073 ± 0.0028 | 6.8 ± 6.3 |
| ae_cnn | polar | 29.20 ± 2.73 | 0.965 ± 0.015 | 0.0083 ± 0.0033 | 0.64 ± 0.11 | 0.0073 ± 0.0028 | 9.3 ± 10.3 |
| ae_circ | linear | 26.86 ± 2.29 | 0.949 ± 0.017 | 0.0114 ± 0.0036 | 0.56 ± 0.12 | 0.0095 ± 0.0033 | 8.8 ± 1.8 |
| ae_circ | polar | 26.81 ± 2.28 | 0.948 ± 0.018 | 0.0116 ± 0.0036 | 0.58 ± 0.13 | 0.0095 ± 0.0033 | 11.0 ± 2.3 |
| vae | linear | 28.88 ± 2.71 | 0.913 ± 0.030 | 0.0107 ± 0.0041 | 0.64 ± 0.13 | 0.0084 ± 0.0026 | 13.1 ± 8.9 |
| vae | polar | 28.88 ± 2.72 | 0.912 ± 0.029 | 0.0107 ± 0.0038 | 0.65 ± 0.13 | 0.0084 ± 0.0026 | 13.2 ± 9.0 |
| spectral_cnn | linear | 30.96 ± 1.95 | 0.976 ± 0.009 | 0.0057 ± 0.0014 | 0.73 ± 0.11 | 0.0052 ± 0.0010 | 2.6 ± 1.4 |
| spectral_cnn | polar | 30.90 ± 2.03 | 0.976 ± 0.009 | 0.0058 ± 0.0015 | 0.73 ± 0.11 | 0.0052 ± 0.0010 | 2.8 ± 1.7 |
| spectral_rank | linear | 30.34 ± 2.69 | 0.972 ± 0.014 | 0.0068 ± 0.0029 | 0.71 ± 0.13 | 0.0057 ± 0.0017 | 3.7 ± 3.1 |
| spectral_rank | polar | 30.32 ± 2.75 | 0.971 ± 0.014 | 0.0070 ± 0.0033 | 0.72 ± 0.13 | 0.0057 ± 0.0017 | 4.9 ± 4.4 |
| oracle_cnn | linear | 31.12 ± 1.72 | 0.977 ± 0.009 | 0.0056 ± 0.0013 | 0.72 ± 0.12 | 0.0051 ± 0.0010 | 1.5 ± 0.1 |
| oracle_cnn | polar | 31.15 ± 1.75 | 0.977 ± 0.008 | 0.0056 ± 0.0013 | 0.72 ± 0.12 | 0.0051 ± 0.0010 | 1.5 ± 0.1 |

| Method | Pose error (°) ↓ | Angle error mean / max (°) ↓ | Order acc. ↑ | Spacing CV ↓ | Winding |
|---|---|---|---|---|---|
| nearest | 5.0 ± 0.0 | - / - | - | - | - |
| pca_cnn | 2.7 ± 2.0 | 53.3 ± 26.7 / 132 ± 57 | 0.46 ± 0.26 | 0.65 ± 0.32 | -1.20 ± +1.17 |
| ae_mlp | 3.5 ± 3.3 | 51.8 ± 16.8 / 145 ± 44 | 0.45 ± 0.15 | 1.34 ± 0.44 | +0.13 ± +0.72 |
| ae_cnn | 2.0 ± 2.5 | 43.3 ± 24.1 / 118 ± 64 | 0.59 ± 0.19 | 0.97 ± 0.36 | +0.47 ± +1.15 |
| ae_circ | 15.9 ± 7.2 | 53.8 ± 12.8 / 152 ± 22 | 0.79 ± 0.08 | 1.63 ± 0.22 | +0.40 ± +0.88 |
| vae | 1.9 ± 2.7 | 50.8 ± 29.2 / 126 ± 65 | 0.63 ± 0.21 | 1.05 ± 0.54 | +0.40 ± +1.54 |
| spectral_cnn | 3.6 ± 3.6 | 14.2 ± 15.9 / 45 ± 51 | 0.92 ± 0.11 | 0.64 ± 0.37 | +0.60 ± +0.80 |
| spectral_rank | 3.6 ± 3.6 | 9.5 ± 16.3 / 42 ± 59 | 0.92 ± 0.11 | 0.39 ± 0.49 | +0.60 ± +0.80 |
| oracle_cnn | - | 0.0 ± 0.0 / 0 ± 0 | 1.00 ± 0.00 | 0.00 ± 0.00 | +1.00 ± +0.00 |

| Comparison (PSNR) | Δ dB | 95% CI (objects bootstrap) | Views won |
|---|---|---|---|
| spectral_cnn − ae_cnn | +1.70 | [+0.45, +2.80] | 82% |
| spectral_rank − spectral_cnn | -0.58 | [-1.47, -0.05] | 38% |
| oracle_cnn − spectral_rank | +0.83 | [+0.01, +1.99] | 68% |
| optical_flow − spectral_rank | +8.77 | [+6.84, +10.42] | 100% |
| optical_flow − oracle_cnn | +7.95 | [+6.71, +9.21] | 100% |

### Spectral graph quality per object

| Gap | obj 1 | obj 2 | obj 3 | obj 4 | obj 5 |
|---|---|---|---|---|---|
| 10° | 90% ring, wind +1, max err 15° | 84% ring, wind +1, max err 142° | 91% ring, wind +1, max err 46° | 95% ring, wind +1, max err 9° | 96% ring, wind -1, max err 10° |

Latent methods are summarised with polar interpolation (both modes are in metrics.csv).
nearest, pixel_lerp and optical_flow run once per object. ae_circ has radius CV = 0 by construction.
oracle_cnn is given the true angle, so it is an upper bound rather than a competitor.
