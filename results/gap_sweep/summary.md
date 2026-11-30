Held-out evaluation: objects [1, 2, 3, 4, 5], seeds [0], 500 epochs. Mean ± std over objects × seeds.

### Gap 15° between training views (48 held-out views per object)

| Method | Interp. | PSNR (dB) ↑ | SSIM ↑ | L1 ↓ | Sharpness (→1) | Train L1 | Jump ratio ↓ |
|---|---|---|---|---|---|---|---|
| nearest | nearest | 29.17 ± 2.06 | 0.971 ± 0.013 | 0.0066 ± 0.0022 | 1.00 ± 0.00 | 0.0000 ± 0.0000 | 18.5 ± 0.7 |
| pixel_lerp | linear | 31.50 ± 2.50 | 0.975 ± 0.012 | 0.0053 ± 0.0020 | 0.75 ± 0.05 | 0.0000 ± 0.0000 | 1.2 ± 0.0 |
| optical_flow | warp | 36.19 ± 1.55 | 0.990 ± 0.006 | 0.0031 ± 0.0009 | 0.76 ± 0.04 | 0.0000 ± 0.0000 | 1.6 ± 0.1 |
| ae_cnn | linear | 28.42 ± 3.00 | 0.960 ± 0.017 | 0.0090 ± 0.0036 | 0.62 ± 0.12 | 0.0072 ± 0.0030 | 5.6 ± 3.5 |
| ae_cnn | polar | 28.35 ± 3.02 | 0.960 ± 0.017 | 0.0091 ± 0.0036 | 0.62 ± 0.12 | 0.0072 ± 0.0030 | 6.2 ± 4.9 |
| ae_circ | linear | 25.73 ± 2.08 | 0.941 ± 0.018 | 0.0131 ± 0.0036 | 0.54 ± 0.13 | 0.0096 ± 0.0032 | 5.6 ± 0.9 |
| ae_circ | polar | 25.65 ± 2.07 | 0.940 ± 0.019 | 0.0134 ± 0.0037 | 0.56 ± 0.14 | 0.0096 ± 0.0032 | 8.1 ± 2.0 |
| spectral_cnn | linear | 29.93 ± 2.70 | 0.968 ± 0.016 | 0.0072 ± 0.0032 | 0.75 ± 0.09 | 0.0047 ± 0.0012 | 4.1 ± 2.6 |
| spectral_cnn | polar | 29.85 ± 2.72 | 0.967 ± 0.016 | 0.0073 ± 0.0032 | 0.76 ± 0.08 | 0.0047 ± 0.0012 | 3.6 ± 1.5 |
| spectral_rank | linear | 28.27 ± 3.42 | 0.959 ± 0.022 | 0.0094 ± 0.0046 | 0.69 ± 0.15 | 0.0056 ± 0.0011 | 3.4 ± 1.7 |
| spectral_rank | polar | 28.24 ± 3.60 | 0.958 ± 0.023 | 0.0097 ± 0.0052 | 0.71 ± 0.15 | 0.0056 ± 0.0011 | 4.9 ± 3.3 |
| oracle_cnn | linear | 30.09 ± 1.71 | 0.974 ± 0.010 | 0.0062 ± 0.0012 | 0.71 ± 0.14 | 0.0047 ± 0.0005 | 1.5 ± 0.2 |
| oracle_cnn | polar | 30.16 ± 1.78 | 0.974 ± 0.010 | 0.0061 ± 0.0012 | 0.72 ± 0.14 | 0.0047 ± 0.0005 | 1.5 ± 0.2 |

| Method | Pose error (°) ↓ | Angle error mean / max (°) ↓ | Order acc. ↑ | Spacing CV ↓ | Winding |
|---|---|---|---|---|---|
| nearest | 5.0 ± 0.0 | - / - | - | - | - |
| ae_cnn | 5.0 ± 4.6 | 48.3 ± 27.7 / 108 ± 66 | 0.59 ± 0.20 | 0.81 ± 0.18 | +0.40 ± +1.62 |
| ae_circ | 24.1 ± 5.7 | 51.7 ± 13.0 / 149 ± 27 | 0.68 ± 0.09 | 1.21 ± 0.17 | +0.40 ± +0.49 |
| spectral_cnn | 10.0 ± 8.5 | 32.2 ± 25.4 / 88 ± 65 | 0.70 ± 0.27 | 0.69 ± 0.16 | -0.40 ± +1.20 |
| spectral_rank | 10.0 ± 8.5 | 28.6 ± 28.0 / 84 ± 75 | 0.70 ± 0.27 | 0.43 ± 0.38 | -0.40 ± +1.20 |
| oracle_cnn | - | 0.0 ± 0.0 / 0 ± 0 | 1.00 ± 0.00 | 0.00 ± 0.00 | +1.00 ± +0.00 |

| Comparison (PSNR) | Δ dB | 95% CI (objects bootstrap) | Views won |
|---|---|---|---|
| spectral_cnn − ae_cnn | +1.50 | [+0.04, +3.76] | 65% |
| spectral_rank − spectral_cnn | -1.61 | [-2.99, -0.41] | 23% |
| oracle_cnn − spectral_rank | +1.92 | [+0.41, +3.51] | 72% |
| optical_flow − spectral_rank | +7.95 | [+5.33, +10.50] | 100% |
| optical_flow − oracle_cnn | +6.02 | [+4.53, +7.62] | 100% |

### Gap 20° between training views (54 held-out views per object)

| Method | Interp. | PSNR (dB) ↑ | SSIM ↑ | L1 ↓ | Sharpness (→1) | Train L1 | Jump ratio ↓ |
|---|---|---|---|---|---|---|---|
| nearest | nearest | 27.83 ± 1.96 | 0.961 ± 0.016 | 0.0082 ± 0.0027 | 1.00 ± 0.00 | 0.0000 ± 0.0000 | 24.0 ± 0.8 |
| pixel_lerp | linear | 29.95 ± 2.29 | 0.967 ± 0.015 | 0.0066 ± 0.0023 | 0.73 ± 0.04 | 0.0000 ± 0.0000 | 1.2 ± 0.0 |
| optical_flow | warp | 33.34 ± 2.04 | 0.982 ± 0.009 | 0.0043 ± 0.0013 | 0.74 ± 0.04 | 0.0000 ± 0.0000 | 1.6 ± 0.1 |
| ae_cnn | linear | 27.39 ± 2.39 | 0.955 ± 0.018 | 0.0099 ± 0.0036 | 0.61 ± 0.12 | 0.0070 ± 0.0031 | 5.4 ± 3.7 |
| ae_cnn | polar | 27.32 ± 2.34 | 0.955 ± 0.018 | 0.0101 ± 0.0034 | 0.61 ± 0.12 | 0.0070 ± 0.0031 | 7.6 ± 5.2 |
| ae_circ | linear | 25.16 ± 1.94 | 0.937 ± 0.018 | 0.0136 ± 0.0037 | 0.53 ± 0.14 | 0.0093 ± 0.0035 | 5.0 ± 0.8 |
| ae_circ | polar | 24.96 ± 1.97 | 0.935 ± 0.020 | 0.0143 ± 0.0040 | 0.56 ± 0.15 | 0.0093 ± 0.0035 | 6.0 ± 0.9 |
| spectral_cnn | linear | 27.58 ± 1.93 | 0.955 ± 0.021 | 0.0095 ± 0.0032 | 0.72 ± 0.13 | 0.0054 ± 0.0010 | 4.7 ± 1.7 |
| spectral_cnn | polar | 27.38 ± 2.04 | 0.954 ± 0.022 | 0.0099 ± 0.0035 | 0.73 ± 0.12 | 0.0054 ± 0.0010 | 6.1 ± 2.2 |
| spectral_rank | linear | 26.48 ± 2.36 | 0.944 ± 0.024 | 0.0121 ± 0.0045 | 0.72 ± 0.08 | 0.0043 ± 0.0007 | 4.0 ± 1.1 |
| spectral_rank | polar | 26.38 ± 2.35 | 0.943 ± 0.025 | 0.0124 ± 0.0044 | 0.77 ± 0.07 | 0.0043 ± 0.0007 | 6.1 ± 1.8 |
| oracle_cnn | linear | 29.28 ± 1.77 | 0.969 ± 0.012 | 0.0070 ± 0.0016 | 0.73 ± 0.13 | 0.0043 ± 0.0003 | 1.6 ± 0.2 |
| oracle_cnn | polar | 29.35 ± 1.83 | 0.970 ± 0.012 | 0.0069 ± 0.0015 | 0.74 ± 0.14 | 0.0043 ± 0.0003 | 1.6 ± 0.2 |

| Method | Pose error (°) ↓ | Angle error mean / max (°) ↓ | Order acc. ↑ | Spacing CV ↓ | Winding |
|---|---|---|---|---|---|
| nearest | 6.7 ± 0.0 | - / - | - | - | - |
| ae_cnn | 1.6 ± 1.0 | 37.6 ± 29.2 / 96 ± 68 | 0.66 ± 0.25 | 0.75 ± 0.14 | +0.60 ± +1.36 |
| ae_circ | 26.3 ± 10.7 | 50.4 ± 14.9 / 148 ± 18 | 0.61 ± 0.16 | 0.98 ± 0.18 | +0.20 ± +1.17 |
| spectral_cnn | 20.3 ± 11.9 | 40.5 ± 23.7 / 110 ± 62 | 0.58 ± 0.16 | 0.81 ± 0.22 | -1.20 ± +0.40 |
| spectral_rank | 20.3 ± 11.9 | 40.4 ± 27.5 / 122 ± 59 | 0.58 ± 0.16 | 0.69 ± 0.16 | -1.20 ± +0.40 |
| oracle_cnn | - | 0.0 ± 0.0 / 0 ± 0 | 1.00 ± 0.00 | 0.00 ± 0.00 | +1.00 ± +0.00 |

| Comparison (PSNR) | Δ dB | 95% CI (objects bootstrap) | Views won |
|---|---|---|---|
| spectral_cnn − ae_cnn | +0.06 | [-1.54, +1.95] | 47% |
| spectral_rank − spectral_cnn | -1.00 | [-1.52, -0.50] | 50% |
| oracle_cnn − spectral_rank | +2.97 | [+2.01, +3.92] | 79% |
| optical_flow − spectral_rank | +6.96 | [+6.17, +7.70] | 98% |
| optical_flow − oracle_cnn | +3.99 | [+2.65, +5.50] | 97% |

### Gap 30° between training views (60 held-out views per object)

| Method | Interp. | PSNR (dB) ↑ | SSIM ↑ | L1 ↓ | Sharpness (→1) | Train L1 | Jump ratio ↓ |
|---|---|---|---|---|---|---|---|
| nearest | nearest | 26.32 ± 1.84 | 0.950 ± 0.020 | 0.0102 ± 0.0033 | 1.01 ± 0.01 | 0.0000 ± 0.0000 | 36.4 ± 1.2 |
| pixel_lerp | linear | 27.89 ± 2.03 | 0.951 ± 0.020 | 0.0091 ± 0.0030 | 0.71 ± 0.03 | 0.0000 ± 0.0000 | 1.2 ± 0.0 |
| optical_flow | warp | 29.84 ± 2.18 | 0.967 ± 0.015 | 0.0068 ± 0.0022 | 0.71 ± 0.05 | 0.0000 ± 0.0000 | 1.6 ± 0.2 |
| ae_cnn | linear | 25.69 ± 2.19 | 0.939 ± 0.021 | 0.0125 ± 0.0043 | 0.64 ± 0.15 | 0.0065 ± 0.0036 | 5.7 ± 3.4 |
| ae_cnn | polar | 25.47 ± 2.02 | 0.939 ± 0.021 | 0.0129 ± 0.0041 | 0.62 ± 0.15 | 0.0065 ± 0.0036 | 6.7 ± 5.1 |
| ae_circ | linear | 24.05 ± 1.45 | 0.924 ± 0.024 | 0.0160 ± 0.0043 | 0.56 ± 0.13 | 0.0078 ± 0.0035 | 3.7 ± 0.9 |
| ae_circ | polar | 23.61 ± 1.53 | 0.920 ± 0.027 | 0.0173 ± 0.0050 | 0.59 ± 0.14 | 0.0078 ± 0.0035 | 4.2 ± 1.1 |
| spectral_cnn | linear | 26.37 ± 2.30 | 0.944 ± 0.027 | 0.0115 ± 0.0045 | 0.78 ± 0.05 | 0.0037 ± 0.0008 | 3.4 ± 1.0 |
| spectral_cnn | polar | 26.18 ± 2.49 | 0.941 ± 0.028 | 0.0120 ± 0.0049 | 0.81 ± 0.04 | 0.0037 ± 0.0008 | 4.2 ± 1.5 |
| spectral_rank | linear | 25.55 ± 2.08 | 0.939 ± 0.026 | 0.0131 ± 0.0046 | 0.69 ± 0.11 | 0.0036 ± 0.0005 | 2.9 ± 0.6 |
| spectral_rank | polar | 25.37 ± 2.20 | 0.935 ± 0.028 | 0.0135 ± 0.0048 | 0.76 ± 0.12 | 0.0036 ± 0.0005 | 3.7 ± 0.5 |
| oracle_cnn | linear | 27.92 ± 2.04 | 0.959 ± 0.017 | 0.0085 ± 0.0027 | 0.80 ± 0.05 | 0.0030 ± 0.0002 | 1.6 ± 0.2 |
| oracle_cnn | polar | 27.95 ± 2.04 | 0.959 ± 0.017 | 0.0085 ± 0.0027 | 0.82 ± 0.06 | 0.0030 ± 0.0002 | 1.6 ± 0.2 |

| Method | Pose error (°) ↓ | Angle error mean / max (°) ↓ | Order acc. ↑ | Spacing CV ↓ | Winding |
|---|---|---|---|---|---|
| nearest | 9.5 ± 1.0 | - / - | - | - | - |
| ae_cnn | 12.4 ± 12.1 | 46.5 ± 17.0 / 114 ± 49 | 0.55 ± 0.15 | 0.71 ± 0.09 | +0.40 ± +0.80 |
| ae_circ | 42.8 ± 6.9 | 56.4 ± 12.6 / 161 ± 8 | 0.45 ± 0.08 | 0.63 ± 0.14 | +0.60 ± +0.80 |
| spectral_cnn | 39.6 ± 19.2 | 47.3 ± 22.1 / 118 ± 52 | 0.50 ± 0.22 | 0.59 ± 0.19 | +0.60 ± +1.36 |
| spectral_rank | 39.6 ± 19.2 | 41.4 ± 25.4 / 122 ± 54 | 0.50 ± 0.22 | 0.46 ± 0.14 | +0.60 ± +1.36 |
| oracle_cnn | - | 0.0 ± 0.0 / 0 ± 0 | 1.00 ± 0.00 | 0.00 ± 0.00 | +1.00 ± +0.00 |

| Comparison (PSNR) | Δ dB | 95% CI (objects bootstrap) | Views won |
|---|---|---|---|
| spectral_cnn − ae_cnn | +0.71 | [-0.83, +2.37] | 65% |
| spectral_rank − spectral_cnn | -0.81 | [-2.09, +0.08] | 37% |
| oracle_cnn − spectral_rank | +2.57 | [+1.88, +3.22] | 86% |
| optical_flow − spectral_rank | +4.47 | [+3.87, +5.15] | 97% |
| optical_flow − oracle_cnn | +1.90 | [+1.12, +2.59] | 91% |

### Spectral graph quality per object

| Gap | obj 1 | obj 2 | obj 3 | obj 4 | obj 5 |
|---|---|---|---|---|---|
| 15° | 75% ring, wind +1, max err 83° | 69% ring, wind -1, max err 144° | 57% ring, wind -2, max err 177° | 92% ring, wind +1, max err 14° | 90% ring, wind -1, max err 19° |
| 20° | 60% ring, wind -1, max err 135° | 65% ring, wind -1, max err 163° | 50% ring, wind -2, max err 178° | 79% ring, wind -1, max err 32° | 77% ring, wind -1, max err 39° |
| 30° | 55% ring, wind +1, max err 125° | 54% ring, wind +2, max err 171° | 47% ring, wind +2, max err 172° | 66% ring, wind -1, max err 37° | 68% ring, wind -1, max err 83° |

Latent methods are summarised with polar interpolation (both modes are in metrics.csv).
nearest, pixel_lerp and optical_flow run once per object. ae_circ has radius CV = 0 by construction.
oracle_cnn is given the true angle, so it is an upper bound rather than a competitor.
