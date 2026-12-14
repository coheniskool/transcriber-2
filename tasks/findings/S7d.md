# S7d: learned difficulty reducer, fit and verdict (AC-S10)

Locked comparison run once: nightq job 1214-4b26, 2026-12-14 05:35-05:44, exit 0. No retuning, no rule change. Outputs: `F:\transcriber-2\out\s7d\locked\`; dev: `F:\transcriber-2\style\reducer\v1\`.

## Verdict

| part | hard | medium | easy |
|---|---|---|---|
| drums | strum | strum | strum |
| guitar | strum | strum | strum |
| bass | learned | strum | learned |
| keys | strum | strum | learned |

Learned wins 3 of 12 cells: bass Hard, bass Easy, keys Easy. STRUM stays in the other 9. **T20d cell: bass easy** (largest learned gain that passed).
`engine/t2/style/reducer_default.json` is the locked run's table, copied unchanged.

Why the 9 cells stayed STRUM: every one has learned above STRUM in F1 with the interval above 0, and at least one of the three ranges fails.

### Failing bands

Paired (reduced - human) in-band difference; a range passes when the interval's lower bound is -0.10 or more.

| cell | range | learned in band | human in band | difference [95 %] |
|---|---|---|---|---|
| bass medium | chord_rate | 0.881 | 0.940 | -0.060 [-0.119, -0.007] |
| drums easy | density | 0.619 | 0.797 | -0.178 [-0.280, -0.076] |
| drums easy | chord_rate | 0.339 | 0.703 | -0.364 [-0.466, -0.263] |
| drums easy | hand_movement | 0.305 | 0.712 | -0.407 [-0.517, -0.297] |
| drums hard | hand_movement | 0.746 | 0.797 | -0.051 [-0.102, -0.008] |
| drums medium | hand_movement | 0.669 | 0.754 | -0.085 [-0.153, -0.017] |
| guitar easy | chord_rate | 0.826 | 0.970 | -0.144 [-0.212, -0.076] |
| guitar hard | density | 0.727 | 0.765 | -0.038 [-0.114, 0.038] |
| guitar medium | density | 0.652 | 0.788 | -0.136 [-0.227, -0.053] |
| keys hard | density | 0.647 | 0.706 | -0.059 [-0.176, 0.000] |
| keys hard | chord_rate | 0.706 | 0.706 | +0.000 [-0.176, 0.176] |
| keys hard | hand_movement | 0.529 | 0.529 | +0.000 [-0.176, 0.176] |
| keys medium | density | 0.765 | 0.647 | +0.118 [-0.118, 0.353] |
| keys medium | chord_rate | 0.706 | 0.647 | +0.059 [-0.118, 0.235] |

Keys Hard and Medium fail on interval width (17 songs): no range's mean difference is below -0.06.

## Locked table (decides)

| part | step | kind | n | learned | strum | identity | learned-strum | bands l-h | verdict |
|---|---|---|---|---|---|---|---|---|---|
| bass | easy | direct | 134 | 0.599 [0.572, 0.627] | 0.164 [0.146, 0.183] | 0.188 [0.167, 0.209] | 0.435 [0.406, 0.464] | +0.08/+0.00/+0.11 | learned |
| bass | easy | hop | 134 | 0.691 [0.666, 0.715] | 0.233 [0.212, 0.254] | 0.395 [0.362, 0.427] | 0.458 [0.431, 0.485] | +0.07/+0.00/+0.13 | - |
| bass | hard | direct | 134 | 0.883 [0.860, 0.902] | 0.779 [0.758, 0.798] | 0.846 [0.822, 0.868] | 0.104 [0.094, 0.114] | +0.03/-0.04/+0.01 | learned |
| bass | hard | hop | 134 | 0.883 [0.860, 0.902] | 0.779 [0.758, 0.798] | 0.846 [0.822, 0.868] | 0.104 [0.094, 0.114] | +0.03/-0.04/+0.01 | - |
| bass | medium | direct | 134 | 0.613 [0.583, 0.644] | 0.353 [0.326, 0.380] | 0.393 [0.363, 0.424] | 0.260 [0.224, 0.296] | -0.01/-0.06/-0.04 | strum |
| bass | medium | hop | 134 | 0.653 [0.621, 0.683] | 0.386 [0.355, 0.418] | 0.446 [0.411, 0.482] | 0.267 [0.234, 0.300] | +0.01/-0.01/-0.04 | - |
| drums | easy | direct | 118 | 0.747 [0.727, 0.765] | 0.372 [0.348, 0.394] | 0.563 [0.544, 0.580] | 0.375 [0.346, 0.404] | -0.18/-0.36/-0.41 | strum |
| drums | easy | hop | 118 | 0.813 [0.795, 0.830] | 0.549 [0.533, 0.565] | 0.794 [0.780, 0.806] | 0.265 [0.242, 0.287] | -0.09/-0.34/-0.30 | - |
| drums | hard | direct | 118 | 0.923 [0.910, 0.936] | 0.879 [0.861, 0.895] | 0.878 [0.860, 0.893] | 0.045 [0.036, 0.054] | +0.00/-0.01/-0.05 | strum |
| drums | hard | hop | 118 | 0.923 [0.910, 0.936] | 0.879 [0.861, 0.895] | 0.878 [0.860, 0.893] | 0.045 [0.036, 0.054] | +0.00/-0.01/-0.05 | - |
| drums | medium | direct | 118 | 0.894 [0.879, 0.908] | 0.687 [0.670, 0.704] | 0.734 [0.714, 0.754] | 0.206 [0.192, 0.221] | +0.01/+0.01/-0.08 | strum |
| drums | medium | hop | 118 | 0.921 [0.908, 0.932] | 0.786 [0.774, 0.798] | 0.840 [0.828, 0.853] | 0.134 [0.121, 0.147] | -0.01/-0.01/-0.04 | - |
| guitar | easy | direct | 132 | 0.476 [0.453, 0.498] | 0.198 [0.181, 0.214] | 0.179 [0.166, 0.193] | 0.278 [0.254, 0.302] | +0.02/-0.14/+0.04 | strum |
| guitar | easy | hop | 132 | 0.616 [0.589, 0.643] | 0.232 [0.215, 0.250] | 0.362 [0.341, 0.382] | 0.384 [0.360, 0.408] | +0.02/-0.01/-0.02 | - |
| guitar | hard | direct | 132 | 0.834 [0.816, 0.852] | 0.717 [0.700, 0.734] | 0.786 [0.768, 0.804] | 0.117 [0.107, 0.127] | -0.04/+0.02/-0.02 | strum |
| guitar | hard | hop | 132 | 0.834 [0.816, 0.852] | 0.717 [0.700, 0.734] | 0.786 [0.768, 0.804] | 0.117 [0.107, 0.127] | -0.04/+0.02/-0.02 | - |
| guitar | medium | direct | 132 | 0.600 [0.582, 0.619] | 0.326 [0.309, 0.344] | 0.381 [0.362, 0.401] | 0.274 [0.253, 0.295] | -0.14/+0.08/-0.02 | strum |
| guitar | medium | hop | 132 | 0.651 [0.633, 0.670] | 0.365 [0.348, 0.384] | 0.452 [0.430, 0.474] | 0.286 [0.264, 0.308] | -0.08/+0.07/+0.06 | - |
| keys | easy | direct | 17 | 0.444 [0.342, 0.553] | 0.253 [0.175, 0.340] | 0.349 [0.274, 0.421] | 0.191 [0.131, 0.257] | +0.35/+0.00/+0.24 | learned |
| keys | easy | hop | 17 | 0.573 [0.459, 0.684] | 0.300 [0.217, 0.390] | 0.581 [0.482, 0.671] | 0.272 [0.188, 0.357] | +0.35/+0.00/+0.18 | - |
| keys | hard | direct | 17 | 0.882 [0.860, 0.903] | 0.817 [0.785, 0.846] | 0.870 [0.836, 0.900] | 0.065 [0.045, 0.084] | -0.06/+0.00/+0.00 | strum |
| keys | hard | hop | 17 | 0.882 [0.860, 0.903] | 0.817 [0.785, 0.846] | 0.870 [0.836, 0.900] | 0.065 [0.045, 0.084] | -0.06/+0.00/+0.00 | - |
| keys | medium | direct | 17 | 0.714 [0.616, 0.801] | 0.363 [0.265, 0.463] | 0.632 [0.554, 0.695] | 0.352 [0.283, 0.426] | +0.12/+0.06/+0.12 | strum |
| keys | medium | hop | 17 | 0.752 [0.661, 0.833] | 0.377 [0.280, 0.474] | 0.735 [0.651, 0.802] | 0.375 [0.302, 0.458] | +0.12/+0.06/+0.24 | - |

`bands l-h` is learned minus human in-band rate for density/chord rate/hand movement. n is songs per cell.

### Band pass rates, locked direct (learned rate / human rate)

| cell | density | chord rate | hand movement | all pass | songs below the 90 % cap |
|---|---|---|---|---|---|
| bass easy | 0.851 / 0.769 | 1.000 / 1.000 | 0.813 / 0.701 | yes | 0 |
| bass hard | 0.776 / 0.746 | 0.888 / 0.933 | 0.851 / 0.836 | yes | 0 |
| bass medium | 0.791 / 0.799 | 0.881 / 0.940 | 0.731 / 0.769 | no | 0 |
| drums easy | 0.619 / 0.797 | 0.339 / 0.703 | 0.305 / 0.712 | no | 0 |
| drums hard | 0.822 / 0.822 | 0.729 / 0.737 | 0.746 / 0.797 | no | 0 |
| drums medium | 0.805 / 0.797 | 0.686 / 0.678 | 0.669 / 0.754 | no | 0 |
| guitar easy | 0.811 / 0.788 | 0.826 / 0.970 | 0.841 / 0.803 | no | 0 |
| guitar hard | 0.727 / 0.765 | 0.841 / 0.818 | 0.720 / 0.735 | no | 1 |
| guitar medium | 0.652 / 0.788 | 0.856 / 0.773 | 0.705 / 0.720 | no | 0 |
| keys easy | 0.941 / 0.588 | 1.000 / 1.000 | 0.706 / 0.471 | yes | 0 |
| keys hard | 0.647 / 0.706 | 0.706 / 0.706 | 0.529 / 0.529 | no | 0 |
| keys medium | 0.765 / 0.647 | 0.706 / 0.647 | 0.647 / 0.529 | no | 0 |

## Dev table (tuned on; no verdict)

| part | step | kind | n | learned | strum | identity | learned-strum | bands l-h | verdict |
|---|---|---|---|---|---|---|---|---|---|
| bass | easy | direct | 49 | 0.587 [0.533, 0.639] | 0.155 [0.124, 0.186] | 0.171 [0.138, 0.205] | 0.433 [0.380, 0.484] | +0.04/+0.00/+0.00 | strum |
| bass | easy | hop | 49 | 0.677 [0.626, 0.728] | 0.223 [0.189, 0.257] | 0.397 [0.337, 0.458] | 0.454 [0.406, 0.500] | +0.00/+0.00/+0.02 | - |
| bass | hard | direct | 49 | 0.886 [0.850, 0.915] | 0.759 [0.728, 0.786] | 0.816 [0.780, 0.848] | 0.127 [0.111, 0.143] | -0.02/+0.04/-0.06 | strum |
| bass | hard | hop | 49 | 0.886 [0.850, 0.915] | 0.759 [0.728, 0.786] | 0.816 [0.780, 0.848] | 0.127 [0.111, 0.143] | -0.02/+0.04/-0.06 | - |
| bass | medium | direct | 49 | 0.648 [0.592, 0.701] | 0.351 [0.300, 0.402] | 0.383 [0.327, 0.440] | 0.298 [0.244, 0.351] | -0.02/+0.02/-0.02 | strum |
| bass | medium | hop | 49 | 0.686 [0.628, 0.740] | 0.406 [0.350, 0.462] | 0.468 [0.405, 0.531] | 0.280 [0.221, 0.339] | -0.02/+0.00/-0.02 | - |
| drums | easy | direct | 49 | 0.753 [0.721, 0.780] | 0.340 [0.301, 0.378] | 0.555 [0.523, 0.584] | 0.412 [0.373, 0.455] | -0.18/-0.59/-0.49 | strum |
| drums | easy | hop | 49 | 0.835 [0.814, 0.856] | 0.542 [0.514, 0.570] | 0.805 [0.791, 0.820] | 0.293 [0.255, 0.334] | -0.06/-0.51/-0.31 | - |
| drums | hard | direct | 49 | 0.911 [0.878, 0.936] | 0.857 [0.819, 0.888] | 0.855 [0.817, 0.885] | 0.054 [0.041, 0.068] | +0.08/+0.04/-0.06 | strum |
| drums | hard | hop | 49 | 0.911 [0.878, 0.936] | 0.857 [0.819, 0.888] | 0.855 [0.817, 0.885] | 0.054 [0.041, 0.068] | +0.08/+0.04/-0.06 | - |
| drums | medium | direct | 49 | 0.888 [0.855, 0.916] | 0.655 [0.621, 0.685] | 0.708 [0.670, 0.743] | 0.233 [0.209, 0.258] | -0.08/-0.06/-0.08 | strum |
| drums | medium | hop | 49 | 0.930 [0.914, 0.944] | 0.765 [0.749, 0.781] | 0.833 [0.813, 0.852] | 0.165 [0.149, 0.181] | -0.02/-0.02/-0.04 | - |
| guitar | easy | direct | 45 | 0.490 [0.446, 0.531] | 0.166 [0.139, 0.194] | 0.166 [0.142, 0.191] | 0.324 [0.289, 0.357] | +0.09/+0.00/+0.11 | learned |
| guitar | easy | hop | 45 | 0.611 [0.564, 0.654] | 0.220 [0.192, 0.249] | 0.365 [0.329, 0.401] | 0.391 [0.348, 0.432] | +0.00/+0.00/+0.16 | - |
| guitar | hard | direct | 45 | 0.864 [0.840, 0.886] | 0.747 [0.715, 0.775] | 0.813 [0.777, 0.844] | 0.117 [0.097, 0.138] | +0.02/+0.02/-0.11 | strum |
| guitar | hard | hop | 45 | 0.864 [0.840, 0.886] | 0.747 [0.715, 0.775] | 0.813 [0.777, 0.844] | 0.117 [0.097, 0.138] | +0.02/+0.02/-0.11 | - |
| guitar | medium | direct | 45 | 0.620 [0.581, 0.660] | 0.311 [0.283, 0.338] | 0.374 [0.339, 0.409] | 0.309 [0.273, 0.345] | -0.02/+0.16/+0.07 | strum |
| guitar | medium | hop | 45 | 0.641 [0.600, 0.682] | 0.343 [0.310, 0.376] | 0.435 [0.390, 0.479] | 0.298 [0.263, 0.334] | +0.02/+0.18/+0.11 | - |
| keys | easy | direct | 17 | 0.401 [0.328, 0.478] | 0.197 [0.134, 0.268] | 0.350 [0.297, 0.407] | 0.203 [0.112, 0.300] | +0.00/+0.06/-0.12 | strum |
| keys | easy | hop | 17 | 0.588 [0.500, 0.681] | 0.243 [0.172, 0.320] | 0.588 [0.522, 0.661] | 0.345 [0.228, 0.458] | +0.00/+0.06/-0.06 | - |
| keys | hard | direct | 17 | 0.836 [0.791, 0.877] | 0.798 [0.756, 0.837] | 0.853 [0.806, 0.896] | 0.038 [0.013, 0.062] | +0.00/-0.06/-0.12 | strum |
| keys | hard | hop | 17 | 0.836 [0.791, 0.877] | 0.798 [0.756, 0.837] | 0.853 [0.806, 0.896] | 0.038 [0.013, 0.062] | +0.00/-0.06/-0.12 | - |
| keys | medium | direct | 17 | 0.657 [0.582, 0.726] | 0.352 [0.290, 0.414] | 0.618 [0.549, 0.680] | 0.305 [0.235, 0.368] | +0.00/-0.06/+0.06 | strum |
| keys | medium | hop | 17 | 0.723 [0.642, 0.797] | 0.394 [0.340, 0.446] | 0.733 [0.650, 0.801] | 0.329 [0.253, 0.395] | +0.00/+0.12/+0.12 | - |

Dev marked guitar Easy as the only `learned` cell; locked gives guitar Easy to STRUM (chord rate) and three other cells to learned. Dev cells are small, so the range checks move a lot between sets.

## Dev choices

| cell | tau | autoregressive shapes | band guard | dev mean F1 | songs |
|---|---|---|---|---|---|
| drums-hard | 0.55 | False | False | 0.911 | 49 |
| drums-medium | 0.45 | False | False | 0.888 | 49 |
| drums-easy | 0.35 | False | False | 0.753 | 49 |
| guitar-hard | 0.45 | True | False | 0.864 | 45 |
| guitar-medium | 0.4 | False | False | 0.620 | 45 |
| guitar-easy | 0.7 | False | False | 0.490 | 45 |
| bass-hard | 0.6 | False | False | 0.886 | 49 |
| bass-medium | 0.45 | True | False | 0.648 | 49 |
| bass-easy | 0.7 | False | False | 0.587 | 49 |
| keys-hard | 0.3 | False | False | 0.836 | 17 |
| keys-medium | 0.65 | False | False | 0.657 | 17 |
| keys-easy | 0.3 | False | True | 0.401 | 17 |

One tuning round. Models subsampled: 0 of 30. Tempo bins merged: none.

## Data

Train gate (gate-v3), part rows by status:

| part | screened | verified | rejected | untestable | not gated |
|---|---|---|---|---|---|
| keys | 434 | 0 | 118 | 189 | 12 |
| drums | 2293 | 8 | 408 | 125 | 45 |
| guitar | 2155 | 0 | 487 | 193 | 142 |
| bass | 2352 | 0 | 329 | 148 | 26 |
| vocals | 2699 | 0 | 0 | 0 | 0 |
| rhythm | 1 | 0 | 0 | 8 | 3 |

`scan_errors_other` summed over train: 225604.

Training filter:

| part | train songs | step | pairs | dropped: lower not in upper | dropped: kept share | units |
|---|---|---|---|---|---|---|
| drums | 999 | hard | 999 | 1 | 0 | 1520362 |
| drums | 999 | medium | 999 | 0 | 0 | 1229376 |
| drums | 999 | easy | 999 | 14 | 2 | 901193 |
| guitar | 1003 | hard | 1003 | 1 | 0 | 813704 |
| guitar | 1003 | medium | 1003 | 7 | 0 | 588057 |
| guitar | 1003 | easy | 1003 | 19 | 0 | 376449 |
| bass | 1123 | hard | 1124 | 4 | 0 | 820565 |
| bass | 1123 | medium | 1124 | 5 | 1 | 649241 |
| bass | 1123 | easy | 1124 | 16 | 1 | 428887 |
| keys | 202 | hard | 202 | 0 | 0 | 101513 |
| keys | 202 | medium | 202 | 1 | 0 | 79244 |
| keys | 202 | easy | 202 | 1 | 0 | 55042 |

## Hop rows and decomposition

Hop rows (one step from the human source) are in both tables above. Chain loss is hop minus direct F1 (learned):

| cell | locked | dev |
|---|---|---|
| bass easy | +0.091 | +0.090 |
| bass hard | +0.000 | +0.000 |
| bass medium | +0.039 | +0.038 |
| drums easy | +0.067 | +0.083 |
| drums hard | +0.000 | +0.000 |
| drums medium | +0.027 | +0.042 |
| guitar easy | +0.141 | +0.121 |
| guitar hard | +0.000 | +0.000 |
| guitar medium | +0.051 | +0.021 |
| keys easy | +0.129 | +0.187 |
| keys hard | +0.000 | +0.000 |
| keys medium | +0.038 | +0.066 |

S7a section 6.4 decomposition, dev hop rows, mean F1 (oracle-selection: human keep/drop with model lanes; oracle-shapes: model keep/drop with human lanes; drums have no lane model):

| cell | learned | oracle-selection | oracle-shapes |
|---|---|---|---|
| bass easy | 0.677 | 0.736 | 0.919 |
| bass hard | 0.886 | 0.944 | 0.937 |
| bass medium | 0.686 | 0.721 | 0.939 |
| drums easy | 0.835 | 0.991 | - |
| drums hard | 0.911 | 0.973 | - |
| drums medium | 0.930 | 0.991 | - |
| guitar easy | 0.611 | 0.695 | 0.863 |
| guitar hard | 0.864 | 0.930 | 0.924 |
| guitar medium | 0.641 | 0.701 | 0.912 |
| keys easy | 0.588 | 0.668 | 0.864 |
| keys hard | 0.836 | 0.900 | 0.926 |
| keys medium | 0.723 | 0.808 | 0.901 |

## Diagnostics, locked direct (reported, deciding nothing)

| cell | learned - identity [95 %] | onset F1 25 ms | chord agreement | direction (chance) | tom/cymbal | HOPO share / human | unseen trigrams / human |
|---|---|---|---|---|---|---|---|
| bass easy | +0.411 [0.380, 0.443] | 0.876 | 1.000 | 0.828 (0.414) | - | 0.000 / 0.000 | 0.000 / 0.000 |
| bass hard | +0.036 [0.025, 0.048] | 0.933 | 0.995 | 0.986 (0.465) | - | 0.027 / 0.037 | 0.004 / 0.002 |
| bass medium | +0.220 [0.183, 0.257] | 0.906 | 0.991 | 0.930 (0.438) | - | 0.000 / 0.001 | 0.001 / 0.002 |
| drums easy | +0.184 [0.166, 0.201] | 0.809 | - | - (-) | 0.997 | - / - | 0.057 / 0.000 |
| drums hard | +0.046 [0.038, 0.054] | 0.938 | - | - (-) | 0.994 | - / - | 0.008 / 0.005 |
| drums medium | +0.160 [0.144, 0.175] | 0.913 | - | - (-) | 0.989 | - / - | 0.018 / 0.002 |
| guitar easy | +0.296 [0.274, 0.318] | 0.746 | 0.993 | 0.714 (0.371) | - | 0.000 / 0.001 | 0.000 / 0.000 |
| guitar hard | +0.048 [0.038, 0.057] | 0.908 | 0.968 | 0.959 (0.397) | - | 0.071 / 0.052 | 0.001 / 0.000 |
| guitar medium | +0.219 [0.198, 0.240] | 0.804 | 0.862 | 0.825 (0.382) | - | 0.000 / 0.005 | 0.000 / 0.001 |
| keys easy | +0.094 [0.023, 0.166] | 0.776 | 1.000 | 0.762 (0.408) | - | 0.000 / 0.000 | 0.000 / 0.000 |
| keys hard | +0.012 [-0.008, 0.035] | 0.907 | 0.950 | 0.955 (0.443) | - | 0.096 / 0.090 | 0.053 / 0.022 |
| keys medium | +0.082 [0.019, 0.143] | 0.835 | 0.879 | 0.896 (0.415) | - | 0.000 / 0.000 | 0.024 / 0.023 |

Learned direct charts outside at least one range: 592 (listed in `s7d-verdict.json`).

No locked song's artist has a training song, so the new-artist subgroup equals the whole set.


## Manifests and gate versions

- reducer-dev: sha256 `6d5d1f74de433f6f80283b1c7858a178615dda489db936cb962ab022effe53a9`
- reducer-locked: sha256 `596574c7af3cd98711963015bf17aa877f50732424afa1f2764134fa9952d977`
- train ids sha256 `b72c673d7a08273ea4bcfc0d04dca8ba5c7fff99f70cfe3c8c36b2d0050572fc`, thresholds sha256 `1d26412716d23e8c0307d69946e6ef23547f2f23258b78a33f7261ea6b91ffc3`
- gate: train gate-v3, frozen sets gate-v2; scikit-learn 1.9.1

## For T18 and T20

- `reduce_default` now needs the fitted models in `F:\transcriber-2\style\reducer\v1\` for bass and keys parts.
- Measured on human Expert charts only. Generated Expert input is a different distribution (S7a open point 4).
- STRUM stays the default in cells where copying Expert (identity) scores higher: bass medium, drums easy, drums medium, guitar hard, guitar medium, keys hard, keys medium (S7a line on AC-S10: said here for T18a).
- Keys has 17 locked songs, so keys Easy (won) and keys Hard and Medium are all underpowered. Keys Easy passes the one-sided range rule while its density in-band rate is well above the human rate.
- AC-S10 names EasyChartGenerator too: no such class exists in `vendor/strum`, so the comparison is with STRUM (S7a section 8).
