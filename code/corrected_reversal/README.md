# Joint reverse generation and held-out validation
This experiment reproduces Section 6's reversal audit on one registered head with 1,000 particles and 9,600 faces. The recorded paper movies used the earlier solver. This directory contains the corrected solver, registered inputs, fitted parameters, results, and the plot. A 24-state bank supplies the default empirical terminal prior. Independent sphere starts remain available for a different test.

Use Python with NumPy and SciPy, and a C++17 compiler. Plotting requires pandas and Matplotlib. Full-scan scoring additionally requires VTK. Run commands from the unzipped directory. A single BLAS thread keeps resource use low.

    export OPENBLAS_NUM_THREADS=1
    python3 solver/generate.py --prior empirical --seed 9071 --output head.npz
    python3 solver/generate.py --prior sphere --seed 9071 --output sphere_start.npz

State index zero in these output files is the start of generation. Fields X, u, e store Cartesian vertices, unit material particle directions, and restricted diagonal bits. Meshes and preparation data are in solver/target.npz and solver/fit.npz. The pickle is a trusted local model tied to this subject. Code compiles its own native geometry checker. Each run draws new reverse noise. Empirical initialization samples one complete terminal tuple with replacement rather than replaying the preceding trajectory.

The included forward data allow retraining without rerunning the C++ forward simulator. To regenerate from scratch, first execute python3 solver/forward.py followed by the integer seed arguments 2000 through 2031 (in Bash: python3 solver/forward.py {2000..2031}). Then:

    python3 solver/experiment.py
    python3 solver/terminal_bank.py
    python3 validate.py solver corrected.csv
    python3 plot.py
    python3 score_endpoints.py

Training uses 2000–2023 only. The eight matched endpoints are from 2024–2031 and are used only in validation. The fresh sphere trials and empirical draws test other initializations. Validation saves matched and empirical trajectories for full-surface scoring. The original.csv file is a pre-correction control using the original registered-head implementation. Surface measurement units are the reference radius. Statistics refer to one subject and one charge fit.

Geometry adapted from Lee Perry-Smith / Infinite-Realities, CC BY 3.0, https://creativecommons.org/licenses/by/3.0/ . Original scan distributed at https://threejs.org/examples/models/gltf/LeePerrySmith/LeePerrySmith.glb . The cropped and capped geometry is included for full-surface evaluation.

Run python3 diversity.py to repeat the charge permutation and zero-charge interventions and pairwise diversity measurements. Run python3 six_heads.py to regenerate the six common-terminal-state examples and their signed displacement maps. Rendering uses Pillow, Matplotlib and a C++ compiler. Six_heads_endpoints.npz includes all six simulated embeddings and their connectivity.
