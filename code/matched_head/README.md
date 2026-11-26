# Matched-resolution forward head retrieval
This experiment uses the registered radial target of the Section 7 9,600-face benchmark and its first two random sphere starts. The Section 6 linear-geodesic charge matrix transfers by the same 1,000 particle labels. Both forward arms store the registered target radii. The corrected arm also stores the radial components of the prepared configuration's physical vertex loads. No displacement is constrained to be radial. Link changes use the reverse benchmark's reference quadrilaterals and physical Metropolis test. Score units are reference-sphere radii. The reverse endpoint is drawn from the archived 16-stage Section 7 sampler and remains visible as a labeled endpoint after stage 16. Only the forward trajectories are extended through 48 updates.

Requires Python 3, NumPy, SciPy, pandas, Pillow, Matplotlib, ffmpeg and a C++17 compiler. From this directory:

    OPENBLAS_NUM_THREADS=1 python run.py 2024 0
    OPENBLAS_NUM_THREADS=1 python run.py 2024 1
    OPENBLAS_NUM_THREADS=1 python run.py 2025 0
    OPENBLAS_NUM_THREADS=1 python run.py 2025 1
    OPENBLAS_NUM_THREADS=1 python analyze.py

The second argument is zero for the spring alone and one for the compensated guide. Runs overwrite the corresponding run NPZ. The scoring script can be run directly with the supplied state histories. The radius error uses 14,000 registered directions and their measured outermost scan radii. A held reference pose assigns one radial feature to each vertex. Unlabeled transport penalties in the original Section 6 experiment have different information content. The comparison is specific to one head. The target and derived images use Lee Perry-Smith / Infinite-Realities head geometry, CC BY 3.0.
