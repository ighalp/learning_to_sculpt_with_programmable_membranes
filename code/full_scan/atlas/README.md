# Full-scan membrane retrieval
The study uses one scanned head, 1,000 frozen P=3 charges, 9,600 mobile faces and the squared chord pair law. Read scores.csv for per-start distances and layers.csv for directional multilayer recall. No intensive runs are required to see the recorded results.

Install Python 3, NumPy, SciPy, Matplotlib, VTK, Pillow, a C++17 compiler and ffmpeg. The following commands start in the top directory of the unzipped package. Use a single BLAS thread if other work is running.

    export OPENBLAS_NUM_THREADS=1
    python3 atlas/sections.py
    python3 atlas/film.py
    python3 atlas/full_score.py
    python3 atlas/layers.py

The recorded radial comparison and registered reverse states are provided. To retrain the joint sampler from the supplied registered mesh, guide and frozen charges, run sequentially:

    cd atlas/run
    python3 forward.py $(seq 2000 2023)
    python3 experiment.py
    cd ../..

To rebuild the registered target from the source scan, run the following first, from the top directory:

    mkdir -p atlas/joint
    python3 atlas/topology.py
    python3 atlas/chart.py
    python3 atlas/remesh.py
    python3 atlas/quality.py
    cp atlas/joint/target.npz atlas/run/target.npz
    python3 atlas/guide.py

The geometric controls can be rebuilt with atlas/meshcode.py and atlas/geometric.py after registration. They have no mobile particles. The prepared guide and reverse parameters are subject-specific. The reference chart is spherical but vertices evolve in three physical coordinates. Physical admissibility checks at sampled states include strict transverse intersections, rather than requiring the embedded mesh to be star-shaped. Restrictions on triangle quality and folds between adjacent faces remain. The alternative directly decimated physical-mesh pilot encountered the native unresolved-fold guard; no retrieval outcomes are reported for that pilot.

Scan: Infinite, Lee Perry-Smith / Infinite-Realities, CC BY 3.0. Source GLB https://threejs.org/examples/models/gltf/LeePerrySmith/LeePerrySmith.glb ; original attribution https://github.com/keijiro/InfiniteScan ; license https://creativecommons.org/licenses/by/3.0/ . Adaptations include clipping, neck closure, registration, simplification, and rendering.
