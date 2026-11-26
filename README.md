# Learning to Sculpt with Hebbian Diffusion on Membranes

Manuscript, code, figures and movies for *Learning to Sculpt with Hebbian
Diffusion on Membranes* (I. Halperin).

## Layout

- `paper/` — LaTeX source, compiled PDF and the figure files it includes
  (compile with pdfLaTeX, twice).
- `code/human_scan/` — scan registration, physical charge fit, mechanical
  releases, reverse bridge, scoring and movie rendering for the Lee Perry-Smith
  head scan (C++17 engine plus Python drivers). See `code/human_scan/README.md`
  for the run order.
- `code/matched_head/` — matched 9,600-face forward Langevin retrieval
  (Sec. 3, Fig. 1, Tables 4 and 5): C++ engine with the linear edge-graph
  geodesic pair law, sliced particle guide (`memory.inc`) and exact radial
  registered step; drivers `run.py` and `analyze.py`; target, fitted charges,
  80 flip sites, archived forward runs, the two archived reverse-sampler
  endpoints (`uniform_*.npz`) and `results.csv`. See its README for the run order.
- `code/head_restoration/` — joint reverse diffusion (Sec. 4.1-4.4, Tables 1, 3-5):
  mesh refinement (`adaptive.py`), 16-step corruption (`*/forward.py`), the
  logistic / Gaussian / von Mises-Fisher reverse sampler (`*/reverse_model.py`),
  benchmarks and logs for 5,120 faces (`fine/`) and 9,600 faces (`high400/`,
  `high1000/`, with the published checkpoint `high1000/model.pkl`), fresh-sphere
  sampling (`run_retrieval.py`), regional scoring and the `Joint_1000` movie and
  frames (`film_revision.py`). The checkpoint is a Python pickle.
- `code/full_scan/` — retrieval of overhangs on the measured surface (Sec. 4.5,
  Table 2, Figs. 3-4): chart construction and registration (`atlas/*.py`),
  corruption and reverse sampler (`atlas/run/`), scores, multilayer recall,
  cross-sections and the full-scan movie.
- `code/corrected_reversal/` — reversal checks of Sec. 4.6 on the
  patch-registered head (Figs. 6-7): corrected solver with common mobilities
  and clean-support projection (`solver/`), training-bank prior, validation
  (`validate.py`, `corrected.csv`, `original.csv`), surface scores, diversity
  and charge-permutation controls, and the six-draw figure (`six_heads.py`).
- `code/figure_table5/` — `Registered_head_movie_stages.png` (`hfig.py`), the
  synchronized movie cut (`hsync.py`) and the Table 5 timings (`hclock.py`,
  `hrclock.py`, `hclock.log`).
- `code/refined/` — regional radial errors on the 5,120- and 9,600-face meshes
  (`fine/`, `high400/`, `high1000/regions.csv`, the source of the joint-reversal
  rows of Table 3), mechanical release scores and the scan multi-intersection
  counts.
- `figures/` — the figures included in the manuscript.
- `movies/` — the two movies behind the manuscript figures:
  `Head_retrieval_matched_time.mp4` (matched forward Langevin and learned reverse
  retrieval on the 9,600-face mesh, Fig. 1) and `Joint_1000.mp4` (joint reverse
  retrieval with 1,000 particles, Fig. 4). `Matched_head_retrieval.mp4`, which
  `code/figure_table5/hfig.py` crops for Fig. 1, is not stored: regenerate it
  with `python analyze.py` in `code/figure_table5/matched9600/` and place it
  there before running `hfig.py`.

## Status

All code behind the manuscript's figures and tables is included.

## License of the scan

Head scan "Infinite" by Lee Perry-Smith / Infinite-Realities, CC BY 3.0
(https://creativecommons.org/licenses/by/3.0/), used with modifications.
