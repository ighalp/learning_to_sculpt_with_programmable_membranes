# Learning to Sculpt with Hebbian Diffusion on Membranes

Code, figures and movies for the manuscript *Learning to Sculpt with Hebbian
Diffusion on Membranes* (I. Halperin). The LaTeX source of the manuscript is
kept separately.

## Layout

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
- `code/refined/` — regional radial errors on the 5,120- and 9,600-face meshes
  (`fine/`, `high400/`, `high1000/regions.csv`, the source of the joint-reversal
  rows of Table 3), mechanical release scores and the scan multi-intersection
  counts.
- `figures/` — the figures included in the manuscript.
- `movies/` — `Head_retrieval_matched_time.mp4` (matched forward Langevin and
  learned reverse retrieval on the 9,600-face mesh, Fig. 1) and the earlier
  head retrieval movies.

## Status

The training and sampling code of the joint reverse sampler (logistic link
and von Mises-Fisher particle transitions, Sec. 4) is not yet in this
repository and will be added. Only its archived endpoints are included.

## License of the scan

Head scan "Infinite" by Lee Perry-Smith / Infinite-Realities, CC BY 3.0
(https://creativecommons.org/licenses/by/3.0/), used with modifications.
