# Learning to Sculpt with Hebbian Diffusion on Membranes

Code, figures and movies for the manuscript *Learning to Sculpt with Hebbian
Diffusion on Membranes* (I. Halperin). The LaTeX source of the manuscript is
kept separately.

## Layout

- `code/human_scan/` — scan registration, physical charge fit, mechanical
  releases, reverse bridge, scoring and movie rendering for the Lee Perry-Smith
  head scan (C++17 engine plus Python drivers). See `code/human_scan/README.md`
  for the run order.
- `code/refined/` — regional radial errors on the 5,120- and 9,600-face meshes
  (`fine/`, `high400/`, `high1000/regions.csv`, the source of the joint-reversal
  rows of Table 3), mechanical release scores and the scan multi-intersection
  counts.
- `figures/` — the figures included in the manuscript.
- `movies/` — `Head_retrieval_matched_time.mp4` (matched forward Langevin and
  learned reverse retrieval on the 9,600-face mesh, Fig. 1) and the earlier
  head retrieval movies.

## Status

The code for the final 9,600-face experiments (distribution-guided forward
Langevin retrieval with the sliced particle penalty, and the joint reverse
sampler with logistic link and von Mises-Fisher particle transitions) is not
yet in this repository and will be added.

## License of the scan

Head scan "Infinite" by Lee Perry-Smith / Infinite-Realities, CC BY 3.0
(https://creativecommons.org/licenses/by/3.0/), used with modifications.
