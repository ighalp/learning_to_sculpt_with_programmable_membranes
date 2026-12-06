# Lean verification of *Learning to Sculpt with Programmable Nematic Membranes*

Machine-checked proofs, in the [Lean 4](https://lean-lang.org) proof assistant with the
[Mathlib](https://github.com/leanprover-community/mathlib4) and
[Physlib](https://github.com/leanprover-community/physlib) libraries, of the exact mathematical
statements in the theory of the paper (`Shape_memory_closed_head_paper/`, Secs. 2 and 3.1 and
Appendix B). [VERIFICATION.md](VERIFICATION.md) lists what is verified, equation by equation,
and what is not.

## Running the proofs

1. Install Lean's version manager `elan` once (macOS / Linux):

   ```bash
   curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh
   ```

   Open a new terminal afterwards (or run `source ~/.elan/env`). The project pins its Lean
   version in `lean-toolchain` (v4.36.0); `elan` downloads it automatically.

2. From this directory, download the prebuilt Mathlib library and check the proofs. Lake also
   fetches Physlib and compiles the parts of it that the proofs use:

   ```bash
   cd lean
   lake exe cache get   # prebuilt Mathlib, a few GB; skipping it means compiling Mathlib for hours
   lake build
   ```

   The build succeeds only if Lean accepts every proof. It ends with
   `Build completed successfully` (about five minutes on a laptop, most of it the download).
   Warnings that Mathlib "is designed for use with the module system" are harmless.

3. To check a single file, for example after editing it:

   ```bash
   lake env lean NematicShell/Rigidity.lean
   ```

   No output means the file is accepted.

4. To confirm that no proof relies on an unproven assumption, ask Lean which axioms a result
   uses, for example in a scratch file `Check.lean` in this directory:

   ```lean
   import NematicShell
   #print axioms NematicShell.rigidity
   ```

   and run `lake env lean Check.lean`. Every result uses only Lean's standard axioms
   `propext`, `Classical.choice` and `Quot.sound`; none uses `sorry`.

## Layout

| File | Paper | Content |
|---|---|---|
| `NematicShell/EnergyLaws.lean` | Secs. 2.2-2.7 | Membrane, hinge, gas and steric energies, sealing, activation law, material limits, bend-test counterexample, mesh counts, dissipation |
| `NematicShell/Geometry.lean` | Eqs. (1), (2) | Gram matrix and face area, the membrane energy at the matrix level |
| `NematicShell/Design.lean` | Sec. 3.1, App. B | Least-prestress design; a design without prestress stores the head as a global minimum |
| `NematicShell/Rigidity.lean` | Sec. 3.1 | A state of zero energy is the head up to a proper rigid motion |
| `NematicShell/Dynamics.lean` | Sec. 2.7 | Energy balance, moving minimum, lag bound |
| `NematicShell/Adiabatic.lean` | Sec. 2.7 | Adiabatic lag with an error bound, mode formula |
| `NematicShell/Stochastic.lean` | Sec. 2.7 | Gibbs stationarity, barrier rate, survival, master equation, Kramers detailed balance, the wells as a Physlib canonical ensemble, jump map, thermal scale |

`NematicShell.lean` imports all files. The Physlib commit is pinned in `lakefile.toml`, and the
Mathlib version comes with it (recorded in `lake-manifest.json`).

### What comes from Physlib

Physlib has no theory of membranes, so most proofs rest on Mathlib alone. Two results of
`Stochastic.lean` are stated with Physlib's statistical mechanics:

- `thermal_energy_ratio` takes the value of `k_B` from Physlib's `boltzmannConstant`.
- `wellEnsemble_probability_stationary` writes the equilibrium weights of the wells as the
  Boltzmann probabilities of a Physlib `CanonicalEnsemble`, at the temperature with
  `k_B T = Θ`, and proves them stationary for the master equation with Kramers rates.
