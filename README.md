# Reproduction code

MATLAB scripts for the experiments. Run them from this folder. Each script sets its own seeds, sample sizes, and file names.

## Software

- MATLAB R2022a
- Optimization Toolbox (`linprog`)
- Parallel Computing Toolbox (`parpool`)
- A C compiler supported by `mex`, used once to build `har_chord_mex`

There is no Python or R dependency.

Compile the sampler on the machine that will run the scripts:

```matlab
cd('path/to/this/folder')
mex('-R2018a','har_chord_mex.c')
```

The compiled file is platform-specific (`har_chord_mex.mexa64` on Linux, `har_chord_mex.mexmaca64` on Apple silicon). Compile it on the machine used for the experiments. The RQ3 scripts, `RQ4_Xi_Sensitivity`, `Appendix_Pos_Tracking`, and `Appendix_Feedback_Robustness` can also use the MATLAB sampler. The archived results can be exported without compiling MEX.

## How to run one script

Run one script at a time. Each script requests 16 parallel workers.

```matlab
cd('path/to/this/folder')
RQ1_Configuration_Selection
```

From a shell, with one BLAS thread per worker:

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  matlab -batch "cd('path/to/this/folder'); RQ1_Configuration_Selection"
```

On a machine with fewer than 16 cores, open the script and lower `cfg.workers` before starting. A full run uses four chains, 100 burn-in transitions, and 200000 production transitions per chain.

## Scripts and outputs

| Script | What it writes |
|---|---|
| `RQ1_Configuration_Selection` | `RQ1_Configuration_Selection.tex` |
| `RQ2_Strategy_Comparison` | `RQ2_Strategy_Comparison.tex` |
| `RQ3_Region_Diagnostics` | `Figures/Figure3.pdf`, `RQ3_Region_Diagnostics.tex`, `RQ3_Region_Diagnostics.fig` |
| `RQ3_Query_Policy` | `RQ3_Query_Policy.tex` |
| `RQ3_Common_Test` | `Figures/Figure4.pdf`, `RQ3_Common_Test.tex`, `RQ3_Common_Test.fig` |
| `RQ4_Ns_Sensitivity` | `Figures/Figure5.pdf`, `RQ4_Ns_Sensitivity.tex`, `RQ4_Ns_Sensitivity.fig` |
| `RQ4_Xi_Sensitivity` | `Figures/Figure6.pdf`, `RQ4_Xi_Sensitivity.fig` |
| `RQ4_Trajectory_Count` | `Figures/Figure7.pdf`, `RQ4_Trajectory_Count.tex`, `RQ4_Trajectory_Count.fig` |
| `RQ4_EpsilonPhi` | `Figures/Figure8.pdf`, `RQ4_EpsilonPhi.tex`, `RQ4_EpsilonPhi.fig` |
| `RQ4_EtaSigma` | `Figures/Figure9.pdf`, `RQ4_EtaSigma.tex`, `RQ4_EtaSigma.fig` |
| `RQ4_Sampler_Configs` | `RQ4_Sampler_Configs.tex` |
| `RQ4_Diagnostics_Nine` | `RQ4_Diagnostics_Nine.tex` |
| `RQ4_Ns_Sensitivity_Appendix` | `Figures/Figure5.pdf`, `RQ4_Ns_Sensitivity_Appendix.tex` (Table H.4), and `RQ4_Ns_Sensitivity_Appendix.mat` |
| `RQ4_Ns_ActiveLearning` | `paired_results.csv`, `paired_results.mat`, and `summary.csv` (Table H.5) |
| `RQ4_Diagnostics_Updated` | `state_diagnostics.csv`, `diagnostics.mat`, and `summary.csv` (Table H.6) |
| `Appendix_Pos_Tracking` | `Figures/FigureA1.pdf`, `Appendix_Pos_Tracking.tex`, `Appendix_Pos_Tracking.fig` |
| `Appendix_Feedback_Robustness` | `Figures/FigureA2.pdf`, `Appendix_Feedback_Robustness.tex`, `Appendix_Feedback_Robustness.fig` |

`RQ1_Configuration_Selection` builds the 27 configurations. `RQ2_Strategy_Comparison` runs AVG--TP--TC with Random, HCAI, HAIW, MS, SM, ES, LS, and Core-set. Batch selection, trajectory coverage, and greedy coverage are inside these scripts.

Figure PDFs go to `Figures/` inside this folder. Set the environment variable `BAL_FIGURE_DIR` to write them somewhere else. The workflow diagram (Figure 1) and the illustrative threshold figure (Figure 2) are not produced by these experiment scripts.

The `.tex` files are generated table fragments.

## Retained-sample sensitivity and updated states

After compiling the C sampler, run these commands from the repository root:

```matlab
RQ4_Ns_Sensitivity_Appendix
RQ4_Ns_ActiveLearning
RQ4_Diagnostics_Updated
```

`RQ4_Ns_Sensitivity_Appendix` generates Figure 5 and Table H.4 from the same paired repetitions. `RQ4_Ns_ActiveLearning` writes the full interaction results under `results/NsActiveLearning/full/`. Its `summary.csv` reports mean errors, paired bootstrap intervals, and run times. Run times depend on the machine.

`RQ4_Diagnostics_Updated` reads `paired_results.mat` from the full interaction run and writes its summaries under `results/DiagnosticsUpdated/full/`. Both scripts use 16 process workers and the C sampler. Set the second argument to choose another output directory. Pass a different interaction MAT file as the third argument of `RQ4_Diagnostics_Updated` to diagnose a run saved elsewhere.

To regenerate summaries from your own saved runs, pass `'archive'` as the first argument and the local file path as the third. Use `RQ4_Ns_Sensitivity_Appendix.mat` for Figure 5 and Table H.4, `paired_results.mat` for Table H.5, and `state_diagnostics.csv` for Table H.6.

## Data and preprocessing

`Datasets/` contains the 13 CSV files read by the scripts: DBS, MPG, CPU, ESL, BCC, CEV, ERA, LEV, MMG, HS, NJN, NZ, and SI. Each file has criterion columns whose names start with `g` and one `Class` column. `readData`, inside each experiment script, reads those columns and rescales a criterion to \([0,1]\) when its observed range lies outside that interval. It does not reverse a criterion direction. `splitData` forms the reference set, the candidate pool, and the test set. There is no separate preprocessing program.

## Seeds and sampling

Seeds are assigned at the top of each script.

- Split, chain, and feedback seeds in RQ1, RQ2, RQ3, the \(\xi\), \(\varepsilon_{\Phi}\), and \(\eta_{\sigma}\) scripts, and the two appendix scripts: `20261009`, `271828`, and `314159`. `RQ3_Query_Policy` uses `cfg.seed = 20261009` for all three roles.
- `RQ4_Trajectory_Count` uses split seed `2026` and the same chain and feedback seeds.
- The hit-and-run screens and the retained-sample comparison use split seed `20261009` and chain seed `271828`.

Sampling uses four chains, 100 burn-in transitions, and 200000 production transitions. With \(N_s = 2000\), each chain retains 500 models at an interval of 400. The direction mixture is a Hessian-preconditioned coordinate direction with probability 0.80 and a Gaussian direction with probability 0.20.
