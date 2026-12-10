# Pincell depletion campaign (patch 0095)

Scripts of the depletion-step campaign (report `RMC_Depletion_Campaign_Report.tex`). They were run
from `/home/claude/vwork/dep` (paths are absolute in the shell scripts; edit `ROOT`/paths to move them).

| script | purpose |
|---|---|
| `chain.py` | the 23-nuclide chain (`chain_small.xml`) |
| `burn.py LAT OUT NODE_STEPS STEP` | analog depletion (openmc.deplete, CE/LI) to the node and one predictor step: `node.json`, `step.json` |
| `build_node.sh LAT` | node precompute (stages A–E', timed) and the step's kernel tables (`twin_tables.py`, stage T) |
| `twin_dep.sh LAT SEED ACTIVE [args]` | one twin run (node = `node.json`, step = `step.json`) with responses, restart-safe |
| `ana_dep.py LAT COMP SEED OUT [p b i] [--no-tally]` | one analog replica with the depletion tallies |
| `lane_rmc.sh`, `lane_analog.sh`, `lane_analog2.sh`, `go.sh` | restart-safe queues (`go.sh` relaunches after a cloud restart) |
| `dana.py LAT` | analysis: every QOI for node, step and difference, per-run and between-seed variances, analog FOM, bootstrap, chi-square, end-of-step densities (`DANA_SEEDS`, `DANA_SKIP`) |
| `wf.py LAT SEEDS` | cost decomposition and FOM waterfall |
| `vdec.py`, `rings.py`, `fig.py`, `tables.py` | variance split L/D/B, ring decomposition, figures, LaTeX tables |
| `dt_test.sh` | data-term resolution test (graphite) |

Environment of a twin run with responses:
`RMC_FUEL_COMP=node.json RMC_TWIN_COMP=step.json RMC_TWIN_CONST=ct.json RMC_TWIN_TABLES=lat/tw RMC_KEYED=1
RMC_BAND_PARTITION=lat/bp.npz RMC_RESPONSES="U235:f,U235:a,...,flux"`; optional `RMC_MG_PRIOR=file.npz`
(precomputed multigroup flux, with `--mg-prior-rays 100000`), `RMC_RESP_PROP=1` (response-aware tally
energies, `RMC_RESP_PROP_NORM=1` normalizes each response).

Times differ between cloud sessions: `dana.py` normalizes every time by the analog replicas' active time
per session (`speed_factor`); add a new boundary to `_B` after every restart.
