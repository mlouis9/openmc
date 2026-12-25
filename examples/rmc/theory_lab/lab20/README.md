# lab20: toward twenty, and what a core needs

Laboratory for `reports/RMC_Twenty_Report.tex` (round 18). Two independent laboratories.

## 1. Angular slab (Python, uses `../rmc_lab`)

The g30slab preset of `rmc_lab.angular`, about a minute per script.

| script | question | result in the report |
|---|---|---|
| `proposal_mismatch.py` | pure exact importances for the add-back: the fission-shape table against capture | Section 2 (undefended tables are not production's) |
| `proposal_mismatch2.py` | coarse defensive tables | Section 2 |
| `proposal_mismatch3.py` | production-like proposal 0.5 \|Q0\| m + 0.5 \|r\| m: capture table, 50/50 mix, none | Table 2 |
| `where_iso.py` | where an exact field pays: far moderator, all moderator, fuel | Section 3 |
| `field_after_A.py` | the field levers after the capture importance | Section 3 |

## 2. Rod lattice (C, `sizelab.c`)

Analog power iteration against a production-like one-collision RMC iteration on N pin cells with
reflective ends; the options are in the header of `sizelab.c`.

    gcc -O3 -march=native -o sizelab sizelab.c -lm
    python3 scan.py scan_p07.json 1,4,16,64,128 16          # plain analog and RMC by size (writes the analog reference)
    python3 tilt_test.py tilt.json t2_short 64 8 0.02 40 300  # slow-mode retention of a tilted field
    python3 scan3.py cmfd.json rmc64_cmfd rmc 64 16 SL_CMFD=1 SL_CMFD_PIN=1   # coarse rebalance, total emission per pin
    python3 scan3.py cmfd.json rmc64_cmfd2 rmc 64 16 SL_CMFD=2               # coarse rebalance of the fission source by particles
    python3 scan3.py cmfd.json an64_cmfd analog 64 16 SL_CMFD=1               # analog with standard CMFD
    python3 scan3.py cmfd.json rmc64_bal3 rmc 64 16 bal=3                    # births set to their expected value

Two threads per driver; a 64-pin case with 16 replicas takes 5-10 minutes on two cores, 128 pins about four
times that. Outputs (`*.json`, `fm_*.bin`) are not committed.
