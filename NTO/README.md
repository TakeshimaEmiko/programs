# Natural Transition Orbital (NTO) Utilities for GAMESS

This Python script calculates natural transition orbitals (NTOs) and rewrite the molecular orbital coefficients in a GAMESS TDDFT log file so they can be visualized with compatible software. (a brute-force approach)

## Usage

```bash
python nto.py datfile logfile outfile
```

- `datfile`: GAMESS `.dat` file containing the molecular orbital coefficients
- `logfile`: GAMESS log file containing the excitation and de-excitation amplitudes
- `outfile`: output GAMESS log file with the rewritten molecular orbital coefficients

## Reference
Martin, R. L., "Natural transition orbitals", *J. Chem. Phys.* 118, 4775–4777 (2003).
