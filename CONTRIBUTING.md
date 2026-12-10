# Contributing to `enso-2027-initiative`

Welcome! The **Oceanography and Atmospheric Dynamics Research Group (OAD)** is an open, collaborative community. We especially encourage **early-career researchers, university students, and citizen atmospheric observers** to participate, test hypotheses, and build practical intuition alongside AI tools.

## Ways to Contribute
1. **Reproduce & Audit Baselines:** Run the Jin (1997) Recharge–Oscillator and EnKF experiments in `src/enso_ro_enkf/`, report discrepancies, or benchmark against NOAA/CPC Niño-3.4 records.
2. **Citizen Observation & IoT Schemas:** Propose sensor calibration notes, metadata fields, or quality-control rules in `schemas/iot/`.
3. **Editorial & Errata for *AOSF*:** Open an issue tagged `[errata]` or `[review]` if you spot a derivation typo, unit mismatch, or broken reference in *Atmospheric and Oceanic Science Frontiers*.

## Pull Request Checklist
- Keep physical units explicit (SI or documented geophysical units like `°C`, `m`, `month^-1`).
- Never fabricate observational data; clearly mark synthetic vs. reanalysis/station inputs.
- Document assumptions honestly—provisional hypotheses should be labeled as such.
- Respect dual licensing: code contributions are licensed under **MIT**; documentation and reports under **CC-BY-4.0**.

## Contact
Questions or collaboration proposals? Open a GitHub Issue or email **Sirong Lai** at `oceanographyoaad@126.com`.
