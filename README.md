# Pacific ENSO Open — 2027 Initiative (`enso-2027-initiative`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25065716.svg)](https://doi.org/10.5281/zenodo.25065716)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Docs%20%26%20Journal-CC%20BY%204.0-lightgrey.svg)](LICENSE-DOCS.md)
[![Portal](https://img.shields.io/badge/Portal-earth.1973911.xyz-0ea5e9.svg)](https://earth.1973911.xyz/)

Open-science repository of the **Oceanography and Atmospheric Dynamics Research Group (OAD)**, supporting *Atmospheric and Oceanic Science Frontiers (AOSF)*—a Diamond Open Access ($0 APC) periodical uniting coupled Earth-system physics, citizen atmospheric observation, and reproducible error analysis.

---

## Inaugural Issue: *AOSF* Vol. 1, No. 1 (Dec 2026 / Jan 2027)

- **Zenodo Archive & PDF:** [https://zenodo.org/records/25065716](https://zenodo.org/records/25065716)
- **Permanent DOI:** [`10.5281/zenodo.25065716`](https://doi.org/10.5281/zenodo.25065716)
- **Zenodo Community:** [pacific-enso-open](https://zenodo.org/communities/pacific-enso-open)
- **Web Portal:** [https://earth.1973911.xyz/](https://earth.1973911.xyz/)

### Key Pillars in Vol. 1, No. 1
1. **Provisional ENSO State-Space & EnKF Baseline:** Formulations derived from the Jin (1997) Recharge–Oscillator equations, framed transparently as an open, testable research hypothesis for empirical verification.
2. **Open Atmosphere IoT & Conceptual Spatial AI:** Citizen-science atmospheric observation protocols and a proposed three-tier spatial aggregation architecture, designed to give early-career scientists, students, and enthusiasts hands-on physical intuition alongside AI.
3. **2026–2027 Master Plan & UN Ocean Decade:** Details OAD's submitted *New Activity* proposal (`01/01/2027–31/12/2027`, UN Ocean Decade Challenges 5, 8, and 9) as the group strengthens open baselines toward pilot endorsement.

---

## Repository Structure

```text
enso-2027-initiative/
├── README.md
├── CITATION.cff
├── .zenodo.json
├── CONTRIBUTING.md
├── LICENSE                 # MIT License (code & scripts)
├── LICENSE-DOCS.md         # CC-BY-4.0 License (journal & docs)
├── .gitignore
├── journal/
│   └── vol1_no1/           # AOSF Vol. 1, No. 1 LaTeX build notes & assets
├── src/
│   └── enso_ro_enkf/       # (Step 2) Jin (1997) RO + EnKF Python baseline
├── schemas/
│   └── iot/                # (Step 3) Open Atmosphere IoT validation schemas
└── data/                   # Public benchmark index & sample metadata
```

---

## Citation

If you use this repository or reference *AOSF* Vol. 1, No. 1, please cite:

```bibtex
@article{lai2026aosf_v1n1,
  author       = {Lai, Sirong},
  title        = {Atmospheric and Oceanic Science Frontiers (AOSF), Vol. 1, No. 1 (Inaugural Issue)},
  journal      = {Atmospheric and Oceanic Science Frontiers},
  year         = {2026},
  month        = dec,
  volume       = {1},
  number       = {1},
  publisher    = {Oceanography and Atmospheric Dynamics Research Group (OAD)},
  doi          = {10.5281/zenodo.25065716},
  url          = {https://doi.org/10.5281/zenodo.25065716}
}
```

---

## Contact & Coordination

- **Lead Coordinator:** Sirong Lai ([ORCID: 0009-0008-0094-776X](https://orcid.org/0009-0008-0094-776X))
- **Email:** `oceanographyoaad@126.com`
