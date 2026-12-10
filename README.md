# Call for Open Collaboration: The 2027 Pacific Rim ENSO Baseline, Digital Twin & Community Resilience Initiative
[![DOI](https://zenodo.org/badge/github/1491030929.svg)](https://doi.org/10.5281/zenodo.25043027)
**Host:** Oceanography and Atmospheric Dynamics Research Group (`https://earth.1973911.xyz/`)  
**Pilot Cycle:** December 2026 – December 2027  
**Framework:** Open Science, FAIR Data, Zero-APC Open Access  

---

## 1. Why Now

Ocean-atmosphere dynamics across the Pacific Rim are entering a period of heightened structural instability. As background ocean temperatures rise, the statistical baselines that have guided climate forecasting for decades are shifting. Much like seismic systems—where slow tectonic accumulation eventually triggers abrupt rupture—the coupled ocean-atmosphere system operates across two inseparable regimes: **gradual baseline drift** and **abrupt, non-stationary extremes**.

El Niño–Southern Oscillation (ENSO) is the clearest, most consequential testbed for this dual behavior. Recent multi-year La Niña persistence and rapid phase transitions have exposed two persistent gaps in current infrastructure:

1. **Fragmented observation and slow reporting:** Heterogeneous public datasets (moored arrays, profiling floats, satellite altimetry) remain difficult for non-specialists and local agencies to synthesize in near real time.
2. **Opaque, compute-heavy modeling:** While large AI weather and climate models advance rapidly, their high compute requirements and black-box behavior make it difficult for independent researchers and coastal communities to verify how they perform during out-of-sample, extreme regime shifts.

To address these gaps, we are launching a **12-month open community research and public observation pilot** focused on ENSO and its socioeconomic impacts across the Pacific Rim.

---

## 2. An Integrated Three-Tier Architecture

Rather than splitting scientific research and public tooling into disconnected tracks, this initiative is structured as a single, end-to-end pipeline. Contributors from different disciplines work on the same scientific target, with each layer feeding directly into the next:

### Tier 1: Long-Term Baseline & Heterogeneous Observation
* **Objective:** Maintain a continuous, quality-controlled record of both slow-moving background states and abrupt anomalies across the tropical Pacific (SST, thermocline depth, surface winds, and sea-level pressure).
* **Scope:** Integrate heterogeneous public feeds—including TAO/TRITON moored buoys, Argo profiling floats, and satellite products—while systematically diagnosing data gaps and sensor drift.
* **Role:** Oceanographers and atmospheric scientists define physical metrics and quality-control standards; data engineers build automated ingestion and cleaning pipelines.

### Tier 2: Lightweight Physics–AI Digital Twin
* **Objective:** Develop transparent, low-compute state-assimilation and forecasting prototypes that combine physical constraints (e.g., nonlinear recharge-oscillator dynamics) with lightweight machine-learning filtering.
* **Scope:** Conduct near-real-time state tracking and predictability sensitivity tests—especially across the Spring Predictability Barrier (SPB). Crucially, we maintain a public **Failure Case Registry** documenting exactly where and why models break down during rapid transitions.
* **Role:** Dynamical modelers, data assimilation researchers, and ML practitioners lead core algorithms, uncertainty quantification, and reproducible benchmarks.

### Tier 3: Zero-Barrier Infrastructure & Disaster Risk Translation
* **Objective:** Remove hardware and technical barriers so researchers, coastal agencies, and the public can inspect live ocean-atmosphere states directly in a standard web browser.
* **Scope:** Build client-side visualization dashboards and translate raw physical indices (e.g., Niño 3.4 anomalies, thermocline tilt) into clear **3-to-6-month regional risk windows** (typhoon activity, flood/drought risk, fisheries and agricultural impacts) for Pacific Rim communities.
* **Role:** Software engineers, frontend developers, science communicators, and disaster-risk analysts build user-facing tools and regional briefings.

---

## 3. Dual-Track Public Outputs

All work produced under this initiative is open-source, archived with persistent DOIs on Zenodo, and released under FAIR data principles:

* **Scientific & Technical Track:** Open-source data pipelines, reproducible physics–AI benchmark code, an open Failure Case Registry, and the zero-APC ***Atmospheric and Oceanic Science Frontiers (AOSF)* Monthly & Annual Reports** published on our portal (`https://earth.1973911.xyz/`), documenting both community research outcomes and the latest global advancements in oceanography and atmospheric science.
* **Public & Preparedness Track:** A live browser-based Pacific Rim ENSO observatory and plain-language regional risk summaries (translated into key Pacific Rim languages) for local emergency managers, fisheries, and the public.

---

## 4. Alignment with the UN Ocean Decade (2021–2030)

This pilot is designed to operate as a community-driven contribution toward the **UN Decade of Ocean Science for Sustainable Development**, directly addressing five core Challenges:

* **Challenge 5 (Ocean–Climate Nexus):** Improving transparent diagnostics of coupled ocean-atmosphere variability under non-stationary warming.
* **Challenge 6 (Community Resilience to Ocean Hazards):** Translating basin-scale ENSO signals into actionable regional risk windows.
* **Challenge 7 (Global Ocean Observing System):** Strengthening the synthesis and usability of heterogeneous public observing networks.
* **Challenge 8 (Digital Representation of the Ocean):** Prototyping lightweight, open-source digital twins accessible without supercomputing clusters.
* **Challenge 9 (Skills, Knowledge & Technology for All):** Delivering zero-barrier, client-side tools tailored for independent researchers and developing Pacific Rim regions.

---

## 5. 2027 Pilot Timeline

| Phase | Period | Key Milestones |
| :--- | :--- | :--- |
| **Phase 1: Infrastructure & Launch** | Dec 2026 – Feb 2027 | Publish open repositories, release initial baseline ingestion scripts, and submit UN Ocean Decade Activity application. |
| **Phase 2: Spring Barrier Sprint** | Mar 2027 – Jun 2027 | Open modular contributor tasks; deploy live browser-based ENSO observatory; launch ***AOSF* Monthly Reports** on the portal. |
| **Phase 3: Mid-Term Review & Outreach** | Jul 2027 – Sep 2027 | Review spring transition performance and model failures via open discussions; issue peak-season regional risk windows. |
| **Phase 4: Annual Release** | Oct 2027 – Dec 2027 | Publish the ***AOSF* 2027 Annual Report** & archival dataset (Zenodo DOI); community vote on 2028 expansion basins. |

---

## 6. How to Join & Contributor Credit

We operate **asynchronously via GitHub**, with occasional, ad-hoc online sync calls scheduled only when needed for major milestones. You do not need an institutional affiliation or supercomputing access to participate.

**Entry Points:**
* **Data & Engineering:** Write or maintain public buoy/satellite ingestion scripts, or improve client-side dashboard performance.
* **Research & Modeling:** Run sensitivity experiments, audit baseline drift, or contribute a case study to the Failure Case Registry.
* **Editorial, Translation & Resilience:** Contribute research digests to *AOSF* Monthly/Annual Reports, translate risk summaries into regional languages, or map physical indicators to local hazard contexts.

**Attribution:** Every contributor with a merged pull request, verified diagnostic report, or published digest is credited on the initiative website. Contributors to datasets and the ***AOSF* Monthly & Annual Reports** receive **full co-authorship** on all portal publications, Zenodo DOI archives, and open preprints.

---

**Get Involved:**
* **Website & AOSF Portal:** `https://earth.1973911.xyz/`
* **Repository & Open Tasks:** `https://github.com/pacific-enso-open/enso-2027-initiative/issues`
* **Data Archive:** `https://zenodo.org/communities/pacific-enso-open`
* **Contact:** `oceanographyoaad@126.com`
