# UltraOink

**Universal MRI-to-Ultrasound Brain Ventricle Volumetry Foundation Model**

`ultraoink` is a single-model, physics-grounded 3D neuroimaging foundation architecture designed to estimate **MRI-level individual brain ventricle volumes (mL)**, **3D ventricular segmentations**, **3rd-ventricle transverse width (mm)**, and **calibrated epistemic uncertainty** from brain MRI and brain ultrasound (3D ultrasound volumes, freehand 2D sweeps, and partial-FOV acoustic windows).

## Key Design Principles

1. **Individual Ventricle Precision:** Separately segments and quantifies all four major ventricular compartments plus total volume:
   - Left Lateral Ventricle (including temporal/inferior horn)
   - Right Lateral Ventricle (including temporal/inferior horn)
   - **Third Ventricle** (bracketed by Left/Right Thalami; key transcranial ultrasound biomarker)
   - **Fourth Ventricle** (posterior fossa, bracketed by brainstem & cerebellum)
   - Total Ventricular Volume (mL) & calibrated uncertainty ($\mu \pm \sigma$ mL)
2. **Physics-Grounded Multi-Window MRI→US Simulation:** Ray-traced acoustic wave propagation modeling tissue impedance $Z$, frequency-dependent attenuation $\alpha$, specular reflection vs. incident ray angle, posterior acoustic enhancement behind CSF, acoustic shadowing behind bone/clots/shunts, PSF-correlated Rayleigh/Gamma speckle, and four clinical acoustic windows (craniotomy/sonolucent implant, transfontanellar, fetal thin-skull, and adult temporal bone window).
3. **Procedural Lifespan & Pathology Diversity:** Smooth diffeomorphic ventricular dilation/contraction (`2 mL → 350+ mL`), intraventricular hemorrhage (IVH) hyperechoic clots, choroid plexus synthesis, midline shift, and lifespan scale randomization.
4. **Single-Model Scaling with Muon + $\mu$P:** Trained with quintic Newton-Schulz **Muon** (3D-conv & attention matrix orthogonalization) + **Maximal Update Parameterization ($\mu$P)** for predictable width/compute scaling laws — zero ensembles and zero model soups.
5. **Strict Zero-Leakage Evaluation:** Patient-disjoint, content-fingerprint-audited `train / val / locked_test` splits with held-out external paired 3D MRI + Ultrasound validation.
6. **Rust Voxel Morphometry (`crates/ultraoink-vol`):** Fast, pure-Rust NIfTI analyzer computing exact affine-determinant (`|det(A)|`) volumes, 3rd ventricle widths, Evans-index proxies, surface areas, and connected-component QC across thousands of 3D scans in parallel.

## Repository Structure

- `src/ultraoink/data/` — Harmonized 12-class acoustic tissue labels, procedural hydrocephalus/IVH engine, and zero-leakage patient-disjoint split manager.
- `src/ultraoink/simulator/` — Differentiable PyTorch multi-window 3D ray-tracing ultrasound physics simulator and real-US acoustic calibration diagnostics.
- `src/ultraoink/optim/` — Muon (2D/3D-Conv), $\mu$P parameter-role scaling, and SOAP/AdamW companions.
- `src/ultraoink/models/` — Unified scale-aware `UltraOink3D` foundation architecture (dual MRI/US input, canonical physical coordinates, visible + completed 3D ventricle heads, anatomical landmark auxiliaries, and heteroscedastic volume/uncertainty prediction).
- `src/ultraoink/eval/` — Strict evaluation harness (per-ventricle Dice, HD95, MAE/MAPE in mL, Bland-Altman, ICC, uncertainty calibration).
- `crates/ultraoink-vol/` — Pure-Rust parallel NIfTI voxel/ventricle morphometry & QC CLI.
- `scripts/` — Portable data preparation, physics validation, scaling-law sweeps, training, and Hugging Face export scripts.
