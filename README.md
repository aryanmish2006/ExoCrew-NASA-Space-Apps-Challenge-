ExoSense

Research‑grade Streamlit application for interpretable exoplanet candidate classification. ExoSense produces calibrated model scores and traceable per‑feature SHAP attributions with interactive Plotly visualizations to support transparent triage, reproducible analysis, and operational decision‑making for follow‑up observations.
Repository: https://github.com/aryanmish2006/ExoCrew-NASA-Space-Apps-Challenge-/tree/main
Quickstart
git clone https://github.com/aryanmish2006/ExoCrew-NASA-Space-Apps-Challenge-.git
cd ExoCrew-NASA-Space-Apps-Challenge-


Create and activate a Python environment and install dependencies:
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
pip install -r requirements.txt


Add trained artifacts to artifacts/:
- model.joblib — serialized classifier
- scaler.joblib — persisted preprocessing scaler
- explainer.joblib — optional SHAP explainer (if absent, the app uses a conservative fallback)
Run the app:
streamlit run app.py


What ExoSense does
- Ingests candidate feature vectors with enforced feature‑order parity.
- Applies deterministic preprocessing consistent with the training pipeline.
- Produces calibrated probabilistic predictions from a serialized model.
- Computes local, per‑feature attributions using a SHAP explainer (or robust fallback).
- Renders interactive, publication‑quality visualizations: signed contribution bars, impact‑ordered waterfall decompositions, and absolute‑impact rankings.
- Exports attribution tables and logs artifact/version metadata for reproducibility.
  
Key features
- Calibrated probabilistic predictions and label scores.
- Per‑feature SHAP attributions with configurable reduction semantics.
- Interactive Plotly visualizations with precise numeric hover text and export options.
- Feature‑order parity checks and artifact version logging to prevent silent mismatch errors.
- Deterministic fallback visualizations and clear diagnostics.
- Exportable CSVs and logged metadata for archival and audit purposes.

Intended impact
- Accelerate candidate triage and prioritization for follow‑up observations.
- Increase scientific transparency and trust in ML‑driven triage by surfacing quantitative, traceable attributions.
- Reduce wasted telescope time and operational cost through evidence‑backed scheduling.
- Provide a reproducible, auditable toolkit suitable for research and mission evaluation workflows.

Validation and provenance
- Archive and version training datasets, preprocessing scripts, and artifacts in artifacts/ with semantic tags.
- Include evaluation artifacts in docs/: cross‑validation metrics (accuracy, precision, recall, F1, ROC‑AUC), calibration plots, and a methods appendix describing dataset selection and preprocessing.
- Log artifact identifiers and input hashes for every prediction.
  
Limitations and caveats
- SHAP attributions reflect associations learned from the training distribution and do not imply causation.
- Attribution quality depends on training data coverage and model capacity. Use calibrated uncertainty for operational decisions.
- Exact feature‑order parity between training and inference is required to avoid incorrect attributions.
  
Deployment guidance
- Local demos: run the Streamlit app directly.
- Containerized deployment: provide a Dockerfile and deploy to Render, Fly.io, or Cloud Run.
- Production architecture (recommended): static frontend (React/Next on Vercel) + Python backend (FastAPI/Flask) for inference/SHAP; cache or precompute SHAP outputs to control latency/cost.
  
Repository structure
- app.py — Streamlit application entry point
- explainers.py — SHAP normalization and reduction utilities
- plots.py — Plotly visualization components
- artifacts/ — model, scaler, explainer bundles (example artifacts included)
- requirements.txt — Python dependencies
- docs/ — validation artifacts and methods (recommended)
- README.md — this file
  
AI usage disclosure

AI tools were used only to accelerate repetitive and mechanical tasks such as scaffolding application structure, generating alternative phrasing for documentation, and creating reusable visualization templates. All scientific work (modeling, feature engineering, evaluation, interpretation) and final code reviews were performed and validated by the team. This disclosure is included to comply with NASA Space Apps guidelines.

License and citation
NASA
Aryan Mishra et al., ExoSense: Interpretable Exoplanet Candidate Classification, 2025.

Contact
Project lead: Aryan Mishra — aryanmish2006@gmail.com
