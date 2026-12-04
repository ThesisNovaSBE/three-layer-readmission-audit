# Readmission Audit Dashboard

A React + TypeScript + Vite dashboard for the readmission prediction
pipeline, with two views: **Pipeline** (the Stage 1 → 2 → 3 diagram with
real metrics) and **Patients** (per-patient scores, SHAP reasons, and the
Stage 3 auditor's verdict). See the main project `README.md` for what each
stage does.

## Prerequisites

- Node.js
- The API from `api.py` running (`uvicorn api:app --reload --port 8000`
  from the repo root). The dev server proxies `/api` to
  `http://localhost:8000` (see `vite.config.ts`); check that base URL and
  port match wherever the API is actually running.

## Commands

```bash
npm install
npm run dev      # start the dev server
npm run build    # production build
```
