# Deploying AI-NIDS Publicly on the Web

This repository includes ready-to-use deployment files for **Hugging Face Spaces**, **Render**, and **Railway**.

> **Note on pre-trained models vs raw datasets:**
> - **Raw datasets (`data/raw/`)** are ~330 MB and are excluded via `.gitignore` / `.dockerignore`.
> - **Trained model artefacts (`models/*.joblib`) and reports (`reports/`)** total ~5.1 MB. If you want your deployed web app to analyse uploaded CSVs immediately upon launch without needing to retrain in the cloud, remove or comment out `models/*.joblib` and `reports/` entries in `.gitignore` before pushing to your hosting repo (or train directly from the **🗂️ Dataset & Training** page after deploying).

---

## Option 1 — Hugging Face Spaces (Recommended, Free)

### A. Streamlit SDK Space
1. Create a new Space at <https://huggingface.co/new-space> and choose **Streamlit** as the Space SDK.
2. Push this repository (or upload files, excluding `data/raw/`).
3. Hugging Face Spaces automatically runs `app.py` (which adds `src/` to `sys.path`) using `requirements.txt` and `.streamlit/config.toml`.

### B. Docker Space (Exact Environment)
1. Create a new Space and choose **Docker** as the Space SDK.
2. Add `app_port: 8501` in your Space `README.md` YAML frontmatter (Hugging Face's standard Docker port setting).
3. Push the repository; the included `Dockerfile` builds and serves Streamlit on port `8501`.

---

## Option 2 — Render (Free Web Service)

1. Push this repository to GitHub (keep `data/raw/` excluded).
2. In the [Render Dashboard](https://dashboard.render.com/), click **New → Blueprint** and select your repo.
3. Render reads [`render.yaml`](../render.yaml) automatically (`pip install -r requirements.txt` and starts Streamlit on `$PORT`).

---

## Option 3 — Railway

1. Push this repository to GitHub.
2. In [Railway](https://railway.app/), click **New Project → Deploy from GitHub repo**.
3. Railway detects either the included `Dockerfile` or `Procfile` and exposes a public HTTPS URL automatically.
