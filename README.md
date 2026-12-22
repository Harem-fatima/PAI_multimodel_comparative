# Multi-Model Classification and Comparative Analysis

PAI semester project with a separate backend (the machine learning code) and a frontend (the Streamlit website).

    PAI_Project/
    ├── backend/    your original project: src/, main.py, data/, notebooks/, report/, outputs/
    │                plus service.py and train_models.py (new) and saved_models/ (created)
    ├── frontend/   the website: app.py, views/, assets/, styles/, ui.py, dataset_view.py
    ├── Start_Website.bat    double-click to start (Windows)
    ├── run_website.py       or run this in VS Code
    ├── requirements.txt
    └── README.md

## Easiest way to open the website (no typing)

**Windows:** double-click **`Start_Website.bat`** in this folder.
**VS Code:** open `run_website.py`, then press the Run button (triangle, top right).

Either one installs the libraries if they are missing (first time only), starts the website and prints the address. Open **http://localhost:8501** in your browser if it does not open by itself. To stop it, close the black window or press **Ctrl + C**.

## Or with commands

1. Open the **PAI_Project** folder in VS Code (File, Open Folder) and open a terminal there.
2. Install once: `python -m pip install -r requirements.txt` (Python 3.10 or newer)
3. Run: `python -m streamlit run frontend/app.py`
4. Open **http://localhost:8501**. Stop with **Ctrl + C**.

There is no separate backend server. The website imports `backend/service.py` directly.

The first start may take about a minute. If the saved models in `backend/saved_models/` were made with a different scikit-learn version, they are trained again automatically. You can also do this yourself: `python backend/train_models.py`

## What is on each page

- **Home:** the three dataset cards, best model per dataset, how the project works, the four models.
- **Each dataset:** Overview (data, classes, preparation steps), Explore data (preview, charts, outliers), Models (all scores, confusion matrix, ROC, per-class scores), Compare all models (10 versions, overfitting, scaling, KNN, ROC, all matrices), Try a prediction (samples, CSV upload, all four models vote), Insights (written findings from the real numbers).
- **Comparison:** all models on all datasets. **About:** objectives, code structure, team.

## Curtains and music

When the website opens, red and cream curtains are closed over the page. Click **Open the curtains** and they slide open while the music starts. It then plays continuously, on every page. Browsers do not allow sound before the first click, which is why the click is needed. If your browser does allow it, the curtains open by themselves.

There is no music button on the page. The small button, card and prediction sounds also play automatically. Press the **M** key to mute or unmute everything (or mute the browser tab). Refreshing the page shows the curtains again and the music continues from where it was.

## Running the original backend alone

    cd backend
    python main.py

This makes the plots and result tables in `backend/outputs/`. See `backend/README.md`.

## Paths and settings

Nothing needs changing. Data files are in `backend/data/`. If port 8501 is busy, run
`python -m streamlit run frontend/app.py --server.port 8502`.

## Important notes

- The intrusion file is a small cleaned sample of two days of CSE-CIC-IDS2018, not the full Kaggle download. Details are in `backend/README.md`.
- If a page shows a red error about missing columns when you upload a CSV, download the example CSV on that page and use its columns.
