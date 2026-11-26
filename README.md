# League of Legends Esports Analytics & Multimodal Win Probability (2026)

**Author:** Balázs László Bognár (`RA7X78`)  
**Institution:** Budapest University of Technology and Economics (BME VIK) — *Department of Telecommunications and Artificial Intelligence*  
**Supervisors:** Toka László, Szmida Patrik Péter

---

## Overview

End-to-end computer vision, Riot Match-v5 telemetry fusion, and real-time win probability modeling framework for professional (**LCK Summer 2026**, 81 full matches) and solo-queue (**Classic Spectator HUD**, 10 full matches) *League of Legends* games:

1. **Computer Vision & Broadcast/Spectator OCR (`Image Recognition.ipynb`):**
   - Custom **YOLOv8** (`1280px`) detector tracking minimap champion icons (`minimap_blue/red`) and on-screen health bars (`screen_hp_blue/red`) with camera viewport projection and Hungarian 1-to-1 champion role Re-ID.
   - Adaptive multi-HUD (`LCK` broadcast & `Classic` spectator) Tesseract OCR & HSV pixel-ratio extraction for match clock, team gold, kills, towers, player levels, HP%, Mana%, summoner spells, and scoreboard items.
2. **Riot Match-v5 Scraping & CV-API Ground Truth Audit (`Scraping and Preparations.ipynb`):**
   - Automated Riot Match-v5 & Timeline CSV pipeline, 1-second CV + server-log alignment (`Classic_2026_Fused_CV_API.csv`), OCR error characterization, and Leave-One-Match-Out objective ablation.
3. **Exploratory Data Analysis & Signal Cleaning (`EDA.ipynb`, `EDA_LCK_Summer_2026.ipynb`):**
   - Temporal jump filtering, monotonic constraints, spatial team centroids/spread/river-projection engineering (37 numerical features + 10 champion roles), and Pro vs. SoloQ domain comparison.
4. **Win Probability Modeling & Domain Adaptation (`Win probability.ipynb`, `Win_Probability_LCK_Summer_2026.ipynb`):**
   - Group-cross-validated **Logistic Regression**, **XGBoost (With Champions)**, and causal 20-step **Optimized LSTM** (`LoLWinPredictorLSTM`) across pure LCK (`Models/lck2026_*`) and joint LCK + Classic (`Models/hybrid2026_*`) model suites.
5. **Interactive Streamlit Web Application (`app.py`, `app_modules/`):**
   - **Match Explorer:** Scrub second-by-second through 81 LCK Pro, 10 Classic CV, and 10 Fused CV+API matches with selectable model curves, Summoner's Rift tactical radar (`Live` / `Last Seen` / `Dead` player tracking & team centroids), mispredicted/comeback match filters, and 1-click animated GIF export.
   - **Riot Match ID Analyzer:** Scrape any live match by Riot Match ID (`EUN1_`, `EUW1_`, `KR_`, `NA1_`, ...) directly into 1 Hz features, evaluate all win probability models, and export CSVs/GIFs.
   - **Live Video Upload (YOLO + OCR + Optional Riot API Fusion + GIF):** Upload `.mp4`/`.webm`/`.mkv` clips (or run repository samples) to watch live full-screen HUD OCR + minimap YOLOv8 detections, optionally fuse with a Riot Match ID (`MAE` & `Pearson_r` audit), and download an annotated `1060x480` detection GIF.
   - **Benchmarks & Error Audit:** Inspect held-out test metrics (`ROC-AUC`, `Brier`, `LogLoss`) and run per-match error/comeback audits.

---

## Quickstart

### 1. Environment Setup
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
*(Optional)* Create a `.env` file in the project root with `RIOT_API_KEY=RGAPI-...` for live Riot Match-v5 scraping, and ensure [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) is installed at `C:\Program Files\Tesseract-OCR\tesseract.exe`.

### 2. Run the Streamlit Web Application
```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```
Stop the local server anytime in the terminal with `Ctrl + C`.

---

## Project Structure

- `app.py` — Main 4-tab Streamlit web application
- `app_modules/`
  - `win_prob_engine.py` — Lazy-loaded `lck2026` / `hybrid2026` ML inference & raw CV telemetry cleaner
  - `riot_pipeline.py` — Riot Match-v5 CSV scraper wrapper, 1 Hz timeline interpolation & CV-API fusion audit
  - `cv_pipeline.py` — Live YOLOv8 + `CompleteBroadcastPipeline` generator with full-screen & minimap overlays
  - `gif_visualizer.py` — Summoner's Rift tactical radar continuity (`Live` / `Est` / `Dead`) & animated GIF builders
- `Models/` — Persisted scalers, Logistic Regression, XGBoost, and Keras LSTM checkpoints + benchmark CSVs
- `weights/` — Trained YOLOv8 checkpoints (`yolov8n_v1` / `v2` / `v3`)
- `thesis_technical_log.md` — Comprehensive technical documentation and engineering log (in Hungarian)
