# RUGBY INTELLIGENCE UNIVERSAL MULTI-LAYER TACTICAL COMMAND OS

**Architected by Kudakwashe Antony Motsi**

---

## System Overview
An end-to-end adaptive sports intelligence and tactical wargaming platform combining **Computer Vision**, **Projective Turf-Horizon Homography**, **15-Player Graph Neural Networks (PyTorch GNN)**, **UCB1 Multi-Armed Bandit Self-Learning**, **Counterfactual Match Simulation**, and **World Rugby Lawbook RAG**.

### Four-Stage Tactical Command Workflow
1. **Stage 1 — Match Context & 10-Minute Tactical Block Selector:** Automatic official team kit calibration (CIE-LAB floodlight adaptation), 23-man GNN squad valuation, referee breakdown strictness modeling, and structured 10-minute match windows (`00-10m` through `70-80m`).
2. **Stage 2 — Synchronized Broadcast Film & Multi-Layer `100m x 70m` Stadium:** Zero-drift video-to-radar synchronization (`clip_start_sec`), per-frame 4-point perspective homography (`cv2.getPerspectiveTransform`), 10-state rugby formation grammar (`Scrum`, `Lineout`, `Maul`, `Ruck`, `Kick-Chase`, `Red-Zone Stand`, `Turnover Counter`, `Open Phase`), context-aware Attack & Defense Set-Piece overlays, and real-time collision telemetry (`Tackles`, `Linebreaks`, `Pack Fatigue %`, `Live Try Prob %`).
3. **Stage 3 — Closed-Loop Counterfactual Wargamer & UCB1 Self-Learning Posterior:** Simulates tactical shifts (`Kicks %`, `Tempo %`, `Discipline %`), verifies plays against the World Rugby Lawbook RAG engine, and visualizes UCB1 posterior win rates and expected gain (`m`).
4. **Stage 4 — Executive Tactical Dossier & 23-Man GNN Squads:** Generates downloadable coaching briefs contrasting pre-match assumptions against live film telemetry.

## Quickstart
```bash
pip install -r requirements.txt
streamlit run src/app/war_room.py
```
