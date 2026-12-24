---
title: IMAGE2MESH AI
emoji: 🧊
colorFrom: blue
colorTo: indigo
sdk: gradio
python_version: "3.10.13"
app_file: app.py
pinned: false
---

# IMAGE2MESH AI

Convert a single reference image into a downloadable 3D mesh (GLB) using TripoSR.

## Deployment notes

- This is a **Gradio Python application**, not a Static Space.
- ZeroGPU hosting requires an eligible Hugging Face account and selecting **ZeroGPU** in the Space hardware settings.
- This configuration selects the Gradio SDK and application entry point; it does **not** grant GPU access or select hardware automatically.
- The current inference code and dependency set still need a successful Space build and real inference test before this project is considered operational.
- TripoSR produces a reconstructed mesh. This starter project does not yet provide a production-ready humanoid rig, animation clips, or guaranteed embedded PBR textures.

See [DEPLOYMENT.md](DEPLOYMENT.md) for setup and troubleshooting.
