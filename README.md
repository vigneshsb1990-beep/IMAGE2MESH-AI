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

Single-image 3D mesh reconstruction using the open-source TripoSR project.

## Space setup

- SDK: Gradio
- Python: 3.10.13
- App entry point: `app.py`
- For ZeroGPU, select ZeroGPU hardware in Space Settings when your account is eligible.

The app downloads the official TripoSR source repository into its container at startup. Model weights are fetched from `stabilityai/TripoSR` on first launch.

## Current scope

This starter creates a GLB mesh with vertex colors. It does not create a humanoid skeleton, skin weights, animation clips, or guaranteed PBR texture maps.
