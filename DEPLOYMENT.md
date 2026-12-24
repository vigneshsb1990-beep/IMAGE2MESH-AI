# Deployment and test checklist

1. Create a Hugging Face Space using the **Gradio** SDK (not Static).
2. Add these files to the Space repository root: `app.py`, `requirements.txt`, `mesh_processor.py`, and `README.md`.
3. Select ZeroGPU hardware in Space Settings only when it is offered to your account.
4. Open **Logs** and wait for dependency installation, TripoSR source download, and model initialization.
5. Open the app, press **Check backend**, then test one image at resolution 128 or 256.
6. If the build fails, copy the first meaningful error from the Logs.

## Notes

- `spaces` is imported before PyTorch and the model is loaded at module scope on `cuda`, following current Hugging Face ZeroGPU guidance.
- The official TripoSR Git repository is cloned into the Space container because its repository is source code rather than a conventional pip package.
- The official TripoSR requirements include `torchmcubes`, `xatlas`, and `moderngl`; native compilation may still fail on a particular Space runtime. A successful dependency build and actual inference test are still required.
- This app exports a GLB mesh with vertex colors. Rigging and animation are future separate stages.
