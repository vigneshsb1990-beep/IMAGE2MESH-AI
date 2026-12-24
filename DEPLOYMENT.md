# IMAGE2MESH AI — deployment checklist

## 1. Create the Space

1. Create a new Hugging Face Space.
2. Select **Gradio** as the SDK. Do not select Static.
3. Choose public or private visibility as you prefer.
4. Once eligible, open **Settings → Hardware** and select **ZeroGPU** if it is offered.

The README front matter configures Gradio and points to `app.py`. It does not automatically assign ZeroGPU hardware.

## 2. Files expected at the Space root

- `app.py`
- `inference_engine.py`
- `mesh_processor.py`
- `requirements.txt`
- `README.md`

Upload these files to the Hugging Face Space repository, or connect the Space to the GitHub repository if that option is available in the Space settings.

## 3. First deployment test

After the files are in the Space:

1. Open the **Logs** tab.
2. Wait for the build to finish.
3. If the build fails, copy the first dependency/build error (not only the final line).
4. If it builds, open the app and press **Check backend**.
5. Only then test one small reference image at the default mesh resolution.

## 4. Important current limitations

- A successful Python build does not prove that TripoSR inference works.
- The current `inference_engine.py` loads the model lazily inside the GPU call. Current ZeroGPU guidance recommends loading models at module scope and placing them on `cuda`; this implementation needs a compatibility review before relying on it for production.
- TripoSR and its native mesh dependencies may require version adjustments for the current ZeroGPU PyTorch/Python runtime. Do not assume the current `requirements.txt` will build without changes.
- GLB export is implemented, but embedded textures, humanoid skeletons, skin weights, and animation clips are not implemented by this starter pipeline.

## 5. Free ZeroGPU eligibility

Hugging Face currently states that free personal accounts in good standing need a verified email and must be more than 30 days old to host up to two ZeroGPU Spaces. Availability is controlled by Hugging Face and can change. Do not purchase a paid plan just to follow this checklist.

Official references:
- https://huggingface.co/docs/hub/spaces-zerogpu
- https://huggingface.co/docs/hub/spaces-config-reference
- https://huggingface.co/docs/hub/spaces-sdks-gradio
