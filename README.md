# Text + Blender depth map → video, on a free Colab GPU

A smaller version of [LTX-2.5](https://github.com/Lightricks/LTX-2) (22B) that makes video from a text prompt and a depth map exported from Blender. It can also match the lips to a voice recording.

- **Blender depth map** decides where things are, how they move and where the camera goes.
- **Text** decides how it looks.
- **Voice** (optional) drives the lips and becomes the sound.

![Blender depth, video before lip sync, video after lip sync](docs/talking.jpg)

*Left: depth map from Blender. Middle: generated video. Right: after lip sync. AI-generated; not a real person.*

Finished videos: [depth strength 0.7](out/talking_results/talking_depth70_final.mp4), [depth strength 1.0](out/talking_results/talking_depth100_final.mp4)

## Results

Measured on Colab's free T4 (15.6 GB) at 768×448, 97 frames (about 4 seconds).

| Version | Model file | Peak GPU memory | Time per clip |
|---|---|---|---|
| Compressed LTX-2.5 with audio | 12.0 GB | 12.55 GB | about 9 min |
| **Audio part removed** | **8.7 GB** | **8.88 GB** | about 7–8 min |
| Audio part removed + Blender depth | 8.7 GB + 0.65 GB | 9.74 GB | about 11 min |
| Lip sync (separate step) | – | 6.91 GB | 2–3 min |

- Removing the audio part caused no visible loss in the three clips compared.
- Removing some of the 48 blocks was also tested. With 4 removed the video looked nearly intact, with 8 it turned hazy, and with 12 it fell apart. **All 48 blocks are kept** so the picture stays clear.

## Make a talking video

1. Open [notebooks/05_talking_video.ipynb](notebooks/05_talking_video.ipynb) in Colab.
2. Choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
3. Allow Google Drive. When it asks for files, choose `out/talking.zip` and `voice/hello.wav` together.
4. Results are saved in the Drive folder `ltx_talking_video`. The first full run took about an hour, including downloads.

If it stops, run all cells again. Finished clips are kept.

## Use your own Blender scene

```bash
blender -b my_scene.blend --python blender/export_depth.py -- --out out/my_clip
```

Upload `out/my_clip.zip` to notebook 04 (video only) or 05 (talking). For notebook 05, add `--fps 25`, and keep the face large, facing the camera and visible in every frame.

To rebuild the two test scenes:

```bash
mkdir -p scenes
blender -b --factory-startup --python blender/make_demo_scene.py -- scenes/demo.blend
blender -b --factory-startup --python blender/make_talking_scene.py -- scenes/talking.blend voice/hello.wav
```

## What is in here

| Path | What it does |
|---|---|
| `notebooks/01_baseline.ipynb` | Early baseline with a smaller model, Wan2.1-VACE-1.3B |
| `notebooks/02_ltx_without_audio.ipynb` | Compares LTX-2.5 with and without its audio part |
| `notebooks/03_rank_blocks.ipynb` | Tests which blocks matter least |
| `notebooks/04_depth_to_video.ipynb` | Blender depth + text → video |
| `notebooks/05_talking_video.ipynb` | Blender depth + text + voice → talking video |
| `blender/` | Exports depth maps and builds the test scenes |
| `tools/` | Audio removal, model loader, depth control, block ranking and lip sync |

The notebooks contain their own copy of the tools they use, so each one runs by itself. They download the models; no model files are stored here.

## Limits

- Depth control has been tested on two simple scenes only: a car on a street and one talking head.
- Clips are about 4 seconds at 768×448.
- It needs about 9.7 GB of GPU memory, so it does not fit on an 8 GB GPU yet.
- After lip sync the mouth is slightly softer, with small jumps at a few moments.

## Licences of the parts it uses

- **LTX-2.5 and its depth add-on:** LTX-2.x Community License.
- **LatentSync 1.5:** code Apache 2.0, model OpenRAIL++.
- **InsightFace's face finder models** (used for lip sync): non-commercial research only.
- `voice/hello.wav` was made with a macOS system voice, for testing only.

Use a real person's face or voice only with their permission.
