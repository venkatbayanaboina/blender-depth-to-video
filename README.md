# Text + Blender depth map → video

**Shrinking LTX-2.5 for scene-controlled talking video: experiments, results and failures**

## Abstract

Large video models need powerful GPUs, and text alone gives little control over where things are and how they move. We study whether [LTX-2.5](https://github.com/Lightricks/LTX-2), a 22-billion-parameter model for video and sound, can be made smaller, follow a Blender scene, and still show a person speaking with matching lips.

We find that 30% of its parameters only handle sound. Removing them cuts the model file from 12.0 to 8.7 GB and peak GPU memory by 25%, with no visible loss in the three clips we compared. Removing whole blocks of the network works far less well: damage is visible at 8 of 48 blocks, and the picture collapses at 12. We also find that ranking blocks one at a time gives a misleading picture of which ones can go together.

With an existing depth add-on and a separate lip-sync step, the smaller model turns a simple Blender scene, a text prompt and a voice recording into a talking video, using at most 9.74 GB of GPU memory. No training was needed. We also report what failed, because it may save others time.

**What this project offers**

- The smaller model itself, [ready to download from Hugging Face](https://huggingface.co/venkatnani2750/LTX-2.5-video-only-GGUF)
- A tool that removes the audio part of LTX-2.5 and leaves the video weights untouched
- A measured ranking of all 48 blocks, with clips showing what happens when they are removed
- A Blender exporter and one notebook that go from a 3D scene to a finished talking video
- The raw results, the script that draws every graph, and a list of everything that went wrong

*This is an independent project with small tests. It is not peer-reviewed, and it is not connected to Lightricks, ByteDance or the makers of the other models used.*

**For education and research only, not for commercial use.** See [licences and permitted use](#licences-and-permitted-use).

![Blender depth, video before lip sync, video after lip sync](docs/images/talking.jpg)

*Left: depth map from Blender. Middle: generated video. Right: after lip sync. AI-generated; not a real person.*

**Download the model:** [LTX-2.5-video-only-GGUF on Hugging Face](https://huggingface.co/venkatnani2750/LTX-2.5-video-only-GGUF) (8.7 GB)

**Watch:** [talking video, depth strength 0.7](out/talking_results/talking_depth70_final.mp4) · [talking video, depth strength 1.0](out/talking_results/talking_depth100_final.mp4)

## Key results

| Question | Answer |
|---|---|
| Can the model be smaller without a clear quality loss? | **Yes.** Removing its audio part cut the file from 12.0 to 8.7 GB (about 27%) and peak GPU memory from 12.55 to 9.38 GB (25%). |
| Can it be cut further by removing blocks? | **Not without damage.** 4 of 48 removed looked nearly intact, 8 looked hazy and 12 broke the picture. We kept all 48. |
| Can it follow a Blender scene? | **Yes, in the two scenes tested**, with a ready-made add-on and no training. |
| Can it talk without its audio part? | **Yes, with a separate lip-sync step** that needs 6.91 GB. |
| Does it fit on an 8 GB GPU? | **Not yet.** The full system peaks at 9.74 GB. |

**Contents:** [How it works](#how-it-works) · [What we tried](#what-we-tried) · [Setup](#experiment-setup) · [1. Audio](#experiment-1-remove-the-audio-part) · [2. Memory crash](#experiment-2-fix-the-memory-crash) · [3. Blocks](#experiment-3-remove-blocks) · [4. Depth](#experiment-4-follow-a-blender-scene) · [5. Lips](#experiment-5-match-the-lips) · [Failures](#everything-that-went-wrong) · [Limits](#limits) · [Run it](#run-it-yourself) · [Licences](#licences-and-permitted-use)

## How it works

![Diagram of the system: three inputs, two models, one finished video](docs/charts/pipeline.svg)

- **The Blender depth map** decides where things are, how they move and where the camera goes.
- **The text** decides how everything looks.
- **The voice** drives the lips and becomes the sound.

## What we tried

![Timeline of ten steps, showing which worked, which were solved and which failed](docs/charts/journey.svg)

## Experiment setup

| | |
|---|---|
| **Model** | LTX-2.5, distilled version (8 steps), compressed by Unsloth (`UD-Q3_K_XL`). It is called 22B; we counted 21.0 billion parameters |
| **GPU** | One NVIDIA T4 with 15.6 GB, on Google Colab |
| **Clips** | 768×448, 97 frames, about 4 seconds |
| **Fair comparison** | Same prompt, same settings and same starting noise (seed 42) for every version |
| **Sharpness** | How much fine detail each frame has |
| **Motion** | How much the picture changes from one frame to the next |
| **Change in the answer** | How far the model's output moves from the full model's output (0 = identical) |

The raw numbers are in [docs/results](docs/results), and [docs/make_charts.py](docs/make_charts.py) draws every graph on this page.

## Experiment 1: remove the audio part

**Idea.** LTX-2.5 makes video and sound together. We only need the video, so how much of the model is there just for sound?

![30 percent of the model's parameters only handle audio](docs/charts/model_parts.svg)

Almost a third. We wrote [a tool](tools/remove_audio.py) that removes those weights and leaves the video weights untouched.

![File sizes with and without the audio part](docs/charts/model_size.svg)

*We built and tested only the smallest version (12.0 → 8.7 GB). The other sizes are worked out from the file headers.*

**Result: no clear loss of quality.**

![Sharpness and motion scores with and without audio](docs/charts/audio_scores.svg)

![Three clips made with and without the audio part](docs/images/audio_removed.jpg)

*Left: original. Right: audio part removed.*

- **The pictures differ, but neither side is worse.** Sound influences the picture in the original, so removing it changes the result.
- **Control test.** The original with its sound switched off gave *exactly* the same output as the smaller model (difference 0.0). So cutting the weights did no harm of its own.
- **The speed gain comes from not making sound.** The original with its sound off took 481 seconds and the smaller model 485. Removing the weights saves memory, not time.
- **Shared weakness.** Faces of people walking quickly smear in *both* versions.

## Experiment 2: fix the memory crash

**Problem.** The first real run stopped before finishing one clip:

```text
OutOfMemoryError: CUDA out of memory. Tried to allocate 44.00 MiB.
GPU 0 has a total capacity of 14.56 GiB of which 31.81 MiB is free.
```

**Cause.** The model itself needed only 11.3 GB. But PyTorch's memory-saving attention does not accept the model's number format (bfloat16) on a T4. PyTorch silently switched to a version that stores a huge table, several GB for one clip. Our earlier tests used tiny clips, so they missed it.

**Fix.** Convert the numbers to float32 for the attention step only ([tools/ltx_gguf.py](tools/ltx_gguf.py)).

![Peak GPU memory of each version and step](docs/charts/memory.svg)

*The smaller model peaked at 9.38 GB in this comparison and at 8.88 GB in the later block test. We did not look into the difference.*

## Experiment 3: remove blocks

**Idea.** The model passes the picture through 48 blocks in a row. If some matter little, removing them would save more memory and time.

**Step 1: rank the blocks.** We skipped each block in turn, with 6 prompts, and measured how much the answer changed.

![How much each of the 48 blocks matters](docs/charts/block_importance.svg)

No block is free. Even the least important one changes the answer by about 17%.

**Step 2: remove several together.** We compared our ranking with simply removing evenly spaced blocks.

![Change in the answer as more blocks are removed](docs/charts/blocks_removed.svg)

**Step 3: make real clips.**

| All 48 blocks | 4 removed | 8 removed | 12 removed |
|---|---|---|---|
| ![](docs/images/blocks_talking_0.jpg) | ![](docs/images/blocks_talking_4.jpg) | ![](docs/images/blocks_talking_8.jpg) | ![](docs/images/blocks_talking_12.jpg) |
| ![](docs/images/blocks_walking_0.jpg) | ![](docs/images/blocks_walking_4.jpg) | ![](docs/images/blocks_walking_8.jpg) | ![](docs/images/blocks_walking_12.jpg) |
| Clear | Nearly intact | Hazy, grainy, stiffer face | Broken |

| Blocks removed | Model on GPU | Time, talking clip | Sharpness, walking clip | Verdict |
|---|---|---|---|---|
| 0 | 8.16 GB | 442 s | 12.95 | **Kept** |
| 4 | 7.57 GB | 403 s | 15.75 | Small saving, small loss |
| 8 | 6.95 GB | 365 s | 22.98 | Visible damage |
| 12 | 6.30 GB | 329 s | 19.12 | Unusable |

**Why it failed, and what it taught us**

- **Scoring blocks one at a time is misleading.** At 12, our ranking removed blocks 37 to 44 all in a row and did *worse* than evenly spaced removal. Neighbouring blocks seem to cover for each other, so losing one is fine but losing all eight is not.
- **A higher sharpness score is not a better picture.** With 8 blocks removed, sharpness rose by 77%, but the clip was only grainier. Always look at the video too.
- **The trade was not worth it.** The 8.7 GB model already fits the GPU, so we kept all 48 blocks. Going further would need retraining, which we did not do.

## Experiment 4: follow a Blender scene

**Wrong assumption.** At first we expected to have to train a depth add-on on a rented GPU, because we found none for LTX-2.5. Then we checked [the one made for LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control): all 480 of its layers match our smaller model. It is only 0.65 GB and needs no training.

![Blender depth map, generated video, and depth outlines drawn over the video](docs/images/depth_control.jpg)

*One Blender scene, two prompts. The green lines are the edges of the depth map, drawn over the video.*

- **It follows the scene.** The car and buildings sit on the Blender outlines in the frames we checked.
- **One scene can give many looks.** Only the text changed between sunset and snow.
- **Cost:** peak memory rises to 9.74 GB, and a clip takes about 11 minutes.
- **Small flaws:** the number plate is unreadable, the car's mirror changes side as the camera moves, and marks on the ground drift.

![Average time per clip](docs/charts/time.svg)

## Experiment 5: match the lips

**Problem.** Without its audio part, the model cannot hear speech, so its lips cannot match any words.

**Solution.** We animated the mouth in Blender from the loudness of a voice recording, then ran a separate lip-sync model, [LatentSync 1.5](https://github.com/bytedance/LatentSync), on the finished video. The newer version 1.6 needs 18 GB, too much for this GPU. We also changed how 1.5 loads: straight to the GPU in half precision, because its own loader needs about 10 GB of ordinary memory.

**Result**

- **A very simple Blender head became a realistic face**, and the head shape follows the depth map.
- **The lips close where they should**, for example on the "m" of "welcome" and the "b" of "beautiful". We checked this frame by frame.
- **Depth strength 0.7 looked slightly better than 1.0**, with a little more skin detail and the same head shape.
- **Weak points:** the mouth is slightly softer and opens less wide than before, with small jumps at a few moments because the tool works in 16-frame pieces.

![Where the time goes for one talking clip](docs/charts/time_split.svg)

## Everything that went wrong

| What happened | Why | What we did | Lesson |
|---|---|---|---|
| Freezing layers and dropout did not shrink anything | Both only matter during training. Every layer still runs when making a video | Looked for parts to remove instead | Check what a method really saves first |
| Kaggle's GPU queue: place 2,715, still waiting after 4 hours | Free GPUs are shared | Moved to Colab | Have a second place to run |
| "No GPU" error on Kaggle | The machine we got had no GPU | The notebook checks first and stops early | Fail before a 44 GB download, not after |
| TPU was not an option | LTX's code is written for NVIDIA GPUs | Stayed with a GPU | Check hardware support early |
| Download looked stuck at 22.8 of 26.3 GB | It had finished. The counter shows data sent, not file size | Waited | Read the second progress line |
| Out of memory on the first real clip | A silent switch to memory-hungry attention | Fixed the loader | Test at full size, not only with tiny clips |
| Rerunning a crashed cell can run out of memory again | The old model can still be on the GPU | The notebook now detects it and says to restart | Clean up before retrying |
| Removing blocks damaged the video | No block is free, and neighbours cover for each other | Kept all 48 | Rank again after every removal |
| Peak memory did not fall when blocks were removed | Our test skipped the blocks but left them on the GPU | Reported the model's size instead | Know what a number measures |
| Skin looked slightly pink after lip sync | The tool dropped the label that says how colours are stored | Put the label back, with no new video needed | Compare colours before and after every step |

## Limits

- **Few tests.** Three clips compared for audio removal, two for block removal, and two Blender scenes, with one seed each. These are good first results, not proof.
- **Quality was judged by eye and with two simple scores.** There was no viewer study and no standard benchmark.
- **Short and small.** Clips are about 4 seconds at 768×448.
- **Not for 8 GB GPUs yet.** The peak is 9.74 GB. Loading the model in parts could fix this, but it is untested.
- **Not tested:** full bodies, several people, fast movement with depth control, and real voices.

## Run it yourself

**Get the model**

Notebooks 04 and 05 download it for you. To get the file on its own:

```python
from huggingface_hub import hf_hub_download

path = hf_hub_download("venkatnani2750/LTX-2.5-video-only-GGUF", "ltx-2.5-video-only-UD-Q3_K_XL.gguf")
```

**Make the talking video**

1. Open [notebooks/05_talking_video.ipynb](notebooks/05_talking_video.ipynb) in Colab.
2. Choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
3. Allow Google Drive. When it asks for files, choose `out/talking.zip` and `voice/hello.wav` together.
4. Results are saved in the Drive folder `ltx_talking_video`. The first full run took about an hour, including downloads.

If it stops, run all cells again. Finished clips are kept.

**Use your own Blender scene**

```bash
blender -b my_scene.blend --python blender/export_depth.py -- --out out/my_clip
```

Upload `out/my_clip.zip` to notebook 04 (video only) or 05 (talking). For notebook 05, add `--fps 25`, and keep the face large, facing the camera and visible in every frame.

**Rebuild the two test scenes**

```bash
mkdir -p scenes
blender -b --factory-startup --python blender/make_demo_scene.py -- scenes/demo.blend
blender -b --factory-startup --python blender/make_talking_scene.py -- scenes/talking.blend voice/hello.wav
```

## What is in here

| Path | What it does |
|---|---|
| `notebooks/01_baseline.ipynb` | Early plan with a smaller model, Wan2.1-VACE-1.3B, before we chose LTX-2.5 |
| `notebooks/02_ltx_without_audio.ipynb` | Experiments 1 and 2 |
| `notebooks/03_rank_blocks.ipynb` | Experiment 3 |
| `notebooks/04_depth_to_video.ipynb` | Experiment 4: Blender depth + text → video |
| `notebooks/05_talking_video.ipynb` | Experiment 5: Blender depth + text + voice → talking video |
| `notebooks/06_upload_model.ipynb` | Makes the 8.7 GB model and puts it on your own Hugging Face page |
| `space/` | A web page for a free Hugging Face Space (ZeroGPU): text and an optional Blender depth map → clip. Not yet run on a real GPU |
| `blender/` | Exports depth maps and builds the test scenes |
| `tools/` | Audio removal, model loader, depth control, block ranking and lip sync |
| `docs/` | Measured results, graphs and pictures for this page |

Each notebook contains its own copy of the tools it uses and downloads the models it needs. No model files are stored here: our smaller model is on [Hugging Face](https://huggingface.co/venkatnani2750/LTX-2.5-video-only-GGUF).

## Licences and permitted use

> **This project is for education and research only. It is not for commercial use.**
> Please do not sell it, or use its code or videos in a paid product or service.

We did not train any of the models below. Each one belongs to its owners and keeps its own licence, which you accept when you use it. Our video-only version is a changed copy of LTX-2.5, so it keeps LTX's licence too. Our educational purpose does not replace those licences.

| What we use | What for | Licence | Commercial use under its own licence |
|---|---|---|---|
| [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) by Lightricks | Makes the video | [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x) | Paid licence needed for companies with $10 million or more in yearly revenue |
| [Compressed LTX-2.5](https://huggingface.co/unsloth/LTX-2.5-GGUF) by Unsloth | The smaller file we start from | [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x) | Same as LTX-2.5 |
| [Our video-only version](https://huggingface.co/venkatnani2750/LTX-2.5-video-only-GGUF) | The 8.7 GB file with the audio part removed | [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x) | Same as LTX-2.5 |
| [Depth add-on](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control) by Lightricks | Follows the Blender depth map | [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) | Paid licence needed for companies with $10 million or more in yearly revenue |
| Text encoder (Google's Gemma 4 12B, adapted by Lightricks) | Reads the prompt | Comes with LTX-2.5, under its licence. Google's original is Apache 2.0 | Same as LTX-2.5 |
| [LTX-2 code](https://github.com/Lightricks/LTX-2) by Lightricks | Runs the video model | [Apache 2.0](https://github.com/Lightricks/LTX-2/blob/main/LICENSE) | Allowed |
| [LatentSync code](https://github.com/bytedance/LatentSync) by ByteDance | Lip sync | [Apache 2.0](https://github.com/bytedance/LatentSync/blob/main/LICENSE) | Allowed |
| [LatentSync 1.5 model](https://huggingface.co/ByteDance/LatentSync-1.5) by ByteDance | Lip sync | OpenRAIL++ | Allowed, with rules against harmful use |
| [InsightFace models](https://github.com/deepinsight/insightface#license) | Find the face for lip sync | Non-commercial research only (its code is MIT) | **Not allowed** |
| [Whisper](https://github.com/openai/whisper) by OpenAI | Listens to the voice for lip sync | [MIT](https://github.com/openai/whisper/blob/main/LICENSE) | Allowed |
| [Image decoder](https://huggingface.co/stabilityai/sd-vae-ft-mse) by Stability AI | Draws the mouth area for lip sync | MIT | Allowed |
| [DeepCache](https://github.com/horseee/DeepCache) | Makes lip sync faster | [Apache 2.0](https://github.com/horseee/DeepCache/blob/master/LICENSE) | Allowed |
| [Wan2.1-VACE-1.3B](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers) by Wan-AI | Notebook 01 only | Apache 2.0 | Allowed |
| macOS system voice by Apple | The test voice, `voice/hello.wav` | Apple's macOS licence | **Not allowed** (personal, non-commercial use only) |

This table is a summary, not legal advice. The full licences are what count, and they also list harmful uses that are not allowed.

**Using it responsibly**

- **No model files are stored in this repository.** The notebooks download our smaller model from [our Hugging Face page](https://huggingface.co/venkatnani2750/LTX-2.5-video-only-GGUF) and the others from their owners.
- **The videos and pictures of people here are AI-generated.** They carry no hidden AI mark (LTX's marking tool is optional and we did not use it), so say so whenever you share them.
- **Use a real person's face or voice only with their permission.**
