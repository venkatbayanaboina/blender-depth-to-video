---
title: Text + Blender Depth to Video
emoji: 🎬
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.13.0
python_version: "3.12"
app_file: app.py
pinned: false
license: other
license_name: ltx-2.x-community-license-agreement
license_link: https://huggingface.co/venkatnani2750/LTX-2.5-video-only-GGUF/blob/main/LICENSE
short_description: Silent clips from text and a Blender depth map
startup_duration_timeout: 1h
models:
- venkatnani2750/LTX-2.5-video-only-GGUF
- unsloth/LTX-2.5-GGUF
- Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control
---

# Text + Blender depth map → video

A web page for [our smaller LTX-2.5](https://huggingface.co/venkatnani2750/LTX-2.5-video-only-GGUF). It makes silent clips of up to 4 seconds from text, and can follow a depth map from a Blender scene.

Code, experiments and failures: [github.com/venkatbayanaboina/blender-depth-to-video](https://github.com/venkatbayanaboina/blender-depth-to-video)

**For education and research only.** The clips are AI-generated, so say so when you share them. The models keep their own licences: the LTX-2.x Community License for the video model and text encoder, and the LTX-2 Community License for the depth add-on. By using this page you accept them, including their use restrictions.
