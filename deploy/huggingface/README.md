---
title: Chest X-ray Pneumonia Demo
emoji: 🫁
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Research demo, not a medical device
---

# Chest X-ray pneumonia demo (research prototype)

Streamlit demo of the frozen ResNet18 + DenseNet121 ensemble from
Project-DL (release v2), with a locked pooled-OOF threshold of 0.502235, drift warnings
and a Monitoring tab. This Space is deployed automatically from the `main`
branch by `.github/workflows/mlops.yml`.

No checkpoints are bundled, so the Space runs in `frozen_showcase` mode: the
four frozen showcase cases are served from stored ensemble outputs.

**Not a medical device. Not a substitute for clinical diagnosis.**
