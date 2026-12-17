---
title: Drive Failure Risk
emoji: 💽
colorFrom: yellow
colorTo: gray
sdk: static
pinned: false
license: mit
short_description: 30-day drive failure risk from SMART values (LightGBM, ONNX)
---

Static demo for [drive-failure-predictor](https://github.com/sanjana-singamsetty/drive-failure-predictor).
Type a drive's SMART values today, 7 days ago and 30 days ago; the LightGBM model trained on Backblaze
drive stats runs in the browser (ONNX Runtime Web) and says whether it would raise an alert.
