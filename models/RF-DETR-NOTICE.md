# RF-DETR Seg Small

Copyright 2025 Roboflow, Inc. Roboflow distributes RF-DETR Seg Small and its pretrained instance-segmentation weights under the Apache License, Version 2.0. [Upstream repository](https://github.com/roboflow/rf-detr) · [Model licensing](https://roboflow.com/model-licenses/rf-detr) · [Included license](Apache-2.0-LICENSE.txt)

PhoSca fine-tuned the pretrained model to segment mounted photographic prints, then exported the changed weights at 480 × 480 input resolution with `rfdetr` 1.12.1. The ONNX graph `album-prints-v33.onnx` references its adjacent `album-prints-v33.weights` file. Both files contain model parameters in their original export precision. [PhoSca model manifest](manifest.json)

The starting checkpoint is Roboflow's `rf-detr-seg-small.pt`, SHA-256 `6de3da31b2572cac214a1c76cce4a92a13966d56390ac2b3a3de9a8dc2b2bca3`. The upstream registry identifies this download by MD5 `0a2a3006381d0c42853907e700eadd08`. [Upstream checkpoint](https://repo.roboflow.com/rfdetr/rf-detr-seg-s-ft.pth)

PhoSca further fine-tuned the physical-print model on 784 training pages for camera captures. The resulting `album-prints-camera.onnx` uses the adjacent `album-prints-camera.weights`. Five CC0 materials from Poly Haven supplied the work surfaces for the camera scenes. Both detectors run locally. [Poly Haven license](https://polyhaven.com/license)
