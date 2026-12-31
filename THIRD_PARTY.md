# Third-party components

| Component | Use | License |
|---|---|---|
| [OpenFX](https://github.com/AcademySoftwareFoundation/openfx) 1.5.1 headers | plug-in API, in `third_party/openfx` | BSD-3-Clause |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) 1.23 | runs the depth network, in the bundle | MIT |
| [DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4) 1.15.4 | GPU inference on Windows, in the bundle | Microsoft Software License Terms, redistributable |
| [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2) ([ONNX export](https://huggingface.co/onnx-community/depth-anything-v2-small)) | depth network, in the bundle | Apache-2.0 |

Only the *Small* Depth Anything V2 model is Apache-2.0. The Base and Large models are
CC-BY-NC-4.0 and must not be shipped with a commercial product.
