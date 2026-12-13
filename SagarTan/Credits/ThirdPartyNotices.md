# Third-party notices

SagarTan downloads speech models from Hugging Face at the user's request and runs
them with code ported to Swift. The ported code and the models keep their licenses.

## Nara SAR

SagarTan's Nara SAR engine (`ASR/NaraAcoustic.swift`, `ASR/NaraDecoder.swift`,
`ASR/NaraEngine.swift`) is derived from Nara SAR's inference code
(`sar_acoustic.py`, `sar_decoder.py`, `sar_syllables.py`, `transcribe.py`).
Changes by the SagarTan authors: ported from Python to Swift on Apple's Accelerate
framework; the decoding recipe and settings are unchanged.

Powered by Nara SAR. https://huggingface.co/YeeNyunn/nara-sar — Apache License 2.0.

NOTICE (reproduced from the Nara SAR release):

    Nara SAR
    Copyright 2026 Nara contributors
    https://naraaudio.app
    
    Nara SAR is Nara's Burmese/English fine-tune of Meta omniASR-CTC-300M.
    Upstream model: https://huggingface.co/facebook/omniASR-CTC-300M
    Copyright 2025 Meta Platforms, Inc. and affiliates.
    The model is distributed under the Apache License, Version 2.0.
    
    This release includes Nara's fine-tuned acoustic weights, matching tokenizer,
    bilingual character language model, final CTC beam decoder and Burmese structural
    syllable rules. Original checkpoint tensors were repackaged losslessly into
    SafeTensors. The ONNX exports adapt the inference graph; the INT8 variant
    quantizes constant matrix multiplications and retains FP32 convolutions.
    
    The portable Torch architecture follows fairseq2's wav2vec2 implementation.
    Copyright (c) Meta Platforms, Inc. and affiliates.
    fairseq2 is MIT-licensed; see LICENSES/fairseq2-MIT.txt.
    
    ONNX Runtime is provided by Microsoft under the MIT license and is installed
    separately. Torch, NumPy, SafeTensors, SoundFile and their dependencies retain
    their own licenses. See THIRD_PARTY.md.
    
    This NOTICE preserves attribution and describes modifications. It does not
    add restrictions to the Apache License or require a particular product name.

### fairseq2 (wav2vec2 architecture followed by the Nara SAR acoustic model)

    MIT License
    
    Copyright (c) Meta Platforms, Inc. and affiliates.
    
    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:
    
    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.
    
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## Myanmar ASR

`ASR/ConformerCTC.swift` and `ASR/MelSpectrogram.swift` are a Swift port of
`model.py` and `transcribe.py` from freococo/myanmar_asr
(https://huggingface.co/freococo/myanmar_asr), Apache License 2.0.
Changes: ported from PyTorch to Swift on Accelerate; greedy CTC decoding as in the original.

## Raj 0.6B and Raj 1.7B

Raj 0.6B (https://huggingface.co/aungzaythant/Raj-0.6B) is an Apache License 2.0
fine-tune of Qwen3-ASR-0.6B. Raj 1.7B (https://huggingface.co/aungzaythant/Raj-1.7B) is an
Apache License 2.0 fine-tune of Qwen3-ASR-1.7B. The original Qwen materials keep their upstream license.
It runs on llama.cpp (https://github.com/ggml-org/llama.cpp), MIT License,
Copyright (c) 2023-2026 The ggml authors.

The full Apache License 2.0 text is at https://www.apache.org/licenses/LICENSE-2.0.

## Gemma 3 270M (fixing text)

SagarTan can download a fine-tuned version of Google's Gemma 3 270M instruction-tuned
model, as the GGUF `gemma-3-270m-burmese-fix-Q8_0.gguf` from
https://huggingface.co/saturngod/gemma-3-270m-burmese-fix-GGUF, and run it with llama.cpp
(`Antigravity/GemmaText.swift`) to fix dictated text.

This is a modified version of Gemma: SagarTan fine-tuned all of its weights on generated
pairs of dictated and typed Burmese and English text. Part of the Burmese sentences come
from Google's FLEURS dataset
(https://huggingface.co/datasets/google/fleurs, CC BY 4.0).

Gemma is provided under and subject to the Gemma Terms of Use found at
https://ai.google.dev/gemma/terms. Use of Gemma is also subject to the Gemma
Prohibited Use Policy at https://ai.google.dev/gemma/prohibited_use_policy.

## WeSpeaker CAM++ (speaker detection)

SagarTan's speaker detection (`Speakers/CAMPPlusEmbedder.swift`) runs the WeSpeaker
CAM++ speaker-embedding model from
https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus-LM, bundled with the app.

Model weights: trained by the WeSpeaker team (https://github.com/wenet-e2e/wespeaker)
on VoxCeleb, Apache License 2.0. SagarTan uses the weights unchanged (batch-norm
statistics are folded into the convolutions when loading; the training-only
classification layer is not used).

The network is ported to Swift on Apple's Accelerate framework from:

- wespeaker's CAM++ (`wespeaker/models/campplus.py`, `pooling_layers.py`),
  Apache License 2.0, Copyright (c) 2021 Hongji Wang, Shuai Wang and others.
- 3D-Speaker's CAM++ (https://github.com/modelscope/3D-Speaker), which wespeaker's
  version is based on, Apache License 2.0, Copyright (c) Alibaba, Inc. and its affiliates.

Changes by the SagarTan authors: ported from Python/PyTorch to Swift; the
checkpoint is read with a data-only pickle reader; clustering of embeddings into
speakers and segment splitting are SagarTan's own.

Reference: H. Wang et al., "CAM++: A Fast and Efficient Network for Speaker
Verification Using Context-Aware Masking", Interspeech 2023.

The full Apache License 2.0 text is at https://www.apache.org/licenses/LICENSE-2.0.

## WeSpeaker ResNet34 (speaker detection)

SagarTan's speaker detection (`Speakers/SpeakerEmbedder.swift`) runs the WeSpeaker
ResNet34 speaker-embedding model, downloaded on request from
https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM.

Model weights: trained by the WeSpeaker team (https://github.com/wenet-e2e/wespeaker)
on VoxCeleb, repackaged for pyannote.audio. Licensed under the Creative Commons
Attribution 4.0 International License (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/. SagarTan uses the weights unchanged
(batch-norm statistics are folded into the convolutions when loading).

The network and its Kaldi-style filterbank features are ported to Swift on Apple's
Accelerate framework from:

- wespeaker's ResNet (`wespeaker/models/resnet.py`, `pooling_layers.py`),
  Apache License 2.0, Copyright (c) 2021 Hongji Wang, Shuai Wang and others.
- pyannote.audio's `WeSpeakerResNet34` wrapper and feature extraction,
  MIT License, Copyright (c) 2020 CNRS.

Changes by the SagarTan authors: ported from Python/PyTorch to Swift; the
checkpoint is read with a data-only pickle reader; clustering of embeddings into
speakers and segment splitting are SagarTan's own.

Reference: H. Wang et al., "WeSpeaker: A Research and Production oriented Speaker
Embedding Learning Toolkit", ICASSP 2023.
