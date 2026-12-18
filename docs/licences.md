# Licences: what we ship, and what is still open

Written 18 December 2026. This is the file to read before claiming any component
is cleared for commercial use.

## The human parser, and why it was replaced

FASHN VTON v1.5's weights are Apache-2.0. The pipeline it ships imports
`fashn_human_parser`, which is a SegFormer fine-tune under the NVIDIA Source Code
License. That licence's own LICENSE file says use is permitted "non-commercially",
and defines non-commercial as "for research or evaluation purposes only". A
"segmentation-free" flag on the Space is not evidence that the parser is never
loaded: the import happens at pipeline construction.

The replacement is `src/tryon_studio/engines/seg_parser.py`: MediaPipe Selfie
Segmenter for the person mask, MediaPipe Pose Landmarker for anatomy, and our own
rules for which label belongs where.

### Evidence for the MediaPipe weights

- Source: https://github.com/google-ai-edge/mediapipe/issues/6404 (opened 13
  November 2026, closed 3 December 2026). A maintainer answer states: "the
  MediaPipe Selfie Segmenter models (square and landscape), including the
  pretrained weights, are released under the Apache License 2.0. You can ship them
  in a paid, closed-source application, either as the original TFLite files or
  converted to another format such as ONNX. The only requirements are the standard
  Apache 2.0 terms: include a copy of the license and keep the attribution/NOTICE."
- This is a maintainer statement in an issue thread, not a licence file sitting
  next to the weights. It is good evidence and it is not the same thing as a
  LICENSE file; if a customer's legal team asks, the thread is the citation.
- Apache-2.0 obligations we must keep: ship a copy of the licence, and keep the
  attribution/NOTICE.

### Open question: training data

The Selfie Segmenter model card ("MediaPipe Selfie Segmentation", 6 May 2021)
says the model was trained on images "including consented images of people using
a mobile AR application" and that most images came from smartphone cameras. It
does not name the rest of the training data. That is a provenance question, not a
licence one, and it is recorded here as open rather than cleared.

## Status of the rest of the stack

- SDXL base 1.0 and SDXL inpainting 0.1: CreativeML Open RAIL++-M. Commercial use
  permitted; the paragraph 5 use restrictions and Attachment A travel downstream
  to anyone who receives the weights, and section III requires we pass them on.
- IP-Adapter (code and weights), DWPose, MediaPipe, diffusers, transformers:
  Apache-2.0.
- CLIP ViT-H-14 (laion2B-s32B-b79K): MIT.
- PyTorch: BSD-3-Clause (GitHub reports the licence as NOASSERTION; the LICENSE
  file is BSD-3).
- IDM-VTON: CC BY-NC-SA 4.0, non-commercial. It is the demo engine behind the
  closed gate, and nothing it produces may be sold.
