# EDGE_PLAN.md — Edge / Offline Deployment Strategy

## Overview

This document outlines how the ArvyaX wellness recommendation system could be deployed to run on mobile and on-device, covering model optimization, latency, and practical tradeoffs.

---

## Current Architecture

| Component | Model | Size (approx) | Latency (GPU) |
|---|---|---|---|
| Text encoder | RoBERTa-base | ~480 MB | ~50 ms |
| Metadata preprocessor | sklearn Pipeline | ~30 KB | <1 ms |
| Fusion classifier | Linear heads | ~2 MB | <1 ms |
| Decision engine | Rule-based | 0 (code only) | <1 ms |

**Total model footprint**: ~482 MB — far too large for mobile deployment.

---

## On-Device Deployment Plan

### Step 1: Model Distillation

Replace RoBERTa-base with a smaller student model:

| Option | Parameters | Size | Accuracy Tradeoff |
|---|---|---|---|
| DistilRoBERTa | 82M | ~330 MB | ~2-3% F1 drop |
| TinyBERT (4-layer) | 14.5M | ~60 MB | ~5-7% F1 drop |
| MobileBERT | 25M | ~100 MB | ~3-5% F1 drop |
| ONNX-quantized DistilRoBERTa | 82M (INT8) | ~85 MB | ~2-4% F1 drop |

**Recommended:** DistilRoBERTa with ONNX INT8 quantization → ~85 MB total, fits comfortably on mobile.

### Step 2: ONNX Export + Quantization

```python
from transformers import AutoModelForSequenceClassification
import torch

model = AutoModelForSequenceClassification.from_pretrained("distilroberta-base")
dummy_input = torch.randint(0, 1000, (1, 128))

torch.onnx.export(model, dummy_input, "model.onnx", opset_version=13)

# Post-training quantization
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic("model.onnx", "model_int8.onnx", weight_type=QuantType.QUInt8)
```

### Step 3: On-Device Runtime

| Platform | Runtime | Notes |
|---|---|---|
| Android | ONNX Runtime Mobile | Native Java/Kotlin bindings, ~5 MB runtime |
| iOS | Core ML (via coremltools) | Convert ONNX → Core ML, native Swift integration |
| Cross-platform | TensorFlow Lite | Requires model conversion from PyTorch → TF → TFLite |

**Recommended:** ONNX Runtime Mobile — supports PyTorch-trained models directly with minimal conversion.

### Step 4: Tokenizer Optimization

The RoBERTa tokenizer (SentencePiece BPE) runs natively on-device:
- Use `tokenizers` library (Rust-based, ~2 MB)
- Pre-compile vocabulary into a flat binary for faster loading
- Max sequence length: 64 tokens (reflections are short — median 11 words)

---

## Latency Estimates

| Component | Desktop (CPU) | Mobile (Snapdragon 8 Gen2) | Mobile (A16 Bionic) |
|---|---|---|---|
| Tokenization | ~2 ms | ~5 ms | ~3 ms |
| Text model (INT8) | ~30 ms | ~80 ms | ~50 ms |
| Metadata processing | <1 ms | ~1 ms | ~1 ms |
| Decision engine | <1 ms | <1 ms | <1 ms |
| **Total** | **~35 ms** | **~90 ms** | **~55 ms** |

All well under the 200 ms threshold for real-time responsiveness.

---

## Offline Capability

The system can work **fully offline** since:
- All model weights are stored locally (no API calls to hosted LLMs)
- Decision engine is pure rule-based code
- Tokenizer vocabulary bundled with the app
- No internet required for predictions

### On-Device Storage Requirements

| Asset | Size |
|---|---|
| Quantized ONNX model | ~85 MB |
| Tokenizer vocabulary | ~2 MB |
| Decision engine code | <50 KB |
| **Total** | **~87 MB** |

This is comparable to a typical mobile app install.

---

## Key Tradeoffs

### Accuracy vs Size
- Full RoBERTa-base: best accuracy (~67% F1) but 480 MB
- Distilled + quantized: ~85 MB with ~3-4% F1 loss → acceptable for a wellness guide where directional accuracy matters more than precision

### Latency vs Quality
- Shorter max sequence length (64 vs 128 tokens) reduces latency ~40% with minimal quality loss since reflections are typically short
- MC Dropout uncertainty requires multiple forward passes — on mobile, reduce to 3 passes (vs 10 on server) as a compromise

### Privacy
- Full on-device processing = zero data leaves the phone
- No server logs, no API calls, complete user privacy
- This is a major advantage for a mental wellness application

### Battery Impact
- Single inference: negligible battery impact
- Continuous monitoring: consider batching predictions or using a timer-based approach (e.g., only predict when user submits a reflection)

---

## Deployment Architecture

```
┌──────────────────────────────┐
│       Mobile App (UI)        │
│  ┌────────────────────────┐  │
│  │   Reflection Input     │  │
│  │   Context Signals UI   │  │
│  └────────┬───────────────┘  │
│           │                  │
│  ┌────────▼───────────────┐  │
│  │  Tokenizer (Rust/BPE)  │  │
│  └────────┬───────────────┘  │
│           │                  │
│  ┌────────▼───────────────┐  │
│  │  ONNX Runtime Mobile   │  │
│  │  (INT8 Quantized)      │  │
│  └────────┬───────────────┘  │
│           │                  │
│  ┌────────▼───────────────┐  │
│  │  Decision Engine       │  │
│  │  (Rule-based, local)   │  │
│  └────────┬───────────────┘  │
│           │                  │
│  ┌────────▼───────────────┐  │
│  │  Supportive Message    │  │
│  │  (Template-based)      │  │
│  └────────────────────────┘  │
│         100% On-Device       │
│         Zero Data Leakage    │
└──────────────────────────────┘
```

---

## Future Optimizations

1. **Federated learning:** train model improvements across users without sharing raw data
2. **Adaptive models:** fine-tune on-device using a user's own reflection history
3. **Model caching:** pre-compute embeddings for common phrases to skip transformer inference
4. **Wake-word triggers:** only run the full pipeline when the user is actively journaling
