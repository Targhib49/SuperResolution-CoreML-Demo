# CoreML Super-Resolution Demo

A demonstration of PyTorch to CoreML model conversion for image super-resolution on iOS/macOS, built as a portfolio piece for freelance ML engineering work.

## Overview

This project demonstrates:

- **PyTorch → CoreML conversion** with FP16 optimization
- **Swift integration** using CoreML framework (no Vision framework dependency)
- **Real-time performance monitoring** (inference time, memory usage)
- **Apple Neural Engine optimization** for M1/M2/M3 devices

## Project Structure

```
SuperResolution-CoreML-Demo/
├── python_conversion/
│   ├── convert_to_coreml.py       # PyTorch → CoreML converter
│   ├── requirements.txt            # Python dependencies
│   └── SuperResolution.mlpackage   # Generated CoreML model (2× upscaling)
└── SuperResolutionDemo/            # iOS/macOS Xcode project
    ├── SuperResolutionProcessor.swift  # CoreML inference handler
    └── ContentView.swift               # SwiftUI interface
```

## Tech Stack

**ML Pipeline:**

- PyTorch 2.0+ for model architecture
- CoreML Tools 7.0+ for conversion
- FP16 quantization for mobile optimization

**iOS/macOS App:**

- Swift 5.9+
- SwiftUI for UI
- CoreML for inference
- Manual pixel buffer handling for image processing

## Quick Start

### 1. Convert Model (Python)

```bash
cd python_conversion
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python convert_to_coreml.py
```

This generates `SuperResolution.mlpackage` (2× super-resolution model, ~1-2MB).

### 2. Run iOS/macOS App

1. Open `SuperResolutionDemo.xcodeproj` in Xcode
2. Ensure `SuperResolution.mlpackage` is in the project
3. Select target: iPhone Simulator or "My Mac (Designed for iPad)"
4. Run (⌘R)

## Model Details

**Architecture:**

- Lightweight CNN with residual connections
- Input: 256×256 RGB image
- Output: 512×512 RGB image (2× upscaling)
- Compute units: CPU + GPU + Neural Engine

**Performance (M1 Pro):**

- Inference time: ~50-150ms
- Memory usage: ~10-30 MB
- Model size: ~1.5 MB (FP16)

## Requirements

- **Development:** Xcode 15+, macOS 13+
- **Deployment:** iOS 15+ / macOS 13+
- **Recommended:** Apple Silicon for Neural Engine acceleration

## Purpose

This demo was created to showcase ML engineering capabilities for freelance opportunities, specifically:

- Deep learning model implementation from scratch
- Production-ready CoreML conversion pipelines
- Swift integration for Apple ecosystem
- Performance optimization techniques

## Limitations

- Model uses random initialization (not trained on real data)
- Output quality is for demonstration purposes only
- For production use, replace with pretrained weights (EDSR, RCAN, etc.)

## Future Improvements

- [ ] Train on real super-resolution datasets (DIV2K, Flickr2K)
- [ ] Implement tiling for large images
- [ ] Add batch processing support
- [ ] Compare multiple SR architectures (EDSR, RCAN, CARE)

## Author

**Targhib Ibrahim**  
Electrical Engineering (Control & Robotics) | Institut Teknologi Bandung  
Specializing in Deep RL, Computer Vision, and Production ML Systems

## License

MIT License - Free to use for educational and portfolio purposes.

---

**Note:** This is a technical demonstration. The model architecture is functional but uses synthetic weights. For production super-resolution applications, integrate pretrained models like EDSR or RCAN.
