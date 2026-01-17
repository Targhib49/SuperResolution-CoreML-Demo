//
//  SuperResolutionProcessor.swift
//  SuperResolutionDemo
//
//  Handles CoreML model inference for super-resolution
//

import CoreML
import Vision
import CoreImage
import UIKit

class SuperResolutionProcessor {
    
    // MARK: - Properties
    
    private var model: SuperResolution?
    private let modelConfiguration: MLModelConfiguration
    
    // Performance tracking
    private var lastInferenceTime: TimeInterval = 0
    private var lastMemoryUsage: UInt64 = 0
    
    // MARK: - Initialization
    
    init() {
        // Configure model for optimal performance
        modelConfiguration = MLModelConfiguration()
        modelConfiguration.computeUnits = .all  // Use CPU + GPU + Neural Engine
        
        loadModel()
    }
    
    private func loadModel() {
        do {
            // Load the CoreML model directly (not through Vision)
            model = try SuperResolution(configuration: modelConfiguration)
            print("✅ CoreML model loaded successfully")
            print("   Compute units: CPU + GPU + Neural Engine")
        } catch {
            print("❌ Failed to load CoreML model: \(error)")
        }
    }
    
    // MARK: - Super-Resolution Processing
    
    /// Process an image through super-resolution model
    func upscale(image: UIImage, completion: @escaping (UIImage?, PerformanceMetrics?) -> Void) {
        
        guard let model = model else {
            print("❌ Model not loaded")
            completion(nil, nil)
            return
        }
        
        print("🔍 Processing image...")
        print("   Original size: \(image.size)")
        
        let startTime = CFAbsoluteTimeGetCurrent()
        let startMemory = getMemoryUsage()
        
        // Process on background thread
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            
            // Resize to 256x256
            guard let resizedImage = self?.resizeImage(image, targetSize: CGSize(width: 256, height: 256)) else {
                print("❌ Failed to resize image")
                DispatchQueue.main.async {
                    completion(nil, nil)
                }
                return
            }
            
            print("   Resized to: \(resizedImage.size)")
            
            // Convert to pixel buffer
            guard let inputBuffer = self?.pixelBuffer(from: resizedImage, width: 256, height: 256) else {
                print("❌ Failed to create pixel buffer")
                DispatchQueue.main.async {
                    completion(nil, nil)
                }
                return
            }
            
            print("   Created input pixel buffer")
            
            // Run inference
            do {
                let input = SuperResolutionInput(input_image: inputBuffer)
                let output = try model.prediction(input: input)
                
                print("   Inference completed")
                
                // Debug the output buffer
                self?.debugPixelBuffer(output.output_image)
                
                // Convert output to UIImage
                guard let outputImage = self?.imageFromPixelBuffer(output.output_image) else {
                    print("❌ Failed to convert output to image")
                    DispatchQueue.main.async {
                        completion(nil, nil)
                    }
                    return
                }
                
                let inferenceTime = CFAbsoluteTimeGetCurrent() - startTime
                let memoryUsage = (self?.getMemoryUsage() ?? 0) - startMemory
                
                let metrics = PerformanceMetrics(
                    inferenceTime: inferenceTime,
                    memoryUsage: memoryUsage,
                    inputSize: resizedImage.size,
                    outputSize: outputImage.size
                )
                
                self?.lastInferenceTime = inferenceTime
                self?.lastMemoryUsage = memoryUsage
                
                print("✅ Processing successful:")
                print("   Time: \(String(format: "%.3f", inferenceTime))s")
                print("   Memory: \(metrics.memoryUsageMB) MB")
                print("   Output size: \(Int(outputImage.size.width))×\(Int(outputImage.size.height))")
                
                DispatchQueue.main.async {
                    completion(outputImage, metrics)
                }
                
            } catch {
                print("❌ Prediction failed: \(error)")
                DispatchQueue.main.async {
                    completion(nil, nil)
                }
            }
        }
    }
    
    // MARK: - Image Processing Helpers
    
    private func resizeImage(_ image: UIImage, targetSize: CGSize) -> UIImage? {
        let renderer = UIGraphicsImageRenderer(size: targetSize)
        return renderer.image { context in
            image.draw(in: CGRect(origin: .zero, size: targetSize))
        }
    }
    
    private func pixelBuffer(from image: UIImage, width: Int, height: Int) -> CVPixelBuffer? {
        let attrs = [
            kCVPixelBufferCGImageCompatibilityKey: kCFBooleanTrue!,
            kCVPixelBufferCGBitmapContextCompatibilityKey: kCFBooleanTrue!,
            kCVPixelBufferMetalCompatibilityKey: kCFBooleanTrue!
        ] as CFDictionary
        
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attrs,
            &pixelBuffer
        )
        
        guard status == kCVReturnSuccess, let buffer = pixelBuffer else {
            print("❌ Failed to create pixel buffer: \(status)")
            return nil
        }
        
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        
        let pixelData = CVPixelBufferGetBaseAddress(buffer)
        
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let context = CGContext(
            data: pixelData,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
        )
        
        guard let cgContext = context else {
            print("❌ Failed to create CG context")
            return nil
        }
        
        cgContext.translateBy(x: 0, y: CGFloat(height))
        cgContext.scaleBy(x: 1, y: -1)
        
        UIGraphicsPushContext(cgContext)
        image.draw(in: CGRect(x: 0, y: 0, width: width, height: height))
        UIGraphicsPopContext()
        
        return buffer
    }
    
    private func debugPixelBuffer(_ pixelBuffer: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer)
        
        guard let pixels = baseAddress?.assumingMemoryBound(to: UInt8.self) else {
            print("   ❌ No pixel data")
            return
        }
        
        // Sample some pixels to see if there's actual data
        var nonZeroCount = 0
        var maxValue: UInt8 = 0
        var minValue: UInt8 = 255
        let sampleSize = min(10000, width * height * 4)
        
        for i in 0..<sampleSize {
            let val = pixels[i]
            if val != 0 {
                nonZeroCount += 1
            }
            maxValue = max(maxValue, val)
            minValue = min(minValue, val)
        }
        
        print("   📊 Output pixel buffer stats:")
        print("      Dimensions: \(width)×\(height)")
        print("      Pixel format: \(pixelFormat)")
        print("      Bytes per row: \(bytesPerRow)")
        print("      Non-zero bytes: \(nonZeroCount)/\(sampleSize)")
        print("      Value range: \(minValue)-\(maxValue)")
        print("      First 32 bytes: \(Array(UnsafeBufferPointer(start: pixels, count: min(32, sampleSize))))")
    }
    
    private func imageFromPixelBuffer(_ pixelBuffer: CVPixelBuffer) -> UIImage? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        
        print("   Converting pixel buffer to UIImage...")
        print("   Buffer: \(width)×\(height), format: \(pixelFormat)")
        
        // Get source pixels
        guard let sourceAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            print("❌ No base address")
            return nil
        }
        
        let sourcePixels = sourceAddress.assumingMemoryBound(to: UInt8.self)
        
        // Create new pixel buffer for scaled output
        let attrs = [
            kCVPixelBufferCGImageCompatibilityKey: kCFBooleanTrue!,
            kCVPixelBufferCGBitmapContextCompatibilityKey: kCFBooleanTrue!
        ] as CFDictionary
        
        var scaledBuffer: CVPixelBuffer?
        CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attrs,
            &scaledBuffer
        )
        
        guard let outputBuffer = scaledBuffer else {
            print("❌ Failed to create scaled buffer")
            return nil
        }
        
        CVPixelBufferLockBaseAddress(outputBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(outputBuffer, []) }
        
        guard let destAddress = CVPixelBufferGetBaseAddress(outputBuffer) else {
            print("❌ No destination address")
            return nil
        }
        
        let destPixels = destAddress.assumingMemoryBound(to: UInt8.self)
        let totalBytes = bytesPerRow * height
        
        // CRITICAL FIX: Scale from model output range to [0,255]
        // Based on debug output, values are mostly 1, which suggests 0.0-1.0 mapped to 0-255
        print("   Scaling pixel values...")
        
        for i in 0..<totalBytes {
            let value = Int(sourcePixels[i])  // Convert to Int to avoid overflow
            // Scale up - multiply by 127 safely
            let scaled = min(255, value * 127)
            destPixels[i] = UInt8(scaled)
        }
        
        print("   Scaling complete")
        
        // Create image from scaled buffer
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue)
        
        guard let context = CGContext(
            data: destAddress,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(outputBuffer),
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            print("❌ Failed to create CGContext")
            return nil
        }
        
        guard let cgImage = context.makeImage() else {
            print("❌ Failed to make image from context")
            return nil
        }
        
        print("   ✅ Image conversion successful: \(cgImage.width)×\(cgImage.height)")
        
        return UIImage(cgImage: cgImage, scale: 1.0, orientation: .up)
    }
    
    private func imageFromPixelBufferManual(_ pixelBuffer: CVPixelBuffer) -> UIImage? {
        print("   Using manual pixel buffer conversion...")
        
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer)
        let pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer)
        
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        
        // Determine bitmap info based on pixel format
        var bitmapInfo: CGBitmapInfo
        
        switch pixelFormat {
        case kCVPixelFormatType_32BGRA:
            bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue)
            print("   Using BGRA format")
        case kCVPixelFormatType_32ARGB:
            bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
            print("   Using ARGB format")
        case kCVPixelFormatType_32RGBA:
            bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
            print("   Using RGBA format")
        default:
            // Try premultiplied first for unknown formats
            bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue)
            print("   Using default premultiplied format for pixel type: \(pixelFormat)")
        }
        
        guard let context = CGContext(
            data: baseAddress,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            print("❌ Failed to create CGContext")
            return nil
        }
        
        guard let cgImage = context.makeImage() else {
            print("❌ Failed to make image from context")
            return nil
        }
        
        print("   ✅ Manual conversion successful: \(cgImage.width)×\(cgImage.height)")
        
        return UIImage(cgImage: cgImage, scale: 1.0, orientation: .up)
    }
    
    // MARK: - Performance Monitoring
    
    private func getMemoryUsage() -> UInt64 {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size) / 4
        
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: 1) {
                task_info(
                    mach_task_self_,
                    task_flavor_t(MACH_TASK_BASIC_INFO),
                    $0,
                    &count
                )
            }
        }
        
        return result == KERN_SUCCESS ? info.resident_size : 0
    }
    
    var lastPerformance: (time: TimeInterval, memory: UInt64) {
        return (lastInferenceTime, lastMemoryUsage)
    }
}

// MARK: - Performance Metrics

struct PerformanceMetrics {
    let inferenceTime: TimeInterval
    let memoryUsage: UInt64
    let inputSize: CGSize
    let outputSize: CGSize
    
    var inferenceTimeMs: Double {
        inferenceTime * 1000
    }
    
    var memoryUsageMB: String {
        String(format: "%.2f", Double(memoryUsage) / 1024 / 1024)
    }
    
    var upscaleFactor: String {
        let widthScale = outputSize.width / inputSize.width
        let heightScale = outputSize.height / inputSize.height
        return String(format: "%.1f×", (widthScale + heightScale) / 2)
    }
}
