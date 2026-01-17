//
//  ContentView.swift
//  SuperResolutionDemo
//
//  Demo app for CoreML Super-Resolution model
//

import SwiftUI
import PhotosUI

struct ContentView: View {
    
    // MARK: - State
    
    @State private var selectedImage: UIImage?
    @State private var processedImage: UIImage?
    @State private var isProcessing = false
    @State private var showImagePicker = false
    @State private var performanceMetrics: PerformanceMetrics?
    @State private var errorMessage: String?
    
    // Model processor
    private let processor = SuperResolutionProcessor()
    
    // MARK: - Body
    
    var body: some View {
        NavigationView {
            ScrollView {
                VStack(spacing: 20) {
                    
                    // Header
                    headerView
                    
                    // Image comparison
                    if selectedImage != nil || processedImage != nil {
                        imageComparisonView
                    } else {
                        placeholderView
                    }
                    
                    // Performance metrics
                    if let metrics = performanceMetrics {
                        metricsView(metrics: metrics)
                    }
                    
                    // Error message
                    if let error = errorMessage {
                        Text(error)
                            .foregroundColor(.red)
                            .font(.caption)
                            .padding()
                    }
                    
                    // Action buttons
                    actionButtonsView
                        .padding(.bottom, 20)
                }
                .padding()
            }
            .navigationTitle("Super-Resolution Demo")
            .navigationBarTitleDisplayMode(.inline)
        }
        .sheet(isPresented: $showImagePicker) {
            ImagePicker(image: $selectedImage)
        }
    }
    
    // MARK: - Subviews
    
    private var headerView: some View {
        VStack(spacing: 8) {
            Text("CoreML Super-Resolution")
                .font(.title2)
                .fontWeight(.bold)
            
            Text("2× Image Upscaling Demo")
                .font(.subheadline)
                .foregroundColor(.secondary)
            
            Text("Powered by Apple Neural Engine")
                .font(.caption)
                .foregroundColor(.blue)
        }
        .padding(.top)
    }
    
    private var placeholderView: some View {
        VStack(spacing: 16) {
            Image(systemName: "photo.on.rectangle.angled")
                .font(.system(size: 80))
                .foregroundColor(.gray.opacity(0.5))
            
            Text("Select an image to upscale")
                .font(.headline)
                .foregroundColor(.secondary)
            
            Text("Works best with images around 256×256")
                .font(.caption)
                .foregroundColor(.secondary)
        }
        .frame(maxWidth: .infinity)
        .frame(height: 300)
        .background(Color.gray.opacity(0.1))
        .cornerRadius(12)
    }
    
    private var imageComparisonView: some View {
        VStack(spacing: 20) {
            
            // Original image
            if let image = selectedImage {
                imageCard(
                    title: "Original",
                    image: image,
                    size: image.size
                )
            }
            
            // Processed image
            if let image = processedImage {
                imageCard(
                    title: "Super-Resolved (2×)",
                    image: image,
                    size: image.size
                )
            }
        }
    }
    
    private func imageCard(title: String, image: UIImage, size: CGSize) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(title)
                    .font(.headline)
                
                Spacer()
                
                Text("\(Int(size.width)) × \(Int(size.height))")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
            
            Image(uiImage: image)
                .resizable()
                .scaledToFit()
                .frame(maxHeight: 300)
                .cornerRadius(8)
                .shadow(radius: 3)
        }
        .padding()
        .background(Color.gray.opacity(0.05))
        .cornerRadius(12)
    }
    
    private func metricsView(metrics: PerformanceMetrics) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Performance Metrics")
                .font(.headline)
            
            HStack(spacing: 20) {
                metricItem(
                    icon: "clock.fill",
                    label: "Inference Time",
                    value: String(format: "%.0f ms", metrics.inferenceTimeMs),
                    color: .blue
                )
                
                metricItem(
                    icon: "memorychip.fill",
                    label: "Memory",
                    value: "\(metrics.memoryUsageMB) MB",
                    color: .purple
                )
            }
            
            HStack(spacing: 20) {
                metricItem(
                    icon: "arrow.up.right.square.fill",
                    label: "Upscale Factor",
                    value: metrics.upscaleFactor,
                    color: .green
                )
                
                Spacer()
            }
        }
        .padding()
        .background(
            LinearGradient(
                colors: [Color.blue.opacity(0.1), Color.purple.opacity(0.1)],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
        )
        .cornerRadius(12)
    }
    
    private func metricItem(icon: String, label: String, value: String, color: Color) -> some View {
        HStack(spacing: 8) {
            Image(systemName: icon)
                .foregroundColor(color)
                .font(.title3)
            
            VStack(alignment: .leading, spacing: 2) {
                Text(label)
                    .font(.caption)
                    .foregroundColor(.secondary)
                
                Text(value)
                    .font(.subheadline)
                    .fontWeight(.semibold)
            }
        }
    }
    
    private var actionButtonsView: some View {
        VStack(spacing: 12) {
            
            // Select image button
            Button(action: {
                showImagePicker = true
                errorMessage = nil
                processedImage = nil
                performanceMetrics = nil
            }) {
                Label("Select Image", systemImage: "photo.on.rectangle")
                    .frame(maxWidth: .infinity)
                    .padding()
                    .background(Color.blue)
                    .foregroundColor(.white)
                    .cornerRadius(10)
                    .shadow(radius: 2)
            }
            
            // Process button
            Button(action: processImage) {
                HStack(spacing: 8) {
                    if isProcessing {
                        ProgressView()
                            .progressViewStyle(CircularProgressViewStyle(tint: .white))
                    }
                    
                    Text(isProcessing ? "Processing..." : "Upscale Image 2×")
                        .fontWeight(.semibold)
                }
                .frame(maxWidth: .infinity)
                .padding()
                .background(selectedImage != nil && !isProcessing ? Color.green : Color.gray)
                .foregroundColor(.white)
                .cornerRadius(10)
                .shadow(radius: 2)
            }
            .disabled(selectedImage == nil || isProcessing)
        }
    }
    
    // MARK: - Actions
    
    private func processImage() {
        guard let image = selectedImage else { return }
        
        isProcessing = true
        errorMessage = nil
        performanceMetrics = nil
        processedImage = nil
        
        processor.upscale(image: image) { result, metrics in
            DispatchQueue.main.async {
                isProcessing = false
                
                if let processedImage = result {
                    self.processedImage = processedImage
                    self.performanceMetrics = metrics
                } else {
                    self.errorMessage = "Failed to process image. Try a different image."
                }
            }
        }
    }
}

// MARK: - Image Picker

struct ImagePicker: UIViewControllerRepresentable {
    @Binding var image: UIImage?
    @Environment(\.presentationMode) var presentationMode
    
    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.delegate = context.coordinator
        picker.sourceType = .photoLibrary
        return picker
    }
    
    func updateUIViewController(_ uiViewController: UIImagePickerController, context: Context) {}
    
    func makeCoordinator() -> Coordinator {
        Coordinator(self)
    }
    
    class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let parent: ImagePicker
        
        init(_ parent: ImagePicker) {
            self.parent = parent
        }
        
        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey : Any]) {
            if let image = info[.originalImage] as? UIImage {
                parent.image = image
            }
            parent.presentationMode.wrappedValue.dismiss()
        }
    }
}

// MARK: - Preview

#Preview {
    ContentView()
}
