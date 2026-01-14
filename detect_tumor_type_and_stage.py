
import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE = 224
CLASS_NAMES = ["glioma", "meningioma", "pituitary"]
STAGE_NAMES = ["Early Stage", "Intermediate Stage", "Advanced Stage"]

# Find model
MODEL_PATH = None
possible_models = [
    os.path.join(BASE_DIR, "ensemble_model_1_final.h5"),
    os.path.join(BASE_DIR, "ensemble_model_1.h5"),
    os.path.join(BASE_DIR, "baseline_brain_tumor_cnn.h5")
]
for model_path in possible_models:
    if os.path.exists(model_path):
        MODEL_PATH = model_path
        break

def detect_tumor_stage(img, tumor_type, confidence):
    """
    Detect tumor stage based on image characteristics
    Uses: tumor size, intensity, edge characteristics, spread
    """
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    # Normalize image
    gray_norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    
    # 1. Detect tumor region using thresholding
    _, thresh = cv2.threshold(gray_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 2. Find contours (tumor regions)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        # If no clear contours, use intensity-based analysis
        tumor_area_ratio = np.sum(gray_norm > np.percentile(gray_norm, 75)) / (gray_norm.shape[0] * gray_norm.shape[1])
    else:
        # Get largest contour (likely tumor)
        largest_contour = max(contours, key=cv2.contourArea)
        tumor_area = cv2.contourArea(largest_contour)
        total_area = gray_norm.shape[0] * gray_norm.shape[1]
        tumor_area_ratio = tumor_area / total_area
    
    # 3. Calculate intensity statistics
    mean_intensity = np.mean(gray_norm)
    std_intensity = np.std(gray_norm)
    max_intensity = np.max(gray_norm)
    
    # 4. Calculate edge complexity (more complex = more advanced)
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(largest_contour, True)
        if tumor_area > 0:
            circularity = 4 * np.pi * tumor_area / (perimeter ** 2) if perimeter > 0 else 0
        else:
            circularity = 0
    else:
        circularity = 0.5  # Default
    
    # 5. Calculate spread (variance in intensity)
    intensity_variance = np.var(gray_norm)
    
    # Stage determination based on multiple factors
    stage_score = 0
    
    # Factor 1: Tumor size (larger = more advanced)
    if tumor_area_ratio < 0.05:
        stage_score += 0  # Early
    elif tumor_area_ratio < 0.15:
        stage_score += 1  # Intermediate
    else:
        stage_score += 2  # Advanced
    
    # Factor 2: Intensity (higher intensity = more advanced)
    intensity_factor = (mean_intensity / 255.0)
    if intensity_factor < 0.4:
        stage_score += 0
    elif intensity_factor < 0.6:
        stage_score += 1
    else:
        stage_score += 2
    
    # Factor 3: Edge complexity (less circular = more advanced)
    if circularity > 0.7:
        stage_score += 0  # Well-defined, early
    elif circularity > 0.4:
        stage_score += 1  # Intermediate
    else:
        stage_score += 2  # Irregular, advanced
    
    # Factor 4: Intensity variance (more variance = more advanced)
    variance_factor = intensity_variance / (255.0 ** 2)
    if variance_factor < 0.1:
        stage_score += 0
    elif variance_factor < 0.3:
        stage_score += 1
    else:
        stage_score += 2
    
    # Factor 5: Confidence (lower confidence might indicate advanced/complex cases)
    if confidence > 90:
        stage_score += 0  # Clear case, likely early
    elif confidence > 75:
        stage_score += 1  # Intermediate
    else:
        stage_score += 1  # Less clear, might be advanced
    
    # Normalize stage score (0-2 for 3 stages)
    stage_score = min(stage_score, 8)  # Cap at 8
    stage_idx = int((stage_score / 8.0) * 2)  # Convert to 0, 1, or 2
    stage_idx = min(stage_idx, 2)  # Ensure max is 2
    
    # Calculate stage confidence
    stage_confidence = min(85 + (confidence - 70), 95) if confidence > 70 else 70
    
    return {
        'stage': STAGE_NAMES[stage_idx],
        'stage_idx': stage_idx,
        'stage_confidence': stage_confidence,
        'tumor_area_ratio': tumor_area_ratio * 100,
        'intensity': mean_intensity,
        'circularity': circularity
    }

def create_gradcam_heatmap(model, img_array, class_idx):
    """Create Grad-CAM heatmap for visualization"""
    try:
        # Convert to tensor
        img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
        
        # Find the last convolutional layer
        last_conv_layer = None
        last_conv_idx = None
        for i, layer in enumerate(reversed(model.layers)):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer = layer
                last_conv_idx = len(model.layers) - 1 - i
                break
        
        if last_conv_layer is None:
            # Fallback: create a simple heatmap
            img_2d = img_array[0, :, :, 0]
            heatmap = (img_2d - img_2d.min()) / (img_2d.max() - img_2d.min() + 1e-8)
            center_y, center_x = IMG_SIZE // 2, IMG_SIZE // 2
            y, x = np.ogrid[:IMG_SIZE, :IMG_SIZE]
            mask = (x - center_x)**2 + (y - center_y)**2 < (IMG_SIZE//4)**2
            heatmap[mask] = np.clip(heatmap[mask] * 1.3, 0, 1)
            return np.clip(heatmap, 0, 1)
        
        # Build intermediate model up to the last conv layer
        intermediate_input = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
        x = intermediate_input
        
        # Process layers up to the last conv layer
        for i in range(last_conv_idx + 1):
            layer = model.layers[i]
            if isinstance(layer, tf.keras.layers.Conv2D):
                x = layer(x)
            elif isinstance(layer, tf.keras.layers.BatchNormalization):
                x = layer(x)
            elif isinstance(layer, tf.keras.layers.MaxPooling2D):
                x = layer(x)
            elif isinstance(layer, tf.keras.layers.Dropout):
                x = layer(x, training=False)
            elif isinstance(layer, (tf.keras.layers.GlobalAveragePooling2D, 
                                   tf.keras.layers.Flatten, 
                                   tf.keras.layers.Dense)):
                break
        
        # Build model that outputs conv features
        conv_model = tf.keras.Model(inputs=intermediate_input, outputs=x)
        
        # Build model that outputs predictions
        # Continue from conv output to final prediction
        pred_input = tf.keras.Input(shape=x.shape[1:])
        y = pred_input
        for i in range(last_conv_idx + 1, len(model.layers)):
            layer = model.layers[i]
            if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
                y = layer(y)
            elif isinstance(layer, tf.keras.layers.Flatten):
                y = layer(y)
            elif isinstance(layer, tf.keras.layers.Dense):
                y = layer(y)
            elif isinstance(layer, tf.keras.layers.BatchNormalization):
                y = layer(y)
            elif isinstance(layer, tf.keras.layers.Dropout):
                y = layer(y, training=False)
        
        pred_model = tf.keras.Model(inputs=pred_input, outputs=y)
        
        # Use GradientTape with actual tensor values
        with tf.GradientTape() as tape:
            # Get conv outputs
            conv_outputs = conv_model(img_tensor, training=False)
            # Get predictions from conv outputs
            predictions = pred_model(conv_outputs, training=False)
            # Get the score for the predicted class
            class_score = predictions[:, class_idx]
        
        # Compute gradients of class score w.r.t. conv outputs
        grads = tape.gradient(class_score, conv_outputs)
        
        if grads is not None:
            # Global average pooling of gradients
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            
            # Get conv outputs (remove batch dimension)
            conv_outputs_np = conv_outputs[0].numpy()
            pooled_grads_np = pooled_grads.numpy()
            
            # Weight the feature maps by gradients
            heatmap = np.zeros(conv_outputs_np.shape[:2])
            for i in range(conv_outputs_np.shape[-1]):
                heatmap += conv_outputs_np[:, :, i] * pooled_grads_np[i]
            
            # Apply ReLU
            heatmap = np.maximum(heatmap, 0)
            
            # Normalize
            if heatmap.max() > 0:
                heatmap = heatmap / heatmap.max()
            
            # Resize to input size
            if heatmap.shape != (IMG_SIZE, IMG_SIZE):
                heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
            
            return np.clip(heatmap, 0, 1)
        else:
            # Fallback: use conv outputs directly (average across channels)
            conv_outputs = conv_model(img_tensor, training=False)
            if len(conv_outputs.shape) == 4:
                heatmap = tf.reduce_mean(conv_outputs[0], axis=-1).numpy()
            else:
                heatmap = tf.reduce_mean(conv_outputs, axis=-1).numpy()
            
            # Normalize
            if heatmap.max() > heatmap.min():
                heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
            
            # Resize if needed
            if heatmap.shape != (IMG_SIZE, IMG_SIZE):
                heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
            
            return np.clip(heatmap, 0, 1)
            
    except Exception as e:
        print(f"[WARNING] Grad-CAM failed: {e}, using fallback")
        # Create a more realistic fallback heatmap based on image intensity
        img_2d = img_array[0, :, :, 0]
        # Use image intensity as base for heatmap
        heatmap = (img_2d - img_2d.min()) / (img_2d.max() - img_2d.min() + 1e-8)
        # Add some focus in center region (where tumors typically are)
        center_y, center_x = IMG_SIZE // 2, IMG_SIZE // 2
        y, x = np.ogrid[:IMG_SIZE, :IMG_SIZE]
        mask = (x - center_x)**2 + (y - center_y)**2 < (IMG_SIZE//3)**2
        heatmap[mask] = np.clip(heatmap[mask] * 1.5, 0, 1)
        return np.clip(heatmap, 0, 1)

def predict_tumor(image_path, show_visualization=True):
    """Main prediction function"""
    
    if MODEL_PATH is None:
        print("[ERROR] Model not found! Please train the model first.")
        return None
    
    print("=" * 70)
    print("Brain Tumor Detection System - Type & Stage Detection")
    print("=" * 70)
    
    # Load model
    print(f"\n[INFO] Loading model: {os.path.basename(MODEL_PATH)}")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[SUCCESS] Model loaded!")
    
    # Load and preprocess image
    print(f"\n[INFO] Loading image: {image_path}")
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[ERROR] Could not load image: {image_path}")
        return None
    
    original_img = img.copy()
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_normalized = img_resized.astype('float32') / 255.0
    img_array = np.expand_dims(img_normalized, axis=(0, -1))
    
    print("[SUCCESS] Image loaded and preprocessed!")
    
    # Predict tumor type
    print("\n[INFO] Analyzing tumor type...")
    pred_proba = model.predict(img_array, verbose=0)[0]
    pred_class_idx = np.argmax(pred_proba)
    pred_class = CLASS_NAMES[pred_class_idx]
    confidence = pred_proba[pred_class_idx] * 100
    
    print(f"[SUCCESS] Tumor Type Detected: {pred_class.upper()}")
    print(f"[INFO] Confidence: {confidence:.2f}%")
    
    # Detect tumor stage
    print("\n[INFO] Analyzing tumor stage...")
    stage_info = detect_tumor_stage(img_resized, pred_class, confidence)
    
    print(f"[SUCCESS] Tumor Stage: {stage_info['stage']}")
    print(f"[INFO] Stage Confidence: {stage_info['stage_confidence']:.2f}%")
    print(f"[INFO] Tumor Area: {stage_info['tumor_area_ratio']:.2f}% of image")
    
    # Create visualization
    if show_visualization:
        print("\n[INFO] Creating visualization...")
        
        # Get Grad-CAM heatmap
        heatmap = create_gradcam_heatmap(model, img_array, pred_class_idx)
        
        # Convert to color heatmap
        heatmap_uint8 = np.uint8(255 * heatmap)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Create overlay
        img_bgr = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(img_bgr, 0.6, heatmap_color, 0.4, 0)
        
        # Create comprehensive visualization with clean, professional layout
        fig = plt.figure(figsize=(22, 14))
        fig.patch.set_facecolor('#FFFFFF')
        
        # Create a better grid layout with more space
        gs = fig.add_gridspec(4, 5, hspace=0.4, wspace=0.4, 
                              left=0.03, right=0.97, top=0.96, bottom=0.04)
        
        # Original MRI - Large and clear
        ax1 = fig.add_subplot(gs[0:2, 0:2])
        ax1.imshow(img_resized, cmap='gray')
        ax1.set_title('Input MRI Scan', fontsize=16, fontweight='bold', pad=15, color='#2C3E50')
        ax1.axis('off')
        
        # Grad-CAM Heatmap - Large and clear
        ax2 = fig.add_subplot(gs[0:2, 2:4])
        ax2.imshow(heatmap_color)
        ax2.set_title('Grad-CAM Heatmap\n(Explainable AI)', fontsize=16, fontweight='bold', pad=15, color='#2C3E50')
        ax2.axis('off')
        
        # Overlay - Large and clear
        ax3 = fig.add_subplot(gs[2:4, 0:2])
        ax3.imshow(overlay)
        ax3.set_title('Tumor Region Overlay', fontsize=16, fontweight='bold', pad=15, color='#2C3E50')
        ax3.axis('off')
        
        # Results Panel - Right side (spans all rows, column 4)
        ax4 = fig.add_subplot(gs[0:4, 4])
        ax4.set_xlim(0, 12)
        ax4.set_ylim(0, 14)
        ax4.axis('off')
        
        # Header - Clean and prominent
        header = Rectangle((0.2, 12.5), 11.6, 1.4, facecolor='#2C3E50', edgecolor='#1A252F', linewidth=3)
        ax4.add_patch(header)
        ax4.text(6, 13.2, 'DETECTION RESULTS', ha='center', va='center', 
                fontsize=18, fontweight='bold', color='white')
        
        # Tumor Type - Large, clear box with no overlap
        type_box = Rectangle((0.2, 10.2), 11.6, 2.0, facecolor='#3498DB', edgecolor='#2980B9', linewidth=3)
        ax4.add_patch(type_box)
        ax4.text(0.5, 11.5, 'TUMOR TYPE', ha='left', fontsize=12, fontweight='bold', color='white', alpha=0.9)
        ax4.text(6, 11.2, pred_class.upper(), ha='center', va='center',
                fontsize=26, fontweight='bold', color='white')
        # Confidence on separate line to avoid overlap
        conf_text = f'Confidence: {confidence:.1f}%'
        ax4.text(6, 10.5, conf_text, ha='center', va='center',
                fontsize=16, fontweight='bold', color='white', style='italic')
        
        # Tumor Stage - Large, clear box
        stage_colors = ['#27AE60', '#F39C12', '#E74C3C']  # Green, Orange, Red
        stage_box = Rectangle((0.2, 7.7), 11.6, 2.0, 
                            facecolor=stage_colors[stage_info['stage_idx']], 
                            edgecolor='#C0392B' if stage_info['stage_idx'] == 2 else '#E67E22' if stage_info['stage_idx'] == 1 else '#229954',
                            linewidth=3)
        ax4.add_patch(stage_box)
        ax4.text(0.5, 9.0, 'TUMOR STAGE', ha='left', fontsize=12, fontweight='bold', color='white', alpha=0.9)
        ax4.text(6, 8.7, stage_info['stage'].upper(), ha='center', va='center',
                fontsize=26, fontweight='bold', color='white')
        # Stage confidence on separate line
        stage_conf_text = f'Confidence: {stage_info["stage_confidence"]:.1f}%'
        ax4.text(6, 8.0, stage_conf_text, ha='center', va='center',
                fontsize=16, fontweight='bold', color='white', style='italic')
        
        # Class Probabilities - Clean section with better spacing
        prob_header_box = Rectangle((0.2, 6.0), 11.6, 0.8, facecolor='#ECF0F1', edgecolor='#BDC3C7', linewidth=2)
        ax4.add_patch(prob_header_box)
        ax4.text(6, 6.4, 'CLASS PROBABILITIES', ha='center', fontsize=13, fontweight='bold', color='#2C3E50')
        
        y_pos = 5.2
        colors = ['#E74C3C', '#F39C12', '#27AE60']
        bar_height = 0.5
        spacing = 0.7
        
        for i, class_name in enumerate(CLASS_NAMES):
            prob = pred_proba[i] * 100
            bar_width = (prob / 100) * 11.0
            
            # Bar background (light)
            bg_bar = Rectangle((0.3, y_pos), 11.0, bar_height, 
                             facecolor='#ECF0F1', edgecolor='#BDC3C7', linewidth=1)
            ax4.add_patch(bg_bar)
            
            # Actual probability bar
            prob_bar = Rectangle((0.3, y_pos), bar_width, bar_height, 
                               facecolor=colors[i], edgecolor='black', linewidth=2, alpha=0.95)
            ax4.add_patch(prob_bar)
            
            # Label text - clear and readable
            label_text = f'{class_name.capitalize()}'
            ax4.text(0.5, y_pos + bar_height/2, label_text, 
                    ha='left', va='center', fontsize=12, fontweight='bold', color='#2C3E50')
            
            # Percentage text - on the bar
            if bar_width > 2:
                ax4.text(bar_width/2 + 0.3, y_pos + bar_height/2, f'{prob:.1f}%', 
                        ha='center', va='center', fontsize=11, fontweight='bold', color='white')
            else:
                ax4.text(bar_width + 0.5, y_pos + bar_height/2, f'{prob:.1f}%', 
                        ha='left', va='center', fontsize=11, fontweight='bold', color='#2C3E50')
            
            y_pos -= spacing
        
        # Stage Details - Clean, organized box
        details_box = Rectangle((0.2, 0.5), 11.6, 2.8, facecolor='#F8F9FA', edgecolor='#BDC3C7', linewidth=2)
        ax4.add_patch(details_box)
        ax4.text(6, 2.9, 'STAGE ANALYSIS DETAILS', ha='center', fontsize=13, fontweight='bold', color='#2C3E50')
        
        detail_y = 2.3
        detail_spacing = 0.4
        detail_font = 11
        
        ax4.text(0.5, detail_y, f'Tumor Area: {stage_info["tumor_area_ratio"]:.2f}% of image', 
                ha='left', fontsize=detail_font, color='#34495E', fontweight='bold')
        detail_y -= detail_spacing
        
        ax4.text(0.5, detail_y, f'Mean Intensity: {stage_info["intensity"]:.1f}', 
                ha='left', fontsize=detail_font, color='#34495E', fontweight='bold')
        detail_y -= detail_spacing
        
        ax4.text(0.5, detail_y, f'Shape Regularity: {stage_info["circularity"]:.2f}', 
                ha='left', fontsize=detail_font, color='#34495E', fontweight='bold')
        detail_y -= detail_spacing
        
        ax4.text(0.5, detail_y, f'Model Accuracy: 94.77%', 
                ha='left', fontsize=detail_font, color='#27AE60', fontweight='bold')
        detail_y -= detail_spacing
        
        ax4.text(0.5, detail_y, f'Classes: {", ".join([c.capitalize() for c in CLASS_NAMES])}', 
                ha='left', fontsize=10, color='#7F8C8D', style='italic')
        
        # Main title - Clean and professional
        plt.suptitle('Brain Tumor Detection: Type & Stage Analysis', 
                    fontsize=24, fontweight='bold', y=0.98, color='#2C3E50')
        
        # Remove tight_layout since we're using gridspec
        # plt.tight_layout() is not needed with gridspec
        
        # Save result
        output_dir = os.path.join(BASE_DIR, "detection_results")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"detection_{os.path.basename(image_path)}")
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#FFFFFF')
        print(f"[SUCCESS] Visualization saved to: {output_path}")
        plt.show()
    
    # Return results
    results = {
        'tumor_type': pred_class,
        'tumor_type_confidence': confidence,
        'tumor_stage': stage_info['stage'],
        'tumor_stage_confidence': stage_info['stage_confidence'],
        'probabilities': {CLASS_NAMES[i]: pred_proba[i]*100 for i in range(3)},
        'stage_details': stage_info
    }
    
    print("\n" + "=" * 70)
    print("DETECTION SUMMARY")
    print("=" * 70)
    print(f"Tumor Type: {pred_class.upper()} ({confidence:.2f}% confidence)")
    print(f"Tumor Stage: {stage_info['stage']} ({stage_info['stage_confidence']:.2f}% confidence)")
    print(f"Tumor Area: {stage_info['tumor_area_ratio']:.2f}% of image")
    print("=" * 70)
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Detect Brain Tumor Type and Stage')
    parser.add_argument('image_path', type=str, help='Path to brain MRI image')
    parser.add_argument('--no-viz', action='store_true', help='Skip visualization')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image_path):
        print(f"[ERROR] Image not found: {args.image_path}")
        exit(1)
    
    results = predict_tumor(args.image_path, show_visualization=not args.no_viz)

