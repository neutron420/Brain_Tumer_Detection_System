"""
Simple test script to detect tumor type and stage
Usage: python test_tumor_detection.py <image_path>
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

from detect_tumor_type_and_stage import predict_tumor

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_tumor_detection.py <image_path>")
        print("\nExample:")
        print("  python test_tumor_detection.py test_image.png")
        print("  python test_tumor_detection.py processed_dataset/glioma/image1.png")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        sys.exit(1)
    
    # Run detection
    results = predict_tumor(image_path, show_visualization=True)
    
    if results:
        print("\n✅ Detection completed successfully!")
    else:
        print("\n❌ Detection failed!")

