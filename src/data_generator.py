import os
import cv2
import numpy as np
import random
from pathlib import Path

# Constants
IMG_SIZE = 96
WAFER_RADIUS = 40
CLASSES = ['Normal', 'Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Random', 'Scratch', 'Near-full']
SPLITS = {'train': 500, 'val': 100, 'test': 100}  # Number of images per class per split

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

def create_base_wafer(size=IMG_SIZE, radius=WAFER_RADIUS):
    img = np.zeros((size, size), dtype=np.uint8)
    center = (size // 2, size // 2)
    cv2.circle(img, center, radius, 128, -1) # 128 for wafer background
    return img

def add_noise(img, probability=0.05):
    noise = np.random.rand(*img.shape)
    img[noise < probability] = 255 # Defect color
    return img

def generate_center(img):
    center = (img.shape[0] // 2, img.shape[1] // 2)
    cv2.circle(img, center, 15, 255, -1)
    return add_noise(img, 0.02)

def generate_donut(img):
    center = (img.shape[0] // 2, img.shape[1] // 2)
    cv2.circle(img, center, 25, 255, -1)
    cv2.circle(img, center, 15, 128, -1)
    return add_noise(img, 0.02)

def generate_edge_loc(img):
    center = (img.shape[0] // 2, img.shape[1] // 2)
    angle = np.random.randint(0, 360)
    distance = WAFER_RADIUS - 10
    x = int(center[0] + distance * np.cos(np.radians(angle)))
    y = int(center[1] + distance * np.sin(np.radians(angle)))
    cv2.circle(img, (x, y), 10, 255, -1)
    return add_noise(img, 0.02)

def generate_edge_ring(img):
    center = (img.shape[0] // 2, img.shape[1] // 2)
    cv2.circle(img, center, WAFER_RADIUS, 255, 3) # Thickness 3
    return img

def generate_loc(img):
    center = (img.shape[0] // 2, img.shape[1] // 2)
    # Random location within wafer
    while True:
        x = np.random.randint(10, IMG_SIZE - 10)
        y = np.random.randint(10, IMG_SIZE - 10)
        if (x - center[0])**2 + (y - center[1])**2 < (WAFER_RADIUS - 10)**2:
            break
    cv2.circle(img, (x, y), 8, 255, -1)
    return add_noise(img, 0.02)

def generate_random(img):
    # Random defects across the wafer
    mask = img == 128
    noise = np.random.randint(0, 1000, img.shape)
    img[(noise < 20) & mask] = 255
    return img

def generate_scratch(img):
    # Draw random lines
    start_pt = (np.random.randint(20, IMG_SIZE-20), np.random.randint(20, IMG_SIZE-20))
    end_pt = (np.random.randint(20, IMG_SIZE-20), np.random.randint(20, IMG_SIZE-20))
    cv2.line(img, start_pt, end_pt, 255, 2)
    return img

def generate_near_full(img):
    # Large defect covering most of the wafer
    center = (img.shape[0] // 2, img.shape[1] // 2)
    cv2.circle(img, center, WAFER_RADIUS - 5, 255, -1)
    return add_noise(img, 0.05)

def generate_normal(img):
    # Just the clean wafer, maybe very light noise
    return img

GENERATORS = {
    'Normal': generate_normal,
    'Center': generate_center,
    'Donut': generate_donut,
    'Edge-Loc': generate_edge_loc,
    'Edge-Ring': generate_edge_ring,
    'Loc': generate_loc,
    'Random': generate_random,
    'Scratch': generate_scratch,
    'Near-full': generate_near_full
}

def main():
    print(f"Generating data in {BASE_DIR}...")
    
    for split, count in SPLITS.items():
        split_dir = os.path.join(BASE_DIR, split)
        
        for class_name in CLASSES:
            class_dir = os.path.join(split_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            gen_func = GENERATORS[class_name]
            
            for i in range(count):
                img = create_base_wafer()
                img = gen_func(img)
                
                # Ensure background is still 0 (in case drawing went outside)
                # Simple mask based on distance from center
                center = (IMG_SIZE // 2, IMG_SIZE // 2)
                y, x = np.ogrid[:IMG_SIZE, :IMG_SIZE]
                mask = (x - center[0])**2 + (y - center[1])**2 > WAFER_RADIUS**2
                img[mask] = 0
                
                filename = os.path.join(class_dir, f"{class_name}_{i}.png")
                cv2.imwrite(filename, img)
            print(f"Generated {count} images for {split}/{class_name}")

if __name__ == "__main__":
    main()
