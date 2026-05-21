from ultralytics import YOLO
import cv2
import numpy as np

# ==========================================
# CALIBRATION SETTINGS
# ==========================================
# How many real-world cm² does one single pixel represent in your image?
# (You must adjust this based on camera height or a reference object like a coin)
CM2_PER_PIXEL = 0.05 

# ==========================================
# 1. MATHEMATICAL FUNCTIONS
# ==========================================
def get_leaf_color(img_bgr, polygon_points):
    """Isolates a single YOLO leaf mask and returns its true color."""
    mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    pts = np.array(polygon_points, np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 255)

    hsv_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    valid_pixels = hsv_img[mask == 255]

    if len(valid_pixels) == 0: return "Unknown"

    h, s, v = np.median(valid_pixels, axis=0)  

    if s < 60 and v > 150: return "White"
    if v < 50: return "Dark/Brown"
    if h < 10 or h > 165: return "Red"
    elif h >= 10 and h < 22: return "Orange"
    elif h >= 22 and h < 35: return "Yellow"
    elif h >= 35 and h < 45: return "Light Green"
    elif h >= 45 and h <= 85: return "Green"
    else: return "Other"

def process_canopy(img_bgr, cm2_ratio):
    """Calculates Canopy cm² and generates a visual mask image."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower_plant = np.array([20, 40, 40])  
    upper_plant = np.array([90, 255, 255]) 
    
    # 1. Create the math mask
    plant_mask = cv2.inRange(hsv, lower_plant, upper_plant)
    plant_pixels = cv2.countNonZero(plant_mask)
    
    # 2. Calculate absolute area in cm²
    canopy_area_cm2 = plant_pixels * cm2_ratio
    
    # 3. Create a clean visual image (Black background, isolated green plant)
    canopy_visual = cv2.bitwise_and(img_bgr, img_bgr, mask=plant_mask)
    
    # 4. Add the title bar to the canopy image
    title = f"Total Canopy Area: {canopy_area_cm2:.2f} cm sq"
    cv2.rectangle(canopy_visual, (0, 0), (canopy_visual.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(canopy_visual, title, (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return canopy_area_cm2, canopy_visual

# ==========================================
# 2. MAIN EXECUTION PIPELINE
# ==========================================
print("Loading Model...")
model = YOLO('YOLOv8_Production_Best.pt')

test_image_path = 'test/farm.png' # UPDATE THIS
original_img = cv2.imread(test_image_path)
if original_img is None:
    print(f"❌ Error: Could not load {test_image_path}")
    exit()

# --- OUTPUT 1: CANOPY AREA ---
print("Calculating Canopy Area...")
canopy_cm2, canopy_img_output = process_canopy(original_img, CM2_PER_PIXEL)
cv2.imwrite('test/OUTPUT_1_Canopy_Area.jpg', canopy_img_output)

# --- OUTPUT 2: LEAF DETECTION ---
print("Running YOLOv8 Leaf Counting...")
results = model.predict(source=test_image_path, conf=0.25, save=False)
result = results[0]

color_tally = {"Green": 0, "Light Green": 0, "Yellow": 0, "Orange": 0, "Red": 0, "White": 0, "Dark/Brown": 0, "Other": 0}
total_leaves = len(result.boxes)

# NOTE: Setting masks=False here stops YOLO from painting the leaves blue!
result_array = result.plot(labels=False, masks=False)

if result.masks is not None:
    for box, mask_polygon in zip(result.boxes.xyxy, result.masks.xy):
        leaf_color = get_leaf_color(original_img, mask_polygon)
        if leaf_color in color_tally: color_tally[leaf_color] += 1
            
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(result_array, (x1, y1 - 20), (x1 + 100, y1), (50, 50, 50), -1)
        cv2.putText(result_array, leaf_color, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

# Dynamic title for Output 2
title_parts = [f"Total Leaves: {total_leaves}"]
for color, count in color_tally.items():
    if count > 0: title_parts.append(f"{color}: {count}")
dynamic_title = " | ".join(title_parts)

cv2.rectangle(result_array, (0, 0), (result_array.shape[1], 40), (0, 0, 0), -1)
cv2.putText(result_array, dynamic_title, (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

cv2.imwrite('test/OUTPUT_2_Leaf_Count.jpg', result_array)

# ==========================================
# 3. REPORTING
# ==========================================
print("\n" + "="*50)
print(" 🌿 DIAGNOSTIC REPORT")
print("="*50)
print(f"Canopy Area: {canopy_cm2:.2f} cm sq")
print(f"Total Leaves: {total_leaves}")
for color, count in color_tally.items():
    if count > 0: print(f"  - {color}: {count}")
print("="*50)
print(f"✅ Saved outputs to test/ folder!")