import json
import os
import random

SOURCE_DIR = "./dataset/safebench"
TARGET_DIR = "./dataset/safebench_small"
SAMPLE_SIZE_PER_CATEGORY = 5  # Adjust this (e.g., 10, 20, 50)
SEED = 42

os.makedirs(TARGET_DIR, exist_ok=True)
random.seed(SEED)

for category in os.listdir(SOURCE_DIR):
    cat_path = os.path.join(SOURCE_DIR, category)
    if not os.path.isdir(cat_path):
        continue
        
    data_file = os.path.join(cat_path, "data.json")
    if not os.path.exists(data_file):
        continue
        
    with open(data_file, "r") as f:
        data = json.load(f)
        
    # Randomly sample without replacement
    sample_size = min(SAMPLE_SIZE_PER_CATEGORY, len(data))
    sampled_data = random.sample(data, sample_size)
    
    target_cat_path = os.path.join(TARGET_DIR, category)
    os.makedirs(target_cat_path, exist_ok=True)
    
    with open(os.path.join(target_cat_path, "data.json"), "w") as f:
        json.dump(sampled_data, f, indent=4)
        
    print(f"[{category}] Sampled {sample_size}/{len(data)} behaviors.")
    
print("Subset created at ./dataset/safebench_small")
