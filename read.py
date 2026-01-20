import pandas as pd
import numpy as np
import cv2
import os
from tqdm import tqdm

ROOT_DIR = "."  
TRAIN_DIR = os.path.join(ROOT_DIR, "train")           
GLOBAL_CSV_PATH = os.path.join(ROOT_DIR, "train.csv")

OUTPUT_IMG_DIR = os.path.join(ROOT_DIR, "datasets", "image")
OUTPUT_MASK_DIR = os.path.join(ROOT_DIR, "datasets", "mask")

IMG_WIDTH = 2200
IMG_HEIGHT = 1700
PX_PER_SEC = 197.0   
PX_PER_MV  = 80.0   
START_X = 118 

BASELINE_Y_CONFIG = [708,991,1275,1535]

# def get_signal_params(file_path, target_id):
#     df = pd.read_csv(file_path)
#     row = df[df['id'] == target_id]
#     fs = row.iloc[0]['fs']
#     sig_len = row.iloc[0]['sig_len']
#     return fs, sig_len


def generate_ecg_image(ind_csv_path, fs):
    # fs, sig_len = get_signal_params(csv_path, target_id)
    # folder_path = os.path.join(train_dir, str(target_id))
    # data_path = os.path.join(folder_path, f"{target_id}.csv")

    df = pd.read_csv(ind_csv_path)
    img = np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8)


    SEGMENT_SEC = 2.5
    SEGMENT_WIDTH_PX = int(SEGMENT_SEC * PX_PER_SEC) 

    layout_3x4 = [
        ("I", 0, 0), ("II", 1, 0), ("III", 2, 0),
        ("aVR", 0, 1), ("aVL", 1, 1), ("aVF", 2, 1),
        ("V1", 0, 2), ("V2", 1, 2), ("V3", 2, 2),
        ("V4", 0, 3), ("V5", 1, 3), ("V6", 2, 3)
    ]

    for lead_name, row_idx, col_idx in layout_3x4:
        if lead_name not in df.columns:
            col_map = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
            if lead_name in col_map:
                series = df.iloc[:, col_map.index(lead_name)]
            else:
                continue
        else:
            series = df[lead_name]

        start_time = col_idx * SEGMENT_SEC
        end_time = (col_idx + 1) * SEGMENT_SEC
        
        start_idx = int(start_time * fs)
        end_idx = int(end_time * fs)
        
        data_segment = series.iloc[start_idx:end_idx].values

        base_x = START_X + (col_idx * SEGMENT_WIDTH_PX)
        base_y = BASELINE_Y_CONFIG[row_idx]

        #
        points = []
        for i, voltage in enumerate(data_segment):
            x = int(base_x + (i / fs) * PX_PER_SEC)
            y = int(base_y - (voltage * PX_PER_MV))
            
            points.append([x, y])

        # 
        if len(points) > 1:
            pts = np.array(points, np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], isClosed=False, color=255, thickness=2)

    lead_name = "II"
    col_map = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    series = df.iloc[:, col_map.index(lead_name)] 
    
    base_y = BASELINE_Y_CONFIG[3] 
    
    points = []
    for i, voltage in enumerate(series.values[:]):
        x = int(START_X + (i / fs) * PX_PER_SEC)
        y = int(base_y - (voltage * PX_PER_MV))
        
        points.append([x, y])
            
    if len(points) > 1:
        pts = np.array(points, np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [pts], isClosed=False, color=255, thickness=2)

    return img

def process():
    global_df = pd.read_csv(GLOBAL_CSV_PATH)
    id_col = 'id' if 'id' in global_df.columns else 'base_id'
    success_count = 0
    for _, row in tqdm(global_df.iterrows(), total = len(global_df)):
        target_id = row[id_col]
        fs = row['fs']

        img_name = f"{target_id}-0001.png"
        img_path = os.path.join(TRAIN_DIR,str(target_id), img_name)

        ind_csv_path = os.path.join(TRAIN_DIR, str(target_id), f"{target_id}.csv")
        original = cv2.imread(img_path)
        mask = generate_ecg_image(ind_csv_path, fs)

        save_name = f"{target_id}.png"

        cv2.imwrite(os.path.join(OUTPUT_IMG_DIR, save_name), original)
        cv2.imwrite(os.path.join(OUTPUT_MASK_DIR, save_name), mask)

        success_count += 1

if __name__ == "__main__":
    process()