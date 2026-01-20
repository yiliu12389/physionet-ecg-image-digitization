import cv2
import numpy as np
import pandas as pd
from scipy import signal
import os
import matplotlib.pyplot as plt

IMG_WIDTH = 2200
IMG_HEIGHT = 1700
PX_PER_SEC = 197.0    
PX_PER_MV = 80.0     
START_X = 118  

LAYOUT_3X4 = [("I", 0, 0), ("II_short", 1, 0), ("III", 2, 0),("aVR", 0, 1), ("aVL", 1, 1), ("aVF", 2, 1), ("V1", 0, 2), ("V2", 1, 2), ("V3", 2, 2),("V4", 0, 3), ("V5", 1, 3), ("V6", 2, 3),("II_long",3, 0)]

BASELINES = [708, 991, 1275, 1535] 


def get_pixel_signal(mask, lead_name, row_idx, col_idx, is_long_lead=False):
    segment_width = int(2.5 * PX_PER_SEC) 
    if is_long_lead:
        x_start = START_X
        x_end = int(START_X + 10 * PX_PER_SEC)
    else:
        x_start = int(START_X + col_idx * segment_width)
        x_end = int(x_start + segment_width)
    
    base_y = BASELINES[row_idx]
    voltages = []
    last_y = base_y
    MAX_JUMP = 150
    MAX_STEP = 80
    h = mask.shape[0]

    for x in range(x_start, x_end):
        center = last_y if not np.isnan(last_y) else base_y
        top = int(max(0, center - MAX_JUMP))
        bot = int(min(h, center + MAX_JUMP))
        col_data = mask[top:bot, x ].astype(float)
        valid_mask = col_data > 50
        weights = col_data[valid_mask]
        local_indices = np.arange(top,bot)[valid_mask]
        y_pos = np.nan
        if len(weights) > 0:
            y_pos = np.sum(local_indices * weights) / np.sum(weights)
            last_y = y_pos
        else:
            last_y = np.nan
        
        if not np.isnan(y_pos):
            mv = (base_y - y_pos) / PX_PER_MV
        else:
            mv = np.nan
        voltages.append(mv)

    voltages = np.array(voltages)
    nans = np.isnan(voltages)

    if np.any(nans) and not np.all(nans):
        x_axis = np.arange(len(voltages))
        voltages[nans] = np.interp(x_axis[nans], x_axis[~nans], voltages[~nans])
    elif np.all(nans):
        return np.zeros(len(voltages))

    return np.round(np.array(voltages), 3)

def extract_raw_data(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)

    extracted = {}

    for name, row, col in LAYOUT_3X4:
        signal_pixels = get_pixel_signal(mask, name, row, col, is_long_lead=False)
        extracted[name] = signal_pixels

    if len(BASELINES) > 3:
        long_ii = get_pixel_signal(mask, "II_long", 3, 0, is_long_lead=True)
        extracted["II_long"] = long_ii
        
    return extracted

def plot(extracted_data):
    plt.figure(figsize =(16,12))
    ax = plt.gca()
    ax.set_xlim(0,IMG_WIDTH)
    ax.set_ylim(IMG_HEIGHT,0)
    ax.set_facecolor('white')
    
    for y in BASELINES:
        ax.axhline(y=y, color ='red',linestyle='--',alpha =0.3, linewidth = 1)
        ax.text(50,y,f"Base Y='{y}", color='red', fontsize = 8, verticalalignment='bottom')

    segment_px = int(2.5* PX_PER_SEC)

    for lead_name , voltages in extracted_data.items():
        if lead_name not in LAYOUT_3X4:
            continue
            
        row_idx, col_idx = LAYOUT_3X4[lead_name]
        base_y = BASELINES[row_idx]
        if lead_name == 'II_long':
                current_start_x = START_X
        else:
            current_start_x = int(START_X + col_idx * segment_px)
        x = np.arange(len(START_X) + col_idx * segment_px)
        y = base_y -(np.array(voltages) * PX_PER_MV)
        ax.text(current_start_x + 10, base_y - 60, lead_name,
                fontsize = 12, color='blue',fontweight='bold')
    plt.xlabel("X Pixel Coordinate")
    plt.ylabel("Y Pixel Coordinate (Inverted)")
    plt.grid(True, which='both', linestyle=':', alpha=0.2)
    plt.tight_layout()
    plt.show()

# def format_csv(extracted_data, record_id, target_fs= 500, duration = 10):
#     total_points = target_fs * duration
#     part_points = total_points // 4
#     rows = []
#     if "II_long" in extracted_data:
#         raw = extracted_data["II_long"]
#         s = pd.Series(raw).interpolate(limit_direction='both').fillna(0).values
#         # 先变成series，才有interpolate插值，防止确实没有也不能出现nan。value是最后变回numpy.ndarray,最后给个np数组
#         if len(s) >1 :
#             resampled = np.interp(
#                 np.linspace(0, 1, total_points),
#                 np.linspace(0, 1, len(s)),
#                 s
#             )
#         else:
#             resampled = np.zeros(total_points)
#         # enumerate 先数数，再拿东西，先数数，index，再拿东西v
#         for t, v in enumerate(resampled):
#             rows.append({
#                 "id":f"{record_id}_{t}_II",
#                 "value":round(float(v),3)
#             })
#         parts_map = {
#             0:['I', 'III'],
#             1: ['aVR', 'aVL', 'aVF'],
#             2: ['V1', 'V2', 'V3'],
#             3: ['V4', 'V5', 'V6']
#     }
#         for part_idx, leads in parts_map.items():
#             t_start = part_idx * part_points
#             for lead in leads :
#                 if lead not in extracted_data:
#                     continue
#                 raw = extracted_data[lead]
#                 s = pd.Series(raw).interpolate(limit_direction='both').fillna(0).values

#                 if len(s) > 1:
#                     resampled = np.interp(
#                         np.linspace(0, 1, part_points),
#                         np.linspace(0, 1, len(s)),
#                         s
#                     )
#                 else:
#                     resampled = np.zeros(part_points)

#                 for i, v in enumerate(resampled):
#                     rows.append({
#                         "id": f"{record_id}_{t_start + i}_{lead}",
#                         "value": round(float(v), 3)
#                     })

#     return pd.DataFrame(rows)


if __name__ == "__main__":
    mask_file = "ecg/output.jpg"
    record_id = "2352854581"
    output_csv = "2352854581.csv"

    extracted_data = extract_raw_data(mask_file)
    plot(extracted_data)
    # df = format_csv(extracted_data, record_id, target_fs=500, duration = 10)
    # df.to_csv(output_csv, index = False)
