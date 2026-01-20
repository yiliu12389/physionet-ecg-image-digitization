# import pandas as pd
# import numpy as np
# import cv2
# import os

# # ================== 配置 ==================
# CSV_PATH = "restored_ecg.csv"     # ← 改成你的 csv 路径
# OUTPUT_PATH = "ecg_mask.png"

# FS = 500                       # 固定采样率
# IMG_WIDTH = 2200
# IMG_HEIGHT = 1700

# PX_PER_SEC = 197.0
# PX_PER_MV  = 80.0
# START_X = 118

# BASELINE_Y_CONFIG = [708, 991, 1275, 1535]
# # =========================================


# def generate_ecg_image(csv_path, fs=500):
#     df = pd.read_csv(csv_path)
#     img = np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8)

#     SEGMENT_SEC = 2.5
#     SEGMENT_WIDTH_PX = int(SEGMENT_SEC * PX_PER_SEC)

#     col_map = ["I", "II", "III", "aVR", "aVL", "aVF",
#                "V1", "V2", "V3", "V4", "V5", "V6"]

#     layout_3x4 = [
#         ("I", 0, 0), ("II", 1, 0), ("III", 2, 0),
#         ("aVR", 0, 1), ("aVL", 1, 1), ("aVF", 2, 1),
#         ("V1", 0, 2), ("V2", 1, 2), ("V3", 2, 2),
#         ("V4", 0, 3), ("V5", 1, 3), ("V6", 2, 3)
#     ]

#     # ----------- 3x4 导联 -----------
#     for lead_name, row_idx, col_idx in layout_3x4:
#         if lead_name in df.columns:
#             series = df[lead_name]
#         else:
#             series = df.iloc[:, col_map.index(lead_name)]

#         start_idx = int(col_idx * SEGMENT_SEC * fs)
#         end_idx = int((col_idx + 1) * SEGMENT_SEC * fs)
#         data_segment = series.iloc[start_idx:end_idx].values

#         base_x = START_X + col_idx * SEGMENT_WIDTH_PX
#         base_y = BASELINE_Y_CONFIG[row_idx]

#         points = []
#         for i, v in enumerate(data_segment):
#             x = int(base_x + (i / fs) * PX_PER_SEC)
#             y = int(base_y - v * PX_PER_MV)
#             points.append([x, y])

#         if len(points) > 1:
#             pts = np.array(points, np.int32).reshape(-1, 1, 2)
#             cv2.polylines(img, [pts], False, 255, 2)

#     # ----------- 底部长导联 II -----------
#     series = df["II"] if "II" in df.columns else df.iloc[:, 1]
#     base_y = BASELINE_Y_CONFIG[3]

#     points = []
#     for i, v in enumerate(series.values):
#         x = int(START_X + (i / fs) * PX_PER_SEC)
#         y = int(base_y - v * PX_PER_MV)
#         points.append([x, y])

#     if len(points) > 1:
#         pts = np.array(points, np.int32).reshape(-1, 1, 2)
#         cv2.polylines(img, [pts], False, 255, 2)

#     return img


# if __name__ == "__main__":
#     mask = generate_ecg_image(CSV_PATH, FS)
#     cv2.imwrite(OUTPUT_PATH, mask)
#     print(f"Saved ECG image to {OUTPUT_PATH}")

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# === 配置路径 ===
# 请确保这两个文件在当前目录下，或者修改为绝对路径
file_restored = 'restored_ecg.csv'
file_gt = '7663343.csv'  # 如果他在子文件夹，请改为 'ecg/datasets/csv/7663343.csv'

def plot_comparison():
    # 1. 读取数据
    if not os.path.exists(file_restored) or not os.path.exists(file_gt):
        print("❌ 找不到文件！请检查文件名路径。")
        return

    df_pred = pd.read_csv(file_restored)
    df_gt = pd.read_csv(file_gt)

    # 2. 设置绘图风格 (黑色背景，让黄色和绿色更显眼)
    plt.style.use('dark_background')
    
    # 准备 12 导联布局 (6行 x 2列)
    leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    fig, axes = plt.subplots(6, 2, figsize=(20, 15))
    axes = axes.flatten()

    print(f"正在绘图... \n绿色 = 原图 (GT)\n黄色 = 你的还原 (Restored)")

    # 3. 循环绘制每个导联
    for i, lead in enumerate(leads):
        ax = axes[i]
        
        # 检查列是否存在
        has_gt = lead in df_gt.columns
        has_pred = lead in df_pred.columns
        
        if has_gt:
            # 绘制真实值 (绿色)
            # alpha=0.7 让它稍微透明一点，方便看重叠
            ax.plot(df_gt[lead].values, color='#00FF00', label='Ground Truth', linewidth=2, alpha=0.7)
            
        if has_pred:
            # 绘制预测值 (黄色)
            # 稍微细一点，叠加在上面
            ax.plot(df_pred[lead].values, color='#FFFF00', label='Restored', linewidth=1.5, alpha=0.9)

        ax.set_title(f'Lead {lead}', color='white', fontsize=12)
        ax.grid(True, color='gray', linestyle='--', alpha=0.3)
        
        # 只在第一个图显示图例，避免遮挡
        if i == 0:
            ax.legend(loc='upper right')

    plt.tight_layout()
    
    # 4. 保存结果
    save_path = 'ecg_compare_result.jpg'
    plt.savefig(save_path, dpi=150)
    print(f"✅ 对比图已保存为: {save_path}")
    # plt.show() # 如果在服务器上运行，请注释掉这一行

if __name__ == '__main__':
    plot_comparison()

