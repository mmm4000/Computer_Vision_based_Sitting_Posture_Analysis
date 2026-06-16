import cv2
import pandas as pd
import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor
from tqdm import tqdm
import logging
import radiomics
import argparse

# --- 1. 設定 Log 靜音 ---
radiomics.setVerbosity(logging.ERROR)

# --- 2. 您的 Class 定義 (直接沿用) ---
class DirectionalRadiomics:
    def __init__(self):
        # 基礎設定
        self.base_settings = {
            'binWidth': 25,
            'resampledPixelSpacing': None,
            'interpolator': sitk.sitkBSpline,
            'verbose': False,
            'force2D': True,
        }
        
        # 定義 4 個方向
        self.directions = {
            'glcm_0':   [[0, 1]],   # 水平
            'glcm_45':  [[-1, 1]],  # 右上
            'glcm_90':  [[-1, 0]],  # 垂直
            'glcm_135': [[-1, -1]]  # 左上
        }
        
        # 定義要保留的重點特徵 (如果您不想看 100 多個欄位，可以只留這些)
        # 如果想要全部，把這行註解掉即可
        self.target_features = [
            'Contrast', 'Correlation', 'JointEntropy', 'JointEnergy', 'Idm'
        ]

    def extract(self, image_arr, mask_arr):
        sitk_img = sitk.GetImageFromArray(image_arr)
        sitk_mask = sitk.GetImageFromArray(mask_arr)
        
        all_features = {}
        
        # --- A. 計算 4 方向 GLCM ---
        for dir_name, offset in self.directions.items():
            settings = self.base_settings.copy()
            settings['distances'] = [1]
            
            extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
            extractor.settings['offsets'] = offset 
            extractor.disableAllFeatures()
            extractor.enableFeatureClassByName('glcm')
            
            try:
                result = extractor.execute(sitk_img, sitk_mask)
                for key, val in result.items():
                    if "original_glcm_" in key:
                        # 取得特徵名稱 (如 Contrast)
                        feat_name = key.replace("original_glcm_", "")
                        
                        # (選用) 篩選：只留重點特徵
                        if hasattr(self, 'target_features') and feat_name not in self.target_features:
                            continue
                            
                        # 組合新名稱：glcm_0_Contrast
                        new_key = f"{dir_name}_{feat_name}"
                        all_features[new_key] = float(val)
            except Exception as e:
                pass # 忽略錯誤

        # --- B. 計算全向 GLDM ---
        settings_gldm = self.base_settings.copy()
        extractor_omni = featureextractor.RadiomicsFeatureExtractor(**self.base_settings)
        extractor_omni.disableAllFeatures()
        
        # 啟用您指定的所有高階特徵
        extractor_omni.enableFeatureClassByName('gldm')  # 依賴矩陣
        try:
            result_omni = extractor_omni.execute(sitk_img, sitk_mask)
            for key, val in result_omni.items():
                if "gldm" in key or "glrlm" in key or "glszm" in key or "ngtdm" in key:
                    feat_name = key.replace("original_", "") # 保留 gldm_ 前綴
                    all_features[feat_name] = float(val)
        except Exception as e:
            pass

        return all_features


if __name__ == "__main__":
    # --- 新增：設定命令列參數 ---
    parser = argparse.ArgumentParser(description="執行 Radiomics 特徵提取")
    parser.add_argument("--input_csv", required=True, help="輸入的 CSV 檔案路徑")
    parser.add_argument("--output_csv", required=True, help="輸出的 CSV 檔案路徑")
    args = parser.parse_args()

    # --- 3. 主程式執行迴圈 ---
    # 改為讀取外部傳入的參數
    csv_path = args.input_csv
    df = pd.read_csv(csv_path)
    df = df.reset_index(drop=True)

    extractor = DirectionalRadiomics()
    results_list = []

    print(f"開始提取多方向紋理特徵，共 {len(df)} 張...")

    for i in tqdm(range(len(df))):
        img_path = df['img_name'][i]
        mask_path = img_path.replace("Dataset_small_grab_final_deepv3", "Dataset_small_grab_zeroone_deepv3")
        
        try:
            img_gray = cv2.imread(img_path, 0)
            mask = cv2.imread(mask_path, 0)
            
            if img_gray is None or mask is None:
                raise ValueError("圖片或遮罩讀取失敗")

            mask = np.where(mask > 0, 1, 0).astype(np.uint8)
            features = extractor.extract(img_gray, mask)
            
            if not features:
                features = {} 
                
        except Exception as e:
            print(f"特徵提取失敗: {e}")
            features = {}

        results_list.append(features)

    # --- 4. 合併與存檔 ---
    print("正在合併資料...")
    df_features = pd.DataFrame(results_list)
    df_final = pd.concat([df, df_features], axis=1)

    # 改為存到外部指定的路徑
    df_final.to_csv(args.output_csv, index=False)
    print(f"完成！存檔至: {args.output_csv}")