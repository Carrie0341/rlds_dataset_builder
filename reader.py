import tensorflow_datasets as tfds
import tensorflow as tf
import numpy as np

# --- 您需要修改的參數 ---
# 只需要提供包含版本號 (1.0.0) 的資料夾路徑
DATASET_DIR = '/home/miislab-server4/Cary/workspace/openvla/data/modified_libero_rlds'
DATASET_NAME = 'libero_10_no_noops' # 根據您的路徑結構，這似乎是資料集名稱

# 構建包含版本號的完整路徑
full_dataset_path = f"{DATASET_DIR}/{DATASET_NAME}/1.0.0"

print(f"--- 正在使用 TFDS 函式庫讀取資料集: {full_dataset_path} ---")

try:
    # 使用 tfds.builder_from_directory 來讀取您的本地檔案和元數據
    # 這是 TFDS 提供的標準方法，用來載入不在官方目錄中的自訂資料集
    builder = tfds.builder_from_directory(builder_dir=full_dataset_path)

    # as_dataset() 會回傳一個 tf.data.Dataset 物件
    # TFDS 會自動處理所有複雜的解析
    dataset = builder.as_dataset(split='train')

    # 現在，dataset 中的每一個元素就是一個完整的、解析好的 episode
    # 它是一個字典，結構與 features.json 完全對應

    # 取出第一個 episode 來看看
    for episode in dataset.take(2):
        print("\n====================== Episode 0 (成功解析！) ======================")
        
        # 印出 episode 中的 high-level keys
        print("Episode 包含的欄位:", list(episode.keys()))
        
        # 查看 episode_metadata
        print("\n--- [Episode Metadata] ---")
        # .numpy().decode() 可以讓輸出的字串更乾淨
        file_path = episode['episode_metadata']['file_path'].numpy().decode('utf-8')
        print(f"file_path: {file_path}")

        # steps 本身也是一個 tf.data.Dataset
        steps_dataset = episode['steps']
        print(f"\n--- [Steps] ---")
        print(f"'steps' 是一個 tf.data.Dataset，包含 episode 的所有時間步。")

        # 我們可以從 steps_dataset 中取出幾個 step 來看看
        print("\n--- [檢視前 2 個 Steps 的內容] ---")
        for i, step in enumerate(steps_dataset.take(10)):
            print(f"\n---------- Step {i} ----------")
            # step 也是一個解析好的字典
            for key, value in step.items():
                
                # *** 核心修正：檢查 value 是否為字典 (針對 'observation' 欄位) ***
                if isinstance(value, dict):
                    print(f"- {key}: (這是一個字典，包含以下子欄位)")
                    # 遍歷巢狀字典
                    for sub_key, sub_value in value.items():
                        # 對於影像，只印出形狀和型態
                        if 'image' in sub_key:
                            print(f"    - {sub_key}:")
                            print(f"      影像 Tensor: 形狀={sub_value.shape}, 型態={sub_value.dtype}")
                        # 對於其他子欄位 (如 state)，印出完整資訊
                        else:
                            print(f"    - {sub_key}:")
                            print(f"      Tensor: 形狀={sub_value.shape}, 型態={sub_value.dtype}, 數值={sub_value.numpy()}")
                # 如果 value 不是字典，那就是一個普通的 Tensor
                else:
                    print(f"- {key}:")
                    print(f"  Tensor: 形狀={value.shape}, 型態={value.dtype}, 數值={value.numpy()}")

    print("\n\n--- 檢視完畢 ---")
    print("所有資料均已成功讀取與解析！")

except Exception as e:
    print(f"\n發生錯誤：{e}")
    print("請確認 DATASET_DIR 和 DATASET_NAME 是否正確，並且資料夾結構完整。")
