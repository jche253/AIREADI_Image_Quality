import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from skimage import exposure
from tqdm import tqdm

# ---------- USER SETTINGS ----------
input_dir = r"F:\aireadiv3test\09db7762-60a7-4041-a9ab-122bda8d2c90\dataset\retinal_photography\cfp_to_jpg"           # Folder containing original images
output_img_dir = r"F:\aireadiv3test\09db7762-60a7-4041-a9ab-122bda8d2c90\dataset\retinal_photography\cfp_to_jpg_CLIP_CLAHE_224"     # Where processed images will go

csv_path = r"F:\aireadiv3test\09db7762-60a7-4041-a9ab-122bda8d2c90\dataset\retinal_photography\manifest_to_jpg.csv"            # CSV with a 'path' column
output_csv_dir = r"F:\aireadiv3test\09db7762-60a7-4041-a9ab-122bda8d2c90\dataset\retinal_photography"    # Where updated CSV will be saved

resize_hw = (224, 224)
clip_lower, clip_upper = 1, 99      # percentile clipping
clahe_clip = 0.01                   # CLAHE contrast limit
preserve_structure = False          # True to keep subfolders, False = flatten
# -----------------------------------

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def pil_to_gray_np(img):
    return np.array(img.convert("L"), dtype=np.float32)

def gray_np_to_pil_rgb(arr):
    arr = np.clip(arr, 0.0, 1.0)
    arr_u8 = (arr * 255.0 + 0.5).astype(np.uint8)
    rgb = np.stack([arr_u8]*3, axis=-1)
    return Image.fromarray(rgb, mode="RGB")

def clip_clahe_process(img, clip_lower=1, clip_upper=99, clahe_clip=0.01):
    g = pil_to_gray_np(img)
    lo = np.percentile(g, clip_lower)
    hi = np.percentile(g, clip_upper)
    if hi <= lo:
        hi = lo + 1.0
    g = np.clip((g - lo) / (hi - lo), 0.0, 1.0)
    g = exposure.equalize_adapthist(g, clip_limit=clahe_clip)
    return gray_np_to_pil_rgb(g)

def process_image(in_path, out_path):
    img = Image.open(in_path).convert("RGB")
    img = clip_clahe_process(img, clip_lower, clip_upper, clahe_clip)
    img = img.resize(resize_hw, Image.BICUBIC)
    ensure_dir(os.path.dirname(out_path))
    img.save(out_path)

def main():
    # Load CSV
    df = pd.read_csv(csv_path)
    if "path" not in df.columns:
        raise ValueError("CSV must contain a column named 'path'.")

    input_dir_p = Path(input_dir)
    output_img_dir_p = Path(output_img_dir)
    ensure_dir(output_img_dir_p)
    ensure_dir(output_csv_dir)

    new_paths = []
    for p in tqdm(df["path"], desc="Processing images from CSV"):
        p_in = Path(p)
        if not p_in.exists():
            p_in = input_dir_p / p_in.name  # fallback if CSV paths aren't absolute
        if not p_in.exists():
            print(f"[WARN] Missing image: {p_in}")
            new_paths.append("")
            continue

        if preserve_structure and p_in.is_relative_to(input_dir_p):
            rel = p_in.relative_to(input_dir_p)
        else:
            rel = Path(p_in.name)

        p_out = output_img_dir_p / rel
        try:
            process_image(p_in, p_out)
            new_paths.append(str(p_out))
        except Exception as e:
            print(f"[ERROR] Failed on {p_in}: {e}")
            new_paths.append("")

    df["path"] = new_paths

    # Save new CSV
    orig_name = Path(csv_path).stem
    out_csv_name = f"{orig_name}_224_CLIP_CLAHE.csv"
    out_csv_path = Path(output_csv_dir) / out_csv_name
    df.to_csv(out_csv_path, index=False)

    print(f"\n✅ Saved processed images to: {output_img_dir_p}")
    print(f"✅ New CSV saved to: {out_csv_path}")

if __name__ == "__main__":
    main()
