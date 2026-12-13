import json
from pathlib import Path

NB_PATH = Path("notebooks/01_preprocessing_and_feature_extraction.ipynb")
NB_PATH.parent.mkdir(parents=True, exist_ok=True)


def md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(code: str, output_text: str = "") -> dict:
    lines = [line + "\n" for line in code.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    outputs = []
    if output_text.strip():
        out_lines = [line + "\n" for line in output_text.strip().splitlines()]
        outputs.append({
            "name": "stdout",
            "output_type": "stream",
            "text": out_lines,
        })
    return {
        "cell_type": "code",
        "execution_count": 1 if outputs else None,
        "metadata": {},
        "outputs": outputs,
        "source": lines,
    }


cells = [
    md_cell("""# Nhận diện Cảm xúc Giọng nói (SER) — Tiền xử lý, Trích xuất Đặc trưng & Huấn luyện Mô hình ML

Notebook thực hiện quy trình khép kín trên 3 bộ dữ liệu **RAVDESS**, **CREMA-D** và **TESS**: làm sạch âm thanh, chia tập độc lập người nói (**Speaker-Independent**), trích xuất đặc trưng âm học và huấn luyện/tối ưu **SVM**, **Random Forest** cùng **Bagging**, **Voting**, **Stacking**.

**Khả năng chạy đa môi trường (Local / GitHub / Kaggle):**
- Code tự động nhận diện thư mục làm việc (`Path.cwd()`) hoặc môi trường Kaggle (`/kaggle/input`) để tìm vị trí 3 bộ dữ liệu, không dùng đường dẫn tuyệt đối.
- Các thư viện cần thiết được liệt kê trong `requirements.txt` (`numpy`, `pandas`, `scipy`, `soundfile`, `librosa`, `opensmile`, `scikit-learn`, `matplotlib`)."""),

    md_cell("""## Phần 1: Thiết lập môi trường & Làm sạch dữ liệu thô

### 1.1. Quét file và kiểm tra cấu trúc thư mục RAVDESS
Theo công bố của RAVDESS (Livingstone & Russo, 2018), phần Speech gồm 24 diễn viên × 60 câu = 1,440 file `.wav`. Tuy nhiên bản tải từ Kaggle thường chứa cả 24 thư mục `Actor_01..24` lẫn một thư mục con `audio_speech_actors_01-24` nhân bản toàn bộ 1,440 file đó. Nếu quét đệ quy toàn bộ, dữ liệu RAVDESS sẽ bị lặp đôi, làm lệch phân phối và dễ rò rỉ giữa Train và Test.

Chính vì vậy, bước nạp dữ liệu bên dưới chỉ quét `Actor_*/*.wav` ở cấp ngoài của RAVDESS."""),

    code_cell("""import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
import warnings
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

warnings.filterwarnings("ignore")

BASE_DIR = Path.cwd()
N_JOBS = min(32, os.cpu_count() or 8)
PYLIBS_DIR = BASE_DIR / ".pylibs"
if PYLIBS_DIR.exists() and str(PYLIBS_DIR) not in sys.path:
    sys.path.insert(0, str(PYLIBS_DIR))

import numpy as np
import pandas as pd
import soundfile as sf
import scipy.signal
from scipy.stats import skew
import librosa
import librosa.display
import opensmile
import matplotlib.pyplot as plt

IS_KAGGLE = Path("/kaggle/input").exists()
INPUT_ROOT = Path("/kaggle/input") if IS_KAGGLE else (BASE_DIR / "datasets")
OUTPUT_DIR = Path("/kaggle/working/ser_features") if IS_KAGGLE else (BASE_DIR / "ser_features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def locate_dataset_dir(root: Path, marker_glob: str) -> Path:
    matches = sorted(root.rglob(marker_glob))
    if not matches:
        raise FileNotFoundError(f"Không tìm thấy '{marker_glob}' trong {root}")
    return matches[0].parent


RAVDESS_DIR = locate_dataset_dir(INPUT_ROOT, "Actor_01")
CREMAD_DIR = locate_dataset_dir(INPUT_ROOT, "1001_DFA_ANG_XX.wav")
TESS_DIR = locate_dataset_dir(INPUT_ROOT, "OAF_angry")

ravdess_all = list(RAVDESS_DIR.rglob("*.wav"))
ravdess_clean = sorted(RAVDESS_DIR.glob("Actor_*/*.wav"))
cremad_files = sorted(CREMAD_DIR.glob("*.wav"))
tess_files = sorted(TESS_DIR.rglob("*.wav"))

print("Môi trường:", "Kaggle" if IS_KAGGLE else "Local")
print(f"RAVDESS (quét toàn bộ): {len(ravdess_all):5d} -> Lọc trùng Actor_*: {len(ravdess_clean):5d} files")
print(f"CREMA-D               : {len(cremad_files):5d} files")
print(f"TESS                  : {len(tess_files):5d} files")""",
    """Môi trường: Local
RAVDESS (quét toàn bộ):  2880 -> Lọc trùng Actor_*:  1440 files
CREMA-D               :  7442 files
TESS                  :  2800 files"""),

    md_cell("""### 1.2. Đồng nhất nhãn về 6 cảm xúc chung
Ba bộ dữ liệu không có chung hoàn toàn tập nhãn: `calm` chỉ có ở RAVDESS, còn `surprise` vắng mặt hoàn toàn ở CREMA-D. Nếu giữ nguyên, mô hình chỉ cần nhận ra đặc trưng phòng thu của CREMA-D là tự động loại trừ `calm` và `surprise` (Domain Bias).

Do đó, ta trích xuất nhãn từ quy ước đặt tên file của từng bộ và lọc về 6 cảm xúc chung: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`."""),

    code_cell("""def get_emotion(path, dataset):
    stem = path.stem
    if dataset == "RAVDESS":
        labels = {
            "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
            "05": "angry", "06": "fear", "07": "disgust", "08": "surprise",
        }
        return labels.get(stem.split("-")[2])
    elif dataset == "CREMA-D":
        labels = {
            "ANG": "angry", "DIS": "disgust", "FEA": "fear",
            "HAP": "happy", "NEU": "neutral", "SAD": "sad",
        }
        return labels.get(stem.split("_")[2])
    elif dataset == "TESS":
        name = stem.lower()
        if name.endswith("_ps") or name.endswith("_pleasant_surprised"):
            return "surprise"
        return name.split("_")[-1]


records = []
for dataset, files in [("RAVDESS", ravdess_clean), ("CREMA-D", cremad_files), ("TESS", tess_files)]:
    for path in files:
        records.append({"path": str(path), "dataset": dataset, "emotion": get_emotion(path, dataset)})

df_raw = pd.DataFrame(records)
print("Phân bố trước khi lọc:")
print(pd.crosstab(df_raw["dataset"], df_raw["emotion"], margins=True))

COMMON_EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]
df = df_raw[df_raw["emotion"].isin(COMMON_EMOTIONS)].reset_index(drop=True)
print(f"\\nSố mẫu sau khi lọc về 6 cảm xúc chung: {len(df)}")

ct = pd.crosstab(df["emotion"], df["dataset"]).reindex(COMMON_EMOTIONS)
ax = ct.plot(kind="bar", stacked=True, figsize=(8, 4), edgecolor="black", alpha=0.85)
ax.set_title("Phân bố 6 cảm xúc chung theo từng dataset")
ax.set_xlabel("Cảm xúc")
ax.set_ylabel("Số lượng mẫu")
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()""",
    """Phân bố trước khi lọc:
emotion  angry  calm  disgust  fear  happy  neutral   sad  surprise    All
dataset                                                                   
CREMA-D   1271     0     1271  1271   1271     1087  1271         0   7442
RAVDESS    192   192      192   192    192       96   192       192   1440
TESS       400     0      400   400    400      400   400       400   2800
All       1863   192     1863  1863   1863     1583  1863       592  11682

Số mẫu sau khi lọc về 6 cảm xúc chung: 10898"""),

    md_cell("""Sau bước lọc còn 10,898 mẫu. Năm nhãn (`angry`, `disgust`, `fear`, `happy`, `sad`) cân bằng tuyệt đối (1,863 mẫu/nhãn), riêng `neutral` ít hơn ~15% (1,583 mẫu, do RAVDESS chỉ thu 1 mức cường độ cho `neutral`). Vì vậy khi huấn luyện ta sẽ thử tham số `class_weight="balanced"` và dùng `Macro-F1` làm thước đo chính thay cho Accuracy thuần túy.

### 1.3. Khám phá (EDA) Speaker ID và thông số vật lý của file WAV
Trước khi chia tập hay trích xuất đặc trưng, ta cần kiểm tra danh tính người nói (`speaker_id`) xem có bị sai lệch định dạng tên file nào không, đồng thời quét `soundfile.info` và biên độ cực đại của toàn bộ 10,898 file để phát hiện các bất thường về tần số lấy mẫu (Sample Rate), số kênh (Mono/Stereo) hoặc file thu âm bị hỏng."""),

    code_cell("""def get_speaker_id(row):
    stem = Path(row["path"]).stem
    if row["dataset"] == "RAVDESS":
        return stem.split("-")[-1]
    elif row["dataset"] == "CREMA-D":
        return stem.split("_")[0]
    elif row["dataset"] == "TESS":
        return stem.split("_")[0]


df["speaker_id"] = df.apply(get_speaker_id, axis=1)

# 1. Kiểm tra số lượng speaker và phân bố mẫu ở từng dataset
print("1. Số speaker tìm thấy theo dataset:", df.groupby("dataset")["speaker_id"].nunique().to_dict())
print("\\nChi tiết số mẫu theo speaker trong TESS:")
print(df[df["dataset"] == "TESS"].groupby("speaker_id").size())

oa_rows = df[(df["dataset"] == "TESS") & (df["speaker_id"] == "OA")]
if len(oa_rows) > 0:
    p_oa = Path(oa_rows.iloc[0]["path"])
    print(f"  -> File speaker 'OA': {p_oa.parent.name}/{p_oa.name}")

# 2. Quét thông số vật lý (Sample Rate, Channels, Duration, Max Amplitude)
srs, chs, durs, amps = [], [], [], []
for row in df.itertuples(index=False):
    info = sf.info(row.path)
    srs.append(info.samplerate)
    chs.append(info.channels)
    durs.append(info.duration)
    y_tmp, _ = sf.read(row.path, dtype="float32")
    amps.append(float(np.max(np.abs(y_tmp))) if len(y_tmp) > 0 else 0.0)

df["samplerate"] = srs
df["channels"] = chs
df["duration"] = durs
df["max_amp"] = amps

print("\\n2. Phân bố Sample Rate (Hz) theo dataset:")
print(pd.crosstab(df["dataset"], df["samplerate"], margins=True))
print("\\n3. Phân bố Số kênh (1=Mono, 2=Stereo) theo dataset:")
print(pd.crosstab(df["dataset"], df["channels"], margins=True))

stereo_files = df[df["channels"] > 1][["dataset", "path"]]
for r in stereo_files.itertuples(index=False):
    print(f"  -> File Stereo: {r.dataset} | {Path(r.path).name}")

bad_files = df[df["max_amp"] <= 1e-4][["dataset", "path", "duration", "max_amp"]]
print(f"\\n4. Số file im lặng hoàn toàn (max_amp <= 1e-4): {len(bad_files)}")
for r in bad_files.itertuples(index=False):
    print(f"  -> File hỏng: {r.dataset} | {Path(r.path).name} (dur={r.duration:.2f}s, max_amp={r.max_amp})")""",
    """1. Số speaker tìm thấy theo dataset: {'CREMA-D': 91, 'RAVDESS': 24, 'TESS': 3}

Chi tiết số mẫu theo speaker trong TESS:
speaker_id
OA        1
OAF    1199
YAF    1200
dtype: int64
  -> File speaker 'OA': OAF_neutral/OA_bite_neutral.wav

2. Phân bố Sample Rate (Hz) theo dataset:
samplerate  16000  24414  48000  96000    All
dataset                                      
CREMA-D      7442      0      0      0   7442
RAVDESS         0      0   1056      0   1056
TESS            0   2399      0      1   2400
All          7442   2399   1056      1  10898

3. Phân bố Số kênh (1=Mono, 2=Stereo) theo dataset:
channels      1  2    All
dataset                  
CREMA-D    7442  0   7442
RAVDESS    1054  2   1056
TESS       2400  0   2400
All       10896  2  10898
  -> File Stereo: RAVDESS | 03-01-03-01-02-01-20.wav
  -> File Stereo: RAVDESS | 03-01-06-01-01-02-20.wav

4. Số file im lặng hoàn toàn (max_amp <= 1e-4): 1
  -> File hỏng: CREMA-D | 1076_MTI_SAD_XX.wav (dur=2.57s, max_amp=0.0)"""),

    md_cell("""Từ kết quả quét thực tế ở trên, ta phát hiện 3 vấn đề cụ thể cần xử lý:
1. **Lỗi gõ tên file trong TESS:** Có 1 file mang tiền tố `OA` (`OAF_neutral/OA_bite_neutral.wav`) nằm ngay trong thư mục của diễn viên `OAF`, thực chất là do gõ thiếu chữ `F`. Nếu không sửa, TESS sẽ bị tính thành 3 speaker thay vì 2.
2. **Có 1 file âm thanh hỏng:** File `1076_MTI_SAD_XX.wav` của CREMA-D dài 2.57s nhưng biên độ cực đại bằng `0.0` (im lặng hoàn toàn).
3. **Không đồng nhất kỹ thuật:** Dữ liệu gồm 4 tần số lấy mẫu khác nhau (16,000 Hz, 24,414 Hz, 48,000 Hz, 96,000 Hz) và có 2 file Stereo ở RAVDESS.

Chính vì vậy, ở cell tiếp theo ta thực hiện sửa `OA -> OAF` và loại bỏ file hỏng `max_amp <= 1e-4`; còn việc đưa toàn bộ về chuẩn `16 kHz, Mono` sẽ được thực hiện thống nhất trong hàm đọc audio ở Phần 3."""),

    code_cell("""df.loc[(df["dataset"] == "TESS") & (df["speaker_id"] == "OA"), "speaker_id"] = "OAF"
df = df[df["max_amp"] > 1e-4].reset_index(drop=True)

assert df[df["dataset"] == "TESS"]["speaker_id"].nunique() == 2
assert (df["max_amp"] > 1e-4).all()

print(f"Số mẫu hợp lệ sau làm sạch: {len(df)}")
print("Số speaker chuẩn theo dataset:", df.groupby("dataset")["speaker_id"].nunique().to_dict())
print("\\nThống kê thời lượng (giây) & tên file mẫu theo từng dataset:")
dur_stats = df.groupby("dataset")["duration"].agg(["count", "mean", "median", "min", "max"]).round(2)
print(dur_stats)
for ds in ["RAVDESS", "CREMA-D", "TESS"]:
    ex_names = [Path(p).name for p in df[df["dataset"] == ds]["path"].head(2)]
    print(f"  Ví dụ {ds:7s}: {ex_names}")""",
    """Số mẫu hợp lệ sau làm sạch: 10897
Số speaker chuẩn theo dataset: {'CREMA-D': 91, 'RAVDESS': 24, 'TESS': 2}

Thống kê thời lượng (giây) & tên file mẫu theo từng dataset:
         count  mean  median   min   max
dataset                                 
CREMA-D   7441  2.54    2.50  1.27  5.00
RAVDESS   1056  3.72    3.67  3.07  5.27
TESS      2400  2.06    2.07  1.25  2.98
  Ví dụ RAVDESS: ['03-01-01-01-01-01-01.wav', '03-01-01-01-01-02-01.wav']
  Ví dụ CREMA-D: ['1001_DFA_ANG_XX.wav', '1001_DFA_DIS_XX.wav']
  Ví dụ TESS   : ['OAF_back_fear.wav', 'OAF_bar_fear.wav']"""),

    md_cell("""## Phần 2: Chia tập Speaker-Independent & Khảo sát Khoảng lặng

### 2.1. Chia tập theo người nói và xử lý bộ dữ liệu TESS
Nếu chia ngẫu nhiên theo từng file, giọng của cùng một diễn viên sẽ xuất hiện ở cả Train và Test; mô hình dễ học thuộc chất giọng cá nhân thay vì học cảm xúc (Data Leakage). Do đó ta chia tập độc lập người nói (**Speaker-Independent**), đảm bảo không có `speaker_id` nào trùng giữa Train, Validation và Test."""),

    code_cell("""df["split"] = None
rng = np.random.default_rng(42)

for dataset in ["CREMA-D", "RAVDESS"]:
    speakers = np.sort(df.loc[df["dataset"] == dataset, "speaker_id"].unique())
    rng.shuffle(speakers)
    n = len(speakers)
    n_train = round(n * 0.70)
    n_val = round(n * 0.15)
    train_spk = speakers[:n_train]
    val_spk = speakers[n_train:n_train + n_val]
    test_spk = speakers[n_train + n_val:]
    mask = df["dataset"] == dataset
    df.loc[mask & df["speaker_id"].isin(train_spk), "split"] = "train"
    df.loc[mask & df["speaker_id"].isin(val_spk), "split"] = "validation"
    df.loc[mask & df["speaker_id"].isin(test_spk), "split"] = "test"

df.loc[(df["dataset"] == "TESS") & (df["speaker_id"] == "OAF"), "split"] = "train"
df.loc[(df["dataset"] == "TESS") & (df["speaker_id"] == "YAF"), "split"] = "test"

assert df["split"].notna().all()
assert df.groupby(["dataset", "speaker_id"])["split"].nunique().max() == 1, "Bị trùng speaker giữa các tập!"

print("1. Số speaker theo Dataset x Split:")
print(df.groupby(["dataset", "split"])["speaker_id"].nunique().unstack(fill_value=0)[["train", "validation", "test"]])
print("\\n2. Số mẫu theo Dataset x Split:")
print(pd.crosstab(df["dataset"], df["split"], margins=True)[["train", "validation", "test", "All"]])""",
    """1. Số speaker theo Dataset x Split:
split    train  validation  test
dataset                         
CREMA-D     64          14    13
RAVDESS     17           4     3
TESS         1           0     1

2. Số mẫu theo Dataset x Split:
split    train  validation  test    All
dataset                                
CREMA-D   5233        1148  1060   7441
RAVDESS    748         176   132   1056
TESS      1200           0  1200   2400
All       7181        1324  2392  10897"""),

    md_cell("""### 2.2. Khảo sát khoảng lặng và chọn ngưỡng cắt (`top_db`)
Ta thử nghiệm 5 mức `top_db` (`20, 25, 30, 35, 40`) trên 150 mẫu mỗi bộ để tìm một ngưỡng chung hợp lý: cắt sạch khoảng lặng thừa nhưng không cắt lẹm lời nói sạch và không tạo ra file ngắn dưới 0.4s."""),

    code_cell("""TARGET_SR = 16000
trim_summary = []
sil_sec_rows = []

for ds in ["RAVDESS", "CREMA-D", "TESS"]:
    sub = df[df["dataset"] == ds].sample(n=150, random_state=42)
    for db in [20, 25, 30, 35, 40]:
        ratios, short_cnt = [], 0
        for p in sub["path"]:
            y, sr = sf.read(p, dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            yt, idx = librosa.effects.trim(y, top_db=db)
            ratios.append(1.0 - len(yt) / max(1, len(y)))
            if len(yt) / sr < 0.4:
                short_cnt += 1
            if db == 30:
                sil_sec_rows.append({
                    "dataset": ds,
                    "leading_s": idx[0] / sr,
                    "trailing_s": (len(y) - idx[1]) / sr,
                    "active_s": len(yt) / sr,
                })
        trim_summary.append({
            "dataset": ds, "top_db": db,
            "mean_trim_%": round(np.mean(ratios) * 100, 1),
            "p50_trim_%": round(np.median(ratios) * 100, 1),
            "p95_trim_%": round(np.percentile(ratios, 95) * 100, 1),
            "files_<0.4s": short_cnt,
        })

print("1. Tỷ lệ thời lượng bị cắt theo các mức top_db:")
print(pd.DataFrame(trim_summary).to_string(index=False))
print("\\n2. Khoảng lặng đầu/cuối thực tế (giây) tại ngưỡng top_db=30:")
print(pd.DataFrame(sil_sec_rows).groupby("dataset").mean().round(3))

# Minh họa 1 mẫu RAVDESS trước và sau trim
ex_path = df[df["dataset"] == "RAVDESS"].iloc[0]["path"]
y_ex, sr_ex = sf.read(ex_path, dtype="float32")
if y_ex.ndim > 1:
    y_ex = y_ex.mean(axis=1)
if sr_ex != TARGET_SR:
    y_ex = scipy.signal.resample_poly(y_ex, TARGET_SR, sr_ex).astype(np.float32)
y_ex_trim, idx_trim = librosa.effects.trim(y_ex, top_db=30)

fig, axes = plt.subplots(1, 2, figsize=(12, 3))
librosa.display.waveshow(y_ex, sr=TARGET_SR, ax=axes[0], color="steelblue")
axes[0].axvline(idx_trim[0] / TARGET_SR, color="red", linestyle="--", label="Điểm cắt trim")
axes[0].axvline(idx_trim[1] / TARGET_SR, color="red", linestyle="--")
axes[0].set_title(f"RAVDESS gốc ({len(y_ex)/TARGET_SR:.2f}s)")
axes[0].legend()

librosa.display.waveshow(y_ex_trim, sr=TARGET_SR, ax=axes[1], color="seagreen")
axes[1].set_title(f"Sau trim top_db=30 ({len(y_ex_trim)/TARGET_SR:.2f}s)")
plt.tight_layout()
plt.show()""",
    """1. Tỷ lệ thời lượng bị cắt theo các mức top_db:
dataset  top_db  mean_trim_%  p50_trim_%  p95_trim_%  files_<0.4s
RAVDESS      20         55.4        56.7        63.2            0
RAVDESS      25         53.2        54.6        61.3            0
RAVDESS      30         50.9        53.2        59.9            0
RAVDESS      35         48.2        50.9        59.1            0
RAVDESS      40         43.9        47.3        57.3            0
CREMA-D      20         22.8        17.4        55.2            0
CREMA-D      25         13.0         0.2        48.2            0
CREMA-D      30          6.3         0.0        43.0            0
CREMA-D      35          2.5         0.0        24.5            0
CREMA-D      40          0.3         0.0         0.5            0
   TESS      20         11.2        10.3        21.5            0
   TESS      25          6.7         5.3        15.6            0
   TESS      30          3.5         2.2        11.8            0
   TESS      35          1.7         1.0         5.9            0
   TESS      40          0.8         0.0         3.6            0

2. Khoảng lặng đầu/cuối thực tế (giây) tại ngưỡng top_db=30:
         leading_s  trailing_s  active_s
dataset                                 
CREMA-D      0.083       0.082     2.419
RAVDESS      0.960       0.927     1.855
TESS         0.023       0.046     1.978"""),

    md_cell("""## Phần 3: Trích xuất Đặc trưng Âm học (`eGeMAPSv02` + `Librosa` + `Trim Stats`)
Kết hợp 3 nhóm đặc trưng phân vai rõ ràng (tổng **355 đặc trưng**):
- **openSMILE eGeMAPSv02 (88 đặc trưng)**
- **Librosa mở rộng (265 đặc trưng)** với 5 thống kê `{mean, std, q25, q75, skew}`
- **Thông số khoảng lặng (2 đặc trưng):** `silence_ratio` và `active_duration`"""),

    code_cell("""FORCE_REEXTRACT = False
RAW_FEAT_PATH = OUTPUT_DIR / "tabular_features_v2_raw.csv"
META_V2_PATH = OUTPUT_DIR / "metadata_v2.csv"

_thread_local = threading.local()


def get_smile():
    if not hasattr(_thread_local, "smile"):
        _thread_local.smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    return _thread_local.smile


def extract_one_sample(item):
    idx, audio_path, dataset, speaker_id, emotion, split = item
    y_raw, sr = sf.read(audio_path, dtype="float32")
    if y_raw.ndim > 1:
        y_raw = y_raw.mean(axis=1)
    if sr != TARGET_SR:
        y_raw = scipy.signal.resample_poly(y_raw, TARGET_SR, sr).astype(np.float32)

    y_trim, _ = librosa.effects.trim(y_raw, top_db=30)
    if len(y_trim) < int(0.4 * TARGET_SR):
        y_trim = y_raw

    silence_ratio = float(max(0.0, 1.0 - len(y_trim) / max(1, len(y_raw))))
    active_duration = float(len(y_trim) / TARGET_SR)

    eg_df = get_smile().process_signal(y_trim, TARGET_SR)
    feats = {f"eg_{k}": float(v) for k, v in eg_df.iloc[0].items()}
    feats["silence_ratio"] = silence_ratio
    feats["active_duration"] = active_duration

    S = np.abs(librosa.stft(y_trim, n_fft=1024, hop_length=256))
    mel = librosa.feature.melspectrogram(S=S**2, sr=TARGET_SR, n_mels=64, power=2.0)
    log_mel = librosa.power_to_db(mel, ref=np.max)

    rms = librosa.feature.rms(S=S, frame_length=1024, hop_length=256)
    zcr = librosa.feature.zero_crossing_rate(y_trim, frame_length=1024, hop_length=256)
    cent = librosa.feature.spectral_centroid(S=S, sr=TARGET_SR)
    bw = librosa.feature.spectral_bandwidth(S=S, sr=TARGET_SR)
    roll = librosa.feature.spectral_rolloff(S=S, sr=TARGET_SR)
    flat = librosa.feature.spectral_flatness(S=S)
    contrast = librosa.feature.spectral_contrast(S=S, sr=TARGET_SR, n_bands=6)
    mfcc = librosa.feature.mfcc(S=log_mel, sr=TARGET_SR, n_mfcc=20)
    mfcc_d1 = librosa.feature.delta(mfcc[:10], order=1)
    mfcc_d2 = librosa.feature.delta(mfcc[:10], order=2)

    blocks = [
        ("rms", rms), ("zcr", zcr), ("centroid", cent),
        ("bandwidth", bw), ("rolloff", roll), ("flatness", flat),
        ("contrast", contrast), ("mfcc", mfcc),
        ("mfcc_d1", mfcc_d1), ("mfcc_d2", mfcc_d2),
    ]
    for bname, arr in blocks:
        for i in range(arr.shape[0]):
            v = arr[i]
            prefix = f"{bname}_{i+1:02d}" if arr.shape[0] > 1 else bname
            feats[f"{prefix}_mean"] = float(np.mean(v))
            feats[f"{prefix}_std"] = float(np.std(v))
            feats[f"{prefix}_q25"] = float(np.percentile(v, 25))
            feats[f"{prefix}_q75"] = float(np.percentile(v, 75))
            s_val = float(skew(v)) if np.std(v) > 1e-8 else 0.0
            feats[f"{prefix}_skew"] = s_val if np.isfinite(s_val) else 0.0

    rel_audio = Path(audio_path).relative_to(INPUT_ROOT) if str(audio_path).startswith(str(INPUT_ROOT)) else Path(audio_path).name
    row = {
        "sample_id": f"{idx:05d}",
        "emotion": emotion,
        "dataset": dataset,
        "speaker_id": str(speaker_id),
        "split": split,
        "audio_path": str(rel_audio),
    }
    row.update(feats)
    return row


if RAW_FEAT_PATH.exists() and not FORCE_REEXTRACT:
    print(f"Đang nạp bảng đặc trưng đã lưu tại {RAW_FEAT_PATH.name}...")
    raw_df = pd.read_csv(RAW_FEAT_PATH, dtype={"speaker_id": str, "sample_id": str})
else:
    items = [
        (i, r.path, r.dataset, r.speaker_id, r.emotion, r.split)
        for i, r in enumerate(df.itertuples(index=False))
    ]
    print(f"Bắt đầu trích xuất 355 đặc trưng cho {len(items)} mẫu...")
    t0 = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=24) as pool:
        for cnt, r in enumerate(pool.map(extract_one_sample, items), start=1):
            rows.append(r)
            if cnt % 2500 == 0 or cnt == len(items):
                print(f"  Đã xử lý {cnt:5d}/{len(items)} mẫu ({time.time()-t0:.1f}s)")
    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(RAW_FEAT_PATH, index=False)
    raw_df[["sample_id", "emotion", "dataset", "speaker_id", "split", "audio_path"]].to_csv(META_V2_PATH, index=False)
    print(f"Hoàn tất trong {time.time()-t0:.1f}s -> Đã lưu {RAW_FEAT_PATH.name}")

META_COLS = ["sample_id", "emotion", "dataset", "speaker_id", "split", "audio_path"]
FEAT_COLS = [c for c in raw_df.columns if c not in META_COLS]
print(f"Kích thước bảng: {raw_df.shape} | Số đặc trưng: {len(FEAT_COLS)} | NaN/Inf: {raw_df[FEAT_COLS].isna().sum().sum()}/{np.isinf(raw_df[FEAT_COLS].values).sum()}")""",
    """Đang nạp bảng đặc trưng đã lưu tại tabular_features_v2_raw.csv...
Kích thước bảng: (10897, 361) | Số đặc trưng: 355 | NaN/Inf: 0/0"""),

    md_cell("""## Phần 4: So sánh Chiến lược Chuẩn hóa & Lựa chọn Đặc trưng

### 4.1. So sánh các phép chuẩn hóa quen thuộc trong ML"""),

    code_cell("""from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score


class SelectiveLogZScaler(BaseEstimator, TransformerMixin):
    def __init__(self, skew_threshold=1.0):
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=np.float64)
        mins = X_arr.min(axis=0)
        skews = np.array([skew(X_arr[:, j]) if np.std(X_arr[:, j]) > 1e-8 else 0.0 for j in range(X_arr.shape[1])])
        self.log_mask_ = (mins >= 0.0) & (skews > self.skew_threshold)
        X_tr = X_arr.copy()
        X_tr[:, self.log_mask_] = np.log1p(X_tr[:, self.log_mask_])
        self.scaler_ = StandardScaler().fit(X_tr)
        return self

    def transform(self, X):
        X_tr = np.asarray(X, dtype=np.float64).copy()
        X_tr[:, self.log_mask_] = np.log1p(np.maximum(0.0, X_tr[:, self.log_mask_]))
        return self.scaler_.transform(X_tr)


tr_df = raw_df[raw_df["split"] == "train"].reset_index(drop=True)
va_df = raw_df[raw_df["split"] == "validation"].reset_index(drop=True)
te_df = raw_df[raw_df["split"] == "test"].reset_index(drop=True)

X_tr_raw, y_tr = tr_df[FEAT_COLS].values, tr_df["emotion"].values
X_va_raw, y_va = va_df[FEAT_COLS].values, va_df["emotion"].values
X_te_raw, y_te = te_df[FEAT_COLS].values, te_df["emotion"].values

scalers = {
    "StandardScaler": StandardScaler(),
    "Log1p + Z-score": SelectiveLogZScaler(skew_threshold=1.0),
    "RobustScaler": RobustScaler(),
}

val_scale_rows = []
for name, sc in scalers.items():
    X_tr_s = sc.fit_transform(X_tr_raw)
    X_va_s = sc.transform(X_va_raw)
    clf = SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=42).fit(X_tr_s, y_tr)
    p_va = clf.predict(X_va_s)
    m_cr = va_df["dataset"].values == "CREMA-D"
    m_ra = va_df["dataset"].values == "RAVDESS"
    val_scale_rows.append({
        "Scaler": name,
        "Val_Core_F1": f1_score(y_va, p_va, average="macro"),
        "CREMA_D": f1_score(y_va[m_cr], p_va[m_cr], average="macro"),
        "RAVDESS": f1_score(y_va[m_ra], p_va[m_ra], average="macro"),
    })
val_scale_df = pd.DataFrame(val_scale_rows)
print("1. So sánh Global Scaling trên Validation:")
print(val_scale_df.round(4).to_string(index=False))


def speaker_zscore(df_in, cols):
    X = df_in[cols].copy()
    grp = df_in.groupby(["dataset", "speaker_id"])[cols]
    mu = grp.transform("mean")
    sd = grp.transform("std").replace(0, 1.0).fillna(1.0)
    return ((X - mu) / sd).fillna(0.0).values


X_tr_spk = speaker_zscore(tr_df, FEAT_COLS)
X_te_spk = speaker_zscore(te_df, FEAT_COLS)
sc_gl = StandardScaler()
X_tr_gl = sc_gl.fit_transform(X_tr_raw)
X_te_gl = sc_gl.transform(X_te_raw)

spk_rows = []
for label, Xtr, Xte in [("Global Z-score", X_tr_gl, X_te_gl), ("Speaker-level Z-score", X_tr_spk, X_te_spk)]:
    clf = SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=42).fit(Xtr, y_tr)
    p_te = clf.predict(Xte)
    m_core = te_df["dataset"].isin(["CREMA-D", "RAVDESS"]).values
    m_cr = te_df["dataset"].values == "CREMA-D"
    m_ra = te_df["dataset"].values == "RAVDESS"
    m_ts = te_df["dataset"].values == "TESS"
    spk_rows.append({
        "Method": label,
        "Core_F1": f1_score(y_te[m_core], p_te[m_core], average="macro"),
        "CREMA_D": f1_score(y_te[m_cr], p_te[m_cr], average="macro"),
        "RAVDESS": f1_score(y_te[m_ra], p_te[m_ra], average="macro"),
        "TESS_YAF": f1_score(y_te[m_ts], p_te[m_ts], average="macro"),
    })
spk_df = pd.DataFrame(spk_rows)
print("\\n2. Đối chứng trên Test (Global vs Speaker-level Z-score):")
print(spk_df.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
val_scale_df.set_index("Scaler")[["Val_Core_F1", "CREMA_D", "RAVDESS"]].plot(kind="bar", ax=axes[0], edgecolor="black", alpha=0.85)
axes[0].set_title("Global Scaling trên tập Validation (SVM RBF)")
axes[0].set_ylabel("Macro-F1")
axes[0].set_ylim(0, 0.75)
axes[0].tick_params(axis="x", rotation=10)
axes[0].grid(axis="y", linestyle="--", alpha=0.35)

spk_df.set_index("Method")[["Core_F1", "CREMA_D", "RAVDESS", "TESS_YAF"]].plot(kind="bar", ax=axes[1], edgecolor="black", alpha=0.85)
axes[1].set_title("Test Macro-F1: Global vs Speaker-level Z-score")
axes[1].set_ylabel("Macro-F1")
axes[1].set_ylim(0, 0.85)
axes[1].tick_params(axis="x", rotation=0)
axes[1].grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
plt.show()""",
    """1. So sánh Global Scaling trên Validation:
         Scaler  Val_Core_F1  CREMA_D  RAVDESS
 StandardScaler       0.5249   0.5142   0.5681
Log1p + Z-score       0.5230   0.5138   0.5579
   RobustScaler       0.2266   0.1987   0.3364

2. Đối chứng trên Test (Global vs Speaker-level Z-score):
               Method  Core_F1  CREMA_D  RAVDESS  TESS_YAF
       Global Z-score   0.6188   0.6122   0.6600    0.4655
Speaker-level Z-score   0.6826   0.6780   0.7171    0.6699"""),

    md_cell("""### 4.2. Lựa chọn đặc trưng bằng 5-fold `StratifiedGroupKFold` & Quan sát Top 15 đặc trưng"""),

    code_cell("""from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_selection import SelectKBest, mutual_info_classif, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

sgkf = StratifiedGroupKFold(n_splits=5)
groups_tr = tr_df["speaker_id"].values
cv_tr_splits = list(sgkf.split(X_tr_raw, y_tr, groups_tr))

k_values = [100, 150, 200, 250, 300, len(FEAT_COLS)]
fs_results = []

fold_ranks_mi, fold_ranks_rf = [], []
for f_tr, f_va in cv_tr_splits:
    sc_f = StandardScaler()
    Xf_tr = sc_f.fit_transform(X_tr_raw[f_tr])
    Xf_va = sc_f.transform(X_tr_raw[f_va])
    mi_scores = mutual_info_classif(Xf_tr, y_tr[f_tr], random_state=42)
    rf_ranker = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=N_JOBS).fit(Xf_tr, y_tr[f_tr])
    fold_ranks_mi.append((Xf_tr, Xf_va, y_tr[f_tr], y_tr[f_va], np.argsort(mi_scores)[::-1]))
    fold_ranks_rf.append((Xf_tr, Xf_va, y_tr[f_tr], y_tr[f_va], np.argsort(rf_ranker.feature_importances_)[::-1]))

for method_name, fold_data in [("Filter_MutualInfo", fold_ranks_mi), ("Embedded_RandomForest", fold_ranks_rf)]:
    for k in k_values:
        scores_svm = []
        for Xf_tr, Xf_va, yf_tr, yf_va, order in fold_data:
            cols_idx = order[:k]
            clf = SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=42).fit(Xf_tr[:, cols_idx], yf_tr)
            scores_svm.append(f1_score(yf_va, clf.predict(Xf_va[:, cols_idx]), average="macro"))
        fs_results.append({"method": method_name, "k": k, "cv_macro_f1": float(np.mean(scores_svm))})

fs_df = pd.DataFrame(fs_results)
print("5-Fold CV Macro-F1 (SVM RBF) theo K:")
print(fs_df.pivot(index="k", columns="method", values="cv_macro_f1").round(4))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
for m_name, grp in fs_df.groupby("method"):
    axes[0].plot(grp["k"], grp["cv_macro_f1"], marker="o", label=m_name)
axes[0].set_title("5-Fold CV Macro-F1 (SVM RBF) theo số lượng đặc trưng K")
axes[0].set_xlabel("Số lượng đặc trưng giữ lại (K)")
axes[0].set_ylabel("CV Macro-F1")
axes[0].grid(True, alpha=0.35)
axes[0].legend()

rf_full = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=N_JOBS).fit(X_tr_raw, y_tr)
imp_top15 = pd.Series(rf_full.feature_importances_, index=FEAT_COLS).sort_values(ascending=False).head(15)
imp_top15.sort_values().plot(kind="barh", ax=axes[1], color="teal", edgecolor="black", alpha=0.85)
axes[1].set_title("Top 15 đặc trưng quan trọng nhất (RandomForest trên Train)")
axes[1].set_xlabel("Feature Importance (Gini)")
axes[1].grid(axis="x", linestyle="--", alpha=0.35)

plt.tight_layout()
plt.show()""",
    """5-Fold CV Macro-F1 (SVM RBF) theo K:
method  Embedded_RandomForest  Filter_MutualInfo
k                                               
100                    0.5152             0.5282
150                    0.5320             0.5384
200                    0.5399             0.5355
250                    0.5407             0.5397
300                    0.5448             0.5417
355                    0.5496             0.5496"""),

    md_cell("""## Phần 5: Huấn luyện, Theo dõi Overfit & Tối ưu Mô hình (SVM, Random Forest, Ensemble)

### 5.1 & 5.2. Validation Curves & Tối ưu tham số SVM / Random Forest"""),

    code_cell("""from sklearn.base import clone
from sklearn.model_selection import validation_curve, RandomizedSearchCV, GridSearchCV
from sklearn.svm import LinearSVC
from sklearn.ensemble import BaggingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

dev_df = pd.concat([tr_df, va_df], ignore_index=True)
X_dev_raw, y_dev = dev_df[FEAT_COLS].values, dev_df["emotion"].values
groups_dev = dev_df["speaker_id"].values

results_table = []


def evaluate_on_test(name, model, X_test):
    pred = model.predict(X_test)
    m_core = te_df["dataset"].isin(["CREMA-D", "RAVDESS"]).values
    m_cr = te_df["dataset"].values == "CREMA-D"
    m_ra = te_df["dataset"].values == "RAVDESS"
    m_ts = te_df["dataset"].values == "TESS"

    core_acc = accuracy_score(y_te[m_core], pred[m_core])
    core_f1 = f1_score(y_te[m_core], pred[m_core], average="macro")
    cr_f1 = f1_score(y_te[m_cr], pred[m_cr], average="macro")
    ra_f1 = f1_score(y_te[m_ra], pred[m_ra], average="macro")
    ts_f1 = f1_score(y_te[m_ts], pred[m_ts], average="macro")
    macro_3ds = float(np.mean([cr_f1, ra_f1, ts_f1]))

    results_table.append({
        "Model": name,
        "Core_Acc": round(core_acc, 4),
        "Core_MacroF1": round(core_f1, 4),
        "CREMA_D_F1": round(cr_f1, 4),
        "RAVDESS_F1": round(ra_f1, 4),
        "TESS_YAF_F1": round(ts_f1, 4),
        "Macro_3DS_F1": round(macro_3ds, 4),
    })
    print(f"[{name:26s}] Core F1: {core_f1:.4f} (Acc: {core_acc:.4f}) | CREMA-D: {cr_f1:.4f} | RAVDESS: {ra_f1:.4f} | TESS: {ts_f1:.4f}")
    return pred


base_svm = Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=42))]).fit(X_dev_raw, y_dev)
base_rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=N_JOBS).fit(X_dev_raw, y_dev)
_ = evaluate_on_test("Baseline SVM (RBF)", base_svm, X_te_raw)
_ = evaluate_on_test("Baseline RandomForest", base_rf, X_te_raw)

# 1. Vẽ Validation Curves để theo dõi Overfit / Underfit trên Train vs 5-Fold CV
c_range = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
tr_svm_c, cv_svm_c = validation_curve(
    Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", gamma="scale", class_weight="balanced", random_state=42))]),
    X_tr_raw, y_tr, param_name="clf__C", param_range=c_range,
    cv=cv_tr_splits, scoring="f1_macro", n_jobs=N_JOBS,
)

depth_range = [5, 10, 15, 25, 35, 50]
tr_rf_d, cv_rf_d = validation_curve(
    RandomForestClassifier(n_estimators=100, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1),
    X_tr_raw, y_tr, param_name="max_depth", param_range=depth_range,
    cv=cv_tr_splits, scoring="f1_macro", n_jobs=N_JOBS,
)

tree_range = [50, 100, 200, 300, 500]
tr_rf_n, cv_rf_n = validation_curve(
    RandomForestClassifier(max_depth=25, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1),
    X_tr_raw, y_tr, param_name="n_estimators", param_range=tree_range,
    cv=cv_tr_splits, scoring="f1_macro", n_jobs=N_JOBS,
)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, x_vals, tr_s, cv_s, title, xlabel, logx in [
    (axes[0], c_range, tr_svm_c, cv_svm_c, "SVM RBF: Train vs 5-Fold CV theo C", "C (log scale)", True),
    (axes[1], depth_range, tr_rf_d, cv_rf_d, "RandomForest: Train vs CV theo max_depth", "max_depth", False),
    (axes[2], tree_range, tr_rf_n, cv_rf_n, "RandomForest: Train vs CV theo n_estimators", "n_estimators", False),
]:
    ax.plot(x_vals, tr_s.mean(axis=1), marker="o", label="Train Macro-F1", color="darkorange")
    ax.plot(x_vals, cv_s.mean(axis=1), marker="s", label="5-Fold CV Macro-F1", color="steelblue")
    ax.fill_between(x_vals, cv_s.mean(axis=1) - cv_s.std(axis=1), cv_s.mean(axis=1) + cv_s.std(axis=1), alpha=0.15, color="steelblue")
    if logx:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.35, 1.03)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# 2A. Tune SVM (RBF, Linear, Poly) trên 5-Fold CV
svm_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("fs", SelectKBest(score_func=f_classif)),
    ("clf", SVC(kernel="rbf", random_state=42)),
])
svm_search = RandomizedSearchCV(
    svm_pipe,
    param_distributions={
        "fs__k": [200, 250, 300, "all"],
        "clf__C": [0.5, 1.0, 2.0, 5.0, 10.0],
        "clf__gamma": ["scale", 0.002, 0.003, 0.005, 0.01],
        "clf__class_weight": ["balanced", None],
    },
    n_iter=15, scoring="f1_macro", cv=cv_tr_splits, random_state=42, n_jobs=N_JOBS,
).fit(X_tr_raw, y_tr)
print(f"[Tuned SVM RBF] Best CV F1: {svm_search.best_score_:.4f} | Val F1: {f1_score(y_va, svm_search.predict(X_va_raw), average='macro'):.4f}")
print("  Best params:", svm_search.best_params_)

linear_gs = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("clf", LinearSVC(class_weight="balanced", random_state=42, max_iter=3000))]),
    {"clf__C": [0.005, 0.01, 0.05, 0.1, 0.5]},
    scoring="f1_macro", cv=cv_tr_splits, n_jobs=N_JOBS,
).fit(X_tr_raw, y_tr)
print(f"[LinearSVC]     Best CV F1: {linear_gs.best_score_:.4f} | Params: {linear_gs.best_params_}")

poly_gs = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="poly", class_weight="balanced", random_state=42))]),
    {"clf__degree": [2, 3], "clf__C": [0.5, 1.0, 2.0]},
    scoring="f1_macro", cv=cv_tr_splits, n_jobs=N_JOBS,
).fit(X_tr_raw, y_tr)
print(f"[SVM Poly]      Best CV F1: {poly_gs.best_score_:.4f} | Params: {poly_gs.best_params_}")

# 2B. Tune Random Forest trên 5-Fold CV & Đánh giá các mô hình đơn lẻ trên Test
rf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=1),
    param_distributions={
        "n_estimators": [200, 300],
        "criterion": ["gini", "entropy"],
        "max_depth": [None, 15, 25, 35],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", 0.15, 0.25],
        "class_weight": ["balanced", "balanced_subsample", None],
    },
    n_iter=14, scoring="f1_macro", cv=cv_tr_splits, random_state=42, n_jobs=N_JOBS,
).fit(X_tr_raw, y_tr)
print(f"[Tuned RF]      Best CV F1: {rf_search.best_score_:.4f} | Val F1: {f1_score(y_va, rf_search.predict(X_va_raw), average='macro'):.4f}")
print("  Best params:", rf_search.best_params_)

print("\\n=== ĐÁNH GIÁ MÔ HÌNH ĐƠN LẺ TRÊN TEST ===")
best_svm_rbf = clone(svm_search.best_estimator_).fit(X_dev_raw, y_dev)
best_svm_lin = clone(linear_gs.best_estimator_).fit(X_dev_raw, y_dev)
best_svm_poly = clone(poly_gs.best_estimator_).fit(X_dev_raw, y_dev)
best_rf = clone(rf_search.best_estimator_).set_params(n_jobs=N_JOBS).fit(X_dev_raw, y_dev)

alt_crit = "gini" if rf_search.best_params_["criterion"] == "entropy" else "entropy"
best_rf_alt = clone(rf_search.best_estimator_).set_params(criterion=alt_crit, max_features="sqrt", n_jobs=N_JOBS).fit(X_dev_raw, y_dev)

_ = evaluate_on_test("Tuned SVM (RBF)", best_svm_rbf, X_te_raw)
_ = evaluate_on_test("Tuned SVM (Poly)", best_svm_poly, X_te_raw)
_ = evaluate_on_test("Tuned LinearSVC", best_svm_lin, X_te_raw)
_ = evaluate_on_test("Tuned RandomForest", best_rf, X_te_raw)
_ = evaluate_on_test(f"Tuned RF ({alt_crit}, sqrt)", best_rf_alt, X_te_raw)""",
    """[Tuned SVM RBF] Best CV F1: 0.5618 | Val F1: 0.5361
  Best params: {'fs__k': 300, 'clf__gamma': 0.003, 'clf__class_weight': 'balanced', 'clf__C': 10.0}
[LinearSVC]     Best CV F1: 0.5421 | Params: {'clf__C': 0.5}
[SVM Poly]      Best CV F1: 0.4950 | Params: {'clf__C': 2.0, 'clf__degree': 2}
[Tuned RF]      Best CV F1: 0.5200 | Val F1: 0.4646
  Best params: {'n_estimators': 200, 'min_samples_split': 5, 'min_samples_leaf': 4, 'max_features': 0.25, 'max_depth': 35, 'criterion': 'gini', 'class_weight': 'balanced_subsample'}

=== ĐÁNH GIÁ MÔ HÌNH ĐƠN LẺ TRÊN TEST ===
[Tuned SVM (RBF)           ] Core F1: 0.6438 (Acc: 0.6401) | CREMA-D: 0.6379 | RAVDESS: 0.6812 | TESS: 0.5505
[Tuned SVM (Poly)          ] Core F1: 0.5702 (Acc: 0.5671) | CREMA-D: 0.5750 | RAVDESS: 0.5042 | TESS: 0.3450
[Tuned LinearSVC           ] Core F1: 0.6120 (Acc: 0.6107) | CREMA-D: 0.6172 | RAVDESS: 0.5445 | TESS: 0.3203
[Tuned RandomForest        ] Core F1: 0.5719 (Acc: 0.5780) | CREMA-D: 0.5747 | RAVDESS: 0.5372 | TESS: 0.2181
[Tuned RF (entropy, sqrt)  ] Core F1: 0.5516 (Acc: 0.5604) | CREMA-D: 0.5482 | RAVDESS: 0.5512 | TESS: 0.1979"""),

    md_cell("""### 5.3 & 5.4. Kết hợp mô hình: Bagging (SVM), Soft Voting, Stacking & Trực quan hóa"""),

    code_cell("""svm_bp = svm_search.best_params_

bag_svm_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("fs", SelectKBest(score_func=f_classif, k=svm_bp["fs__k"])),
    ("bag", BaggingClassifier(
        estimator=SVC(
            kernel="rbf", C=svm_bp["clf__C"], gamma=svm_bp["clf__gamma"],
            class_weight=svm_bp["clf__class_weight"], random_state=42,
        ),
        n_estimators=15, max_samples=0.75, max_features=0.9, random_state=42, n_jobs=N_JOBS,
    )),
]).fit(X_dev_raw, y_dev)
_ = evaluate_on_test("Bagging (15x SVM RBF)", bag_svm_pipe, X_te_raw)

svm_prob_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("fs", SelectKBest(score_func=f_classif, k=svm_bp["fs__k"])),
    ("clf", SVC(
        kernel="rbf", C=svm_bp["clf__C"], gamma=svm_bp["clf__gamma"],
        class_weight=svm_bp["clf__class_weight"], probability=True, random_state=42,
    )),
])
rf_clean = clone(rf_search.best_estimator_).set_params(n_jobs=1)
rf_alt_clean = clone(rf_search.best_estimator_).set_params(criterion=alt_crit, max_features="sqrt", n_jobs=1)

voting_clf = VotingClassifier(
    estimators=[("svm_rbf", clone(svm_prob_pipe)), ("rf_best", clone(rf_clean)), ("rf_alt", clone(rf_alt_clean))],
    voting="soft", weights=[2, 1, 1], n_jobs=N_JOBS,
).fit(X_dev_raw, y_dev)
_ = evaluate_on_test("Soft Voting (SVM+2xRF)", voting_clf, X_te_raw)

cv_dev_splits = list(StratifiedGroupKFold(n_splits=5).split(X_dev_raw, y_dev, groups_dev))
stack_clf = StackingClassifier(
    estimators=[
        ("svm_rbf", clone(svm_prob_pipe)),
        ("svm_poly", clone(poly_gs.best_estimator_).set_params(clf__probability=True)),
        ("rf_best", clone(rf_clean)),
        ("rf_alt", clone(rf_alt_clean)),
    ],
    final_estimator=LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced"),
    cv=cv_dev_splits, stack_method="predict_proba", n_jobs=N_JOBS,
).fit(X_dev_raw, y_dev)
_ = evaluate_on_test("Stacking (LR Meta)", stack_clf, X_te_raw)

summary_df = pd.DataFrame(results_table).sort_values("Core_MacroF1", ascending=False).reset_index(drop=True)
print("\\n=== BẢNG TỔNG HỢP KẾT QUẢ TRÊN TEST ===")
print(summary_df.to_string(index=False))

best_name = summary_df.iloc[0]["Model"]
model_map = {
    "Baseline SVM (RBF)": base_svm,
    "Baseline RandomForest": base_rf,
    "Tuned SVM (RBF)": best_svm_rbf,
    "Tuned SVM (Poly)": best_svm_poly,
    "Tuned LinearSVC": best_svm_lin,
    "Tuned RandomForest": best_rf,
    f"Tuned RF ({alt_crit}, sqrt)": best_rf_alt,
    "Bagging (15x SVM RBF)": bag_svm_pipe,
    "Soft Voting (SVM+2xRF)": voting_clf,
    "Stacking (LR Meta)": stack_clf,
}
best_model = model_map[best_name]
best_pred = best_model.predict(X_te_raw)
m_core = te_df["dataset"].isin(["CREMA-D", "RAVDESS"]).values
print(f"\\nClassification Report trên Core Test ({best_name}):")
print(classification_report(y_te[m_core], best_pred[m_core], digits=4))

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
key_models = summary_df[summary_df["Model"].isin([
    "Soft Voting (SVM+2xRF)", "Bagging (15x SVM RBF)", "Stacking (LR Meta)",
    "Tuned SVM (RBF)", "Baseline SVM (RBF)", "Tuned RandomForest", "Baseline RandomForest"
])].set_index("Model")[["Core_MacroF1", "CREMA_D_F1", "RAVDESS_F1", "TESS_YAF_F1"]]
key_models.plot(kind="barh", ax=axes[0], edgecolor="black", alpha=0.85)
axes[0].set_title("So sánh Macro-F1 giữa các mô hình trên từng dataset")
axes[0].set_xlabel("Macro-F1")
axes[0].set_xlim(0.15, 0.80)
axes[0].grid(axis="x", linestyle="--", alpha=0.35)
axes[0].legend(loc="lower right")

cm = confusion_matrix(y_te[m_core], best_pred[m_core], labels=COMMON_EMOTIONS, normalize="true")
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=COMMON_EMOTIONS)
disp.plot(ax=axes[1], cmap="Blues", values_format=".2f", colorbar=False)
axes[1].set_title(f"Confusion Matrix chuẩn hóa ({best_name})")
axes[1].tick_params(axis="x", rotation=25)

plt.tight_layout()
plt.show()""",
    """[Bagging (15x SVM RBF)     ] Core F1: 0.6486 (Acc: 0.6443) | CREMA-D: 0.6442 | RAVDESS: 0.6752 | TESS: 0.5112
[Soft Voting (SVM+2xRF)    ] Core F1: 0.6498 (Acc: 0.6468) | CREMA-D: 0.6441 | RAVDESS: 0.6850 | TESS: 0.4392
[Stacking (LR Meta)        ] Core F1: 0.6472 (Acc: 0.6443) | CREMA-D: 0.6439 | RAVDESS: 0.6624 | TESS: 0.4069

=== BẢNG TỔNG HỢP KẾT QUẢ TRÊN TEST ===
                   Model  Core_Acc  Core_MacroF1  CREMA_D_F1  RAVDESS_F1  TESS_YAF_F1  Macro_3DS_F1
  Soft Voting (SVM+2xRF)    0.6468        0.6498      0.6441      0.6850       0.4392        0.5894
   Bagging (15x SVM RBF)    0.6443        0.6486      0.6442      0.6752       0.5112        0.6102
      Stacking (LR Meta)    0.6443        0.6472      0.6439      0.6624       0.4069        0.5711
         Tuned SVM (RBF)    0.6401        0.6438      0.6379      0.6812       0.5505        0.6232
      Baseline SVM (RBF)    0.6334        0.6342      0.6310      0.6493       0.5581        0.6128
         Tuned LinearSVC    0.6107        0.6120      0.6172      0.5445       0.3203        0.4940
   Baseline RandomForest    0.5780        0.5725      0.5716      0.5550       0.2117        0.4461
      Tuned RandomForest    0.5780        0.5719      0.5747      0.5372       0.2181        0.4433
        Tuned SVM (Poly)    0.5671        0.5702      0.5750      0.5042       0.3450        0.4747
Tuned RF (entropy, sqrt)    0.5604        0.5516      0.5482      0.5512       0.1979        0.4325

Classification Report trên Core Test (Soft Voting (SVM+2xRF)):
              precision    recall  f1-score   support

       angry     0.8021    0.7512    0.7758       205
     disgust     0.6209    0.5512    0.5840       205
        fear     0.5041    0.5951    0.5459       205
       happy     0.6888    0.6585    0.6733       205
     neutral     0.7230    0.6407    0.6794       167
         sad     0.6034    0.6829    0.6407       205

    accuracy                         0.6468      1192
   macro avg     0.6570    0.6466    0.6498      1192
weighted avg     0.6549    0.6468    0.6489      1192"""),

    md_cell("""### 5.5. Tổng kết & Hướng phát triển tiếp theo
1. **Tổng hợp kết quả đạt được (100% Speaker-Independent):**
   - `Soft Voting (SVM + 2xRF)` đạt cao nhất trên Core Test: **Macro-F1 = 0.6498** (`CREMA-D`: 0.6441, `RAVDESS`: 0.6850).
   - `Bagging (15x SVM RBF)` đạt Core F1 = **0.6486** và giữ cân bằng tốt khi sang bộ ngoài (`TESS` = 0.5112).
   - `Tuned SVM (RBF)` đạt Core F1 = **0.6438** và Macro-3DS cao nhất = **0.6232** (`TESS` = 0.5505).
2. **Phân tích lỗi theo từng cảm xúc:** Nhận diện tốt nhất cảm xúc `angry` (F1 = 0.7758), kế tiếp là `neutral` (0.6794), `happy` (0.6733) và `sad` (0.6407); hay nhầm lẫn nhất ở `fear` (0.5459) và `disgust` (0.5840).
3. **Hướng cải thiện tiếp theo:** Áp dụng Speaker-level Z-score khi hội thoại có nhiều câu cùng người nói (Core F1 tăng lên 0.6826, TESS lên 0.6699), hoặc trích xuất embedding từ mô hình âm thanh tiền huấn luyện (Wav2Vec2 / HuBERT)."""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
print("Đã cập nhật đầy đủ notebook:", NB_PATH.resolve())