# CODEBASE — Giải thích code, kiến trúc và luồng dữ liệu

Tài liệu này giải thích **từng file**, **luồng dữ liệu từ đầu đến cuối**, và **cơ chế hoạt động** của project FeSTa để bất kỳ ai đọc code lần đầu cũng hiểu được.

---

## Mục lục

1. [Tổng quan kiến trúc](#1-tổng-quan-kiến-trúc)
2. [Luồng dữ liệu: OpenML → Kết quả](#2-luồng-dữ-liệu-openml--kết-quả)
3. [Chức năng từng file](#3-chức-năng-từng-file)
4. [Cơ chế Few-shot](#4-cơ-chế-few-shot)
5. [Cơ chế Augmentation (transform.py)](#5-cơ-chế-augmentation-transformpy)
6. [Contrastive Learning với SCARF](#6-contrastive-learning-với-scarf)
7. [Cách evaluate SSL models (4 probing methods)](#7-cách-evaluate-ssl-models-4-probing-methods)
8. [Cấu trúc configs/ và YAML](#8-cấu-trúc-configs-và-yaml)
9. [Cấu trúc results/ và output files](#9-cấu-trúc-results-và-output-files)
10. [Chạy song song (run_full_experiment.py)](#10-chạy-song-song-run_full_experimentpy)

---

## 1. Tổng quan kiến trúc

```
OpenML API
    │
    ▼
libs/data.py          ← Tải + tiền xử lý dataset
    │
    ▼
main.py               ← Entry point, điều phối toàn bộ pipeline
    │
    ├── libs/utils.py       ← load_config() đọc configs/*.yaml
    ├── libs/model.py       ← get_model() tạo instance model đúng loại
    │       │
    │       ├── libs/models/scarf.py      (sslmasking / sslshuffling / sslrq)
    │       │       └── libs/transform.py  ← Augmentation functions
    │       ├── libs/models/stunt.py      (stunt)
    │       ├── libs/models/tree.py       (xgboost / lightgbm)
    │       └── libs/models/mlp.py        (mlp, cũng là backbone cho SCARF)
    │
    ▼
results/seed=*/shot=*/model=*/data=*/
    │  performance.npy, train_preds.npy, test_preds.npy, ...
    │
    ▼
aggregate_results.py  ← Gom tất cả → aggregate_results.csv
```

---

## 2. Luồng dữ liệu: OpenML → Kết quả

### Bước 1 — Tải dataset từ OpenML (`libs/data.py:load_data`)

```
openml_id (ví dụ: 1510)
    │
    ▼
openml.datasets.get_dataset(openml_id)   ← Gọi OpenML API (tải về lần đầu,
    │                                       cache ở ~/.openml/ các lần sau)
    ▼
dataset.get_data(target=default_target)  ← Trả về (X DataFrame, y Series,
    │                                       categorical_indicator, attribute_names)
    ▼
Xử lý NaN:
  1. Drop column có ≥ 50% NaN
  2. Drop row còn NaN sau bước 1
    │
    ▼
Label-encode mọi cột non-numeric (string/object → integer)
Label-encode target nếu là string
    │
    ▼
Trả về: (X: np.ndarray, y: np.ndarray, attribute_names, target_name)
```

**Lưu ý quan trọng**: Data được cache ở `~/.openml/org/openml/www/datasets/`. Lần đầu cần internet, các lần sau chạy offline được.

---

### Bước 2 — Khởi tạo TabularDataset (`libs/data.py:TabularDataset`)

```
(X raw, y raw)
    │
    ▼
train_test_split(train_size=0.8, random_state=seed)
    │   → X_train (80%), X_test (20%)
    │
    ▼
cat_num_features(cat_threshold=20):
    │   Phân loại feature:
    │   - X_cat: index cột có ≤ 20 unique values → categorical
    │   - X_num: các cột còn lại → numerical
    │
    ▼
Encode categorical:
    - supervised/SSL models: chia giá trị cho cat_threshold (normalize 0-1)
    - LightGBM/CatBoost: remap thành sequential integer (0, 1, 2, ...)
    │
    ▼
FEW-SHOT SUBSAMPLE (nếu labeled_data > 0):
    - Stratified sampling: lấy đúng `shot` samples/class từ X_train
    - Các sample còn lại: y_train[i] = NaN  (unlabeled — SSL dùng vẫn thấy X)
    │
    ▼
Quantile Transform (QuantileTransformer, output_distribution='uniform'):
    - Áp dụng trên X_num của X_train (fit) và X_test (transform)
    - Kết quả: mọi numerical feature đều nằm trong [0, 1] theo phân phối uniform
    │
    ▼
TabularDataset sẵn sàng, có:
    .X_train, .y_train  (full train, y = NaN cho unlabeled)
    .X_test, .y_test    (test set — luôn đầy đủ label)
    .X_cat, .X_num      (index categorical / numerical features)
    .X_categories       (số unique values mỗi cat feature)
```

---

### Bước 3 — Build model (`libs/model.py:get_model`)

`main.py` gọi `get_model(modelname, kwargs)` — hàm này là một **dict** map tên → lambda tạo instance:

```python
model_zoo = {
    "xgboost":     lambda ...: simple_baseline("xgboost", ...),
    "lightgbm":    lambda ...: simple_baseline("lightgbm", ...),
    "mlp":         lambda ...: MLP(...),
    "sslmasking":  lambda ...: SCARF(...),   # ← cùng class SCARF
    "sslshuffling":lambda ...: SCARF(...),   # ← transform khác nhau
    "sslrq":       lambda ...: SCARF(...),   # ← qua config YAML
    "stunt":       lambda ...: stunt(...),
    ...
}
```

Ba SSL models (`sslmasking`, `sslshuffling`, `sslrq`) dùng **cùng class `SCARF`** — điểm khác biệt là **transform** nào được chọn, quy định bởi `configs/*.yaml` (xem Mục 8).

---

### Bước 4 — Training

```
model.fit(X_train, y_train)
    │
    ├── Supervised (XGBoost/LightGBM/MLP):
    │       labeled_idx = torch.where(~y_train.isnan())[0]
    │       X_labeled = X_train[labeled_idx]   ← chỉ dùng labeled samples
    │       Fit sklearn/torch model trên X_labeled, y_train[labeled_idx]
    │
    └── SSL (SCARF):
            Pretraining (toàn bộ X_train, kể cả unlabeled):
              for epoch in range(ssl_epochs):
                  X_anchor = X_train (full)
                  X_positive = transform(X_train)   ← augmented view
                  z_anchor   = encoder(X_anchor)    ← projection head output
                  z_positive = encoder(X_positive)
                  loss = NTXent(z_anchor, z_positive)  ← contrastive loss
                  backward()
            │
            Fine-tuning/Linear Eval (chỉ labeled):
              Đóng băng encoder → fit linear/KNN head trên labeled embeddings
```

---

### Bước 5 — Prediction & Evaluation

```
model.predict(X_test)      → class labels
model.predict_proba(X_test) → probability scores
    │
    ▼
evaluate(preds, y_test, probs, tasktype):
    → accuracy_score(y_test, preds)
    → roc_auc_score(y_test, probs[:, 1])   ← cho binary classification
    → log_loss(y_test, probs)
    → trả về (acc, auc, logloss)
```

**Lưu ý SSL**: SSL models trả về `preds` và `probs` dạng **list 4 phần tử** (một per evaluation method). `main.py` evaluate cả 4 — `aggregate_results.py` chỉ lấy **"lr"** (logistic regression) làm kết quả chính.

---

### Bước 6 — Lưu kết quả (`libs/utils.py:saveresults`)

```
savepath = results/seed={seed}/shot={shot}/model={model}/data={openml_id}/

Ghi ra:
    config.yaml        ← copy config chạy (để reproduce)
    performance.npy    ← dict {"Train": (acc, auc, logloss), "Test": (acc, auc, logloss)}
    train_preds.npy    ← nhãn dự đoán trên train set
    test_preds.npy     ← nhãn dự đoán trên test set
    train_probs.npy    ← xác suất class trên train set (classification only)
    test_probs.npy     ← xác suất class trên test set
```

---

### Bước 7 — Tổng hợp (`aggregate_results.py`)

```
Walk toàn bộ results/seed=*/shot=*/model=*/data=*/performance.npy
    │
    Parse path → (seed, shot, model, dataset_id)
    Load performance.npy → extract (acc, auroc)
    │
    Group theo (dataset_id, model, shot):
        tính mean / std / min / max trên 20 seeds
    │
    Ghi aggregate_results.csv (70 rows = 7 models × 5 datasets × 2 shots)
```

---

## 3. Chức năng từng file

### Root level

| File | Chức năng |
|------|-----------|
| `main.py` | Entry point. Parse CLI args, load config, khởi tạo dataset + model, chạy training, evaluate, lưu kết quả. Toàn bộ pipeline 1 run nằm ở đây. |
| `run_full_experiment.py` | Orchestrator song song. Tạo 1400 task (7×5×2×20), dùng `ProcessPoolExecutor` chạy `main.py` subprocess song song. Skip nếu `performance.npy` đã tồn tại (resume-safe). |
| `aggregate_results.py` | Walk `results/`, parse tất cả `performance.npy`, group theo (model, dataset, shot), tính mean/std/min/max qua 20 seeds, ghi `aggregate_results.csv`. |
| `statistical_analysis.py` | Friedman test + Nemenyi post-hoc + CD diagram. Đọc `aggregate_results.csv`, thực hiện kiểm định thống kê. |
| `ranking_chart.py` | Vẽ horizontal bar chart ranking kiểu paper ML (worst on top, best on bottom, color-coded by category). |
| `dataset_id.json` | JSON mapping `openml_id → {tasktype, name}`. Được đọc trong `main.py` để biết dataset là `binclass` / `multiclass` / `regression`. |
| `requirements.txt` | Python dependencies. |

### `libs/`

| File | Chức năng |
|------|-----------|
| `libs/data.py` | **Tầng data**. `load_data(openml_id)` tải từ OpenML + clean NaN + label-encode. `TabularDataset` làm train/test split + few-shot subsample + quantile normalize. `Binning()` helper tạo bin boundaries cho BinShuffling. |
| `libs/model.py` | **Registry model**. `get_model(modelname, kwargs)` — một dict lớn map tên → lambda constructor. Không chứa logic training, chỉ routing. |
| `libs/transform.py` | **Augmentation functions**. Mỗi class là một callable `(sample_dict) → augmented_dict`. Xem Mục 5 để biết chi tiết từng transform. |
| `libs/utils.py` | **Helpers**: `load_config()` đọc YAML, `check_trained()` kiểm tra cache, `evaluate()` tính metrics, `saveresults()` ghi file, `CosineAnnealingLR_Warmup` learning rate scheduler. |

### `libs/models/`

| File | Chức năng |
|------|-----------|
| `scarf.py` | **Core của 3 SSL models**. `NTXent` loss (NT-Xent contrastive), `EarlyStopping`, `SCARF` class: pretraining encoder với augmented views + 4 evaluation protocols (lr, knn, lineareval, finetuning). |
| `mlp.py` | **MLP backbone**. `build_mlp()` tạo Sequential [Linear → Norm → Activation → Dropout] × depth. Dùng làm supervised MLP và encoder backbone trong SCARF. |
| `stunt.py` | **STUNT**. Few-shot meta-learning: tạo pseudo tasks từ unlabeled data, train prototype classifier theo episode. |
| `supervised.py` | Wrapper sklearn: fit/predict/predict_proba chuẩn cho supervised models. |
| `tree.py` | `simple_baseline(modelname, ...)` — khởi tạo XGBoost hoặc LightGBM classifier với hyperparams từ config. |

### `configs/`

| File | Chức năng |
|------|-----------|
| `sslshuffling.yaml` | Config cho CL+Range-limited Shuffling (phương pháp chính). `transform: shuffling` → `BinShuffling` được chọn trong `scarf.py`. |
| `sslmasking.yaml` | Config cho CL+Masking. `transform: masking` → `Masking(alpha=0.3)`. |
| `sslrq.yaml` | Config cho CL+Random Quantization. `transform: rq` → `RandQuant(10)`. |
| `xgboost.yaml` | Hyperparams XGBoost (n_estimators, max_depth, ...). |
| `lightgbm.yaml` | Hyperparams LightGBM. |
| `mlp.yaml` | Hyperparams MLP (depth, width, dropout, optimizer, epochs). |
| `stunt.yaml` | Hyperparams STUNT. |

---

## 4. Cơ chế Few-shot

**Few-shot = cực ít labeled data**. Cụ thể:

- `shot=1`: 1 sample/class = **2 labeled samples** tổng cho binary classification
- `shot=5`: 5 samples/class = **10 labeled samples** tổng

### Cách triển khai trong `TabularDataset`:

```python
if labeled_data > 0:
    # Stratified: đảm bảo mỗi class đều có đúng `shot` samples
    for class_idx in unique_classes:
        class_samples = torch.where(y_train == class_idx)[0]
        selected = class_samples[torch.randperm(len(class_samples))][:shot]
        indices.append(selected)

    subsample_indices = torch.cat(indices)   # tổng = shot × n_classes
    unlabeled_indices = complement of subsample_indices

    # Key: KHÔNG xóa unlabeled, chỉ set y = NaN
    y_train[unlabeled_indices] = torch.nan
```

### Hệ quả với từng loại model:

```
Supervised (XGBoost, LightGBM, MLP):
    labeled_idx = torch.where(~y_train.isnan())[0]
    model.fit(X_train[labeled_idx], y_train[labeled_idx])
    ← Chỉ thấy 2 (shot=1) hoặc 10 (shot=5) samples!

SSL (SCARF):
    Pretraining: dùng TOÀN BỘ X_train (kể cả unlabeled)
    ← Đây là lợi thế cốt lõi của SSL trong few-shot setting
    Fine-tuning: chỉ dùng labeled samples (như supervised)

STUNT:
    Tạo pseudo tasks từ toàn bộ unlabeled data
    ← Cũng tận dụng unlabeled, nhưng theo cách meta-learning
```

---

## 5. Cơ chế Augmentation (`transform.py`)

Mỗi augmentation tạo **corrupted view** của input để huấn luyện contrastive learning. Input là `sample = {'image': X_batch}` (tên 'image' là legacy từ computer vision).

### So sánh 3 augmentations trong scope:

```
Input: X_batch (B × F) — B samples, F features, đã quantile-normalized về [0,1]

──────────────────────────────────────────────────────────────────────
Masking (sslmasking):
    Chọn ngẫu nhiên 30% features (mask_prob=0.3)
    Thay giá trị đó bằng 0 (masking_constant=0)

    Ví dụ: [0.8, 0.3, 0.6, 0.9] → [0.0, 0.3, 0.0, 0.9]
                                    ^^^         ^^^  ← bị mask
    Vấn đề: mất hoàn toàn thông tin về feature đó

──────────────────────────────────────────────────────────────────────
RandQuant (sslrq) — Random Quantization:
    Chia [min, max] của mỗi feature thành 10 bins ngẫu nhiên
    Thay thế giá trị bằng 1 điểm ngẫu nhiên trong cùng bin

    Ví dụ feature có giá trị 0.73, bin của nó là [0.6, 0.8]:
    → Thay bằng random ∈ [0.6, 0.8], ví dụ 0.67

    Khác biệt: bin boundaries ngẫu nhiên → không có "range-limited" thực sự

──────────────────────────────────────────────────────────────────────
BinShuffling (sslshuffling) — PHƯƠNG PHÁP CHÍNH:
    Chia mỗi NUMERICAL feature thành 4 bins đều nhau: [0,0.25], [0.25,0.5], [0.5,0.75], [0.75,1]
    Với mỗi feature được chọn (30% xác suất):
        Chỉ SHUFFLE giá trị TRONG CÙNG BIN với các sample khác

    Ví dụ feature với bin [0.5, 0.75]:
    Sample A: 0.62, Sample B: 0.71, Sample C: 0.58
    → Sau shuffle: A:0.71, B:0.58, C:0.62 (vẫn trong [0.5,0.75])

    Lý do hiệu quả:
    ✓ Giá trị augmented nằm trong cùng range → không thay đổi semantic
    ✓ Encoder phải học invariance đối với perturbation nhỏ
    ✓ Diversity vừa phải — không over-augment như global shuffling
──────────────────────────────────────────────────────────────────────
```

### BinShuffling — chi tiết code:

```python
class BinShuffling:
    def __init__(self, alpha=0.3, num_bins=4, num_features=[numerical_indices], boundarytype=0):
        # boundarytype=0: uniform bins [0, 0.25, 0.5, 0.75, 1.0]
        # boundarytype=1: random boundaries
        # boundarytype=2: uniform + small Gaussian noise

    def __call__(self, sample):
        img = sample['image']  # (B, F)
        mask = random(img.shape) < 0.3  # 30% features bị augment

        for f in numerical_features:
            # Tìm mỗi sample thuộc bin nào
            bin_idx = torch.bucketize(img[:, f], boundaries)

            # Shuffle CHỈ trong từng bin
            for each_bin in unique(bin_idx):
                samples_in_bin = where(bin_idx == each_bin)
                img[samples_in_bin, f] = img[shuffle(samples_in_bin), f]

        # Áp dụng mask: chỉ thay thế những feature được chọn
        return img * (1 - mask) + permuted * mask
```

**Categorical features**: không được augment (pass-through unchanged), chỉ numerical features mới bị BinShuffling.

---

## 6. Contrastive Learning với SCARF

### Kiến trúc tổng thể:

```
                    X_train (full, B × F)
                         │
              ┌──────────┴──────────┐
              │                     │
              ▼                     ▼
         X_anchor              X_positive = transform(X_anchor)
              │                     │
              ▼                     ▼
         Encoder(X)           Encoder(X_positive)
         MLP (depth=2,        (shared weights)
              width=256)
              │                     │
              ▼                     ▼
         z_anchor (B × d)    z_positive (B × d)
              │                     │
              └──────────┬──────────┘
                         ▼
                  NT-Xent Loss
                  Maximize similarity(z_i, z_j) for same sample
                  Minimize similarity(z_i, z_k) for different samples
```

### NT-Xent Loss (`scarf.py:NTXent`):

```
z = cat([z_anchor, z_positive])   # (2B × d)
similarity = cosine_similarity(z, z)  # (2B × 2B matrix)

positives = diagonal entries (offset B)  # pair anchor-positive
negatives = all other 2(B-1) pairs in batch

loss = -log(exp(sim_pos / T) / sum(exp(sim_neg / T)))
```

Temperature T (từ config): điều chỉnh độ "sharp" của distribution. T nhỏ → discrimination mạnh hơn.

### Training loop trong `SCARF.fit()`:

```
Phase 1 — SSL Pretraining (ssl_epochs=1000):
    - Dùng TOÀN BỘ X_train (labeled + unlabeled)
    - Optimizer: Adam (ssl_lr=0.001)
    - LR Scheduler: CosineAnnealing với warmup
    - EarlyStopping: patience=3 trên validation loss (10% của unlabeled)

Phase 2 — Downstream Evaluation (4 methods song song):
    Freeze encoder weights sau pretrain

    (a) lr   : LogisticRegression trên frozen embeddings của labeled data
    (b) knn  : KNeighborsClassifier (k=shot) trên frozen embeddings
    (c) lineareval: Linear layer mới, train (le_epochs=100) trên labeled
    (d) finetuning: Unfreeze encoder + linear head, fine-tune (ft_epochs=100)
```

---

## 7. Cách evaluate SSL models (4 probing methods)

SSL model trả về predictions từ **4 methods** khác nhau:

| Method | Mô tả | Khi nào tốt hơn |
|--------|-------|----------------|
| `lr` | Logistic Regression trên embedding (sklearn) | Ổn định nhất, ít overfit |
| `knn` | k-NN (k=shot) trên embedding | Tốt khi manifold cục bộ rõ |
| `lineareval` | Linear layer train từ đầu (torch) | Có thể adapt tốt hơn LR |
| `finetuning` | Unfreeze toàn bộ encoder + fine-tune | Tốt nhất nếu đủ data |

**`aggregate_results.py` luôn dùng `lr`** làm kết quả chính vì:
- Các method khác (đặc biệt `knn`, `finetuning`) thường bị stuck ở 0.5 trong shot=1 setting do quá ít data
- `lr` ổn định và reproducible hơn

Xem trong `aggregate_results.py`:
```python
if isinstance(test_score, dict) and "lr" in test_score:
    test_score = test_score["lr"]
```

---

## 8. Cấu trúc configs/ và YAML

Mỗi YAML định nghĩa `modelname` và `params`. `main.py` gọi `load_config(filename, shot=shot)` để load.

### Ví dụ `sslshuffling.yaml`:

```yaml
modelname: sslshuffling

params:
    # MLP backbone
    depth: 2          # số hidden layers của encoder
    width: 256        # số neurons mỗi layer
    dropout: 0.1
    normalization: batchnorm
    activation: relu

    # SSL pretraining
    ssl_learning_rate: 0.001
    ssl_weight_decay: 0.
    ssl_epochs: 1000
    ssl_lr_scheduler: False

    # Linear eval (phase 2a)
    le_learning_rate: 0.01
    le_epochs: 100
    le_lr_scheduler: True

    # Fine-tuning (phase 2b)
    ft_learning_rate: 0.001
    ft_weight_decay: 0.00001
    ft_epochs: 100
    ft_lr_scheduler: True

    transform: shuffling   # ← KEY: quy định augmentation nào được dùng
```

### Transform selection trong `scarf.py`:

```python
transform_map = {
    "masking":   Masking(alpha=0.3),
    "shuffling": BinShuffling(alpha=0.3, num_bins=4, num_features=X_num, ...),
    "rq":        RandQuant(num_bins=10),
}
self.transform = transform_map[configs["params"]["transform"]]
```

---

## 9. Cấu trúc `results/` và output files

```
results/
└── seed=0/
    └── shot=1/
        └── model=sslshuffling/
            └── data=1510/
                ├── config.yaml       ← config đã dùng (để reproduce)
                ├── performance.npy   ← {"Train": (acc, auc, logloss),
                │                        "Test": (acc, auc, logloss)}
                │                    ← SSL: {"Train": {"lr":..., "knn":..., ...},
                │                            "Test": {"lr":..., "knn":..., ...}}
                ├── train_preds.npy   ← class predictions trên train set
                ├── test_preds.npy    ← class predictions trên test set
                ├── train_probs.npy   ← probability scores train set
                └── test_probs.npy    ← probability scores test set
```

**Naming convention**: `seed=0..19`, `shot=1|5`, `model=sslshuffling|sslmasking|...`, `data=31|53|1464|1488|1510`.

**Tổng số**: 7 models × 5 datasets × 2 shots × 20 seeds × ~5 files ≈ 7000 files (một số run SSL có thêm log file).

**Check tồn tại**: `run_full_experiment.py` kiểm tra `performance.npy` trước khi chạy → **resume-safe**, chạy lại script sẽ skip những run đã xong.

---

## 10. Chạy song song (`run_full_experiment.py`)

```python
# Tạo 1400 tasks
all_tasks = [(model, dataset_id, shot, seed)
             for model in MODELS       # 7
             for dataset_id in DATASETS # 5
             for shot in SHOTS         # 2
             for seed in SEEDS]        # 20

# Phân loại cached/pending
cached  = [t for t in all_tasks if os.path.exists(perf_path(*t))]
pending = [t for t in all_tasks if not cached]

# Chạy song song
with ProcessPoolExecutor(max_workers=8) as executor:
    futures = {executor.submit(run_one, task): task for task in pending}
    for future in as_completed(futures):
        model, data, shot, seed, status, time = future.result()
        print(status)
```

### `run_one(task)`:

```python
def run_one(model, dataset_id, shot, seed):
    cmd = ["python", "main.py",
           f"--openml_id={dataset_id}",
           f"--shot={shot}",
           f"--seed={seed}",
           f"--config_filename={model}.yaml"]

    # Limit thread per subprocess (tránh oversubscription)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    subprocess.run(cmd, env=env, timeout=7200)

    # Auto-retry 1 lần nếu performance.npy chưa được tạo
    if not exists(perf_path): subprocess.run(cmd, ...)

    return status
```

**Thread limiting**: Không set → OpenBLAS/LightGBM spawn 16 threads × 8 workers = 128 threads trên máy 8 core → context switch bão hòa → chạy chậm hơn sequential. Set `OMP/MKL=1` → mỗi worker dùng 1 core → throughput tối ưu.

---

## Tóm tắt quan hệ giữa các file

```
dataset_id.json ──┐
configs/*.yaml ───┤
                  ▼
main.py ──────► utils.py (load_config, check_trained, evaluate, saveresults)
   │               │
   ▼               ▼
data.py ──────► TabularDataset (OpenML → tensors)
   │
   ▼
model.py ─────► get_model() routing
                    │
          ┌─────────┼─────────┬──────────┐
          ▼         ▼         ▼          ▼
       tree.py   mlp.py    scarf.py   stunt.py
      (XGB/LGB)  (MLP)   (SSL×3)    (STUNT)
                            │
                        transform.py
                    (Masking/BinShuffling/RandQuant)
```

---

*Xem thêm comments trong từng file nguồn để hiểu chi tiết implementation.*
