# FeSTa — Few-Shot Tabular Learning with Range-limited Augmentation

> **Đồ án Data Mining** — Tái lập (reproduce) bài báo **FeSTa** (KDD 2025) và mở rộng đánh giá trên 2 dataset y tế bổ sung.

**Bài báo gốc**: Kyungeun Lee et al., *"Range-limited Augmentation for Few-shot Learning in Tabular Data with Comprehensive Benchmark"*, KDD 2025.
**Repo gốc**: https://github.com/kyungeun-lee/festa

---

## Mục tiêu

1. **Tái lập** kết quả paper trên 3 dataset gốc (Credit-g, Blood-transfusion, WDBC).
2. **Mở rộng** đánh giá trên 2 dataset y tế bổ sung (Heart-Statlog, Parkinsons).
3. **So sánh** 7 thuật toán: 3 Supervised, 1 Unsupervised (STUNT), 3 Self-supervised (CL variants).

---

## Datasets (5 datasets, tất cả từ OpenML)

| OpenML ID | Tên | Domain | Samples | Features | Task |
|-----------|-----|--------|---------|----------|------|
| 31 | Credit-g | Tài chính | 1000 | 20 (mix) | Binary |
| 1464 | Blood-transfusion | Y tế | 748 | 4 num | Binary |
| 1510 | WDBC | Y tế (ung thư vú) | 569 | 30 num | Binary |
| 53 | Heart-Statlog | Y tế (tim) | 270 | 13 num | Binary |
| 1488 | Parkinsons | Y tế (giọng nói) | 195 | 22 num | Binary |

Chi tiết: [`DATASETS.md`](DATASETS.md)

---

## Models (7 models)

| Model | Loại | Mô tả |
|-------|------|-------|
| `xgboost` | Supervised | XGBoost tree boosting |
| `lightgbm` | Supervised | LightGBM gradient boosting |
| `mlp` | Supervised | Multi-Layer Perceptron |
| `stunt` | Unsupervised | STUNT few-shot meta-learning |
| `sslmasking` | Self-supervised | SCARF + Random Masking |
| `sslrq` | Self-supervised | SCARF + Range-limited Sampling (Random Quantization) |
| `sslshuffling` | Self-supervised | **SCARF + Range-limited Shuffling** (phương pháp chính) |

---

## Cài đặt

```bash
pip install -r requirements.txt
```

**Yêu cầu**: Python 3.9+, PyTorch, scikit-learn, openml, lightgbm, xgboost.

---

## Cách chạy

### 1. Chạy 1 experiment đơn lẻ

```bash
python main.py --openml_id=1510 --shot=1 --seed=0 --config_filename=sslshuffling.yaml
```

| Tham số | Giá trị hợp lệ | Mô tả |
|---------|---------------|-------|
| `--openml_id` | 31, 53, 1464, 1488, 1510 | ID dataset trên OpenML |
| `--shot` | 1, 5 | Số sample/class cho few-shot training |
| `--seed` | 0–19 | Random seed |
| `--config_filename` | `*.yaml` trong `configs/` | Config model |

Kết quả lưu tại: `results/seed={seed}/shot={shot}/model={model}/data={id}/`

### 2. Chạy full sweep (7 models × 5 datasets × 2 shots × 20 seeds = 1400 runs)

```bash
python run_full_experiment.py            # 8 workers mặc định
python run_full_experiment.py --workers 4   # máy ít core hơn
python run_full_experiment.py --skip_aggregate  # không auto-aggregate sau khi xong
```

### 3. Tổng hợp kết quả

```bash
python aggregate_results.py
```

Cập nhật `aggregate_results.csv` từ toàn bộ `results/`.

---

## Cấu trúc thư mục

```
festa-main/
│
├── main.py                    # Entry point — chạy 1 experiment đơn lẻ
├── run_full_experiment.py     # Orchestrator parallel — chạy toàn bộ 1400 runs
├── aggregate_results.py       # Tổng hợp results/ → aggregate_results.csv
│
├── libs/
│   ├── data.py                # Load OpenML → preprocess → TabularDataset
│   ├── model.py               # Registry: tên model → class instance
│   ├── transform.py           # Augmentations: Masking, BinShuffling, RandQuant, ...
│   ├── utils.py               # Metrics, logging, config loader, result saver
│   └── models/
│       ├── scarf.py           # SCARF encoder + NTXent loss (base cho 3 SSL models)
│       ├── mlp.py             # MLP backbone (dùng trong SCARF và supervised)
│       ├── stunt.py           # STUNT few-shot meta-learning
│       ├── supervised.py      # Wrapper sklearn cho supervised training
│       └── tree.py            # Wrapper XGBoost / LightGBM
│
├── configs/                   # YAML hyperparameters cho từng model
│   ├── sslshuffling.yaml      # CL + Range-limited Shuffling (phương pháp chính)
│   ├── sslmasking.yaml        # CL + Masking
│   ├── sslrq.yaml             # CL + Random Quantization
│   ├── xgboost.yaml
│   ├── lightgbm.yaml
│   ├── mlp.yaml
│   └── stunt.yaml
│
├── results/                   # Raw output từng run (.npy files) — 9395 files
├── aggregate_results.csv      # Bảng kết quả tổng hợp (70 rows: 7×5×2)
├── aggregate_results_backup_7043.csv  # Backup gần nhất
├── dataset_id.json            # Mapping OpenML ID → tasktype
├── requirements.txt
├── DATASETS.md                # Mô tả chi tiết 5 datasets
└── CODEBASE.md                # Giải thích code, luồng dữ liệu, kiến trúc
```

Xem [`CODEBASE.md`](CODEBASE.md) để hiểu chi tiết từng file và luồng dữ liệu.

---

## Kết quả chính (test AUROC, trung bình 20 seeds)

| Dataset | Shot | XGBoost | LightGBM | MLP | STUNT | CL+Masking | CL+Range-limited Sampling | **CL+Range-limited Shuffling** |
|---------|------|---------|---------|-----|-------|-----------|--------------------------|--------------------------------|
| WDBC | 1 | 0.500 | 0.500 | **0.828** | 0.971 | 0.885 | 0.935 | 0.885 |
| WDBC | 5 | 0.828 | 0.908 | 0.943 | 0.973 | 0.971 | 0.974 | **0.975** |
| Blood | 1 | 0.500 | 0.509 | **0.620** | 0.573 | 0.592 | 0.589 | 0.584 |
| Blood | 5 | 0.596 | 0.612 | 0.689 | 0.617 | 0.688 | **0.695** | 0.678 |
| Credit-g | 1 | 0.500 | 0.511 | **0.555** | 0.520 | 0.541 | 0.548 | 0.551 |
| Credit-g | 5 | 0.557 | 0.600 | 0.575 | 0.547 | 0.547 | 0.553 | **0.555** |
| Heart | 1 | 0.500 | 0.568 | **0.658** | 0.647 | 0.632 | 0.625 | 0.654 |
| Heart | 5 | **0.699** | 0.727 | 0.689 | 0.723 | 0.669 | 0.698 | 0.689 |
| Parkinsons | 1 | 0.500 | 0.502 | **0.739** | 0.710 | 0.734 | 0.749 | 0.747 |
| Parkinsons | 5 | 0.754 | 0.720 | 0.818 | 0.828 | 0.842 | **0.855** | 0.846 |

Số liệu đầy đủ (mean ± std) xem trong `aggregate_results.csv`.

**Phân tích thống kê**: Friedman test cho thấy sự khác biệt có ý nghĩa thống kê (p=0.0016) trên AUROC ở shot=1. Nemenyi post-hoc: MLP và CL+Range-limited Shuffling significantly better hơn XGBoost (p<0.05). Xem `statistical_analysis.py` và `statistical_report.txt`.

---

## Tham khảo

- Lee et al., *"Range-limited Augmentation for Few-shot Learning in Tabular Data"*, KDD 2025
- Chen et al., *"A Simple Framework for Contrastive Learning"* (SimCLR), ICML 2020
- Medina et al., *"STUNT: Few-shot Tabular Learning with Self-generated Tasks"*, ICLR 2023
- OpenML: https://openml.org

---

*Đồ án Data Mining — UIT, 2026.*
