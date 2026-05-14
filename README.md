# Data Mining — Few-shot Tabular Learning với Range-limited Augmentation

> **Đồ án Data Mining**: Tái lập (reproduce) bài báo **FeSTa** (KDD 2025) và mở rộng đánh giá trên 2 dataset y tế bổ sung.

**Bài báo gốc**: Kyungeun Lee et al., *"Range-limited Augmentation for Few-shot Learning in Tabular Data with Comprehensive Benchmark"*, KDD 2025.
**Repo gốc**: https://github.com/kyungeun-lee/festa

---

## Mục tiêu đồ án

1. **Tái lập** kết quả của paper trên 3 dataset gốc (Credit-g, Blood, WDBC)
2. **Mở rộng** đánh giá trên 2 dataset y tế mới (Heart-Statlog, Parkinson's)
3. **Kiểm chứng** xem phương pháp đề xuất (CL+Range-limited Shuffling) có thực sự vượt trội so với baselines (XGBoost, CL+Masking) hay không

---

## Thuật toán so sánh

| Thuật toán | Vai trò | Mô tả |
|---|---|---|
| **XGBoost** | Baseline cổ điển | Boosting tree, không dùng SSL |
| **CL+Masking** | Baseline SSL | Contrastive Learning + Random Masking |
| **CL+Range-limited Shuffling** | **Phương pháp chính của paper** | CL + Shuffle giá trị trong từng bin (range-limited) |

---

## Cấu trúc thư mục

```
DATA-MINING/
├── main.py                      # Entry point — chạy 1 experiment đơn lẻ
├── aggregate_results.py         # Tổng hợp kết quả thành CSV
├── run_experiments.py           # Wrapper gốc của paper
├── run_sslbinshuffling.py       # Script chạy CL+Range-limited Shuffling sweep
├── run_parkinsons.py            # Script chạy Parkinson's sweep
│
├── libs/
│   ├── data.py                  # Load + preprocess dataset từ OpenML
│   ├── model.py                 # Định nghĩa SCARF / XGBoost wrapper
│   ├── transform.py             # Tất cả augmentation: Masking, BinShuffling, RandQuant...
│   ├── utils.py                 # Helper: logging, metrics, seed
│   └── models/                  # Architecture chi tiết (SCARF encoder + projection head)
│
├── configs/                     # YAML hyperparams
│   ├── xgboost.yaml
│   ├── sslmasking.yaml
│   └── sslbinshuffling.yaml     # Config phương pháp chính
│
├── results/                     # Raw output từng run (.npy + config.yaml)
├── aggregate_results.csv        # Bảng tổng hợp cuối cùng
├── dataset_id.json              # Mapping ID → tên dataset + tasktype
├── requirements.txt             # Dependencies
├── README.md                    # File này
└── DATASETS.md                  # Mô tả chi tiết 5 datasets
```

---

## Datasets sử dụng (5 datasets)

### 3 Dataset gốc (từ paper FeSTa)

| ID | Tên | Domain | Samples | Features | Class balance |
|---|---|---|---|---|---|
| 31 | Credit-g | Tài chính (rủi ro tín dụng) | 1000 | 20 (mix) | 700/300 (~70/30) |
| 1464 | Blood-transfusion | Y tế (hành vi hiến máu) | 748 | 4 numerical | 570/178 (~76/24) |
| 1510 | WDBC | Y tế (ung thư vú) | 569 | 30 numerical | 357/212 (~63/37) |

### 2 Dataset bổ sung (do nhóm thêm vào để mở rộng đánh giá)

| ID | Tên | Domain | Samples | Features | Class balance |
|---|---|---|---|---|---|
| 53 | Heart-Statlog | Y tế (bệnh tim) | 270 | 13 (mix) | 150/120 (~56/44) |
| 1488 | Parkinson's | Y tế (chẩn đoán Parkinson qua giọng nói) | 195 | 22 numerical | 147/48 (~75/25) |

Chi tiết xem trong [`DATASETS.md`](DATASETS.md).

---

## Cách chạy lại thí nghiệm

### Cài đặt

```bash
pip install -r requirements.txt
```

### Chạy 1 experiment đơn lẻ

```bash
python main.py --gpu_id=0 --openml_id=53 --shot=1 --seed=0 --config_filename=sslbinshuffling.yaml
```

Tham số:
- `--openml_id`: ID OpenML (31, 1464, 1510, 53, 1488)
- `--shot`: số sample mỗi class (1 hoặc 5)
- `--seed`: random seed (0-19)
- `--config_filename`: `xgboost.yaml`, `sslmasking.yaml`, hoặc `sslbinshuffling.yaml`

### Chạy full sweep

```bash
python run_sslbinshuffling.py   # CL+Range-limited Shuffling sweep
python run_parkinsons.py        # Parkinson's sweep (1 dataset × 3 models × 2 shots × 20 seeds = 120 runs)
```

### Tổng hợp kết quả

```bash
python aggregate_results.py
```

→ Cập nhật `aggregate_results.csv`.

---

## Kết quả chính

CL+Range-limited Shuffling **thắng hoặc ngang** baselines trên hầu hết các (dataset, shot) cells AUROC, xác nhận claim của paper.

| Dataset | Shot | XGBoost | CL+Masking | **CL+Range-limited Shuffling** |
|---|---|---|---|---|
| WDBC | 5 | 0.828 | 0.971 | **0.973** |
| WDBC | 1 | 0.500 | **0.885** | 0.885 |
| Parkinson's | 5 | 0.754 | 0.812 | **0.813** |
| Parkinson's | 1 | 0.500 | 0.723 | **0.726** |
| Credit-g | 5 | 0.557 | 0.540 | **0.574** |
| Credit-g | 1 | 0.500 | 0.552 | **0.555** |
| Blood-transfusion | 5 | 0.596 | **0.687** | 0.672 |
| Blood-transfusion | 1 | 0.500 | 0.597 | **0.614** |
| Heart-Statlog | 5 | **0.699** | 0.677 | 0.684 |
| Heart-Statlog | 1 | 0.500 | 0.624 | **0.639** |

Đơn vị: test AUROC (trung bình 20 seeds). Chi tiết với độ lệch chuẩn xem trong `aggregate_results.csv`.

**Nhận xét**:
- **5-shot WDBC**: CL+Range-limited Shuffling đạt AUROC 0.973, cao nhất — phù hợp claim của paper.
- **Blood-transfusion 5-shot**: CL+Masking nhỉnh hơn — cho thấy không phải lúc nào Range-limited Shuffling cũng best.
- **Heart-Statlog 5-shot**: XGBoost (tree-based) lại tốt hơn SSL — phù hợp khi dataset nhỏ và features mix.
- **1-shot XGBoost AUROC = 0.5**: chỉ có 2 training samples (1 per class), không đủ học → degenerate kết quả (đây là behavior bình thường, không phải bug).

---

## Nhóm thực hiện

Đồ án **Data Mining** — Trường UIT, 2026.

---

## Tham khảo

- Paper gốc: Lee et al., "Range-limited Augmentation for Few-shot Learning in Tabular Data with Comprehensive Benchmark", KDD 2025
- Repo gốc: https://github.com/kyungeun-lee/festa
- OpenML: https://openml.org
