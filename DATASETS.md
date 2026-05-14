# Datasets — Mô tả chi tiết

Đồ án sử dụng **5 datasets** binary classification từ [OpenML](https://openml.org). 3 dataset gốc từ paper FeSTa, 2 dataset bổ sung do nhóm thêm vào để mở rộng đánh giá.

---

## 3 Dataset gốc (từ paper FeSTa)

### 1. Credit-g — OpenML ID 31

- **Nguồn**: UCI — German Credit Data
- **Domain**: Tài chính — đánh giá rủi ro tín dụng
- **Task**: Binary classification (`good` / `bad` credit risk)
- **Samples**: 1000
- **Features**: 20 (mix numerical + categorical: account status, duration, credit history, purpose, savings, employment, ...)
- **Class balance**: 700 good / 300 bad (~70/30)
- **Reference**: Hofmann, H. — Statlog (German Credit Data) Data Set

### 2. Blood-transfusion — OpenML ID 1464

- **Nguồn**: UCI — Blood Transfusion Service Center
- **Domain**: Y tế — dự đoán hành vi hiến máu
- **Task**: Binary classification (có hiến máu vào kỳ tới / không)
- **Samples**: 748
- **Features**: 4 numerical
  - `Recency` — số tháng từ lần hiến gần nhất
  - `Frequency` — tổng số lần hiến
  - `Monetary` — tổng máu hiến (cc)
  - `Time` — số tháng kể từ lần hiến đầu tiên
- **Class balance**: 570/178 (~76/24, imbalanced)
- **Reference**: Yeh et al. 2008, *Expert Systems with Applications*

### 3. WDBC — OpenML ID 1510

- **Nguồn**: UCI — Wisconsin Diagnostic Breast Cancer
- **Domain**: Y tế — chẩn đoán ung thư vú
- **Task**: Binary classification (benign / malignant)
- **Samples**: 569
- **Features**: 30 numerical (10 đặc trưng × 3 thống kê: mean/SE/worst)
  - Các đặc trưng tế bào: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension
- **Class balance**: 357 benign / 212 malignant (~63/37)
- **Reference**: Street, W. N., Wolberg, W. H., Mangasarian, O. L. — *IS&T/SPIE Symposium on Electronic Imaging*, 1993

---

## 2 Dataset bổ sung (do nhóm thêm vào)

### 4. Heart-Statlog — OpenML ID 53

- **Nguồn**: UCI — Statlog Heart Disease Dataset
- **Domain**: Y tế — chẩn đoán bệnh tim
- **Task**: Binary classification (bệnh tim `absent` / `present`)
- **Samples**: 270
- **Features**: 13 (mix nhưng OpenML đánh dấu hết là numerical)
  - `age`, `sex`, `chest` pain type, `resting_blood_pressure`, `serum_cholestoral`, `fasting_blood_sugar`, `resting_electrocardiographic_results`, `maximum_heart_rate_achieved`, `exercise_induced_angina`, `oldpeak` (ST depression), `slope`, `number_of_major_vessels`, `thal`
- **Class balance**: 150 absent / 120 present (~56/44)
- **Reference**: Detrano et al. 1989, *American Journal of Cardiology* (kinh điển, 2000+ citations)
- **Lý do chọn**: Dataset y tế kinh điển, schema mix giống WDBC, 13 features có numerical đủ để áp dụng Range-limited Shuffling

### 5. Parkinson's Disease — OpenML ID 1488

- **Nguồn**: UCI — Oxford Parkinson's Disease Detection
- **Domain**: Y tế — chẩn đoán Parkinson qua phân tích giọng nói
- **Task**: Binary classification (Parkinson's `có` / `không`)
- **Samples**: 195 (từ 31 người, mỗi người ~6 mẫu giọng)
- **Features**: 22 numerical (toàn acoustic voice measurements)
  - Pitch variations: jitter (Jitter%, Jitter:Abs, RAP, PPQ5, DDP)
  - Amplitude variations: shimmer (Shimmer, Shimmer:dB, APQ3, APQ5, APQ, DDA)
  - Noise ratios: NHR, HNR
  - Nonlinear measures: RPDE, DFA, spread1, spread2, D2, PPE
- **Class balance**: 147 PD / 48 healthy (~75/25, imbalanced giống Blood)
- **Reference**: Little, M. A. et al. 2008, *IEEE Transactions on Biomedical Engineering*, 3000+ citations
- **Lý do chọn**: 22 numerical features đồng nhất → ideal cho Range-limited Shuffling (bin 4 × 22 features = 88 bins augmentation space, gấp ~7 lần Heart-Statlog)

---

## Tiêu chí chọn dataset bổ sung

Nhóm chọn Heart-Statlog và Parkinson's vì đáp ứng tất cả tiêu chí:

| Tiêu chí | Heart-Statlog | Parkinson's |
|---|---|---|
| Tabular | ✓ | ✓ |
| Binary classification | ✓ | ✓ |
| KHÔNG nằm trong 50 dataset gốc paper FeSTa | ✓ | ✓ |
| Phổ biến, có paper kinh điển | ✓ (Detrano 1989) | ✓ (Little 2008) |
| Có numerical features (cần cho Range-limited Shuffling) | ✓ (13/13) | ✓ (22/22) |
| Cùng domain y tế với Blood/WDBC | ✓ | ✓ |
| Sample size phù hợp few-shot (< 1000) | ✓ (270) | ✓ (195) |

---

## Lưu ý preprocessing chung

Pipeline `libs/data.py:load_data()` áp dụng cho tất cả OpenML datasets:

1. **Drop columns** có ≥50% NaN
2. **Drop rows** còn NaN sau bước 1
3. **LabelEncode** mọi column non-numeric
4. **LabelEncode** target nếu là string
5. **Train/test split** 80/20 với seed cố định
6. **Few-shot subsample**: stratified `k` sample/class (k=1 hoặc 5)
7. **Quantile transform** (uniform) cho numerical features
8. **Cat/num auto-classify** trong `TabularDataset` bằng `cat_threshold=20` (cột có ≤20 unique values → categorical)
