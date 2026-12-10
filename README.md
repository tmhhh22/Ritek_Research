# RiTeK-Prime: truy hồi đồ thị con và hỏi đáp trên KG y sinh

Mã nguồn và notebook cho bài nghiên cứu trên tập Prime của benchmark [RiTeK](https://github.com/ToneLi/Medical-Textual-KG-Reasoning-Benchmark).

- **Task 1:** phân tích khám phá dữ liệu (EDA) trên bộ câu hỏi và đồ thị tri thức PrimeKG.
- **Task 2:** truy hồi đồ thị con (Hit@1, Recall@20, F2) và hỏi đáp (Exact Match, ROUGE-1: P/R/F1).

Báo cáo đầy đủ: `report/2task_report.pdf` (nguồn LaTeX trong `report/`, biên dịch bằng XeLaTeX).

## Cấu trúc thư mục

```
notebooks/
  00-setup-kg.ipynb      tải PrimeKG (bản xử lý của STaRK), dựng danh sách kề CSR, kiểm tra id
  01-eda-qa.ipynb        EDA bộ câu hỏi (A1–A6), tách tập validation
  02-eda-kg.ipynb        EDA đồ thị tri thức (B1–B3)
  03-retrieval.ipynb     embedding toàn KG, R1/R2/R3, ablation, xuất ứng viên cho QA
  04-qa.ipynb            Q1–Q4 với Qwen2.5-3B-Instruct, chọn prompt, phân tích lỗi
src/metrics.py           Hit@1, Recall@20, F-beta
outputs/                 kết quả (csv, json) và file trung gian
report/                  báo cáo LaTeX, PDF và hình
```

## Môi trường

- Kaggle Notebook, GPU **NVIDIA T4** (16 GB), Python 3.13.
- Thư viện chính: `torch`, `transformers`, `sentence-transformers`, `scikit-learn`, `scipy`, `pandas`, `numpy`, `matplotlib`, `huggingface_hub`, `tqdm`. Tất cả có sẵn trên Kaggle.
- Không cài `stark-qa` (lỗi build trên Python 3.13): KG được tải trực tiếp bằng
  `hf_hub_download('snap-stanford/stark', 'skb/prime/processed.zip', repo_type='dataset')`.
- Bộ câu hỏi và script chấm điểm được tải tự động ở ô đầu mỗi notebook bằng `git clone` repo RiTeK.

## Thứ tự chạy

Chạy lần lượt, mỗi notebook chạy từ trên xuống:

| Bước | Notebook | GPU | Đầu ra chính |
| --- | --- | --- | --- |
| 1 | `00-setup-kg` | không | kiểm tra KG (129.375 nút, 8.100.498 cạnh có hướng) |
| 2 | `01-eda-qa` | không | `figures/a*.png`, `outputs/val_ids.json` |
| 3 | `02-eda-kg` | không | `figures/b*.png`, `outputs/b3_hops.csv` |
| 4 | `03-retrieval` | có | `outputs/retrieval_val.csv`, `retrieval_test.csv`, `r3_val_top20.json`, `r3_test_top20.json` |
| 5 | `04-qa` | có | `outputs/qa_val.csv`, `qa_test.csv`, `raw_Q*_*.json`, `error_groups_test.csv`, `error_labels_B25.csv` |

**Lưu ý khi chạy `04-qa`.** Notebook này cần GPU cho LLM nhưng không cần KG: nó chỉ đọc danh sách ứng viên do `03-retrieval` xuất ra, gồm `r3_val_top20.json` và `r3_test_top20.json`. Hai file này **có sẵn trong `outputs/` của repo**, nên có thể bỏ qua bước chạy lại `03-retrieval`:

1. Trên Kaggle, tạo một dataset từ hai file `outputs/r3_val_top20.json` và `outputs/r3_test_top20.json`, rồi thêm dataset đó vào phần *Input* của notebook `04-qa`.
2. Ở ô đầu của mục 1, sửa `CAND_PATH` thành đường dẫn của `r3_val_top20.json` trong dataset vừa thêm. Phần chạy trên test tự tìm `r3_test_top20.json` bằng `glob`, không cần sửa.

## Cấu hình thực nghiệm

| Thành phần | Giá trị |
| --- | --- |
| Tập validation | 15% train, `random_state=42` (4294 / 758 câu) |
| Bộ mã hoá | `BAAI/bge-small-en-v1.5` (33.360.000 tham số), vector chuẩn hoá, tiền tố truy vấn của bge |
| Văn bản nút | `tên (loại).` + trường mô tả theo loại, tối đa 80 từ |
| Bộ phân loại loại đáp án | TF-IDF (1–2 gram) + Logistic Regression, đầu vào: câu hỏi + loại topic |
| R3 | điểm = cos + β·P(loại) − γ·khoảng cách; BFS 3 bước; giữ 2 loại xác suất cao nhất; β = 1,0, γ = 0,15 |
| Topic đáng ngờ | xuất hiện ≥ 25 lần trong phần train và tên không có trong câu hỏi → tìm trên toàn KG |
| F2 | tính trên 5 nút đầu |
| LLM | `Qwen/Qwen2.5-3B-Instruct` (3.085.938.688 tham số), fp16, greedy, batch 8, tối đa 64 token (128 cho Q1) |
| Q3 / Q4 | top-3 của R3 / LLM chọn từ 10 ứng viên với prompt v2, trả về danh sách số thứ tự JSON |

Tổng số tham số mô hình khoảng **3,12 tỷ** (< 7B). Mọi tham số được chọn trên validation; tập test chỉ chạy một lần.

## Kết quả trên tập test (2801 câu, đơn vị %)

| Truy hồi | Hit@1 | Recall@20 | F2 |
| --- | --- | --- | --- |
| R1 (dense, toàn KG) | 11,1 | 29,8 | 12,3 |
| R2 (dense, K = 1) | 10,1 | 35,2 | 16,6 |
| **R3** | **18,6** | **52,8** | **24,3** |

| Hỏi đáp | EM P | EM R | EM F1 | ROUGE F1 |
| --- | --- | --- | --- | --- |
| Q1: LLM không truy hồi | 4,76 | 4,25 | 3,58 | 7,43 |
| Q2: top-1 của R3 | 18,64 | 11,77 | 13,10 | 21,31 |
| Q3: top-3 của R3 | 16,92 | 30,62 | 19,18 | 26,13 |
| **Q4: LLM chọn từ top-10 R3** | **22,92** | 27,69 | **21,46** | **28,12** |
