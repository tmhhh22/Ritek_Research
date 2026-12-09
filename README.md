\# RiTeK-Prime: truy hồi đồ thị con và hỏi đáp trên KG y sinh



Mã nguồn và notebook cho bài nghiên cứu trên tập Prime của benchmark \[RiTeK](https://github.com/ToneLi/Medical-Textual-KG-Reasoning-Benchmark). 



\- \*\*Task 1:\*\* phân tích khám phá dữ liệu (EDA) trên bộ câu hỏi và đồ thị tri thức PrimeKG.

\- \*\*Task 2:\*\* truy hồi đồ thị con (Hit@1, Recall@20, F2) và hỏi đáp (Exact Match, ROUGE-1: P/R/F1).



Báo cáo đầy đủ: `report/main.pdf` (nguồn LaTeX trong `report/`, biên dịch bằng XeLaTeX).



\## Cấu trúc thư mục



```

notebooks/

&#x20; 00\_setup\_kg.ipynb      tải PrimeKG (bản xử lý của STaRK), dựng danh sách kề CSR, kiểm tra id

&#x20; 01\_eda\_qa.ipynb        EDA bộ câu hỏi (A1–A6), tách tập validation

&#x20; 02\_eda\_kg.ipynb        EDA đồ thị tri thức (B1–B3)

&#x20; 03\_retrieval.ipynb     embedding toàn KG, R1/R2/R3, ablation, xuất ứng viên cho QA

&#x20; 04\_qa.ipynb            Q1–Q4 với Qwen2.5-3B-Instruct, chọn prompt, phân tích lỗi

src/metrics.py           Hit@1, Recall@20, F-beta

outputs/                 kết quả (csv, json) và file trung gian

report/                  báo cáo LaTeX và hình

```



\## Môi trường



\- Kaggle Notebook, GPU \*\*NVIDIA T4\*\* (16 GB), Python 3.13.

\- Thư viện chính: `torch`, `transformers`, `sentence-transformers`, `scikit-learn`, `scipy`, `pandas`, `numpy`, `matplotlib`, `huggingface\_hub`, `tqdm`. Tất cả có sẵn trên Kaggle.

\- Không cài `stark-qa` (lỗi build trên Python 3.13): KG được tải trực tiếp bằng

&#x20; `hf\_hub\_download('snap-stanford/stark', 'skb/prime/processed.zip', repo\_type='dataset')`.

\- Bộ câu hỏi và script chấm điểm được tải tự động ở ô đầu mỗi notebook bằng `git clone` repo RiTeK.



\## Thứ tự chạy



Chạy lần lượt, mỗi notebook chạy từ trên xuống:



| Bước | Notebook | GPU | Đầu ra chính |

| --- | --- | --- | --- |

| 1 | `00\_setup\_kg` | không | kiểm tra KG (129.375 nút, 8.100.498 cạnh có hướng) |

| 2 | `01\_eda\_qa` | không | `figures/a\*.png`, `outputs/val\_ids.json` |

| 3 | `02\_eda\_kg` | không | `figures/b\*.png`, `outputs/b3\_hops.csv` |

| 4 | `03\_retrieval` | có | `outputs/retrieval\_val.csv`, `retrieval\_test.csv`, `r3\_val\_top20.json`, `r3\_test\_top20.json` |

| 5 | `04\_qa` | có | `outputs/qa\_val.csv`, `qa\_test.csv`, `raw\_Q\*\_\*.json`, `error\_groups\_test.csv`, `error\_labels\_B25.csv` |



`04\_qa` đọc file ứng viên do `03\_retrieval` xuất ra. Trên Kaggle, tải `r3\_val\_top20.json` và `r3\_test\_top20.json` lên thành một dataset rồi thêm vào Input của `04\_qa`; notebook tìm file bằng `glob` (sửa `CAND\_PATH` nếu cần). Bước sinh trên test lưu tiến độ sau mỗi lô, nên nếu phiên bị ngắt có thể chạy lại ô đó để tiếp tục.



\## Cấu hình thực nghiệm



| Thành phần | Giá trị |

| --- | --- |

| Tập validation | 15% train, `random\_state=42` (4.294 / 758 câu) |

| Bộ mã hoá | `BAAI/bge-small-en-v1.5` (33.360.000 tham số), vector chuẩn hoá, tiền tố truy vấn của bge |

| Văn bản nút | `tên (loại).` + trường mô tả theo loại, tối đa 80 từ |

| Bộ phân loại loại đáp án | TF-IDF (1–2 gram) + Logistic Regression, đầu vào: câu hỏi + loại topic |

| R3 | điểm = cos + β·P(loại) − γ·khoảng cách; BFS 3 bước; giữ 2 loại xác suất cao nhất; β = 1,0, γ = 0,15 |

| Topic đáng ngờ | xuất hiện ≥ 25 lần trong phần train và tên không có trong câu hỏi → tìm trên toàn KG |

| F2 | tính trên 5 nút đầu |

| LLM | `Qwen/Qwen2.5-3B-Instruct` (3.085.938.688 tham số), fp16, greedy, lô 8, tối đa 64 token (128 cho Q1) |

| Q3 / Q4 | top-3 của R3 / LLM chọn từ 10 ứng viên với prompt v2, trả về danh sách số thứ tự JSON |



Tổng số tham số mô hình khoảng \*\*3,12 tỷ\*\* (< 7B). Mọi tham số được chọn trên validation; tập test chỉ chạy một lần.



\## Kết quả trên tập test (2.801 câu)



| Truy hồi | Hit@1 | Recall@20 | F2 |

| --- | --- | --- | --- |

| R1 (dense, toàn KG) | 11,1 | 29,8 | 12,3 |

| R2 (dense, K = 1) | 10,1 | 35,2 | 16,6 |

| \*\*R3\*\* | \*\*18,6\*\* | \*\*52,8\*\* | \*\*24,3\*\* |



| Hỏi đáp | EM P | EM R | EM F1 | ROUGE F1 |

| --- | --- | --- | --- | --- |

| Q1: LLM không truy hồi | 4,76 | 4,25 | 3,58 | 7,43 |

| Q2: top-1 của R3 | 18,64 | 11,77 | 13,10 | 21,31 |

| Q3: top-3 của R3 | 16,92 | 30,62 | 19,18 | 26,13 |

| \*\*Q4: LLM chọn từ top-10 R3\*\* | \*\*22,92\*\* | 27,69 | \*\*21,46\*\* | \*\*28,12\*\* |

