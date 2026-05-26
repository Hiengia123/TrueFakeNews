CHƯƠNG 2: THIẾT KẾ VÀ XÂY DỰNG HỆ THỐNG PHÁT HIỆN TIN GIẢ
2.1 Tổng quan quy trình hệ thống
2.1.1 Sơ đồ tổng thể pipeline (vẽ flowchart: Data → Preprocess → BERT → Train → Evaluate → Predict)
2.1.2 Môi trường và công cụ triển khai (Python 3, PyTorch, HuggingFace, Jupyter)
2.2 Thu thập và Khám phá Dữ liệu
2.2.1 Nguồn dữ liệu (a1_True.csv, a2_Fake.csv)
2.2.2 Mô tả cấu trúc dataset (số lượng mẫu, các cột: title, text, subject, date)
2.2.3 Gán nhãn dữ liệu (True = 0, Fake = 1)
2.2.4 Phân tích tính cân bằng dữ liệu (biểu đồ Pie chart)
2.3 Tiền xử lý Dữ liệu
2.3.1 Gộp và trộn ngẫu nhiên hai tập dữ liệu (pd.concat + sample)
2.3.2 Chia tập Train / Validation / Test theo tỉ lệ 70:15:15
2.3.3 Tokenization bằng BertTokenizerFast
Tham số: max_length=15, pad_to_max_length, truncation
Output: input_ids, attention_mask
2.3.4 Chuyển đổi sang Tensor và tạo DataLoader (TensorDataset, RandomSampler, SequentialSampler, batch_size=32)
2.4 Thiết kế Kiến trúc Mô hình
2.4.1 Nạp mô hình BERT pre-trained (bert-base-uncased)
2.4.2 Đóng băng tham số BERT (requires_grad = False)
2.4.3 Thiết kế lớp phân loại tùy chỉnh BERT_Arch
BERT pooler_output (768 chiều)
Dense(768 → 512) → ReLU → Dropout(0.1) → Dense(512 → 2) → LogSoftmax
2.4.4 Sơ đồ kiến trúc mô hình (vẽ hình)
2.5 Huấn luyện Mô hình
2.5.1 Cấu hình huấn luyện (Optimizer: AdamW, lr=1e-5; Loss: NLLLoss; Epochs: 2)
2.5.2 Hàm train() — vòng lặp forward/backward, gradient clipping
2.5.3 Hàm evaluate() — tính validation loss
2.5.4 Lưu trọng số mô hình tốt nhất (c2_new_model_weights.pt)
2.5.5 Biểu đồ Training Loss vs Validation Loss theo epoch
2.6 Đánh giá Mô hình
2.6.1 Nạp trọng số tốt nhất và chạy trên tập Test
2.6.2 Kết quả Classification Report (Precision, Recall, F1-Score cho từng lớp)
2.6.3 Nhận xét và phân tích kết quả
2.7 Dự đoán trên Dữ liệu Mới
2.7.1 Quy trình dự đoán tin tức chưa thấy (unseen news)
2.7.2 Kết quả demo với 4 mẫu tin (2 Fake + 2 True)
2.7.3 Nhận xét độ chính xác thực tế
Tóm lại sơ đồ chương:

Mục 2.3 và 2.4 nên có hình minh họa (sơ đồ kiến trúc, bảng thống kê dataset). Mục 2.6 nên copy bảng Classification Report từ output notebook vào báo cáo.
