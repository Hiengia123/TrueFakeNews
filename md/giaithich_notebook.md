# Giải Thích Chi Tiết Notebook: x1_FakeNewDetection.ipynb

## Tổng Quan

Notebook này thực hiện bài toán **phát hiện tin tức giả (Fake News Detection)** bằng cách **fine-tune mô hình BERT** (Bidirectional Encoder Representations from Transformers) của Google. Dữ liệu gồm hai file CSV: tin thật (`a1_True.csv`) và tin giả (`a2_Fake.csv`). Mô hình học cách phân biệt tiêu đề tin tức là **Thật** hay **Giả** dựa trên ngữ nghĩa của văn bản.

---

## Luồng Xử Lý Tổng Thể

```
Cài thư viện → Import → Load dữ liệu → Tiền xử lý → Tokenize → 
Tạo tensor → DataLoader → Định nghĩa mô hình → Huấn luyện → Đánh giá → Dự đoán
```

---

## Phần 1 — Cài Đặt Môi Trường

### Cell 1 — Tiêu đề phần (Markdown)
```
## Setup Environment
```
Đây là tiêu đề đánh dấu phần cài đặt môi trường, không có code thực thi.

---

### Cell 2 — Cài đặt thư viện (Code)
```python
! pip install transformers
! pip install pycaret
```

**Mục đích:** Cài đặt các thư viện cần thiết từ PyPI.

| Thư viện | Công dụng |
|----------|-----------|
| `transformers` | Cung cấp mô hình BERT pre-trained và tokenizer từ HuggingFace |
| `pycaret` | Thư viện AutoML (hiện bị comment, không dùng trong notebook) |

> **Lưu ý:** Dòng `!` ở đầu nghĩa là chạy lệnh shell trực tiếp trong Colab/Jupyter.

---

### Cell 3 — Import thư viện (Code)
```python
import numpy as np
import pandas as pd
import transformers
from transformers import AutoModel, BertTokenizerFast
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import torch
import torch.nn as nn
device = torch.device("cuda")
```

**Mục đích:** Nạp toàn bộ thư viện sẽ dùng trong notebook.

| Import | Vai trò |
|--------|---------|
| `numpy` | Tính toán mảng số học, xử lý ma trận |
| `pandas` | Đọc và thao tác dữ liệu dạng bảng (DataFrame) |
| `transformers` | Framework của HuggingFace để làm việc với BERT |
| `AutoModel` | Tự động tải kiến trúc mô hình theo tên |
| `BertTokenizerFast` | Tokenizer tốc độ cao cho BERT |
| `matplotlib.pyplot` | Vẽ đồ thị trực quan |
| `ConfusionMatrixDisplay` | Hiển thị ma trận nhầm lẫn |
| `train_test_split` | Phân chia dữ liệu thành tập train/test |
| `classification_report` | In báo cáo precision, recall, F1-score |
| `torch` | Framework deep learning PyTorch |
| `torch.nn` | Module xây dựng mạng nơ-ron |
| `device = cuda` | Chạy mô hình trên GPU để tăng tốc |

---

### Cell 4 — Mount Google Drive (Code)
```python
from google.colab import drive
drive.mount('/content/drive')
```

**Mục đích:** Kết nối Google Drive vào môi trường Colab tại đường dẫn `/content/drive`. Sau khi mount, có thể đọc file từ Drive như đọc file cục bộ. Chỉ cần thiết khi chạy trên Google Colab.

---

### Cell 5 — Đặt thư mục làm việc (Code)
```python
%cd /content/drive/MyDrive/Colab Notebooks/FakeNewDatasets
```

**Mục đích:** Chuyển thư mục làm việc sang nơi chứa file dữ liệu trên Google Drive. Lệnh `%cd` là magic command của Jupyter/Colab để thay đổi đường dẫn hiện tại. Phần comment bên dưới hướng dẫn thay thế bằng `os.chdir()` nếu chạy trên máy cục bộ.

---

## Phần 2 — Tải Và Khám Phá Dữ Liệu

### Cell 6 — Tiêu đề phần (Markdown)
```
## Load Dataset
```
Đánh dấu phần bắt đầu tải dữ liệu.

---

### Cell 7 — Tải và chuẩn bị dữ liệu (Code) ⭐ Quan trọng
```python
import pandas as pd

# Load Dataset
true_data = pd.read_csv('a1_True.csv')
fake_data = pd.read_csv('a2_Fake.csv')

# Add labels
true_data['Target'] = 'True'
fake_data['Target'] = 'Fake'

# Merge and shuffle
data = pd.concat([true_data, fake_data]) \
         .sample(frac=1) \
         .reset_index(drop=True)

# Drop rows with missing title or Target
data = data.dropna(subset=['title', 'Target']).reset_index(drop=True)

# Create integer label: 0 = True, 1 = Fake
data['label'] = (data['Target'] == 'Fake').astype(int)

print(data.shape)
print(data['label'].value_counts())
data.head()
```

**Mục đích:** Đây là cell quan trọng nhất trong phần tiền xử lý dữ liệu.

**Các bước thực hiện:**

1. **Đọc dữ liệu:** Nạp hai file CSV — tin thật và tin giả — vào hai DataFrame riêng biệt.
2. **Gán nhãn chuỗi:** Thêm cột `Target` với giá trị `'True'` hoặc `'Fake'` để phân biệt nguồn gốc.
3. **Gộp và xáo trộn:** Nối hai DataFrame bằng `pd.concat`, sau đó `sample(frac=1)` xáo trộn ngẫu nhiên toàn bộ hàng, `reset_index(drop=True)` đặt lại chỉ số từ 0.
4. **Loại bỏ dữ liệu thiếu:** `dropna(subset=['title', 'Target'])` xóa các hàng có tiêu đề (`title`) hoặc nhãn (`Target`) bị trống — **bước này ngăn lỗi `ValueError: Input y contains NaN`** khi dùng `train_test_split`.
5. **Tạo nhãn số nguyên:** `data['label'] = (data['Target'] == 'Fake').astype(int)` chuyển nhãn thành số:
   - `0` = Tin thật (True)
   - `1` = Tin giả (Fake)
   
   Nhãn số nguyên bắt buộc phải có vì PyTorch `NLLLoss` yêu cầu kiểu `torch.long`, không chấp nhận chuỗi.

---

### Cell 8 — Xem dữ liệu đầu (Code)
```python
data.head()
```

**Mục đích:** Hiển thị 5 hàng đầu tiên của DataFrame để kiểm tra cấu trúc dữ liệu sau khi xử lý. Kiểm tra xem các cột (`title`, `Target`, `label`) có đúng không.

---

### Cell 9 — Biểu đồ tỷ lệ dữ liệu (Code)
```python
label_size = [data['label'].sum(), len(data['label']) - data['label'].sum()]
plt.pie(label_size, explode=[0.1,0.1], colors=['firebrick','navy'],
        startangle=90, shadow=True, labels=['Fake','True'], autopct='%1.1f%%')
```

**Mục đích:** Vẽ biểu đồ hình tròn (pie chart) để kiểm tra xem dữ liệu có **cân bằng** giữa hai lớp không.

- `data['label'].sum()` = tổng số tin giả (label=1)
- `len(data['label']) - ...` = số tin thật (label=0)
- `explode=[0.1, 0.1]` = tách hai mảnh ra một chút để dễ nhìn
- `autopct='%1.1f%%'` = hiển thị phần trăm với 1 chữ số thập phân

Nếu tỷ lệ hai lớp xấp xỉ 50/50 → dữ liệu cân bằng → mô hình sẽ học công bằng.

---

## Phần 3 — Phân Chia Dữ Liệu

### Cell 10 — Tiêu đề phần (Markdown)
```
## Train-test-split
```

---

### Cell 11 — Phân chia train/validation/test (Code) ⭐ Quan trọng
```python
# Lần phân chia 1: 70% train, 30% temp
train_text, temp_text, train_labels, temp_labels = train_test_split(
    data['title'],
    data['label'],
    random_state=2018,
    test_size=0.3,
    stratify=data['label']
)
# Lần phân chia 2: 50% val, 50% test (từ 30% temp)
val_text, test_text, val_labels, test_labels = train_test_split(
    temp_text,
    temp_labels,
    random_state=2018,
    test_size=0.5,
    stratify=temp_labels
)
```

**Mục đích:** Chia dữ liệu thành ba tập theo tỷ lệ **70 : 15 : 15**.

**Cách hoạt động (2 bước):**

| Bước | Input | Output | Tỷ lệ |
|------|-------|--------|-------|
| 1 | Toàn bộ data | train (70%) + temp (30%) | 70:30 |
| 2 | temp (30%) | val (15%) + test (15%) | 50:50 |

**Tham số quan trọng:**
- `stratify=data['label']`: Đảm bảo tỷ lệ Fake/True được giữ nguyên trong mỗi tập — tránh trường hợp tập test chứa toàn tin giả.
- `random_state=2018`: Cố định hạt giống ngẫu nhiên để kết quả tái lặp được.

---

## Phần 4 — Fine-tune BERT

### Cell 12 — Tiêu đề phần (Markdown)
```
## BERT Fine-tuning
### Load pretrained BERT Model
```

---

### Cell 13 — Tải mô hình BERT (Code)
```python
bert = AutoModel.from_pretrained('bert-base-uncased')
tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
```

**Mục đích:** Tải mô hình BERT và tokenizer đã được huấn luyện trước từ HuggingFace.

| Thành phần | Mô tả |
|-----------|-------|
| `bert-base-uncased` | BERT 12 lớp Transformer, 110 triệu tham số, không phân biệt hoa thường |
| `AutoModel` | Tự động tải kiến trúc phù hợp (encoder của BERT) |
| `BertTokenizerFast` | Tokenizer tốc độ cao, phân tách văn bản thành token theo từ điển BERT (30.000 từ) |

Khi tải lần đầu, HuggingFace sẽ tự động tải file weight (~440MB) về cache local.

---

### Cell 14 — Tiêu đề phần (Markdown)
```
### Prepare Input Data
```

---

### Cell 15 — Phân tích độ dài tiêu đề (Code)
```python
seq_len = [len(title.split()) for title in train_text]
pd.Series(seq_len).hist(bins=40, color='firebrick')
plt.xlabel('Number of Words')
plt.ylabel('Number of texts')
```

**Mục đích:** Vẽ histogram để xem phân phối số từ trong tiêu đề tin tức.

- `title.split()` chia tiêu đề thành danh sách các từ
- `len(...)` đếm số từ
- Histogram cho thấy phần lớn tiêu đề có bao nhiêu từ → giúp chọn `MAX_LENGTH` phù hợp cho tokenizer

Nếu MAX_LENGTH quá nhỏ → cắt mất thông tin. Quá lớn → tốn bộ nhớ GPU.

---

### Cell 16 — Demo tokenizer (Code)
```python
sample_data = ["Build fake news model.", "Using bert."]
tokenized_sample_data = tokenizer(sample_data, padding=True)
print(tokenized_sample_data)
```

**Mục đích:** Minh họa cách BERT tokenizer hoạt động trên ví dụ nhỏ.

Kết quả trả về là dictionary gồm:
- `input_ids`: Danh sách ID của từng token (số nguyên tương ứng với từ điển BERT)
- `attention_mask`: Mask nhị phân — `1` = token thật, `0` = padding
- `token_type_ids`: Phân biệt câu A và câu B (trong bài toán 2 câu)

---

### Cell 17 — Token hóa toàn bộ dữ liệu (Code) ⭐ Quan trọng
```python
MAX_LENGTH = 256

tokens_train = tokenizer(train_text.tolist(), max_length=MAX_LENGTH,
                         padding='max_length', truncation=True, return_tensors='pt')
tokens_val   = tokenizer(val_text.tolist(),   max_length=MAX_LENGTH, ...)
tokens_test  = tokenizer(test_text.tolist(),  max_length=MAX_LENGTH, ...)
```

**Mục đích:** Chuyển đổi toàn bộ văn bản thành dạng số mà BERT hiểu được.

**Tham số tokenizer:**

| Tham số | Giá trị | Ý nghĩa |
|---------|---------|---------|
| `max_length` | 256 | Giới hạn tối đa 256 token mỗi câu |
| `padding='max_length'` | — | Thêm token `[PAD]` vào các câu ngắn hơn 256 để đồng đều kích thước |
| `truncation=True` | — | Cắt câu dài hơn 256 token |
| `return_tensors='pt'` | — | Trả về PyTorch Tensor thay vì list Python |

Sau bước này, mỗi tiêu đề được biểu diễn bởi một vector 256 số nguyên.

---

### Cell 18 — Chuyển sang PyTorch Tensor (Code)
```python
train_seq  = torch.tensor(tokens_train['input_ids'])
train_mask = torch.tensor(tokens_train['attention_mask'])
train_y    = torch.tensor(train_labels.tolist(), dtype=torch.long)

val_seq  = torch.tensor(tokens_val['input_ids'])
val_mask = torch.tensor(tokens_val['attention_mask'])
val_y    = torch.tensor(val_labels.tolist(), dtype=torch.long)

test_seq  = torch.tensor(tokens_test['input_ids'])
test_mask = torch.tensor(tokens_test['attention_mask'])
test_y    = torch.tensor(test_labels.tolist(), dtype=torch.long)
```

**Mục đích:** Đóng gói dữ liệu thành PyTorch Tensor để đưa vào mô hình.

**Ba tensor cho mỗi tập:**

| Tensor | Shape | Nội dung |
|--------|-------|---------|
| `*_seq` | (N, 256) | Token ID của từng câu |
| `*_mask` | (N, 256) | Attention mask (1 = thật, 0 = padding) |
| `*_y` | (N,) | Nhãn đúng — **bắt buộc** `dtype=torch.long` vì `NLLLoss` yêu cầu kiểu Long |

> **Lưu ý sửa lỗi:** `dtype=torch.long` được thêm để tránh lỗi `RuntimeError: expected scalar type Long but found Bool`.

---

### Cell 19 — Tạo DataLoader (Code)
```python
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
batch_size = 32

train_data    = TensorDataset(train_seq, train_mask, train_y)
train_sampler = RandomSampler(train_data)
train_dataloader = DataLoader(train_data, sampler=train_sampler, batch_size=batch_size)

val_data    = TensorDataset(val_seq, val_mask, val_y)
val_sampler = SequentialSampler(val_data)
val_dataloader = DataLoader(val_data, sampler=val_sampler, batch_size=batch_size)
```

**Mục đích:** Tạo pipeline cấp dữ liệu theo từng batch cho quá trình training.

**Giải thích:**

| Thành phần | Vai trò |
|-----------|---------|
| `TensorDataset` | Gói nhiều tensor lại thành dataset duy nhất, mỗi mẫu là một bộ `(seq, mask, label)` |
| `RandomSampler` | Lấy mẫu ngẫu nhiên trong train → tránh mô hình học theo thứ tự |
| `SequentialSampler` | Lấy mẫu tuần tự trong validation → kết quả ổn định, không cần xáo trộn |
| `DataLoader` | Chia dataset thành mini-batch 32 mẫu, hỗ trợ đa luồng tải dữ liệu |
| `batch_size=32` | Mỗi lần cập nhật gradient xử lý 32 mẫu |

---

## Phần 5 — Xây Dựng Kiến Trúc Mô Hình

### Cell 20 — Tiêu đề phần (Markdown)
```
### Freeze Layers
```

---

### Cell 21 — Đóng băng tham số BERT (Code)
```python
for param in bert.parameters():
    param.requires_grad = False
```

**Mục đích:** Ngăn không cho các tham số của BERT bị cập nhật trong quá trình huấn luyện.

**Tại sao làm vậy?**
- BERT đã được huấn luyện trên 3,3 tỷ từ tiếng Anh — các tham số đã rất tốt
- Nếu train lại BERT từ đầu → rất tốn tài nguyên (hàng tuần trên nhiều GPU)
- Chỉ cần train các **lớp phân loại phía trên** để mô hình thích ứng với bài toán cụ thể
- Kỹ thuật này gọi là **Transfer Learning** (học chuyển giao)

---

### Cell 22 — Tiêu đề phần (Markdown)
```
### Define Model Architecture
```

---

### Cell 23 — Định nghĩa kiến trúc mô hình (Code) ⭐ Quan trọng
```python
class BERT_Arch(nn.Module):
    def __init__(self, bert):
        super(BERT_Arch, self).__init__()
        self.bert    = bert
        self.dropout = nn.Dropout(0.1)
        self.relu    = nn.ReLU()
        self.fc1     = nn.Linear(768, 512)
        self.fc2     = nn.Linear(512, 2)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, sent_id, mask):
        cls_hs = self.bert(sent_id, attention_mask=mask)['pooler_output']
        x = self.fc1(cls_hs)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.softmax(x)
        return x

model = BERT_Arch(bert)
optimizer = AdamW(model.parameters(), lr=1e-5)
cross_entropy = nn.NLLLoss()
epochs = 2
```

**Kiến trúc mô hình:**

```
Input Token IDs (256)
        ↓
   BERT Encoder (đóng băng)
        ↓
  pooler_output (768 chiều) — vector đại diện cho toàn câu
        ↓
  Linear Layer 1: 768 → 512
        ↓
     ReLU Activation
        ↓
   Dropout (p=0.1) — ngăn overfitting
        ↓
  Linear Layer 2: 512 → 2
        ↓
  LogSoftmax → Log xác suất [lớp 0, lớp 1]
        ↓
  Output: [P(Thật), P(Giả)]
```

**Giải thích từng thành phần:**

| Thành phần | Vai trò |
|-----------|---------|
| `bert(...)['pooler_output']` | Lấy vector 768 chiều từ token `[CLS]` — đại diện ngữ nghĩa toàn câu |
| `nn.Linear(768, 512)` | Lớp fully-connected giảm chiều từ 768 xuống 512 |
| `nn.ReLU()` | Hàm kích hoạt, giữ lại giá trị dương, loại bỏ âm |
| `nn.Dropout(0.1)` | Ngẫu nhiên tắt 10% nơ-ron → giảm overfitting |
| `nn.Linear(512, 2)` | Lớp output, 2 đầu ra tương ứng 2 lớp |
| `nn.LogSoftmax` | Chuyển thành log xác suất (kết hợp với NLLLoss = CrossEntropy) |

**Hyperparameters:**
- `AdamW` optimizer với `lr=1e-5` — learning rate rất nhỏ để không phá vỡ BERT
- `NLLLoss` — phù hợp với đầu ra LogSoftmax
- `epochs=2` — chỉ train 2 vòng (BERT fine-tune không cần nhiều epoch)

---

## Phần 6 — Huấn Luyện Mô Hình

### Cell 24 — Tiêu đề phần (Markdown)
```
### Define Train & Evaluate Function
```

---

### Cell 25 — Định nghĩa hàm train() và evaluate() (Code) ⭐ Quan trọng
```python
def train():
    model.train()
    total_loss = 0
    for step, batch in enumerate(train_dataloader):
        if step % 50 == 0 and not step == 0:
            print('Batch {:>5,} of {:>5,}.'.format(step, len(train_dataloader)))
        batch = [r for r in batch]
        sent_id, mask, labels = batch
        model.zero_grad()
        preds = model(sent_id, mask)
        loss = cross_entropy(preds, labels)
        total_loss += loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        preds = preds.detach().cpu().numpy()
    avg_loss = total_loss / len(train_dataloader)
    return avg_loss

def evaluate():
    model.eval()
    total_loss = 0
    for step, batch in enumerate(val_dataloader):
        batch = [t for t in batch]
        sent_id, mask, labels = batch
        with torch.no_grad():
            preds = model(sent_id, mask)
            loss = cross_entropy(preds, labels)
            total_loss += loss.item()
            preds = preds.detach().cpu().numpy()
    avg_loss = total_loss / len(val_dataloader)
    return avg_loss
```

**Hàm `train()` — quy trình huấn luyện:**

| Bước | Code | Ý nghĩa |
|------|------|---------|
| 1 | `model.train()` | Bật chế độ train (kích hoạt Dropout) |
| 2 | `for batch in train_dataloader` | Lặp qua từng batch 32 mẫu |
| 3 | `model.zero_grad()` | Xóa gradient từ batch trước |
| 4 | `preds = model(sent_id, mask)` | Forward pass — tính dự đoán |
| 5 | `loss = cross_entropy(preds, labels)` | Tính loss |
| 6 | `loss.backward()` | Backpropagation — tính gradient |
| 7 | `clip_grad_norm_(..., 1.0)` | Cắt gradient tối đa 1.0 → tránh exploding gradient |
| 8 | `optimizer.step()` | Cập nhật tham số |

**Hàm `evaluate()` — quy trình đánh giá:**

| Bước | Code | Ý nghĩa |
|------|------|---------|
| 1 | `model.eval()` | Tắt chế độ train (tắt Dropout) |
| 2 | `torch.no_grad()` | Không tính gradient → tiết kiệm bộ nhớ |
| 3 | Forward pass + tính loss | Đánh giá mà không cập nhật tham số |

---

### Cell 26 — Tiêu đề phần (Markdown)
```
### Model training
```

---

### Cell 27 — Vòng lặp huấn luyện (Code) ⭐ Quan trọng
```python
best_valid_loss = float('inf')
train_losses = []
valid_losses = []

for epoch in range(epochs):
    print('\n Epoch {:} / {:}'.format(epoch + 1, epochs))
    train_loss = train()
    valid_loss = evaluate()
    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        torch.save(model.state_dict(), 'c2_new_model_weights.pt')
    train_losses.append(train_loss)
    valid_losses.append(valid_loss)
    print(f'Training Loss: {train_loss:.3f}')
    print(f'Validation Loss: {valid_loss:.3f}')
```

**Mục đích:** Thực thi huấn luyện qua `epochs=2` vòng lặp và lưu mô hình tốt nhất.

**Logic Early Saving:**
- Sau mỗi epoch, so sánh `valid_loss` với `best_valid_loss`
- Nếu validation loss thấp hơn → lưu trọng số vào `c2_new_model_weights.pt`
- Điều này đảm bảo lưu lại **mô hình tổng quát tốt nhất**, không phải mô hình cuối cùng

**Output mỗi epoch:**
```
Epoch 1 / 2
Evaluating...
Training Loss: 0.123
Validation Loss: 0.098
```

---

## Phần 7 — Đánh Giá Mô Hình

### Cell 28 — Tiêu đề phần (Markdown)
```
### Model performance
```

---

### Cell 29 — Tải trọng số mô hình tốt nhất (Code)
```python
path = 'c1_fakenews_weights.pt'
model.load_state_dict(torch.load(path), strict=False)
model.eval()
```

**Mục đích:** Nạp lại trọng số từ file `.pt` để đánh giá trên tập test.

- `c1_fakenews_weights.pt` — file trọng số đã train sẵn (pre-trained weights)
- `strict=False` — bỏ qua các key không khớp (như `bert.embeddings.position_ids` xuất hiện trong transformers mới nhưng không có trong file .pt cũ)
- `model.eval()` — chuyển sang chế độ suy luận (tắt Dropout)

---

### Cell 30 — Đánh giá trên tập test (Code)
```python
with torch.no_grad():
    preds = model(test_seq, test_mask)
    preds = preds.detach().cpu().numpy()

preds = np.argmax(preds, axis=1)
print(classification_report(test_y, preds))
```

**Mục đích:** Chạy mô hình trên toàn bộ tập test và in báo cáo đánh giá.

**Quy trình:**
1. `model(test_seq, test_mask)` — forward pass toàn bộ test set
2. `.detach().cpu().numpy()` — chuyển từ GPU tensor về numpy array trên CPU
3. `np.argmax(preds, axis=1)` — lấy lớp có xác suất cao nhất (0 hoặc 1)
4. `classification_report` — in bảng đánh giá

**Báo cáo `classification_report` gồm:**

| Chỉ số | Ý nghĩa |
|--------|---------|
| Precision | Trong số dự đoán là Fake, bao nhiêu % thật sự là Fake |
| Recall | Trong số tin Fake thật, mô hình phát hiện được bao nhiêu % |
| F1-score | Trung bình điều hòa của Precision và Recall |
| Support | Số mẫu thật sự thuộc mỗi lớp trong tập test |

---

## Phần 8 — Dự Đoán Tin Tức Mới

### Cell 31 — Tiêu đề phần (Markdown)
```
## Fake News Predictions
```

---

### Cell 32 — Load weights (Code — commented)
```python
# path = 'c1_fakenews_weights.pt'
# model.load_state_dict(torch.load(path))
```

**Mục đích:** Code này bị comment, chỉ dùng khi cần load lại model mà chưa chạy cell 29. Không cần thực thi.

---

### Cell 33 — Dự đoán tin tức chưa thấy (Code) ⭐
```python
unseen_news_text = [
    "Donald Trump Sends Out Embarrassing New Year's Eve Message...",   # Fake
    "WATCH: George W. Bush Calls Out Trump For Supporting...",         # Fake
    "U.S. lawmakers question businessman at 2016 Trump Tower...",      # True
    "Trump administration issues new rules on U.S. visa waivers"       # True
]

MAX_LENGHT = 15
tokens_unseen = tokenizer(unseen_news_text, max_length=MAX_LENGHT,
                          padding='max_length', truncation=True)

unseen_seq  = torch.tensor(tokens_unseen['input_ids'])
unseen_mask = torch.tensor(tokens_unseen['attention_mask'])

with torch.no_grad():
    preds = model(unseen_seq, unseen_mask)
    preds = preds.detach().cpu().numpy()

preds = np.argmax(preds, axis=1)
preds
```

**Mục đích:** Kiểm tra mô hình trên 4 tiêu đề tin tức thực tế chưa từng thấy trong training.

**Luồng xử lý:**
1. Chuẩn bị 4 tiêu đề (2 fake + 2 true)
2. Tokenize với `MAX_LENGHT=15` (ngắn để chạy nhanh demo)
3. Chuyển thành tensor
4. Forward pass qua mô hình
5. `argmax` để lấy nhãn dự đoán

**Kết quả mong đợi:** `[1, 1, 0, 0]` — 2 cái đầu là Fake (1), 2 cái sau là True (0).

---

### Cell 34 — Cell trống
Cell cuối cùng trống, không có code. Đây là placeholder cho các thí nghiệm thêm sau này.

---

## Tóm Tắt Pipeline Hoàn Chỉnh

```
┌─────────────────────────────────────────────────┐
│           FAKE NEWS DETECTION PIPELINE           │
├─────────────────────────────────────────────────┤
│  1. CÀI ĐẶT & IMPORT                           │
│     pip install transformers                    │
│     import torch, pandas, sklearn...            │
├─────────────────────────────────────────────────┤
│  2. TẢI DỮ LIỆU                                │
│     a1_True.csv + a2_Fake.csv                  │
│     → concat → shuffle → dropna → label(0/1)   │
├─────────────────────────────────────────────────┤
│  3. PHÂN CHIA                                   │
│     70% train / 15% val / 15% test             │
│     stratify theo label để cân bằng lớp        │
├─────────────────────────────────────────────────┤
│  4. TOKENIZE                                    │
│     BertTokenizerFast                          │
│     max_length=256, padding, truncation        │
│     → input_ids, attention_mask               │
├─────────────────────────────────────────────────┤
│  5. TẠO DATALOADER                             │
│     TensorDataset → DataLoader (batch=32)     │
├─────────────────────────────────────────────────┤
│  6. MÔ HÌNH                                    │
│     BERT (đóng băng) → FC(768→512) → ReLU     │
│     → Dropout(0.1) → FC(512→2) → LogSoftmax  │
├─────────────────────────────────────────────────┤
│  7. HUẤN LUYỆN                                 │
│     AdamW lr=1e-5, NLLLoss, 2 epochs          │
│     Lưu best model → c2_new_model_weights.pt  │
├─────────────────────────────────────────────────┤
│  8. ĐÁNH GIÁ                                   │
│     classification_report trên test set       │
│     Precision / Recall / F1-score             │
├─────────────────────────────────────────────────┤
│  9. DỰ ĐOÁN TIN MỚI                           │
│     Tokenize → Tensor → model → argmax        │
│     0 = Thật, 1 = Giả                        │
└─────────────────────────────────────────────────┘
```

---

## Các Lỗi Đã Được Sửa

| Lỗi | Nguyên nhân | Cách sửa |
|-----|------------|----------|
| `ValueError: Input y contains NaN` | `data['Target']` có hàng NaN từ CSV | Thêm `dropna()` trước khi split |
| `AttributeError: 'label' not found` | Chưa tạo cột `label` số nguyên | Thêm `data['label'] = (data['Target'] == 'Fake').astype(int)` |
| `RuntimeError: expected Long but found Bool` | `torch.tensor(labels)` trả về BoolTensor | Thêm `dtype=torch.long` |
| `AttributeError: batch_encode_plus removed` | API cũ bị xóa trong transformers mới | Dùng `tokenizer()` trực tiếp |
| Key mismatch khi load .pt | `bert.embeddings.position_ids` không có trong file cũ | Dùng `strict=False` trong `load_state_dict` |
