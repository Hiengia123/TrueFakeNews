# Data Flow — Fake News Detection Project

## 1. Toàn Bộ Kiến Trúc Hệ Thống

```mermaid
flowchart TD
    subgraph DATA["📦 Raw Data"]
        CSV1[("a1_True.csv\n~21k rows")]
        CSV2[("a2_Fake.csv\n~23k rows")]
    end

    subgraph TRAIN["🎓 Training Pipeline (Notebook)"]
        T1["Load & Label\ntrue_data / fake_data"]
        T2["Concat + Shuffle\npd.concat + sample(frac=1)"]
        T3["Clean\ndropna(title, Target)"]
        T4["Integer Label\n0=True · 1=Fake"]
        T5["train_test_split\n70% · 15% · 15%"]
        T6["BertTokenizerFast\nmax_length=256"]
        T7["PyTorch Tensors\ninput_ids · attention_mask · label"]
        T8["DataLoader\nbatch_size=32"]
        T9[["BERT_Arch\nforward pass"]]
        T10["NLLLoss + AdamW\nlr = 1e-5"]
        T11{"val_loss improved?"}
        T12[("Save\nmodel_weights.pt\nc2_new_model_weights.pt")]
    end

    subgraph PROD["⚡ Production Flow"]
        P1["React UI\nHome.jsx — textarea + model selector"]
        P2["usePrediction.js\nanalyze(text, modelVersion)"]
        P3["api.js\nPOST /api/v1/predict"]
        P4["FastAPI\nroutes.py — PredictRequest"]
        P5["InferenceService\n.predict(text, version)"]
        P6["FakeNewsPredictor\nv1 or v2"]
        P7["TextProcessor\nencode_single(text)"]
        P8["BertTokenizerFast\nmax_length=15"]
        P9[["BERTClassifier\nforward pass"]]
        P10["argmax → Fake / True\nconfidence score"]
        P11[("PostgreSQL\nsave prediction record")]
        P12["PredictResponse\n{prediction · confidence · model_version}"]
        P13["Frontend\nResultCard + ConfidenceChart"]
    end

    CSV1 --> T1
    CSV2 --> T1
    T1 --> T2 --> T3 --> T4 --> T5
    T5 --> T6 --> T7 --> T8 --> T9
    T9 --> T10 --> T11
    T11 -->|Yes| T12
    T11 -->|No — next batch| T9

    T12 -->|"ml/weights/*.pt\nloaded at startup"| P6

    P1 --> P2 --> P3 --> P4 --> P5 --> P6
    P6 --> P7 --> P8 --> P9 --> P10
    P10 --> P11
    P10 --> P12 --> P13
```

---

## 2. Chi Tiết Luồng Training (Notebook)

```mermaid
flowchart LR
    A1[("a1_True.csv")] --> B["pd.read_csv\n+ Target='True'"]
    A2[("a2_Fake.csv")] --> C["pd.read_csv\n+ Target='Fake'"]

    B --> D["pd.concat\n+ sample frac=1\n+ reset_index"]
    C --> D

    D --> E["dropna\nsubset=title,Target"]
    E --> F["label column\nFake→1  True→0"]

    F --> G["train_test_split\n70% train"]
    F --> H["15% val"]
    F --> I["15% test"]

    G --> J["tokenizer\nmax_length=256\npadding=max_length\ntruncation=True\nreturn_tensors=pt"]
    H --> J
    I --> J

    J --> K["input_ids Tensor\n(N × 256)"]
    J --> L["attention_mask Tensor\n(N × 256)"]
    F --> M["label Tensor\ndtype=torch.long"]

    K --> N["TensorDataset"]
    L --> N
    M --> N

    N --> O["DataLoader\nbatch_size=32\nRandomSampler"]

    O --> P["BERT_Arch\nforward(sent_id, mask)"]
    P --> Q["NLLLoss\npreds vs labels"]
    Q --> R["loss.backward\nclip_grad_norm 1.0"]
    R --> S["AdamW.step\nlr=1e-5"]
    S -->|next batch| O

    S --> T{"epoch done?\nval_loss < best?"}
    T -->|Yes| U[("torch.save\nmodel_weights.pt")]
    T -->|No| O
```

---

## 3. Chi Tiết Kiến Trúc BERT_Arch

```mermaid
flowchart TD
    IN["Input\nToken IDs  + Attention Mask\n(batch × 256)"]

    IN --> BERT["BERT Encoder\nbert-base-uncased\n12 Transformer layers\n110M params — FROZEN ❄️"]
    BERT --> CLS["pooler_output\n[CLS] token vector\n(batch × 768)"]

    CLS --> FC1["Linear  768 → 512"]
    FC1 --> RELU["ReLU\nmax(0, x)"]
    RELU --> DROP["Dropout  p=0.1\nOnly active during training"]
    DROP --> FC2["Linear  512 → 2"]
    FC2 --> SOFT["LogSoftmax  dim=1"]

    SOFT --> OUT0["log P(True)  — class 0"]
    SOFT --> OUT1["log P(Fake)  — class 1"]

    OUT0 --> ARGMAX["argmax → predicted class"]
    OUT1 --> ARGMAX
    ARGMAX --> LABEL["Label\n0 = True News\n1 = Fake News"]
    ARGMAX --> CONF["Confidence\ntorch.exp → softmax → max"]
```

---

## 4. Chi Tiết Luồng Inference Production

```mermaid
flowchart TD
    U["User\nNhập tiêu đề tin tức"] --> R["React\nHome.jsx\nChọn model v1 / v2"]

    R --> H["usePrediction.js\nanalyze(text, modelVersion)"]
    H --> API["api.js\naxios.post /api/v1/predict\n{text, model_version}"]

    API -->|"HTTP POST :8000"| FW["FastAPI\nroutes.py\npredict()"]

    FW --> AUTH["Validate\nPredictRequest\npydantic schema"]
    AUTH --> INF["InferenceService\n.predict(text, version)"]

    INF -->|"version = v1"| P1["FakeNewsPredictor v1\nmodel_weights.pt"]
    INF -->|"version = v2"| P2["FakeNewsPredictor v2\nmodel_weights_v2.pt"]

    P1 --> TP["TextProcessor\nencode_single(text)"]
    P2 --> TP

    TP --> TOK["BertTokenizerFast\nmax_length=15\npadding=max_length"]
    TOK --> TEN["Tensors\ninput_ids + attention_mask"]

    TEN --> MODEL["BERTClassifier\nforward pass"]
    MODEL --> PROB["torch.exp(logits)\nconvert log-probs → probs"]
    PROB --> MAX["torch.max\n→ confidence + class_idx"]
    MAX --> RES["Result dict\n{prediction, confidence}"]

    RES --> DB["PostgreSQL\ncreate_prediction()\nTable: predictions"]
    RES --> RESP["PredictResponse\n{prediction_id, prediction,\nconfidence, model_version}"]

    RESP -->|"JSON response"| FE["React\nResultCard\nConfidenceChart"]
    FE --> FB["User Feedback\nsubmitFeedback()\nTable: feedback"]
```

---

## 5. Luồng Dữ Liệu Database

```mermaid
flowchart LR
    subgraph CSV_TABLES["📋 Read-Only CSV Tables (pre-imported)"]
        T1[("a1_true\n~21k rows\ntitle · text · subject · date")]
        T2[("a2_fake\n~23k rows\ntitle · text · subject · date")]
    end

    subgraph APP_TABLES["✏️ App Tables (created at startup)"]
        T3[("predictions\nid UUID\ninput_text\npredicted_label\nconfidence_score\nmodel_version\nuser_ip\ncreated_at")]
        T4[("feedback\nid UUID\nprediction_id FK\nuser_correction\ncomments\ncreated_at")]
    end

    API1["GET /data/true-news\npage · size · search"] --> T1
    API2["GET /data/fake-news\npage · size · search"] --> T2

    API3["POST /predict"] --> T3
    API4["POST /feedback"] --> T4
    T3 -->|"prediction_id FK"| T4

    API5["GET /stats"] --> T3
    API6["GET /predictions"] --> T3
```

---

## 6. Tóm Tắt End-to-End

```mermaid
flowchart LR
    RAW["📄 Raw CSV\na1_True + a2_Fake"]
    NB["📓 Notebook\nPreprocess + Fine-tune BERT"]
    WT["⚖️ Weights\n.pt files\n(v1 + v2)"]
    ML["🧠 ML Module\nml/inference\nml/models\nml/utils"]
    BE["🚀 FastAPI Backend\n:8000\nlifespan loads models"]
    DB["🗄️ PostgreSQL\npredictions\nfeedback"]
    FE["🖥️ React Frontend\n:5173\nVite proxy /api → :8000"]
    USER["👤 User"]

    RAW -->|"train"| NB
    NB -->|"save"| WT
    WT -->|"load at startup"| ML 
    ML -->|"imported by"| BE
    BE <-->|"async SQLAlchemy"| DB
    BE <-->|"REST API JSON"| FE
    FE <-->|"browser"| USER
```
