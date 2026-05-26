Full-Stack AI Application Architecture Plan
This document outlines the strategy for refactoring your Jupyter Notebook-based Fake News Detection project into a scalable, full-stack, production-ready AI application.

1. Recommended Folder Structure
For a project of this scale, a monorepo approach is recommended. This keeps all related code in one repository while clearly separating concerns.

text
fake-news-detector/
│
├── backend/                  # FastAPI Application
│   ├── app/
│   │   ├── api/              # API Routers (endpoints like /predict)
│   │   ├── core/             # Config, security, events (startup/shutdown)
│   │   ├── db/               # Database setup, SQLAlchemy models, CRUD operations
│   │   ├── schemas/          # Pydantic models (Input/Output validation)
│   │   ├── services/         # Business logic (e.g., InferenceService calling ML)
│   │   └── main.py           # FastAPI application entry point
│   ├── tests/                # Backend unit tests
│   ├── requirements.txt      # Backend dependencies
│   └── Dockerfile            # Backend Docker instructions
│
├── frontend/                 # React + Vite Application
│   ├── public/               # Static assets
│   ├── src/
│   │   ├── assets/           # Images, fonts
│   │   ├── components/       # Reusable UI components (Buttons, Cards, Charts)
│   │   ├── pages/            # Main pages (Home, Dashboard)
│   │   ├── services/         # API client (Axios calls to backend)
│   │   ├── hooks/            # Custom React hooks
│   │   ├── styles/           # Global CSS, Theme config
│   │   ├── App.jsx           # Root component
│   │   └── main.jsx          # Entry point
│   ├── package.json          # Frontend dependencies
│   └── Dockerfile            # Frontend Docker instructions
│
├── ml/                       # Machine Learning Module
│   ├── data/                 # Raw/processed data (ignored in git)
│   ├── models/               # PyTorch model definitions (.py classes)
│   ├── weights/              # Saved .pt weights (like c1_fakenews_weights.pt)
│   ├── training/             # Scripts extracted from Notebooks (train.py, eval.py)
│   ├── inference/            # Clean inference classes (used by backend)
│   ├── utils/                # Text preprocessing, tokenization logic
│   └── requirements.txt      # ML-specific dependencies
│
├── docker-compose.yml        # Orchestrates Frontend, Backend, and Database
├── .env.example              # Template for environment variables
└── README.md                 # Project documentation
2. Responsibility of Each Folder/File
backend/: Handles all HTTP requests, interacts with the database, and serves as a bridge between the user interface and the ML model.
frontend/: The visual interface. Responsible solely for displaying data to the user, collecting input, and sending it to the backend. It contains no complex business logic.
ml/: The dedicated home for data science work. It is completely isolated from web concerns. It contains the code to train, evaluate, and package the model for inference.
backend/app/services/: The glue layer. Specifically, an InferenceService here will import your ML classes from the ml/ folder, load the .pt weights on startup, and provide a clean predict(text) method for the FastAPI routes.
3. Refactoring Strategy from Notebook to Production
Jupyter Notebooks mix data exploration, training, and testing. To refactor:

Extract Model Architecture (ml/models/bert_classifier.py): Move your PyTorch nn.Module class for the BERT classifier into a dedicated Python file.
Extract Data Preprocessing (ml/utils/text_processor.py): Move all cleaning (removing stop words, punctuation, lowercase) and tokenization logic here.
Create Training Script (ml/training/train.py): Extract the dataset loading (pandas reading the CSVs), PyTorch Dataset/DataLoader creation, and the training loop into a standalone script. This script should save the model weights to ml/weights/ upon completion.
Create Inference Wrapper (ml/inference/predictor.py): Build a clean Python class (e.g., FakeNewsPredictor). Its __init__ should load the weights and tokenizer. It should have a predict(text: str) -> dict method.
Clean up Notebooks: Keep b1_BERT_Walkthrough.ipynb and b2_FakeNewDetection.ipynb strictly for exploration, data visualization, and experiment tracking, not as part of the application runtime.
4. Backend API Design (FastAPI)
FastAPI is ideal due to its speed, async support, and automatic Swagger documentation.

Endpoints:
POST /api/v1/predict: Accepts a JSON payload {"text": "..."}, returns {"prediction": "Fake", "confidence": 0.95}.
POST /api/v1/feedback: Allows users to report if a prediction was incorrect (useful for future retraining).
GET /api/v1/stats: Returns aggregated data for the frontend Chart.js components (e.g., total predictions made, fake vs. true ratio).
Lifespan Events: Use FastAPI's lifespan feature to load the heavy PyTorch model into memory once when the server starts, rather than on every request.
5. Model Inference Service Structure
python
# backend/app/services/inference_service.py
import torch
from transformers import BertTokenizer
from ml.models.bert_classifier import BERTClassifier # Your extracted model
class InferenceService:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.model = BERTClassifier()
        # Load your existing weights (e.g., c1_fakenews_weights.pt)
        self.model.load_state_dict(torch.load("ml/weights/model_weights.pt", map_location=self.device))
        self.model.to(self.device)
        self.model.eval() # CRITICAL: Set to evaluation mode
    def predict(self, text: str) -> dict:
        # 1. Preprocess text
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # 2. Forward pass (no gradients needed)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
        # 3. Post-process to readable output
        confidence, predicted_class = torch.max(probabilities, dim=1)
        label = "True" if predicted_class.item() == 1 else "Fake"
        
        return {
            "prediction": label,
            "confidence": round(confidence.item(), 4)
        }
6. Database Design Suggestion (PostgreSQL)
A relational database will track usage, enable analytics, and store user feedback.

Tables:

predictions:
id (UUID, Primary Key)
input_text (Text)
predicted_label (String: "Fake" or "True")
confidence_score (Float)
created_at (Timestamp)
user_ip (String, optional for rate limiting)
feedback:
id (UUID, Primary Key)
prediction_id (UUID, Foreign Key)
user_correction (String: "Fake" or "True")
comments (Text, optional)
7. Frontend to Backend Communication
Vite Proxy: During development, configure Vite (vite.config.js) to proxy /api requests to http://localhost:8000 to avoid CORS issues.
Axios Client: Create a centralized API client in React to handle requests.
javascript
// frontend/src/services/api.js
import axios from 'axios';
const api = axios.create({
    baseURL: import.meta.env.VITE_API_URL || '/api/v1',
});
export const predictNews = async (text) => {
    const response = await api.post('/predict', { text });
    return response.data;
};
State Management: Use React Hooks (useState, useMutation from React Query if complex) to manage loading states (showing a spinner while the model predicts) and displaying the result or errors.
8. Best Practices for AI Application Development
Decouple Training and Serving: Never put training code inside your FastAPI app. They should have separate environments if possible, as training requires different dependencies than serving.
Model Versioning: Don't overwrite weights.pt. Use naming like model_v1.0.pt. Store the version in your database alongside predictions to know which model made which prediction.
CPU vs GPU: While training requires a GPU, inference can often run fine on a CPU for text classification if traffic isn't massive. Ensure your inference code uses map_location='cpu' when loading weights if deploying to a standard web server.
Stateless API: Ensure the FastAPI backend remains stateless. The model should be loaded in memory, but no user data should be stored in memory across requests—save it to PostgreSQL immediately.
Logging: Use robust logging (e.g., Python's logging module or Loguru) in FastAPI to monitor model latency (how long a prediction takes) and catch tokenization errors.
9. Example Workflow (User Input to Output)
User Action: The user pastes a news article into a Textarea on the React frontend and clicks "Analyze".
Frontend Request: React sets isLoading = true (showing a modern loading animation) and sends a POST request via Axios containing the text payload to the FastAPI backend.
Backend Validation: FastAPI (via Pydantic) validates that the request contains a valid, non-empty string.
Inference: FastAPI routes the text to the InferenceService. The service tokenizes the text, passes it through the loaded BERT PyTorch model, and extracts the label ("Fake") and confidence score (e.g., 98.5%).
Database Storage: FastAPI asynchronously saves the original text, the prediction, and the timestamp to PostgreSQL.
Backend Response: FastAPI returns the JSON response {"prediction": "Fake", "confidence": 0.985}.
Frontend Render: React receives the response, sets isLoading = false, and updates the UI. A Chart.js donut chart animates to show the 98.5% confidence level, and the text is styled with a red warning theme if Fake, or green if True.
