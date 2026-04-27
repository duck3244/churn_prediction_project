# Customer Churn Prediction

머신러닝 + 딥러닝 + 풀스택 웹 애플리케이션으로 구성된 통신사 고객 이탈(Churn) 예측 시스템입니다.

- **백엔드**: FastAPI 기반 추론 API + scikit-learn / LightGBM / TensorFlow 학습 파이프라인
- **프론트엔드**: React 18 + TypeScript + Vite SPA — 실시간 예측, 모델 비교, EDA 시각화
- **모델**: 7종 ML(LR, DT, RF, GB, SVM, KNN, LightGBM) + DL(MLP) 자동 비교 후 F1 기준 최적 모델 자동 서빙

> 데이터셋: [Telco Customer Churn (Kaggle)](https://www.kaggle.com/code/bhartiprasad17/customer-churn-prediction/input)

---

## 데모

![Churn Prediction Web App Demo](demo.png)

> Predict 페이지 — 19개 고객 특성을 입력하면 우측 카드에서 이탈 확률(Probability), 결정(Decision), 적용된 임계값(Threshold), 서빙 모델(Model)을 즉시 확인할 수 있습니다.

---

## 목차

1. [프로젝트 구조](#프로젝트-구조)
2. [빠른 시작](#빠른-시작)
3. [학습 파이프라인](#학습-파이프라인-backend)
4. [API 서버](#api-서버-fastapi)
5. [프론트엔드](#프론트엔드-react--vite)
6. [모델 상세](#모델-상세)
7. [설정 커스터마이징](#설정-커스터마이징)
8. [산출물(Artifacts)](#산출물-artifacts)
9. [트러블슈팅](#트러블슈팅)
10. [문서](#문서)

---

## 프로젝트 구조

```
churn_prediction_project/
├── backend/
│   ├── main.py                       # 학습 파이프라인 CLI 진입점
│   ├── config.py                     # 전역 설정 (모델/학습/경로)
│   ├── requirements.txt
│   ├── api/                          # FastAPI 서빙 레이어
│   │   ├── main.py                   # 앱 팩토리 + CORS + lifespan
│   │   ├── schemas.py                # Pydantic 요청/응답 모델
│   │   ├── inference.py              # 모델/전처리기 로딩 및 단건 예측
│   │   └── routers/
│   │       ├── predict.py            # POST /api/predict
│   │       ├── models.py             # GET  /api/models, /api/models/best
│   │       └── eda.py                # GET  /api/eda/summary, /api/eda/image/:name
│   ├── src/                          # ML/DL 코어 모듈
│   │   ├── data_preprocessing.py     # DataLoader, DataPreprocessor
│   │   ├── ml_models.py              # MLModelTrainer (7 models)
│   │   ├── dl_models.py              # DeepLearningTrainer
│   │   ├── eda.py                    # ExploratoryAnalyzer
│   │   └── evaluation.py             # ModelEvaluator
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── frontend/                         # React + Vite + TypeScript SPA
│   ├── src/
│   │   ├── main.tsx                  # QueryClient + Router 부트스트랩
│   │   ├── App.tsx                   # 라우팅/레이아웃
│   │   ├── api/client.ts             # API 클라이언트 + 타입
│   │   ├── pages/                    # Predict / Models / Eda
│   │   ├── components/ui/            # Shadcn UI
│   │   └── lib/utils.ts
│   ├── vite.config.ts                # /api → :8000 프록시
│   └── package.json
├── outputs/                          # 학습 산출물 (모델, 전처리기, PNG)
├── docs/
│   ├── architecture.md               # 시스템 아키텍처 문서
│   └── uml.md                        # UML 다이어그램 (Mermaid)
└── README.md
```

---

## 빠른 시작

### 사전 요구사항

| 도구 | 권장 버전 |
|------|-----------|
| Python | 3.10 ~ 3.11 |
| Node.js | 18 LTS 이상 |
| npm / pnpm | 최신 |

### 1) 백엔드 설치

```bash
cd backend
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) 모델 학습 (최초 1회)

```bash
# 실데이터로 학습 (권장)
python main.py --data WA_Fn-UseC_-Telco-Customer-Churn.csv

# 데이터가 없을 때 (합성 데이터로 자동 fallback)
python main.py
```

학습이 완료되면 `outputs/` 에 모델/전처리기/시각화 산출물이 생성됩니다.

### 3) API 서버 기동

```bash
# backend/ 에서
uvicorn api.main:app --reload --port 8000
# → http://localhost:8000/docs (Swagger UI)
```

### 4) 프론트엔드 기동

새 터미널에서:

```bash
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

브라우저에서 `http://localhost:5173` 으로 접속하면 됩니다.

---

## 학습 파이프라인 (Backend)

`backend/main.py` 가 다음 단계를 순차 실행합니다.

```
CSV 로드 → 전처리/피처엔지니어링 → 분할(stratified)
        → EDA 시각화
        → ML 7개 모델 학습 (K-Fold CV + OOF 임계값 튜닝)
        → DL 모델 학습 (EarlyStopping + ReduceLROnPlateau)
        → 모델 평가/비교 (F1, AUC, PR-AUC, ROC, Confusion Matrix)
        → 최적 모델 + 전처리기 직렬화 (joblib)
```

### CLI 옵션

```bash
python main.py --help
```

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--data` | 학습 CSV 경로 | 자동 탐색 (없으면 샘플) |
| `--epochs` | DL 학습 에포크 수 | `config.TRAINING_CONFIG['epochs']` |
| `--batch-size` | DL 배치 크기 | `config.TRAINING_CONFIG['batch_size']` |
| `--no-visualization` | PNG 생성 비활성화 | `False` |

### 모듈 직접 사용

```python
from src.data_preprocessing import prepare_data
from src.eda import perform_eda
from src.ml_models import train_ml_models
from src.dl_models import train_deep_learning_model
from src.evaluation import evaluate_all_models

X_train, X_test, y_train, y_test, preprocessor = prepare_data(
    data_path='WA_Fn-UseC_-Telco-Customer-Churn.csv',
    use_sample=False,
)

ml_trainer = train_ml_models(X_train, y_train, X_test, y_test)
dl_trainer = train_deep_learning_model(X_train, y_train, X_test, y_test)
evaluator, comparison_df = evaluate_all_models(ml_trainer, dl_trainer, y_test)
```

---

## API 서버 (FastAPI)

서버 시작 시 `lifespan` 이 `outputs/best_model.pkl` 과 `outputs/preprocessor.pkl` 을 메모리에 상주시켜 cold-start 없이 응답합니다.

| Method | Path | 설명 | 응답 |
|--------|------|------|------|
| GET | `/api/health` | 헬스체크 | `{"status":"ok"}` |
| POST | `/api/predict` | 단건 이탈 예측 | `PredictResponse` |
| GET | `/api/models` | 전체 모델 비교 | `List[ModelMetric]` |
| GET | `/api/models/best` | 현재 서빙 중인 모델 | `{name, threshold, metrics}` |
| GET | `/api/eda/summary` | 데이터셋 요약 | `EdaSummary` |
| GET | `/api/eda/image/:name` | 시각화 PNG | `image/png` |

### 예측 호출 예시

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 79.85,
    "TotalCharges": 950.5
  }'
```

응답:

```json
{
  "probability": 0.7234,
  "label": 1,
  "threshold": 0.42,
  "model": "LightGBM"
}
```

---

## 프론트엔드 (React + Vite)

| 영역 | 기술 |
|------|------|
| 프레임워크 | React 18.3 + TypeScript |
| 빌드 | Vite 5.4 |
| 라우팅 | React Router 6.30 |
| 서버 상태 | TanStack React Query 5 |
| 폼 / 검증 | React Hook Form 7.74 + Zod |
| UI | Shadcn UI (Tailwind 3.4 기반) |
| 차트 | Recharts |

### 페이지

| 경로 | 컴포넌트 | 기능 |
|------|----------|------|
| `/predict` | `Predict` | 18개 필드 입력 폼 → 실시간 이탈 확률/라벨 표시 |
| `/models` | `Models` | Best 모델 카드, F1 BarChart, 전체 비교 표, ROC/Confusion 이미지 |
| `/eda` | `Eda` | 데이터셋 요약 카드 + EDA/평가 시각화 이미지 |

### Vite 프록시

`vite.config.ts` 에서 `/api` 를 `http://localhost:8000` 으로 프록시하므로 개발 환경에서는 CORS 설정 없이 동작합니다.

### 빌드

```bash
cd frontend
npm run build
# 산출물: frontend/dist/
```

---

## 모델 상세

### 머신러닝 (7종)

| 모델 | 비고 |
|------|------|
| Logistic Regression | `class_weight='balanced'` |
| Decision Tree | `max_depth=10`, balanced |
| Random Forest | 100 estimators, balanced |
| Gradient Boosting | 100 estimators |
| SVM (RBF) | `probability=True`, balanced |
| KNN | k=5 |
| **LightGBM** | RandomizedSearchCV(`n_iter=20`, F1) 으로 자동 튜닝 |

각 모델에 대해:

1. **K-Fold CV 메트릭** 계산 (F1 mean/std, AUC mean)
2. **OOF 임계값 튜닝** — `cross_val_predict` 로 OOF 확률을 얻고, precision-recall 곡선에서 F1 최대점을 임계값으로 채택 (단순 0.5 사용 X)
3. 전체 train 셋으로 재학습 후 test 셋 평가

### 딥러닝 (TensorFlow 2.x / Keras)

```
Input (n features)
  → Dense(128) + BatchNorm + Dropout(0.3)
  → Dense(64)  + BatchNorm + Dropout(0.3)
  → Dense(32)  + BatchNorm + Dropout(0.2)
  → Dense(16)  + Dropout(0.2)
  → Dense(1, sigmoid)

Optimizer:  Adam (lr=0.001)
Loss:       binary_crossentropy
Callbacks:  EarlyStopping(patience=15, monitor='val_loss')
            ReduceLROnPlateau(patience=7)
ClassWeight: compute_class_weight('balanced')
```

### 전처리/피처엔지니어링

`DataPreprocessor` 가 다음을 자동 수행합니다.

- `customerID` 제거, `Churn` 정수화, `TotalCharges`/`tenure`/`MonthlyCharges` 타입 보정
- 결측치 imputation: 수치형 중앙값, 범주형 최빈값
- 인코딩: 이진 → LabelEncoder, 다중 → one-hot
- 스케일링: StandardScaler
- **신규 피처**: `num_services`, `avg_monthly`, `tenure_group`, `is_auto_payment`, `has_internet`
- **데이터 누수 방지**: train/test 분할 → fit → transform 순서 강제

---

## 설정 커스터마이징

`backend/config.py` 의 상수를 수정하여 동작을 조정할 수 있습니다.

```python
# 딥러닝 모델 구조 변경
DL_MODEL_CONFIG = {
    'layers': [256, 128, 64, 32],
    'dropout_rates': [0.4, 0.3, 0.3, 0.2],
    'learning_rate': 0.0005,
}

# 학습 설정 변경
TRAINING_CONFIG = {
    'epochs': 200,
    'batch_size': 64,
}

# EarlyStopping 인내심 조정
EARLY_STOPPING_CONFIG = {
    'monitor': 'val_loss',
    'patience': 20,
    'restore_best_weights': True,
}
```

---

## 산출물 (Artifacts)

학습 후 `outputs/` 에 생성되는 파일들입니다.

| 파일 | 형식 | 용도 |
|------|------|------|
| `best_model.pkl` | joblib pickle | API 서빙용 최적 모델 (이름, 모델, 임계값, 메트릭 dict) |
| `preprocessor.pkl` | joblib pickle | 추론 시 동일한 전처리 적용 (스케일러/인코더/통계 포함) |
| `churn_dl_model.keras` | Keras 저장 포맷 | 학습된 딥러닝 모델 |
| `model_results.csv` | CSV | 전체 모델 메트릭 비교 표 |
| `churn_eda.png` | PNG | EDA 4-패널 시각화 |
| `model_comparison.png` | PNG | 모델 성능 비교 차트 |
| `roc_curves.png` | PNG | 모든 모델 ROC 곡선 |
| `confusion_matrices.png` | PNG | 모델별 혼동 행렬 |
| `dl_training_history.png` | PNG | 딥러닝 학습 과정 (Loss/Accuracy/Precision/AUC) |

---

## 트러블슈팅

### TensorFlow 설치
```bash
pip install "tensorflow>=2.10,<2.16"
```
GPU 가속이 필요하면 호환되는 CUDA/cuDNN 을 설치하거나, `config.py` 의 GPU 비활성 설정을 그대로 두고 CPU 로 실행하세요 (기본값).

### 메모리 부족
```bash
python main.py --batch-size 16
```

### 학습 시간 단축
```bash
python main.py --epochs 30
```

### `best_model.pkl` 이 없습니다 오류
API 서버는 학습 산출물을 필요로 합니다. 먼저 학습을 1회 실행하세요.
```bash
cd backend && python main.py
```

### CORS / 프록시 이슈
프론트엔드 개발 모드는 `vite.config.ts` 의 프록시로 `/api` 호출을 백엔드로 전달합니다. 프록시 우회가 필요하면 `frontend/.env` 에 `VITE_API_BASE_URL=http://localhost:8000/api` 를 설정할 수 있습니다.

---

## 문서

| 문서 | 설명 |
|------|------|
| [`docs/architecture.md`](docs/architecture.md) | 레이어드 아키텍처, 모듈 책임, 데이터 흐름, 설계 결정 |
| [`docs/uml.md`](docs/uml.md) | Mermaid 기반 UML (유스케이스/컴포넌트/클래스/시퀀스/상태/활동) |

---

## 라이선스

본 저장소의 라이선스는 [`LICENSE`](LICENSE) 파일을 따릅니다.
