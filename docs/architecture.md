# Churn Prediction Project — Architecture

## 1. 개요

본 프로젝트는 통신사 고객 이탈(Telco Customer Churn) 예측을 위한 풀스택 머신러닝 애플리케이션입니다.
백엔드(Python / FastAPI)에서 ML·DL 모델을 학습·서빙하고, 프론트엔드(React + TypeScript)에서 실시간 예측, 모델 비교, EDA 결과를 시각적으로 확인할 수 있습니다.

- **목적**: 고객 정보를 입력하면 이탈 확률(probability)과 결정 라벨(label)을 반환하는 추론 서비스 제공
- **모델 종류**: 7종 ML 모델(LR, DT, RF, GB, SVM, KNN, LightGBM) + DL(TensorFlow/Keras MLP)
- **모델 선택 전략**: 교차검증 + OOF(Out-Of-Fold) 기반 임계값 튜닝 → F1-Score 기준 최고 성능 모델 자동 선정 후 직렬화

---

## 2. 프로젝트 디렉터리 구조

```
churn_prediction_project/
├── backend/
│   ├── main.py                  # 학습 파이프라인 진입점 (CLI)
│   ├── config.py                # 전역 설정 (모델/학습/경로)
│   ├── requirements.txt
│   ├── api/                     # FastAPI 서빙 레이어
│   │   ├── main.py              # 앱 팩토리 + CORS + lifespan
│   │   ├── schemas.py           # Pydantic 요청/응답 모델
│   │   ├── inference.py         # 모델/전처리기 로딩 및 예측
│   │   └── routers/
│   │       ├── predict.py       # POST /api/predict
│   │       ├── models.py        # GET  /api/models, /api/models/best
│   │       └── eda.py           # GET  /api/eda/summary, /api/eda/image/{name}
│   ├── src/                     # ML/DL 코어 모듈
│   │   ├── data_preprocessing.py
│   │   ├── ml_models.py
│   │   ├── dl_models.py
│   │   ├── eda.py
│   │   └── evaluation.py
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── frontend/                    # React + Vite + TypeScript SPA
│   ├── src/
│   │   ├── main.tsx             # QueryClient + Router 부트스트랩
│   │   ├── App.tsx              # 라우팅 + 레이아웃
│   │   ├── api/client.ts        # API 클라이언트 + 타입
│   │   ├── pages/               # Predict / Models / Eda
│   │   ├── components/ui/       # Shadcn UI 컴포넌트
│   │   └── lib/utils.ts
│   ├── vite.config.ts           # /api → :8000 프록시
│   └── package.json
├── outputs/                     # 학습 산출물 (모델, 전처리기, PNG)
└── docs/                        # 본 문서
```

---

## 3. 시스템 아키텍처

### 3.1 레이어드 구조

```
┌────────────────────────────────────────────────────────────┐
│                     Presentation Layer                      │
│   React SPA (Vite, React Query, React Hook Form, Zod)       │
│   ─ Predict 페이지 / Models 페이지 / EDA 페이지              │
└────────────────────────────┬───────────────────────────────┘
                             │ HTTP (JSON) — Vite Dev Proxy
┌────────────────────────────▼───────────────────────────────┐
│                       API Layer                             │
│         FastAPI + Pydantic + CORS Middleware                │
│  routers/predict, routers/models, routers/eda               │
└────────────────────────────┬───────────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────┐
│                    Inference Layer                          │
│  inference.py — load_artifacts(), predict_one()             │
│  ⇢ best_model.pkl + preprocessor.pkl 메모리 상주             │
└────────────────────────────┬───────────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────┐
│                  Domain / Core Layer                        │
│  src/data_preprocessing.py  src/ml_models.py                │
│  src/dl_models.py           src/eda.py                      │
│  src/evaluation.py                                          │
└────────────────────────────┬───────────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────┐
│                Persistence / Artifacts                      │
│  outputs/best_model.pkl  outputs/preprocessor.pkl           │
│  outputs/churn_dl_model.keras  outputs/model_results.csv    │
│  outputs/*.png (EDA / 비교 / ROC / Confusion Matrix)         │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 두 가지 런타임 흐름

본 시스템은 명확하게 분리된 두 개의 실행 경로를 가집니다.

| 구분 | 진입점 | 역할 | 산출물 |
|------|--------|------|--------|
| **학습 파이프라인** | `backend/main.py` (CLI) | 데이터 로드 → 전처리 → EDA → ML/DL 학습 → 평가 → 직렬화 | `outputs/*.pkl`, `*.keras`, `*.png`, `model_results.csv` |
| **서빙 파이프라인** | `backend/api/main.py` (FastAPI) | 산출물 로드 → REST 엔드포인트로 추론 결과 제공 | HTTP JSON 응답 |

---

## 4. 백엔드 상세

### 4.1 기술 스택

| 영역 | 라이브러리 | 비고 |
|------|-----------|------|
| 웹 프레임워크 | FastAPI 0.110+, Uvicorn 0.27+ | `lifespan` 로 모델 사전 로딩 |
| 검증 | Pydantic 2.6+ | `CustomerInput`, `PredictResponse` |
| ML | scikit-learn 1.3, LightGBM 4.0 | 7개 모델 + RandomizedSearchCV |
| DL | TensorFlow 2.10–2.15 (Keras 2 API) | MLP + BatchNorm + Dropout |
| 데이터 | pandas 2.0+, numpy 1.23+ | |
| 직렬화 | joblib 1.3 | `.pkl` 형식 |

### 4.2 주요 모듈

#### `config.py`
`DATA_CONFIG`, `DL_MODEL_CONFIG`, `ML_MODELS_CONFIG`, `TRAINING_CONFIG`, `EARLY_STOPPING_CONFIG`, `LR_REDUCTION_CONFIG`, `OUTPUT_PATHS` 등 전역 상수 일괄 관리.

#### `src/data_preprocessing.py`
- `DataLoader`: CSV 다중 인코딩 시도(`utf-8`, `latin1`, …), 실패 시 합성 데이터 생성
- `DataPreprocessor` (sklearn-style fit/transform):
  - `prepare_raw()` – customerID 제거, 타입 보정, 타깃 정수화
  - `_engineer_features()` – `num_services`, `avg_monthly`, `tenure_group`, `is_auto_payment`, `has_internet`
  - `split_data()` – stratified 80/20
  - `fit_transform()` / `transform()` – 결측치 imputation(중앙값/최빈값) + 범주형 인코딩(이진은 LabelEncoder, 다중은 one-hot)
  - `scale_features()` – StandardScaler
  - `transform_inference()` – 추론 시 raw row → 스케일링된 array 까지 end-to-end 변환
  - **데이터 누수 방지**: 분할 → fit → transform 순서를 강제

#### `src/ml_models.py`
- `MLModelTrainer` – 7개 모델 일괄 학습/평가
  - `_initialize_models()` – `class_weight='balanced'` 기본 적용
  - `_tune_lightgbm()` – RandomizedSearchCV(`n_iter=20`, F1 scoring)
  - `_compute_oof_threshold()` – cross_val_predict 로 OOF 확률 → precision-recall 곡선 → F1 최대 임계값
  - `_kfold_metrics()` – K-fold CV F1 mean/std, AUC mean
  - `get_best_model(metric='f1')` – F1 기준 최고 모델 반환

#### `src/dl_models.py`
- `DeepLearningModelBuilder` – Sequential MLP 빌더
  - 레이어: `Dense(128) → BN → Dropout(0.3) → Dense(64) → BN → Dropout(0.3) → Dense(32) → BN → Dropout(0.2) → Dense(16) → Dropout(0.2) → Dense(1, sigmoid)`
  - 옵티마이저: Adam, 손실: binary_crossentropy
- `DeepLearningTrainer` – 학습 오케스트레이션
  - `compute_class_weight('balanced')` 로 불균형 보정
  - `EarlyStopping(patience=15)`, `ReduceLROnPlateau(patience=7)` 콜백
  - `save_model()` – `.keras` 포맷 저장

#### `src/eda.py`
- `ExploratoryAnalyzer` – 기초 통계, 타깃 분포, 상관관계 + 2×2 시각화 (Churn 분포 / Tenure / MonthlyCharges / Contract)

#### `src/evaluation.py`
- `ModelEvaluator` – ML/DL 결과 통합 비교
  - `compare_models()` – F1 내림차순 정렬된 DataFrame
  - `plot_comparison()`, `plot_roc_curves()`, `plot_confusion_matrices()`, `plot_dl_training_history()`
  - `generate_final_report()` – 최종 요약 출력

### 4.3 FastAPI 서빙

#### Lifespan 패턴
앱 시작 시 `load_artifacts()` 가 `best_model.pkl` 와 `preprocessor.pkl` 을 메모리에 상주시켜, 첫 요청부터 Cold-start 없이 응답합니다.

#### 엔드포인트

| Method | Path | 설명 | 응답 모델 |
|--------|------|------|-----------|
| GET  | `/api/health` | 헬스체크 | `{status: "ok"}` |
| POST | `/api/predict` | 단건 예측 | `PredictResponse` |
| GET  | `/api/models` | 전체 모델 비교 표 | `List[ModelMetric]` |
| GET  | `/api/models/best` | 현재 서빙 중인 모델 정보 | `{name, threshold, metrics}` |
| GET  | `/api/eda/summary` | 데이터셋 요약(행/열 수, churn rate) | `EdaSummary` |
| GET  | `/api/eda/image/{name}` | EDA/평가 PNG 응답 | `FileResponse` |

#### CORS
`http://localhost:5173` (Vite 개발 서버) 를 기본 허용.

---

## 5. 프론트엔드 상세

### 5.1 기술 스택

| 영역 | 라이브러리 |
|------|-----------|
| 프레임워크 | React 18.3 + TypeScript |
| 빌드 | Vite 5.4 |
| 라우팅 | React Router 6.30 |
| 서버 상태 | TanStack React Query 5 |
| 폼 | React Hook Form 7.74 + Zod |
| UI | Shadcn UI (Tailwind 3.4 기반) |
| 차트 | Recharts 3.8 |
| 아이콘 | Lucide React |

### 5.2 라우팅

| Path | 컴포넌트 | 책임 |
|------|----------|------|
| `/` | `<Navigate to="/predict">` | 기본 리다이렉트 |
| `/predict` | `Predict` | 18개 필드 입력 폼 + 실시간 예측 결과 카드 |
| `/models` | `Models` | Best 모델 카드, F1 차트, 비교 표, ROC/Confusion 이미지 |
| `/eda` | `Eda` | 데이터셋 요약 카드, EDA/평가 시각화 이미지 |

### 5.3 API 클라이언트
`frontend/src/api/client.ts` 에서 `fetch` 래퍼로 모든 백엔드 호출을 표준화하고, 백엔드 Pydantic 스키마와 동일한 TypeScript 타입을 노출합니다. Vite 개발 모드에서는 `/api` 가 `http://localhost:8000` 으로 프록시됩니다.

### 5.4 상태 관리 전략
- **서버 상태**: React Query — `useQuery(['models'])`, `useQuery(['best-model'])`, `useQuery(['eda-summary'])`, `useMutation` for predict
- **폼 상태**: React Hook Form + Zod — 클라이언트 측에서 즉시 enum/숫자 범위 검증
- **전역 클라이언트 상태**: 없음 (단순 URL 라우팅 + React Query 캐시로 충분)

---

## 6. 데이터 흐름

### 6.1 학습 파이프라인 (offline)

```
CSV ─► DataLoader ─► DataPreprocessor.prepare_raw
                          │
                          ▼
                    split_data (stratified)
                    │              │
                    ▼              ▼
            ExploratoryAnalyzer    fit_transform → scale_features
                                         │
                          ┌──────────────┴──────────────┐
                          ▼                              ▼
                  MLModelTrainer                DeepLearningTrainer
              (7 models + threshold)       (MLP + class_weight + EarlyStopping)
                          │                              │
                          └──────────────┬───────────────┘
                                         ▼
                                 ModelEvaluator
                          (compare → plot → report)
                                         │
                                         ▼
                  Artifacts: best_model.pkl, preprocessor.pkl,
                  churn_dl_model.keras, model_results.csv, *.png
```

### 6.2 추론 파이프라인 (online)

```
Browser Form ─► React Hook Form (Zod) ─► useMutation(api.predict)
                                                  │
                                                  ▼
                                       POST /api/predict
                                                  │
                                                  ▼
                                       routers.predict.predict()
                                                  │
                                                  ▼
                                       inference.predict_one()
                                                  │
                          ┌───────────────────────┼───────────────────────┐
                          ▼                       ▼                       ▼
                preprocessor.transform_   model.predict_proba(X)   threshold 비교
                inference(raw_df)                                        │
                                                                         ▼
                                                              PredictResponse
                                                              (probability, label,
                                                               threshold, model)
                                                                         │
                                                                         ▼
                                                                ResultCard 렌더
```

---

## 7. 산출물(Artifact) 명세

| 파일 | 형식 | 생성 주체 | 소비 주체 |
|------|------|-----------|-----------|
| `best_model.pkl` | joblib pickle | `backend/main.py` | `api/inference.py` |
| `preprocessor.pkl` | joblib pickle | `backend/main.py` | `api/inference.py` |
| `churn_dl_model.keras` | Keras 저장 포맷 | `DeepLearningTrainer.save_model()` | (분석/디버그용) |
| `model_results.csv` | CSV | `ModelEvaluator.compare_models()` | `routers/models.py` |
| `churn_eda.png`, `model_comparison.png`, `roc_curves.png`, `confusion_matrices.png`, `dl_training_history.png` | PNG | 각 `plot_*` 함수 | `routers/eda.py` (`FileResponse`) |

`best_model.pkl` 의 직렬화 구조:
```python
{
    "name": "LightGBM",
    "model": <fitted sklearn estimator>,
    "threshold": 0.42,
    "metrics": {"f1": 0.63, "auc": 0.85, "pr_auc": 0.65, ...}
}
```

---

## 8. 주요 설계 결정

1. **데이터 누수 방지**: `train_test_split` 을 fit 보다 먼저 수행. `transform_inference` 는 학습 시 저장된 통계(중앙값/최빈값/스케일러 평균·분산)를 그대로 사용.
2. **클래스 불균형 대응**:
   - ML — `class_weight='balanced'`
   - DL — `sklearn.utils.class_weight.compute_class_weight('balanced')` 를 `model.fit(class_weight=...)` 로 전달
3. **임계값 튜닝**: 단순 `0.5` 가 아닌 OOF 확률 기반 precision-recall 곡선에서 F1 최대점을 임계값으로 선택 → 운영 시에도 일관되게 적용.
4. **모델 사전 로딩 (FastAPI lifespan)**: 첫 요청 지연 제거.
5. **프론트/백 타입 동기화**: 백엔드 Pydantic `CustomerInput` 과 프론트 `CustomerInput` (Zod + TS) 이 1:1 대응되어 양쪽에서 동일하게 검증.
6. **Vite 프록시**: 개발 환경에서 CORS 우회 — `vite.config.ts` 의 `server.proxy` 가 `/api` 요청을 `:8000` 으로 포워딩.
7. **Sample Data Fallback**: CSV 가 없을 경우 `DataLoader.create_sample_data()` 가 합성 데이터를 생성하여 파이프라인이 항상 실행 가능.

---

## 9. 실행 방법 (요약)

### 학습
```bash
cd backend
python main.py --data WA_Fn-UseC_-Telco-Customer-Churn.csv --epochs 100
# 산출물은 ../outputs/ 에 생성
```

### API 서버
```bash
cd backend
uvicorn api.main:app --reload --port 8000
```

### 프론트엔드
```bash
cd frontend
npm install
npm run dev   # http://localhost:5173
```

---

## 10. 확장 포인트

- **모델 추가**: `MLModelTrainer._initialize_models()` 에 estimator 등록 → 자동으로 평가/비교/직렬화에 포함
- **신규 피처**: `DataPreprocessor._engineer_features()` 에 컬럼 추가 + Pydantic `CustomerInput` 동기화 + Zod 스키마 갱신
- **신규 엔드포인트**: `api/routers/` 에 라우터 파일 추가 후 `api/main.py` 에서 `include_router`
- **모델 모니터링**: `inference.predict_one()` 에 로깅/메트릭 미들웨어 삽입 가능
