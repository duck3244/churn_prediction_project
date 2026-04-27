# Churn Prediction Project — UML Diagrams

> 본 문서의 모든 다이어그램은 [Mermaid](https://mermaid.js.org/) 문법으로 작성되어 있습니다.
> GitHub, GitLab, VS Code(+Markdown Preview Mermaid Support), JetBrains IDE 에서 렌더링됩니다.

---

## 목차

1. [유스케이스 다이어그램](#1-유스케이스-다이어그램-use-case-diagram)
2. [컴포넌트 다이어그램](#2-컴포넌트-다이어그램-component-diagram)
3. [클래스 다이어그램 — 백엔드 코어](#3-클래스-다이어그램-backend-core)
4. [클래스 다이어그램 — API 레이어](#4-클래스-다이어그램-api-layer)
5. [시퀀스 다이어그램 — 학습 파이프라인](#5-시퀀스-다이어그램-training-pipeline)
6. [시퀀스 다이어그램 — 단건 예측](#6-시퀀스-다이어그램-prediction-flow)
7. [시퀀스 다이어그램 — 모델 비교 조회](#7-시퀀스-다이어그램-model-comparison-query)
8. [상태 다이어그램 — FastAPI 앱 라이프사이클](#8-상태-다이어그램-fastapi-lifecycle)
9. [활동 다이어그램 — 학습/평가 흐름](#9-활동-다이어그램-trainevaluate-activity)

---

## 1. 유스케이스 다이어그램 (Use Case Diagram)

```mermaid
graph LR
    User((Business User))
    Engineer((ML Engineer))

    subgraph "Web Application"
        UC1[고객 정보 입력 후<br/>이탈 확률 예측]
        UC2[모델 성능 비교<br/>조회]
        UC3[현재 서빙 모델<br/>정보 확인]
        UC4[EDA 결과 시각화<br/>조회]
    end

    subgraph "Training Pipeline"
        UC5[데이터 전처리]
        UC6[ML/DL 모델 학습]
        UC7[모델 평가 및<br/>최적 모델 선정]
        UC8[모델/전처리기<br/>직렬화]
    end

    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4

    Engineer --> UC5
    Engineer --> UC6
    Engineer --> UC7
    Engineer --> UC8

    UC6 -.includes.-> UC5
    UC7 -.includes.-> UC6
    UC8 -.includes.-> UC7
```

---

## 2. 컴포넌트 다이어그램 (Component Diagram)

```mermaid
graph TB
    subgraph Frontend["Frontend (React + Vite)"]
        FE_Main[main.tsx<br/>QueryClient + Router]
        FE_App[App.tsx<br/>Routing Layout]
        FE_Predict[pages/Predict.tsx]
        FE_Models[pages/Models.tsx]
        FE_Eda[pages/Eda.tsx]
        FE_Client[api/client.ts]
        FE_UI[components/ui/*]
        FE_Utils[lib/utils.ts]
    end

    subgraph Backend["Backend (FastAPI)"]
        API_Main[api/main.py<br/>App + Lifespan + CORS]
        API_Schemas[api/schemas.py<br/>Pydantic Models]
        API_Inference[api/inference.py<br/>Model State]
        R_Predict[routers/predict.py]
        R_Models[routers/models.py]
        R_Eda[routers/eda.py]
    end

    subgraph Core["Core ML/DL Modules"]
        Core_Pre[src/data_preprocessing.py]
        Core_ML[src/ml_models.py]
        Core_DL[src/dl_models.py]
        Core_EDA[src/eda.py]
        Core_Eval[src/evaluation.py]
    end

    subgraph Pipeline["Training Pipeline"]
        Train_Main[backend/main.py<br/>CLI Entry]
    end

    subgraph Storage["Artifacts (outputs/)"]
        ART_Best[best_model.pkl]
        ART_Pre[preprocessor.pkl]
        ART_DL[churn_dl_model.keras]
        ART_CSV[model_results.csv]
        ART_PNG[*.png]
    end

    FE_Main --> FE_App
    FE_App --> FE_Predict
    FE_App --> FE_Models
    FE_App --> FE_Eda
    FE_Predict --> FE_Client
    FE_Models --> FE_Client
    FE_Eda --> FE_Client
    FE_Predict --> FE_UI
    FE_Models --> FE_UI
    FE_Eda --> FE_UI
    FE_Predict --> FE_Utils
    FE_Models --> FE_Utils
    FE_Eda --> FE_Utils

    FE_Client -.HTTP/JSON.-> API_Main

    API_Main --> R_Predict
    API_Main --> R_Models
    API_Main --> R_Eda
    R_Predict --> API_Inference
    R_Predict --> API_Schemas
    R_Models --> API_Inference
    R_Models --> ART_CSV
    R_Eda --> ART_PNG

    API_Inference --> ART_Best
    API_Inference --> ART_Pre

    Train_Main --> Core_Pre
    Train_Main --> Core_EDA
    Train_Main --> Core_ML
    Train_Main --> Core_DL
    Train_Main --> Core_Eval
    Train_Main --> ART_Best
    Train_Main --> ART_Pre

    Core_DL --> ART_DL
    Core_Eval --> ART_CSV
    Core_Eval --> ART_PNG
    Core_EDA --> ART_PNG
```

---

## 3. 클래스 다이어그램 — Backend Core

```mermaid
classDiagram
    class DataLoader {
        +data: DataFrame
        +load_from_csv(filepath) DataFrame
        +create_sample_data(n_samples) DataFrame
        +get_data_info() void
    }

    class DataPreprocessor {
        -scaler: StandardScaler
        -label_encoders: dict
        -numeric_medians: dict
        -categorical_modes: dict
        -train_columns: list
        -feature_names: list
        +prepare_raw(data, target_column) tuple
        +split_data(X, y) tuple
        +fit_transform(X_train) DataFrame
        +transform(X_test) DataFrame
        +scale_features(X_train, X_test) tuple
        +transform_inference(raw_df) ndarray
        -_engineer_features(df) DataFrame
        -_fit_impute(df) DataFrame
        -_fit_encode(df) DataFrame
        -_convert_numeric_columns(df) DataFrame
    }

    class MLModelTrainer {
        +models: dict
        +results: dict
        +train_all_models(X_train, y_train, X_test, y_test, tune_threshold, cv_splits) void
        +get_best_model(metric) tuple
        +get_results_summary() DataFrame
        -_initialize_models() void
        -_tune_lightgbm(X_train, y_train, n_iter, cv) void
        -_compute_oof_threshold(model, X_train, y_train, cv) float
        -_kfold_metrics(model, X_train, y_train, n_splits) dict
        -_evaluate_model(y_true, y_pred, y_pred_proba) dict
    }

    class DeepLearningModelBuilder {
        +input_dim: int
        +model: Sequential
        +build_model(layers, dropout_rates, activation, output_activation) Sequential
        +compile_model(learning_rate) Sequential
        +get_model() Sequential
    }

    class DeepLearningTrainer {
        +input_dim: int
        +model: Sequential
        +history: History
        +results: dict
        +build_and_compile_model() Sequential
        +train(X_train, y_train, X_test, y_test, epochs, batch_size, validation_split) History
        +save_model(filepath) void
        +get_training_history() dict
        +get_results() dict
        -_evaluate(X_test, y_test) void
    }

    class ExploratoryAnalyzer {
        +data: DataFrame
        +analyze_basic_info() void
        +analyze_target(target_column) void
        +analyze_correlations(target_column) void
        +visualize_all(save_path) void
        +generate_report() void
        -_plot_churn_distribution(ax) void
        -_plot_tenure_analysis(ax) void
        -_plot_charges_analysis(ax) void
        -_plot_contract_analysis(ax) void
    }

    class ModelEvaluator {
        +y_test: ndarray
        +all_results: dict
        +add_ml_results(ml_trainer) void
        +add_dl_results(dl_trainer, model_name) void
        +compare_models() DataFrame
        +plot_comparison(comparison_df, save_path) void
        +plot_roc_curves(save_path) void
        +plot_confusion_matrices(save_path) void
        +plot_dl_training_history(dl_trainer, save_path) void
        +generate_final_report(comparison_df) void
    }

    DeepLearningTrainer --> DeepLearningModelBuilder : uses
    ModelEvaluator --> MLModelTrainer : aggregates results
    ModelEvaluator --> DeepLearningTrainer : aggregates results
    DataPreprocessor ..> DataLoader : consumes data from
```

---

## 4. 클래스 다이어그램 — API Layer

```mermaid
classDiagram
    class FastAPI_App {
        +title: str
        +version: str
        +lifespan: AsyncContextManager
        +include_router(router) void
    }

    class CustomerInput {
        <<Pydantic>>
        +gender: Literal
        +SeniorCitizen: int
        +Partner: YesNo
        +Dependents: YesNo
        +tenure: int
        +PhoneService: YesNo
        +MultipleLines: YesNoNoInternet
        +InternetService: Literal
        +OnlineSecurity: YesNoNoInternet
        +OnlineBackup: YesNoNoInternet
        +DeviceProtection: YesNoNoInternet
        +TechSupport: YesNoNoInternet
        +StreamingTV: YesNoNoInternet
        +StreamingMovies: YesNoNoInternet
        +Contract: Literal
        +PaperlessBilling: YesNo
        +PaymentMethod: Literal
        +MonthlyCharges: float
        +TotalCharges: float
    }

    class PredictResponse {
        <<Pydantic>>
        +probability: float
        +label: int
        +threshold: float
        +model: str
    }

    class ModelMetric {
        <<Pydantic>>
        +Model: str
        +Accuracy: float
        +Precision: float
        +Recall: float
        +F1_Score: float
        +AUC: float
        +PR_AUC: float
        +Threshold: float
        +CV_F1_mean: float
        +CV_F1_std: float
    }

    class EdaSummary {
        <<Pydantic>>
        +n_rows: int
        +n_cols: int
        +churn_rate: float
        +columns: list~str~
    }

    class InferenceState {
        <<module-level>>
        -_state: dict
        +load_artifacts() void
        +is_ready() bool
        +get_artifact() dict
        +predict_one(payload) dict
        +find_dataset_csv() Path
    }

    class PredictRouter {
        +POST /api/predict
        +predict(payload: CustomerInput) PredictResponse
    }

    class ModelsRouter {
        +GET /api/models
        +GET /api/models/best
        +list_models() list~ModelMetric~
        +best_model() dict
    }

    class EdaRouter {
        +GET /api/eda/summary
        +GET /api/eda/image/:name
        +eda_summary() EdaSummary
        +eda_image(name) FileResponse
    }

    FastAPI_App --> PredictRouter : include_router
    FastAPI_App --> ModelsRouter : include_router
    FastAPI_App --> EdaRouter : include_router
    FastAPI_App ..> InferenceState : lifespan loads

    PredictRouter ..> CustomerInput : validates
    PredictRouter ..> PredictResponse : returns
    PredictRouter ..> InferenceState : predict_one()

    ModelsRouter ..> ModelMetric : returns
    ModelsRouter ..> InferenceState : get_artifact()

    EdaRouter ..> EdaSummary : returns
    EdaRouter ..> InferenceState : find_dataset_csv()
```

---

## 5. 시퀀스 다이어그램 — Training Pipeline

```mermaid
sequenceDiagram
    actor Engineer
    participant CLI as backend/main.py
    participant Loader as DataLoader
    participant Pre as DataPreprocessor
    participant EDA as ExploratoryAnalyzer
    participant ML as MLModelTrainer
    participant DL as DeepLearningTrainer
    participant Eval as ModelEvaluator
    participant FS as outputs/

    Engineer->>CLI: python main.py --data ... --epochs 100
    CLI->>Loader: load_from_csv(path)
    Loader-->>CLI: raw DataFrame

    CLI->>Pre: prepare_raw(data)
    Pre-->>CLI: (X, y)
    CLI->>Pre: split_data(X, y)
    Pre-->>CLI: (X_train, X_test, y_train, y_test)

    par EDA in parallel
        CLI->>EDA: perform_eda(data)
        EDA->>FS: save churn_eda.png
    and Preprocessing
        CLI->>Pre: fit_transform(X_train)
        CLI->>Pre: transform(X_test)
        CLI->>Pre: scale_features(...)
        Pre-->>CLI: scaled arrays
    end

    par ML training
        CLI->>ML: train_all_models(...)
        loop for each of 7 models
            ML->>ML: _kfold_metrics()
            ML->>ML: _compute_oof_threshold()
            ML->>ML: fit + predict
        end
        ML-->>CLI: results dict
    and DL training
        CLI->>DL: build_and_compile_model()
        CLI->>DL: train(... callbacks: EarlyStopping, ReduceLROnPlateau)
        DL-->>CLI: history + metrics
        CLI->>DL: save_model()
        DL->>FS: churn_dl_model.keras
    end

    CLI->>Eval: add_ml_results(ml)
    CLI->>Eval: add_dl_results(dl)
    CLI->>Eval: compare_models()
    Eval->>FS: model_results.csv
    CLI->>Eval: plot_comparison() / roc / cm / dl_history
    Eval->>FS: *.png

    CLI->>ML: get_best_model('f1')
    ML-->>CLI: (name, result)
    CLI->>FS: joblib.dump(best_model.pkl)
    CLI->>FS: joblib.dump(preprocessor.pkl)
    CLI-->>Engineer: 학습 완료 (요약 출력)
```

---

## 6. 시퀀스 다이어그램 — Prediction Flow

```mermaid
sequenceDiagram
    actor User
    participant Browser as React (Predict.tsx)
    participant Form as React Hook Form + Zod
    participant Client as api/client.ts
    participant API as FastAPI / routers/predict
    participant Inf as inference.py
    participant Pre as DataPreprocessor (in-memory)
    participant Model as best_model (in-memory)

    User->>Browser: 입력 폼 작성 후 Submit
    Browser->>Form: handleSubmit(values)
    Form->>Form: zodSchema.parse(values)
    alt validation OK
        Form->>Client: api.predict(input)
        Client->>API: POST /api/predict (JSON)
        API->>API: CustomerInput.parse() (Pydantic)
        API->>Inf: predict_one(payload)
        Inf->>Pre: transform_inference(raw_df)
        Pre-->>Inf: scaled_array
        Inf->>Model: predict_proba(X)
        Model-->>Inf: probability
        Inf->>Inf: probability >= threshold ? 1 : 0
        Inf-->>API: {probability, label, threshold, model}
        API-->>Client: PredictResponse (JSON)
        Client-->>Browser: parsed response
        Browser->>User: ResultCard 표시 (확률 %, Churn/Stay)
    else validation Error
        Form-->>Browser: 필드별 에러
        Browser->>User: 인라인 에러 표시
    end
```

---

## 7. 시퀀스 다이어그램 — Model Comparison Query

```mermaid
sequenceDiagram
    actor User
    participant Browser as React (Models.tsx)
    participant RQ as React Query
    participant Client as api/client.ts
    participant API as routers/models
    participant Inf as inference.py
    participant FS as outputs/

    User->>Browser: /models 페이지 진입
    Browser->>RQ: useQuery(['models'])
    Browser->>RQ: useQuery(['best-model'])

    par 모델 비교 표
        RQ->>Client: api.models()
        Client->>API: GET /api/models
        API->>FS: read model_results.csv
        FS-->>API: DataFrame
        API-->>Client: ModelMetric[]
        Client-->>RQ: cached result
    and Best 모델 정보
        RQ->>Client: api.bestModel()
        Client->>API: GET /api/models/best
        API->>Inf: get_artifact()
        Inf-->>API: {name, threshold, metrics}
        API-->>Client: response
        Client-->>RQ: cached result
    end

    RQ-->>Browser: data ready
    Browser->>User: F1 BarChart + 비교 표 + Best 카드
    Browser->>API: GET /api/eda/image/roc_curves
    API->>FS: read PNG
    API-->>Browser: image bytes
    Browser->>User: ROC/Confusion 이미지 렌더
```

---

## 8. 상태 다이어그램 — FastAPI Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Initializing : uvicorn 실행
    Initializing --> LoadingArtifacts : lifespan startup

    LoadingArtifacts --> Ready : load_artifacts() 성공
    LoadingArtifacts --> Degraded : 파일 없음 / 예외 발생

    Ready --> Serving : 요청 수신
    Serving --> Ready : 응답 완료

    Degraded --> Serving : /api/health 등 read-only 요청
    Degraded --> ServingError : /api/predict (503 Service Unavailable)
    ServingError --> Degraded

    Ready --> ShuttingDown : SIGTERM
    Degraded --> ShuttingDown : SIGTERM
    ShuttingDown --> [*]
```

---

## 9. 활동 다이어그램 — Train/Evaluate Activity

```mermaid
flowchart TD
    Start([Start]) --> Args[CLI 인자 파싱]
    Args --> CSVCheck{CSV 존재?}
    CSVCheck -- Yes --> Load[DataLoader.load_from_csv]
    CSVCheck -- No --> Sample[create_sample_data]
    Load --> PrepareRaw
    Sample --> PrepareRaw

    PrepareRaw[prepare_raw + feature engineering] --> Split[stratified train/test split]

    Split --> EDA[ExploratoryAnalyzer.visualize_all]
    Split --> Fit[fit_transform train]
    Fit --> Transform[transform test]
    Transform --> Scale[scale_features]

    Scale --> ML[MLModelTrainer.train_all_models]
    Scale --> DL[DeepLearningTrainer.train]

    ML --> CV[K-Fold CV + OOF threshold]
    CV --> FitFull[Fit on full train + predict test]
    FitFull --> MLDone[ML results dict]

    DL --> ClassWeight[compute_class_weight balanced]
    ClassWeight --> Train[fit with EarlyStopping + ReduceLROnPlateau]
    Train --> DLEval[evaluate on test]
    DLEval --> SaveDL[save churn_dl_model.keras]

    MLDone --> Aggregate[ModelEvaluator.add_ml_results]
    SaveDL --> Aggregate2[ModelEvaluator.add_dl_results]

    Aggregate --> Compare[compare_models → DataFrame]
    Aggregate2 --> Compare
    Compare --> SaveCSV[저장: model_results.csv]
    Compare --> Plots[plot_comparison / roc / cm / dl_history]
    Plots --> SavePNG[저장: *.png]

    SaveCSV --> Best[get_best_model 'f1']
    Best --> Serialize[joblib.dump best_model.pkl + preprocessor.pkl]
    Serialize --> End([End])

    EDA --> EDAPNG[저장: churn_eda.png]
    EDAPNG --> Aggregate
```

---

## 부록: 다이어그램 미리보기 도구

| 도구 | 용도 |
|------|------|
| GitHub / GitLab | 푸시 시 자동 렌더링 |
| VS Code | "Markdown Preview Mermaid Support" 확장 |
| JetBrains IDE | "Mermaid" 플러그인 |
| 온라인 | [mermaid.live](https://mermaid.live) 에 코드 블록 붙여넣기 |
