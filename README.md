# Customer Churn Prediction 📊

## 머신러닝 & 딥러닝을 활용한 고객 이탈 예측 프로젝트

전통적인 머신러닝 알고리즘과 TensorFlow 2.0 기반 딥러닝을 결합한 종합 고객 이탈 예측 시스템입니다.

---
#### CUSTOMER CHURN PREDICTION Dataset
- Input Data URL : https://www.kaggle.com/code/bhartiprasad17/customer-churn-prediction/input

---

## 📁 프로젝트 구조

```
churn_prediction_project/
│
├── main.py                      # 메인 실행 파일
├── config.py                    # 전역 설정 파일
├── requirements.txt             # 필수 패키지 목록
├── README.md                    # 프로젝트 문서
│
├── src/                         # 소스 코드 모듈
│   ├── data_preprocessing.py   # 데이터 로드 및 전처리
│   ├── eda.py                  # 탐색적 데이터 분석
│   ├── ml_models.py            # 머신러닝 모델
│   ├── dl_models.py            # 딥러닝 모델 (TensorFlow)
│   └── evaluation.py           # 모델 평가 및 비교
│
├── outputs/                     # 결과 파일 저장 (실행 후 생성)
└── data/                        # 데이터 파일 (선택사항)
```

---

## 🎯 주요 기능

### 1. 데이터 처리 (`data_preprocessing.py`)
- CSV 파일 로드
- 샘플 데이터 자동 생성
- 결측치 처리
- 범주형 변수 인코딩 (Label Encoding, One-Hot Encoding)
- 데이터 분할 (Train/Test)
- 특성 스케일링 (StandardScaler)

### 2. 탐색적 데이터 분석 (`eda.py`)
- 데이터 기본 정보 분석
- 결측치 및 이상치 확인
- 타겟 변수 분포 분석
- 상관관계 분석
- 시각화 (Churn 분포, Tenure, Charges, Contract Type)

### 3. 머신러닝 모델 (`ml_models.py`)
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- SVM (Support Vector Machine)
- KNN (K-Nearest Neighbors)

### 4. 딥러닝 모델 (`dl_models.py`)
- TensorFlow 2.0 기반 Dense Neural Network
- 4개 Hidden Layers (128 → 64 → 32 → 16)
- Batch Normalization
- Dropout (과적합 방지)
- Adam Optimizer
- Early Stopping
- Learning Rate Scheduling

### 5. 모델 평가 (`evaluation.py`)
- 성능 지표: Accuracy, Precision, Recall, F1-Score, AUC
- 모델 간 비교 시각화
- ROC Curves
- Confusion Matrices
- 딥러닝 학습 과정 시각화
- 최종 리포트 생성

---

## 🚀 설치 및 실행

### 1. 환경 설정

```bash
# 가상환경 생성 (권장)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 패키지 설치
pip install -r requirements.txt
```

### 2. 실행 방법

#### 기본 실행 (샘플 데이터)
```bash
python main.py
```

#### 실제 데이터로 실행
```bash
python main.py --data WA_Fn-UseC_-Telco-Customer-Churn.csv
```

#### 옵션 사용
```bash
# 에포크 수 조정
python main.py --epochs 150

# 배치 크기 조정
python main.py --batch-size 64

# 시각화 생성 안함
python main.py --no-visualization

# 여러 옵션 조합
python main.py --data data.csv --epochs 200 --batch-size 64
```

#### 도움말
```bash
python main.py --help
```

---

## 📊 출력 결과

실행 후 `/mnt/user-data/outputs/` 디렉토리에 다음 파일들이 생성됩니다:

1. **churn_eda.png** - 탐색적 데이터 분석 시각화
2. **dl_training_history.png** - 딥러닝 학습 과정 (Loss, Accuracy, Precision, AUC)
3. **model_comparison.png** - 모델 성능 비교 차트
4. **roc_curves.png** - 모든 모델의 ROC 곡선
5. **confusion_matrices.png** - 각 모델의 혼동 행렬
6. **churn_dl_model.h5** - 학습된 딥러닝 모델 파일
7. **model_results.csv** - 모델 성능 비교 데이터

---

## 💡 사용 예시

### Python 코드에서 직접 사용

```python
# 데이터 준비
from src.data_preprocessing import prepare_data

X_train, X_test, y_train, y_test, preprocessor = prepare_data(
    data_path='WA_Fn-UseC_-Telco-Customer-Churn.csv',  # 또는 None (샘플 데이터)
    use_sample=False
)

# EDA 수행
from src.eda import perform_eda
from src.data_preprocessing import DataLoader

loader = DataLoader()
data = loader.load_from_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
analyzer = perform_eda(data, save_visualization=True)

# 머신러닝 모델 학습
from src.ml_models import train_ml_models

ml_trainer = train_ml_models(X_train, y_train, X_test, y_test)

# 딥러닝 모델 학습
from src.dl_models import train_deep_learning_model

dl_trainer = train_deep_learning_model(
    X_train, y_train, X_test, y_test,
    epochs=100,
    batch_size=32
)

# 모델 평가
from src.evaluation import evaluate_all_models

evaluator, comparison_df = evaluate_all_models(ml_trainer, dl_trainer, y_test)
```

---

## ⚙️ 설정 커스터마이징

### config.py 파일 수정

```python
# 딥러닝 모델 구조 변경
DL_MODEL_CONFIG = {
    'layers': [256, 128, 64, 32],  # 레이어 크기 변경
    'dropout_rates': [0.4, 0.3, 0.3, 0.2],
    'learning_rate': 0.0001,  # 학습률 조정
}

# 학습 설정 변경
TRAINING_CONFIG = {
    'epochs': 200,  # 에포크 수 증가
    'batch_size': 64,  # 배치 크기 조정
}
```

---

## 🔧 트러블슈팅

### TensorFlow 설치 오류
```bash
# CPU 버전
pip install tensorflow==2.15.0

# GPU 버전 (CUDA 필요)
pip install tensorflow-gpu==2.15.0
```

### 메모리 부족
```python
# 배치 크기 줄이기
python main.py --batch-size 16
```

### 학습 시간이 너무 긴 경우
```python
# 에포크 수 줄이기
python main.py --epochs 50
```

---

## 📚 학습 자료

### 딥러닝 모델 구조
```
Input (n features)
    ↓
Dense(128) + ReLU + BatchNorm + Dropout(0.3)
    ↓
Dense(64) + ReLU + BatchNorm + Dropout(0.3)
    ↓
Dense(32) + ReLU + BatchNorm + Dropout(0.2)
    ↓
Dense(16) + ReLU + Dropout(0.2)
    ↓
Dense(1) + Sigmoid
```

### 평가 지표 설명
- **Accuracy**: 전체 정확도
- **Precision**: 이탈 예측의 정밀도
- **Recall**: 실제 이탈자 검출률
- **F1-Score**: Precision과 Recall의 조화평균
- **AUC-ROC**: 분류 성능의 종합 평가

---
