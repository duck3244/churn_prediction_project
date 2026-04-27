"""
프로젝트 설정 파일
Configuration settings for the Customer Churn Prediction project
"""

# ====================================================================
# GPU/CPU 설정 (CuDNN 오류 해결)
# ====================================================================
import os

# CuDNN 버전 불일치 오류 해결: CPU 강제 사용
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # GPU 비활성화, CPU로 실행
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # TensorFlow 경고 메시지 숨김 (0=모두, 1=INFO, 2=WARNING, 3=ERROR)

# GPU 사용을 원하는 경우:
# 1. 위 두 줄을 주석 처리하고
# 2. CuDNN을 8.9.4 이상으로 업그레이드하거나
# 3. TensorFlow 버전을 CuDNN 8.1.1과 호환되는 버전으로 변경하세요

# ====================================================================
# 데이터 설정
DATA_CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'validation_split': 0.2,
}

# 샘플 데이터 생성 설정
SAMPLE_DATA_CONFIG = {
    'n_samples': 5000,
    'random_state': 42,
}

# 딥러닝 모델 설정
DL_MODEL_CONFIG = {
    'layers': [128, 64, 32, 16],
    'dropout_rates': [0.3, 0.3, 0.2, 0.2],
    'activation': 'relu',
    'output_activation': 'sigmoid',
    'optimizer': 'adam',
    'learning_rate': 0.001,
    'loss': 'binary_crossentropy',
}

# 학습 설정
TRAINING_CONFIG = {
    'epochs': 100,
    'batch_size': 32,
    'verbose': 1,
}

# Early Stopping 설정
EARLY_STOPPING_CONFIG = {
    'monitor': 'val_loss',
    'patience': 15,
    'restore_best_weights': True,
    'verbose': 1,
}

# Learning Rate Reduction 설정
LR_REDUCTION_CONFIG = {
    'monitor': 'val_loss',
    'factor': 0.5,
    'patience': 7,
    'min_lr': 1e-7,
    'verbose': 1,
}

# 머신러닝 모델 설정
# class_weight='balanced' — Telco Churn 처럼 양성 비율이 ~26% 인 불균형 데이터에서 recall 보강
# (gradient_boosting / knn 은 class_weight 미지원이라 제외)
ML_MODELS_CONFIG = {
    'logistic_regression': {
        'random_state': 42,
        'max_iter': 1000,
        'class_weight': 'balanced',
    },
    'decision_tree': {
        'random_state': 42,
        'max_depth': 10,
        'class_weight': 'balanced',
    },
    'random_forest': {
        'n_estimators': 100,
        'random_state': 42,
        'class_weight': 'balanced',
    },
    'gradient_boosting': {
        'n_estimators': 100,
        'random_state': 42,
    },
    'svm': {
        'kernel': 'rbf',
        'probability': True,
        'random_state': 42,
        'class_weight': 'balanced',
    },
    'knn': {
        'n_neighbors': 5,
    },
    'lightgbm': {
        'random_state': 42,
        'class_weight': 'balanced',
        'n_estimators': 200,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'verbose': -1,
    },
}

# LightGBM RandomizedSearchCV 탐색 공간
LGBM_SEARCH_SPACE = {
    'n_estimators': [100, 200, 300, 500],
    'learning_rate': [0.01, 0.03, 0.05, 0.1],
    'num_leaves': [15, 31, 63, 127],
    'max_depth': [-1, 5, 7, 10],
    'min_child_samples': [10, 20, 30, 50],
    'reg_alpha': [0.0, 0.1, 0.5, 1.0],
    'reg_lambda': [0.0, 0.1, 0.5, 1.0],
}

# 시각화 설정
VISUALIZATION_CONFIG = {
    'style': 'seaborn-v0_8-darkgrid',
    'palette': 'husl',
    'figure_dpi': 300,
    'figure_format': 'png',
}

# 출력 경로
# 프로젝트 루트 디렉토리 설정
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')

# outputs 디렉토리가 없으면 생성
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_PATHS = {
    'eda_plot': os.path.join(OUTPUT_DIR, 'churn_eda.png'),
    'training_history': os.path.join(OUTPUT_DIR, 'dl_training_history.png'),
    'model_comparison': os.path.join(OUTPUT_DIR, 'model_comparison.png'),
    'roc_curves': os.path.join(OUTPUT_DIR, 'roc_curves.png'),
    'confusion_matrices': os.path.join(OUTPUT_DIR, 'confusion_matrices.png'),
    'dl_model': os.path.join(OUTPUT_DIR, 'churn_dl_model.keras'),
    'results_csv': os.path.join(OUTPUT_DIR, 'model_results.csv'),
    'best_model': os.path.join(OUTPUT_DIR, 'best_model.pkl'),
    'preprocessor': os.path.join(OUTPUT_DIR, 'preprocessor.pkl'),
}

# 로깅 설정
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
}
