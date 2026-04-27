"""
모델/preprocessor 로드와 추론 로직
"""

from pathlib import Path
import joblib
import pandas as pd

from config import OUTPUT_PATHS, PROJECT_ROOT


_state = {
    'preprocessor': None,
    'artifact': None,
}


def load_artifacts():
    """startup 에서 한 번 호출 — best_model.pkl + preprocessor.pkl 로드"""
    pre_path = Path(OUTPUT_PATHS['preprocessor'])
    model_path = Path(OUTPUT_PATHS['best_model'])
    if not pre_path.exists() or not model_path.exists():
        raise RuntimeError(
            f"학습 산출물이 없습니다. 먼저 'python main.py' 로 학습하세요. "
            f"(찾는 경로: {pre_path}, {model_path})"
        )
    _state['preprocessor'] = joblib.load(pre_path)
    _state['artifact'] = joblib.load(model_path)


def is_ready() -> bool:
    return _state['preprocessor'] is not None and _state['artifact'] is not None


def get_artifact():
    return _state['artifact']


def predict_one(payload: dict) -> dict:
    """단일 고객 입력 → 예측 결과"""
    pre = _state['preprocessor']
    art = _state['artifact']
    df = pd.DataFrame([payload])
    X = pre.transform_inference(df)
    proba = float(art['model'].predict_proba(X)[0, 1])
    threshold = float(art['threshold'])
    return {
        'probability': proba,
        'label': int(proba >= threshold),
        'threshold': threshold,
        'model': art['name'],
    }


def find_dataset_csv() -> Path | None:
    """프로젝트 루트의 *Churn*.csv 자동 탐지"""
    candidates = sorted(Path(PROJECT_ROOT).glob('*Churn*.csv'))
    return candidates[0] if candidates else None
