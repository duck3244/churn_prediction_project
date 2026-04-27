import math
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException

from config import OUTPUT_PATHS

from ..inference import get_artifact, is_ready


router = APIRouter(tags=['models'])


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


@router.get('/models')
def list_models():
    """학습된 모델들의 메트릭 비교 (model_results.csv 기반)"""
    csv_path = Path(OUTPUT_PATHS['results_csv'])
    if not csv_path.exists():
        raise HTTPException(404, 'model_results.csv not found — run training first')
    df = pd.read_csv(csv_path)
    records = df.to_dict(orient='records')
    return [{k: _clean(v) for k, v in r.items()} for r in records]


@router.get('/models/best')
def best_model():
    """현재 서빙 중인 베스트 ML 모델 정보"""
    if not is_ready():
        raise HTTPException(503, 'model not loaded')
    art = get_artifact()
    return {
        'name': art['name'],
        'threshold': art['threshold'],
        'metrics': art['metrics'],
    }
