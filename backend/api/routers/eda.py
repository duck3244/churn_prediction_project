from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from config import OUTPUT_PATHS

from ..inference import find_dataset_csv
from ..schemas import EdaSummary


router = APIRouter(tags=['eda'])

# 노출 허용된 이미지 키 (config OUTPUT_PATHS 키)
_IMAGE_KEYS = {
    'eda_plot',
    'training_history',
    'model_comparison',
    'roc_curves',
    'confusion_matrices',
}


@router.get('/eda/summary', response_model=EdaSummary)
def eda_summary():
    csv_path = find_dataset_csv()
    if csv_path is None:
        raise HTTPException(404, 'dataset CSV not found')
    df = pd.read_csv(csv_path)
    churn_rate = float((df['Churn'].astype(str) == 'Yes').mean()) if 'Churn' in df.columns else 0.0
    return EdaSummary(
        n_rows=len(df),
        n_cols=df.shape[1],
        churn_rate=churn_rate,
        columns=df.columns.tolist(),
    )


@router.get('/eda/image/{name}')
def eda_image(name: str):
    if name not in _IMAGE_KEYS:
        raise HTTPException(404, 'image not found')
    path = Path(OUTPUT_PATHS[name])
    if not path.exists():
        raise HTTPException(404, 'image file missing')
    return FileResponse(path, media_type='image/png')
