from fastapi import APIRouter, HTTPException

from ..inference import predict_one, is_ready
from ..schemas import CustomerInput, PredictResponse


router = APIRouter(tags=['predict'])


@router.post('/predict', response_model=PredictResponse)
def predict(payload: CustomerInput):
    if not is_ready():
        raise HTTPException(503, 'model not loaded')
    return predict_one(payload.model_dump())
