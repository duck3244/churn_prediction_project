"""
딥러닝 모델 학습 모듈 (TensorFlow 2.0)
Deep Learning model training module
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                            f1_score, roc_auc_score, average_precision_score)
from sklearn.utils.class_weight import compute_class_weight
from config import (DL_MODEL_CONFIG, TRAINING_CONFIG,
                   EARLY_STOPPING_CONFIG, LR_REDUCTION_CONFIG, OUTPUT_PATHS)


class DeepLearningModelBuilder:
    """딥러닝 모델 빌더 클래스"""
    
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.model = None
    
    def build_model(self, layers=None, dropout_rates=None, 
                   activation=None, output_activation=None):
        """딥러닝 모델 구축"""
        
        if layers is None:
            layers = DL_MODEL_CONFIG['layers']
        if dropout_rates is None:
            dropout_rates = DL_MODEL_CONFIG['dropout_rates']
        if activation is None:
            activation = DL_MODEL_CONFIG['activation']
        if output_activation is None:
            output_activation = DL_MODEL_CONFIG['output_activation']
        
        print("\n[딥러닝 모델 구축]")
        print("="*60)
        
        model = Sequential()

        # Input Layer + First Hidden Layer
        model.add(Input(shape=(self.input_dim,)))
        model.add(Dense(layers[0], activation=activation, name='input_layer'))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rates[0]))
        
        # Hidden Layers
        for i, (units, dropout) in enumerate(zip(layers[1:], dropout_rates[1:]), 1):
            model.add(Dense(units, activation=activation, name=f'hidden_layer_{i}'))
            if i < len(layers) - 1:  # 마지막 hidden layer 전까지만 BatchNorm
                model.add(BatchNormalization())
            model.add(Dropout(dropout))
        
        # Output Layer
        model.add(Dense(1, activation=output_activation, name='output_layer'))
        
        self.model = model
        
        print("\n모델 구조:")
        model.summary()
        
        return model
    
    def compile_model(self, learning_rate=None):
        """모델 컴파일"""
        if self.model is None:
            raise ValueError("먼저 build_model()을 호출하세요.")
        
        if learning_rate is None:
            learning_rate = DL_MODEL_CONFIG['learning_rate']
        
        optimizer = Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss=DL_MODEL_CONFIG['loss'],
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.AUC(name='auc')
            ]
        )
        
        print(f"\n✓ 모델 컴파일 완료 (learning_rate={learning_rate})")
        
        return self.model
    
    def get_model(self):
        """모델 반환"""
        return self.model


class DeepLearningTrainer:
    """딥러닝 모델 학습 클래스"""
    
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.model = None
        self.history = None
        self.results = {}
    
    def build_and_compile_model(self):
        """모델 빌드 및 컴파일"""
        builder = DeepLearningModelBuilder(self.input_dim)
        model = builder.build_model()
        model = builder.compile_model()
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_test, y_test, 
             epochs=None, batch_size=None, validation_split=None):
        """모델 학습"""
        
        if self.model is None:
            self.build_and_compile_model()
        
        if epochs is None:
            epochs = TRAINING_CONFIG['epochs']
        if batch_size is None:
            batch_size = TRAINING_CONFIG['batch_size']
        if validation_split is None:
            from config import DATA_CONFIG
            validation_split = DATA_CONFIG['validation_split']
        
        print("\n" + "="*80)
        print("딥러닝 모델 학습")
        print("="*80)
        print(f"Epochs: {epochs}")
        print(f"Batch Size: {batch_size}")
        print(f"Validation Split: {validation_split}")
        print("="*80)
        
        # Callbacks 설정
        callbacks = self._get_callbacks()

        # 클래스 불균형 보정용 가중치 자동 계산
        classes = np.unique(y_train)
        weights = compute_class_weight('balanced', classes=classes, y=y_train)
        class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
        print(f"Class weight: {class_weight}")

        # 학습
        self.history = self.model.fit(
            X_train, y_train,
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=TRAINING_CONFIG['verbose']
        )
        
        # 평가
        print("\n[모델 평가]")
        self._evaluate(X_test, y_test)
        
        return self.history
    
    def _get_callbacks(self):
        """Callbacks 생성"""
        early_stopping = EarlyStopping(**EARLY_STOPPING_CONFIG)
        reduce_lr = ReduceLROnPlateau(**LR_REDUCTION_CONFIG)
        
        return [early_stopping, reduce_lr]
    
    def _evaluate(self, X_test, y_test):
        """모델 평가"""
        # 예측
        y_pred_proba = self.model.predict(X_test).flatten()
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # 평가 지표 계산
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'auc': roc_auc_score(y_test, y_pred_proba),
            'pr_auc': average_precision_score(y_test, y_pred_proba),
        }
        
        # 결과 저장
        self.results = {
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'history': self.history,
            **metrics
        }
        
        # 결과 출력
        print("\n딥러닝 모델 성능:")
        print("="*60)
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        print(f"  AUC:       {metrics['auc']:.4f}")
        print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
        print("="*60)
    
    def save_model(self, filepath=None):
        """모델 저장"""
        if self.model is None:
            print("저장할 모델이 없습니다.")
            return
        
        if filepath is None:
            filepath = OUTPUT_PATHS['dl_model']
        
        self.model.save(filepath)
        print(f"\n✓ 딥러닝 모델 저장 완료: {filepath}")
    
    def load_model(self, filepath):
        """모델 로드"""
        from tensorflow.keras.models import load_model
        self.model = load_model(filepath)
        print(f"\n✓ 딥러닝 모델 로드 완료: {filepath}")
        return self.model
    
    def get_results(self):
        """결과 반환"""
        return self.results
    
    def get_training_history(self):
        """학습 히스토리 반환"""
        if self.history is None:
            return None
        return self.history.history


def train_deep_learning_model(X_train, y_train, X_test, y_test, 
                              epochs=None, batch_size=None):
    """
    딥러닝 모델 학습 (통합 함수)
    
    Args:
        X_train: 학습 특성
        y_train: 학습 타겟
        X_test: 테스트 특성
        y_test: 테스트 타겟
        epochs: 에포크 수
        batch_size: 배치 크기
    
    Returns:
        trainer: DeepLearningTrainer 객체
    """
    input_dim = X_train.shape[1]
    
    trainer = DeepLearningTrainer(input_dim)
    trainer.train(X_train, y_train, X_test, y_test, 
                 epochs=epochs, batch_size=batch_size)
    trainer.save_model()
    
    return trainer
