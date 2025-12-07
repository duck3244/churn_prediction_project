"""
머신러닝 모델 학습 모듈
Machine Learning model training module
"""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, classification_report)
from config import ML_MODELS_CONFIG


class MLModelTrainer:
    """머신러닝 모델 학습 클래스"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self._initialize_models()
    
    def _initialize_models(self):
        """모델 초기화"""
        self.models = {
            'Logistic Regression': LogisticRegression(
                **ML_MODELS_CONFIG['logistic_regression']
            ),
            'Decision Tree': DecisionTreeClassifier(
                **ML_MODELS_CONFIG['decision_tree']
            ),
            'Random Forest': RandomForestClassifier(
                **ML_MODELS_CONFIG['random_forest']
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                **ML_MODELS_CONFIG['gradient_boosting']
            ),
            'SVM': SVC(
                **ML_MODELS_CONFIG['svm']
            ),
            'KNN': KNeighborsClassifier(
                **ML_MODELS_CONFIG['knn']
            ),
        }
    
    def train_all_models(self, X_train, y_train, X_test, y_test):
        """모든 모델 학습 및 평가"""
        print("\n" + "="*80)
        print("머신러닝 모델 학습")
        print("="*80)
        
        for name, model in self.models.items():
            print(f"\n[{name}] 학습 중...")
            
            # 학습
            model.fit(X_train, y_train)
            
            # 예측
            y_pred = model.predict(X_test)
            y_pred_proba = None
            
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # 평가
            metrics = self._evaluate_model(y_test, y_pred, y_pred_proba)
            
            # 결과 저장
            self.results[name] = {
                'model': model,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                **metrics
            }
            
            # 결과 출력
            self._print_metrics(name, metrics)
        
        print("\n" + "="*80)
        print("✓ 모든 모델 학습 완료")
        print("="*80)
    
    def _evaluate_model(self, y_true, y_pred, y_pred_proba=None):
        """모델 평가"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
        }
        
        if y_pred_proba is not None:
            metrics['auc'] = roc_auc_score(y_true, y_pred_proba)
        else:
            metrics['auc'] = 0.0
        
        return metrics
    
    def _print_metrics(self, model_name, metrics):
        """평가 지표 출력"""
        print(f"\n{model_name} 성능:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        if metrics['auc'] > 0:
            print(f"  AUC:       {metrics['auc']:.4f}")
    
    def get_best_model(self, metric='f1'):
        """최고 성능 모델 반환"""
        if not self.results:
            return None
        
        best_model_name = max(self.results, key=lambda x: self.results[x][metric])
        return best_model_name, self.results[best_model_name]
    
    def get_results_summary(self):
        """결과 요약 반환"""
        import pandas as pd
        
        summary = {
            'Model': [],
            'Accuracy': [],
            'Precision': [],
            'Recall': [],
            'F1-Score': [],
            'AUC': []
        }
        
        for name, result in self.results.items():
            summary['Model'].append(name)
            summary['Accuracy'].append(result['accuracy'])
            summary['Precision'].append(result['precision'])
            summary['Recall'].append(result['recall'])
            summary['F1-Score'].append(result['f1'])
            summary['AUC'].append(result['auc'])
        
        df = pd.DataFrame(summary)
        df = df.sort_values('F1-Score', ascending=False).reset_index(drop=True)
        
        return df
    
    def print_classification_report(self, model_name, y_test):
        """분류 리포트 출력"""
        if model_name not in self.results:
            print(f"'{model_name}' 모델을 찾을 수 없습니다.")
            return
        
        y_pred = self.results[model_name]['predictions']
        
        print(f"\n[{model_name}] Classification Report:")
        print("="*60)
        print(classification_report(y_test, y_pred, 
                                   target_names=['Not Churned', 'Churned']))


def train_ml_models(X_train, y_train, X_test, y_test):
    """
    머신러닝 모델 학습 (통합 함수)
    
    Args:
        X_train: 학습 특성
        y_train: 학습 타겟
        X_test: 테스트 특성
        y_test: 테스트 타겟
    
    Returns:
        trainer: MLModelTrainer 객체
    """
    trainer = MLModelTrainer()
    trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    return trainer
