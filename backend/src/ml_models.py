"""
머신러닝 모델 학습 모듈
Machine Learning model training module
"""

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import (cross_val_predict, StratifiedKFold,
                                     RandomizedSearchCV)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                            f1_score, roc_auc_score, average_precision_score,
                            precision_recall_curve, classification_report)
from lightgbm import LGBMClassifier
from config import ML_MODELS_CONFIG, LGBM_SEARCH_SPACE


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
            'LightGBM': LGBMClassifier(
                **ML_MODELS_CONFIG['lightgbm']
            ),
        }
    
    def train_all_models(self, X_train, y_train, X_test, y_test,
                          tune_threshold=True, cv_splits=5,
                          tune_lightgbm=True, lgbm_n_iter=20):
        """모든 모델 학습 및 평가 (선택적 임계값 튜닝 + K-Fold CV)"""
        print("\n" + "="*80)
        print("머신러닝 모델 학습")
        print("="*80)

        if tune_lightgbm and 'LightGBM' in self.models:
            self._tune_lightgbm(X_train, y_train, n_iter=lgbm_n_iter, cv=cv_splits)

        for name, model in self.models.items():
            print(f"\n[{name}] 학습 중...")

            # K-Fold CV 메트릭 (모델 안정성 평가)
            cv_metrics = self._kfold_metrics(model, X_train, y_train,
                                             n_splits=self._cv_for(name, cv_splits))

            # 임계값 튜닝 (OOF 확률 기반, train 만 사용 → 누수 없음)
            threshold = 0.5
            if tune_threshold and hasattr(model, 'predict_proba'):
                threshold = self._compute_oof_threshold(
                    model, X_train, y_train, cv=self._cv_for(name, cv_splits)
                )
                print(f"  → optimal threshold (OOF): {threshold:.3f}")

            # 본 학습 (전체 train)
            model.fit(X_train, y_train)

            # 예측 (튜닝된 임계값 적용)
            y_pred_proba = None
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                y_pred = (y_pred_proba >= threshold).astype(int)
            else:
                y_pred = model.predict(X_test)

            # 평가
            metrics = self._evaluate_model(y_test, y_pred, y_pred_proba)

            # 결과 저장
            self.results[name] = {
                'model': model,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'threshold': threshold,
                'cv_f1_mean': cv_metrics['f1_mean'],
                'cv_f1_std': cv_metrics['f1_std'],
                'cv_auc_mean': cv_metrics['auc_mean'],
                **metrics
            }

            # 결과 출력
            self._print_metrics(name, metrics)
            print(f"  CV F1:     {cv_metrics['f1_mean']:.4f} ± {cv_metrics['f1_std']:.4f}")

        print("\n" + "="*80)
        print("✓ 모든 모델 학습 완료")
        print("="*80)

    @staticmethod
    def _cv_for(model_name, default):
        """SVM 은 probability=True 라 매우 느려서 fold 수 축소"""
        if model_name == 'SVM':
            return 3
        return default

    def _tune_lightgbm(self, X_train, y_train, n_iter=20, cv=5):
        """LightGBM RandomizedSearchCV — F1 maximization"""
        print(f"\n[LightGBM 하이퍼파라미터 탐색] n_iter={n_iter}, cv={cv}")
        base = LGBMClassifier(**ML_MODELS_CONFIG['lightgbm'])
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        search = RandomizedSearchCV(
            base, LGBM_SEARCH_SPACE,
            n_iter=n_iter, cv=skf, scoring='f1',
            n_jobs=-1, random_state=42, verbose=0,
        )
        search.fit(X_train, y_train)
        print(f"  → best CV F1: {search.best_score_:.4f}")
        print(f"  → best params: {search.best_params_}")
        # 학습된 best estimator 로 모델 교체
        self.models['LightGBM'] = search.best_estimator_

    def _compute_oof_threshold(self, model, X_train, y_train, cv=5):
        """K-fold OOF 확률로 F1 최대화 임계값 산출"""
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        proba = cross_val_predict(
            clone(model), X_train, y_train,
            cv=skf, method='predict_proba', n_jobs=-1,
        )[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(y_train, proba)
        f1 = 2 * precisions * recalls / (precisions + recalls + 1e-12)
        if len(thresholds) == 0:
            return 0.5
        # f1 길이는 thresholds 보다 1 큼 — 마지막 항목 (recall=0) 제외
        best_idx = int(np.argmax(f1[:-1]))
        return float(thresholds[best_idx])

    def _kfold_metrics(self, model, X_train, y_train, n_splits=5):
        """Stratified K-fold OOF 기반 F1/AUC 평균±표준편차"""
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        f1_scores, auc_scores = [], []
        for fold_train, fold_val in skf.split(X_train, y_train):
            X_t, X_v = X_train[fold_train], X_train[fold_val]
            y_t, y_v = y_train.iloc[fold_train], y_train.iloc[fold_val]
            m = clone(model)
            m.fit(X_t, y_t)
            if hasattr(m, 'predict_proba'):
                proba = m.predict_proba(X_v)[:, 1]
                pred = (proba >= 0.5).astype(int)
                auc_scores.append(roc_auc_score(y_v, proba))
            else:
                pred = m.predict(X_v)
            f1_scores.append(f1_score(y_v, pred, zero_division=0))
        return {
            'f1_mean': float(np.mean(f1_scores)),
            'f1_std': float(np.std(f1_scores)),
            'auc_mean': float(np.mean(auc_scores)) if auc_scores else 0.0,
        }
    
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
            metrics['pr_auc'] = average_precision_score(y_true, y_pred_proba)
        else:
            metrics['auc'] = 0.0
            metrics['pr_auc'] = 0.0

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
            print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    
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
            'AUC': [],
            'PR-AUC': []
        }

        for name, result in self.results.items():
            summary['Model'].append(name)
            summary['Accuracy'].append(result['accuracy'])
            summary['Precision'].append(result['precision'])
            summary['Recall'].append(result['recall'])
            summary['F1-Score'].append(result['f1'])
            summary['AUC'].append(result['auc'])
            summary['PR-AUC'].append(result.get('pr_auc', 0.0))
        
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
