"""
모델 평가 및 비교 모듈
Model evaluation and comparison module
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
from config import VISUALIZATION_CONFIG, OUTPUT_PATHS


class ModelEvaluator:
    """모델 평가 클래스"""
    
    def __init__(self, y_test):
        self.y_test = y_test
        self.all_results = {}
    
    def add_ml_results(self, ml_trainer):
        """머신러닝 결과 추가"""
        for name, result in ml_trainer.results.items():
            self.all_results[name] = result
    
    def add_dl_results(self, dl_trainer, model_name='Deep Learning (TensorFlow)'):
        """딥러닝 결과 추가"""
        self.all_results[model_name] = dl_trainer.results
    
    def compare_models(self):
        """모델 성능 비교"""
        print("\n" + "="*80)
        print("모델 성능 비교")
        print("="*80)
        
        # 비교 DataFrame 생성
        comparison_data = {
            'Model': [],
            'Accuracy': [],
            'Precision': [],
            'Recall': [],
            'F1-Score': [],
            'CV F1 (mean)': [],
            'CV F1 (std)': [],
            'AUC': [],
            'PR-AUC': [],
            'Threshold': [],
        }

        for name, result in self.all_results.items():
            comparison_data['Model'].append(name)
            comparison_data['Accuracy'].append(result['accuracy'])
            comparison_data['Precision'].append(result['precision'])
            comparison_data['Recall'].append(result['recall'])
            comparison_data['F1-Score'].append(result['f1'])
            comparison_data['CV F1 (mean)'].append(result.get('cv_f1_mean', float('nan')))
            comparison_data['CV F1 (std)'].append(result.get('cv_f1_std', float('nan')))
            comparison_data['AUC'].append(result.get('auc', 0.0))
            comparison_data['PR-AUC'].append(result.get('pr_auc', 0.0))
            comparison_data['Threshold'].append(result.get('threshold', 0.5))
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('F1-Score', ascending=False).reset_index(drop=True)
        
        print("\n모델 성능 비교표:")
        print(df.to_string(index=False))
        
        # 최고 성능 모델
        best_model = df.iloc[0]
        print(f"\n🏆 최고 성능 모델: {best_model['Model']}")
        print(f"   F1-Score: {best_model['F1-Score']:.4f}")
        
        return df
    
    def plot_comparison(self, comparison_df, save_path=None):
        """모델 비교 시각화"""
        if save_path is None:
            save_path = OUTPUT_PATHS['model_comparison']
        
        print("\n[모델 비교 시각화] 생성 중...")
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. 전체 메트릭 비교
        self._plot_metrics_comparison(comparison_df, axes[0])
        
        # 2. F1-Score 비교
        self._plot_f1_comparison(comparison_df, axes[1])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=VISUALIZATION_CONFIG['figure_dpi'], 
                   bbox_inches='tight')
        print(f"✓ 모델 비교 시각화 저장: {save_path}")
        plt.close()
    
    def _plot_metrics_comparison(self, df, ax):
        """전체 메트릭 비교 막대 그래프"""
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
        x = np.arange(len(df))
        width = 0.15
        
        for i, metric in enumerate(metrics):
            ax.bar(x + i*width, df[metric], width, label=metric, alpha=0.8)
        
        ax.set_xlabel('Models', fontweight='bold', fontsize=12)
        ax.set_ylabel('Score', fontweight='bold', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(df['Model'], rotation=45, ha='right')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim([0, 1.1])
    
    def _plot_f1_comparison(self, df, ax):
        """F1-Score 비교 수평 막대 그래프"""
        colors = plt.cm.viridis(np.linspace(0, 1, len(df)))
        bars = ax.barh(df['Model'], df['F1-Score'], color=colors, alpha=0.8)
        
        # 최고 성능 모델 강조
        best_idx = df['F1-Score'].idxmax()
        bars[best_idx].set_color('gold')
        bars[best_idx].set_edgecolor('black')
        bars[best_idx].set_linewidth(2)
        
        ax.set_xlabel('F1-Score', fontweight='bold', fontsize=12)
        ax.set_title('F1-Score Comparison (Best Model Highlighted)', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        ax.set_xlim([0, 1])
        
        # 값 표시
        for i, v in enumerate(df['F1-Score']):
            ax.text(v + 0.01, i, f'{v:.4f}', va='center')
    
    def plot_roc_curves(self, save_path=None):
        """ROC Curve 비교"""
        if save_path is None:
            save_path = OUTPUT_PATHS['roc_curves']
        
        print("\n[ROC Curves] 생성 중...")
        
        plt.figure(figsize=(10, 8))
        
        for name, result in self.all_results.items():
            if result.get('probabilities') is not None:
                fpr, tpr, _ = roc_curve(self.y_test, result['probabilities'])
                auc = result.get('auc', 0)
                plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.3f})")
        
        # 대각선 (Random Classifier)
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        plt.title('ROC Curves - All Models', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.savefig(save_path, dpi=VISUALIZATION_CONFIG['figure_dpi'], 
                   bbox_inches='tight')
        print(f"✓ ROC Curves 저장: {save_path}")
        plt.close()
    
    def plot_confusion_matrices(self, save_path=None):
        """Confusion Matrix 비교"""
        if save_path is None:
            save_path = OUTPUT_PATHS['confusion_matrices']
        
        print("\n[Confusion Matrices] 생성 중...")
        
        n_models = len(self.all_results)
        n_cols = 3
        n_rows = (n_models + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        
        if n_models == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for idx, (name, result) in enumerate(self.all_results.items()):
            cm = confusion_matrix(self.y_test, result['predictions'])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       cbar_kws={'label': 'Count'},
                       xticklabels=['Not Churned', 'Churned'],
                       yticklabels=['Not Churned', 'Churned'])
            
            axes[idx].set_title(f'{name}\nConfusion Matrix', fontweight='bold')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        # 빈 subplot 제거
        for idx in range(n_models, len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=VISUALIZATION_CONFIG['figure_dpi'], 
                   bbox_inches='tight')
        print(f"✓ Confusion Matrices 저장: {save_path}")
        plt.close()
    
    def plot_dl_training_history(self, dl_trainer, save_path=None):
        """딥러닝 학습 과정 시각화"""
        if save_path is None:
            save_path = OUTPUT_PATHS['training_history']
        
        history_dict = dl_trainer.get_training_history()
        
        if history_dict is None:
            print("학습 히스토리가 없습니다.")
            return
        
        print("\n[딥러닝 학습 과정] 시각화 생성 중...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(history_dict['loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(history_dict['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 0].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(history_dict['accuracy'], label='Train Accuracy', linewidth=2)
        axes[0, 1].plot(history_dict['val_accuracy'], label='Val Accuracy', linewidth=2)
        axes[0, 1].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Precision
        axes[1, 0].plot(history_dict['precision'], label='Train Precision', linewidth=2)
        axes[1, 0].plot(history_dict['val_precision'], label='Val Precision', linewidth=2)
        axes[1, 0].set_title('Model Precision', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # AUC
        axes[1, 1].plot(history_dict['auc'], label='Train AUC', linewidth=2)
        axes[1, 1].plot(history_dict['val_auc'], label='Val AUC', linewidth=2)
        axes[1, 1].set_title('Model AUC', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('AUC')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=VISUALIZATION_CONFIG['figure_dpi'], 
                   bbox_inches='tight')
        print(f"✓ 학습 과정 시각화 저장: {save_path}")
        plt.close()
    
    def generate_final_report(self, comparison_df):
        """최종 리포트 생성"""
        print("\n" + "="*80)
        print("최종 분석 리포트")
        print("="*80)
        
        print("\n📊 모델 성능 요약:")
        print(comparison_df.to_string(index=False))
        
        best_model = comparison_df.iloc[0]
        print(f"\n🏆 최고 성능 모델: {best_model['Model']}")
        print(f"   - Accuracy:  {best_model['Accuracy']:.4f}")
        print(f"   - Precision: {best_model['Precision']:.4f}")
        print(f"   - Recall:    {best_model['Recall']:.4f}")
        print(f"   - F1-Score:  {best_model['F1-Score']:.4f}")
        print(f"   - AUC:       {best_model['AUC']:.4f}")
        print(f"   - PR-AUC:    {best_model['PR-AUC']:.4f}")
        
        if 'Deep Learning (TensorFlow)' in comparison_df['Model'].values:
            dl_row = comparison_df[comparison_df['Model'] == 'Deep Learning (TensorFlow)'].iloc[0]
            dl_rank = comparison_df[comparison_df['Model'] == 'Deep Learning (TensorFlow)'].index[0] + 1
            print(f"\n🧠 딥러닝 모델 성능:")
            print(f"   - 순위: {dl_rank}위")
            print(f"   - F1-Score: {dl_row['F1-Score']:.4f}")
        
        print("\n" + "="*80)
        print("✅ 분석 완료!")
        print("="*80)


def evaluate_all_models(ml_trainer, dl_trainer, y_test):
    """
    모든 모델 평가 (통합 함수)
    
    Args:
        ml_trainer: MLModelTrainer 객체
        dl_trainer: DeepLearningTrainer 객체
        y_test: 테스트 타겟
    
    Returns:
        evaluator: ModelEvaluator 객체
        comparison_df: 비교 DataFrame
    """
    evaluator = ModelEvaluator(y_test)
    
    # 결과 추가
    evaluator.add_ml_results(ml_trainer)
    evaluator.add_dl_results(dl_trainer)
    
    # 비교 및 시각화
    comparison_df = evaluator.compare_models()
    evaluator.plot_comparison(comparison_df)
    evaluator.plot_roc_curves()
    evaluator.plot_confusion_matrices()
    evaluator.plot_dl_training_history(dl_trainer)
    
    # 최종 리포트
    evaluator.generate_final_report(comparison_df)
    
    return evaluator, comparison_df
