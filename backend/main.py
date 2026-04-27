"""
Customer Churn Prediction - Main Script
고객 이탈 예측 메인 실행 파일

사용법:
    python main.py                    # 샘플 데이터로 실행
    python main.py --data path.csv    # 실제 데이터로 실행
    python main.py --help             # 도움말
"""

import sys
import os
import glob
import argparse

# 프로젝트 경로 추가
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_preprocessing import DataLoader, prepare_data
from src.eda import perform_eda
from src.ml_models import train_ml_models
from src.dl_models import train_deep_learning_model
from src.evaluation import evaluate_all_models
from config import TRAINING_CONFIG, PROJECT_ROOT


def autodetect_csv():
    """프로젝트 루트의 Telco Churn CSV 를 자동 탐지"""
    candidates = sorted(glob.glob(os.path.join(PROJECT_ROOT, '*Churn*.csv')))
    return candidates[0] if candidates else None


def print_header():
    """프로젝트 헤더 출력"""
    print("\n" + "="*80)
    print(" " * 20 + "Customer Churn Prediction Project")
    print(" " * 15 + "Machine Learning & Deep Learning with TensorFlow 2.0")
    print("="*80)


def parse_arguments():
    """명령줄 인수 파싱"""
    parser = argparse.ArgumentParser(
        description='고객 이탈 예측 - 머신러닝 & 딥러닝 프로젝트'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        default=None,
        help='CSV 데이터 파일 경로 (기본: 샘플 데이터 사용)'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=TRAINING_CONFIG['epochs'],
        help=f'딥러닝 학습 에포크 수 (기본: {TRAINING_CONFIG["epochs"]})'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=TRAINING_CONFIG['batch_size'],
        help=f'배치 크기 (기본: {TRAINING_CONFIG["batch_size"]})'
    )
    
    parser.add_argument(
        '--no-visualization',
        action='store_true',
        help='시각화 생성 건너뛰기'
    )
    
    return parser.parse_args()


def main():
    """메인 실행 함수"""
    
    # 헤더 출력
    print_header()
    
    # 인수 파싱
    args = parse_arguments()

    # --data 미지정 시 프로젝트 루트의 Churn CSV 자동 탐지, 없으면 샘플 데이터
    if args.data is None:
        detected = autodetect_csv()
        if detected is not None:
            args.data = detected
            print(f"\n[자동 감지] CSV 사용: {os.path.basename(detected)}")

    # 설정 출력
    print("\n[실행 설정]")
    print(f"  데이터: {'샘플 데이터' if args.data is None else args.data}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  시각화: {'생성 안함' if args.no_visualization else '생성'}")
    
    try:
        # ============================================================
        # 1. 데이터 준비
        # ============================================================
        print("\n" + "="*80)
        print("STEP 1: 데이터 로드 및 전처리")
        print("="*80)
        
        use_sample = (args.data is None)
        X_train, X_test, y_train, y_test, preprocessor = prepare_data(
            data_path=args.data,
            use_sample=use_sample
        )
        
        # 원본 데이터 로드 (EDA용)
        if use_sample:
            loader = DataLoader()
            original_data = loader.create_sample_data()
        else:
            loader = DataLoader()
            original_data = loader.load_from_csv(args.data)
        
        # ============================================================
        # 2. 탐색적 데이터 분석 (EDA)
        # ============================================================
        print("\n" + "="*80)
        print("STEP 2: 탐색적 데이터 분석 (EDA)")
        print("="*80)
        
        perform_eda(original_data, save_visualization=not args.no_visualization)
        
        # ============================================================
        # 3. 머신러닝 모델 학습
        # ============================================================
        print("\n" + "="*80)
        print("STEP 3: 머신러닝 모델 학습")
        print("="*80)
        
        ml_trainer = train_ml_models(X_train, y_train, X_test, y_test)
        
        # ============================================================
        # 4. 딥러닝 모델 학습
        # ============================================================
        print("\n" + "="*80)
        print("STEP 4: 딥러닝 모델 학습 (TensorFlow 2.0)")
        print("="*80)
        
        dl_trainer = train_deep_learning_model(
            X_train, y_train, X_test, y_test,
            epochs=args.epochs,
            batch_size=args.batch_size
        )
        
        # ============================================================
        # 5. 모델 평가 및 비교
        # ============================================================
        print("\n" + "="*80)
        print("STEP 5: 모델 평가 및 비교")
        print("="*80)
        
        evaluator, comparison_df = evaluate_all_models(
            ml_trainer, dl_trainer, y_test
        )
        
        # ============================================================
        # 6. 결과 저장
        # ============================================================
        print("\n" + "="*80)
        print("STEP 6: 결과 저장")
        print("="*80)
        
        # CSV로 결과 저장
        import joblib
        from config import OUTPUT_PATHS
        comparison_df.to_csv(OUTPUT_PATHS['results_csv'], index=False)
        print(f"✓ 결과 CSV 저장: {OUTPUT_PATHS['results_csv']}")

        # 추론 서빙용: 베스트 ML 모델 + preprocessor 직렬화
        # (DL 이 1위면 .keras 가 이미 저장되어 있으므로 ML 차순위 모델을 베스트로 저장)
        ml_only_df = comparison_df[
            comparison_df['Model'] != 'Deep Learning (TensorFlow)'
        ]
        best_ml_name = ml_only_df.iloc[0]['Model']
        best_ml_result = ml_trainer.results[best_ml_name]
        artifact = {
            'name': best_ml_name,
            'model': best_ml_result['model'],
            'threshold': best_ml_result['threshold'],
            'metrics': {
                'f1': best_ml_result['f1'],
                'auc': best_ml_result['auc'],
                'pr_auc': best_ml_result['pr_auc'],
                'cv_f1_mean': best_ml_result['cv_f1_mean'],
            },
        }
        joblib.dump(artifact, OUTPUT_PATHS['best_model'])
        joblib.dump(preprocessor, OUTPUT_PATHS['preprocessor'])
        print(f"✓ 베스트 ML 모델 저장: {best_ml_name} → {OUTPUT_PATHS['best_model']}")
        print(f"✓ Preprocessor 저장: {OUTPUT_PATHS['preprocessor']}")
        
        # ============================================================
        # 완료
        # ============================================================
        print("\n" + "="*80)
        print("프로젝트 실행 완료! 🎉")
        print("="*80)
        print("\n생성된 파일:")
        print("  📊 churn_eda.png - 탐색적 데이터 분석")
        print("  📈 dl_training_history.png - 딥러닝 학습 과정")
        print("  📊 model_comparison.png - 모델 성능 비교")
        print("  📉 roc_curves.png - ROC 곡선")
        print("  🔢 confusion_matrices.png - 혼동 행렬")
        print("  🤖 churn_dl_model.keras - 학습된 딥러닝 모델")
        print("  📄 model_results.csv - 모델 결과 데이터")
        print(f"\n모든 결과는 {OUTPUT_PATHS['eda_plot'].rsplit('/', 1)[0]}/ 에 저장되었습니다.")
        print("="*80 + "\n")
        
        return 0
        
    except Exception as e:
        print("\n" + "="*80)
        print("오류 발생!")
        print("="*80)
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
