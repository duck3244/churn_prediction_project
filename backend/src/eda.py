"""
탐색적 데이터 분석(EDA) 모듈
Exploratory Data Analysis module
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import VISUALIZATION_CONFIG, OUTPUT_PATHS


class ExploratoryAnalyzer:
    """탐색적 데이터 분석 클래스"""
    
    def __init__(self, data):
        self.data = data
        self._setup_visualization()
    
    def _setup_visualization(self):
        """시각화 설정"""
        plt.style.use(VISUALIZATION_CONFIG['style'])
        sns.set_palette(VISUALIZATION_CONFIG['palette'])
    
    def analyze_basic_info(self):
        """기본 정보 분석"""
        print("\n" + "="*80)
        print("탐색적 데이터 분석 (EDA)")
        print("="*80)
        
        print("\n[1] 데이터 구조")
        print(f"Shape: {self.data.shape}")
        print(f"Columns: {self.data.columns.tolist()}")
        
        print("\n[2] 데이터 타입")
        print(self.data.dtypes)
        
        print("\n[3] 결측치 확인")
        missing = self.data.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("결측치 없음")
        
        print("\n[4] 기술 통계")
        print(self.data.describe())
    
    def analyze_target(self, target_column='Churn'):
        """타겟 변수 분석"""
        if target_column not in self.data.columns:
            print(f"Warning: '{target_column}' 컬럼을 찾을 수 없습니다.")
            return
        
        print(f"\n[5] 타겟 변수 ({target_column}) 분석")
        counts = self.data[target_column].value_counts()
        print(f"\n분포:\n{counts}")
        
        ratio = counts / len(self.data) * 100
        print(f"\n비율:\n{ratio}")
        
        # 불균형 확인
        if len(counts) == 2:
            imbalance_ratio = max(ratio) / min(ratio)
            if imbalance_ratio > 2:
                print(f"\n⚠ 클래스 불균형 감지! (비율: {imbalance_ratio:.2f}:1)")
            else:
                print(f"\n✓ 클래스 균형 양호 (비율: {imbalance_ratio:.2f}:1)")
    
    def analyze_correlations(self, target_column='Churn'):
        """상관관계 분석"""
        print("\n[6] 상관관계 분석")
        
        # 숫자형 변수만 선택
        numeric_cols = self.data.select_dtypes(include=['float64', 'int64']).columns
        
        if len(numeric_cols) > 1:
            corr_matrix = self.data[numeric_cols].corr()
            
            # 타겟 변수와의 상관관계
            if target_column in numeric_cols:
                target_corr = corr_matrix[target_column].sort_values(ascending=False)
                print(f"\n{target_column}와의 상관관계:")
                print(target_corr)
        else:
            print("숫자형 변수가 충분하지 않습니다.")
    
    def visualize_all(self, save_path=None):
        """전체 시각화"""
        print("\n[7] 데이터 시각화 생성 중...")
        
        if save_path is None:
            save_path = OUTPUT_PATHS['eda_plot']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Churn 분포
        if 'Churn' in self.data.columns:
            self._plot_churn_distribution(axes[0, 0])
        
        # 2. Tenure vs Churn
        if 'tenure' in self.data.columns and 'Churn' in self.data.columns:
            self._plot_tenure_analysis(axes[0, 1])
        
        # 3. Monthly Charges vs Churn
        if 'MonthlyCharges' in self.data.columns and 'Churn' in self.data.columns:
            self._plot_charges_analysis(axes[1, 0])
        
        # 4. Contract Type vs Churn
        if 'Contract' in self.data.columns and 'Churn' in self.data.columns:
            self._plot_contract_analysis(axes[1, 1])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=VISUALIZATION_CONFIG['figure_dpi'], bbox_inches='tight')
        print(f"✓ 시각화 저장 완료: {save_path}")
        plt.close()
    
    def _plot_churn_distribution(self, ax):
        """Churn 분포 시각화"""
        counts = self.data['Churn'].value_counts()
        colors = ['green', 'red']
        ax.bar(counts.index, counts.values, color=colors, alpha=0.7, edgecolor='black')
        ax.set_title('Churn Distribution', fontsize=14, fontweight='bold')
        ax.set_xlabel('Churn (0: No, 1: Yes)')
        ax.set_ylabel('Count')
        ax.set_xticks([0, 1])
        
        # 비율 표시
        for i, v in enumerate(counts.values):
            ax.text(i, v + 50, f'{v}\n({v/len(self.data)*100:.1f}%)', 
                   ha='center', va='bottom', fontweight='bold')
    
    def _plot_tenure_analysis(self, ax):
        """Tenure 분석 시각화"""
        self.data.boxplot(column='tenure', by='Churn', ax=ax)
        ax.set_title('Tenure by Churn Status', fontsize=14, fontweight='bold')
        ax.set_xlabel('Churn')
        ax.set_ylabel('Tenure (months)')
        plt.sca(ax)
        plt.xticks([1, 2], ['Not Churned', 'Churned'])
    
    def _plot_charges_analysis(self, ax):
        """Monthly Charges 분석 시각화"""
        self.data.boxplot(column='MonthlyCharges', by='Churn', ax=ax)
        ax.set_title('Monthly Charges by Churn Status', fontsize=14, fontweight='bold')
        ax.set_xlabel('Churn')
        ax.set_ylabel('Monthly Charges ($)')
        plt.sca(ax)
        plt.xticks([1, 2], ['Not Churned', 'Churned'])
    
    def _plot_contract_analysis(self, ax):
        """Contract Type 분석 시각화"""
        crosstab = pd.crosstab(self.data['Contract'], self.data['Churn'])
        crosstab.plot(kind='bar', ax=ax, stacked=True, 
                     color=['green', 'red'], alpha=0.7, edgecolor='black')
        ax.set_title('Contract Type vs Churn', fontsize=14, fontweight='bold')
        ax.set_xlabel('Contract Type')
        ax.set_ylabel('Count')
        ax.legend(['Not Churned', 'Churned'], loc='upper right')
        ax.tick_params(axis='x', rotation=45)
    
    def generate_report(self):
        """EDA 리포트 생성"""
        print("\n" + "="*80)
        print("EDA 리포트 요약")
        print("="*80)
        
        print(f"\n데이터 크기: {self.data.shape[0]} rows × {self.data.shape[1]} columns")
        
        # 변수 타입 요약
        print(f"\n변수 타입:")
        print(f"  - 숫자형: {len(self.data.select_dtypes(include=['float64', 'int64']).columns)}개")
        print(f"  - 범주형: {len(self.data.select_dtypes(include=['object']).columns)}개")
        
        # 결측치 요약
        missing_total = self.data.isnull().sum().sum()
        print(f"\n결측치: {missing_total}개")
        
        # Churn 요약
        if 'Churn' in self.data.columns:
            # Churn이 Yes/No 문자열인 경우 처리
            if self.data['Churn'].dtype == 'object':
                churn_yes = (self.data['Churn'] == 'Yes').sum()
                churn_total = len(self.data['Churn'])
                churn_rate = (churn_yes / churn_total) * 100
            else:
                churn_rate = self.data['Churn'].mean() * 100
            print(f"\nChurn Rate: {churn_rate:.2f}%")

        print("\n" + "="*80)


def perform_eda(data, save_visualization=True):
    """
    탐색적 데이터 분석 수행 (통합 함수)

    Args:
        data: 분석할 데이터프레임
        save_visualization: 시각화 저장 여부

    Returns:
        analyzer: ExploratoryAnalyzer 객체
    """
    analyzer = ExploratoryAnalyzer(data)

    # 분석 수행
    analyzer.analyze_basic_info()
    analyzer.analyze_target()
    analyzer.analyze_correlations()

    # 시각화
    if save_visualization:
        analyzer.visualize_all()

    # 리포트 생성
    analyzer.generate_report()

    return analyzer