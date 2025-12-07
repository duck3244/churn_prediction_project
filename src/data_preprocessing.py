"""
데이터 로드 및 전처리 모듈
Data loading and preprocessing module
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from config import DATA_CONFIG, SAMPLE_DATA_CONFIG


class DataLoader:
    """데이터 로드 클래스"""
    
    def __init__(self):
        self.data = None
    
    def load_from_csv(self, filepath):
        """CSV 파일에서 데이터 로드"""
        print(f"\n[데이터 로드] {filepath}에서 데이터를 읽는 중...")
        try:
            # 다양한 인코딩 시도
            encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252']
            for encoding in encodings:
                try:
                    self.data = pd.read_csv(filepath, encoding=encoding)
                    print(f"✓ 데이터 로드 완료 ({encoding} 인코딩): {self.data.shape}")
                    break
                except UnicodeDecodeError:
                    continue
            else:
                # 모든 인코딩 실패 시 기본값 사용
                self.data = pd.read_csv(filepath)
                print(f"✓ 데이터 로드 완료: {self.data.shape}")
        except Exception as e:
            print(f"❌ 오류: 데이터 로드 실패 - {e}")
            raise
        
        return self.data
    
    def create_sample_data(self, n_samples=None):
        """샘플 데이터 생성"""
        if n_samples is None:
            n_samples = SAMPLE_DATA_CONFIG['n_samples']
        
        print(f"\n[샘플 데이터 생성] {n_samples}개의 샘플 생성 중...")
        np.random.seed(SAMPLE_DATA_CONFIG['random_state'])
        
        data = {
            'tenure': np.random.randint(1, 72, n_samples),
            'MonthlyCharges': np.random.uniform(20, 120, n_samples),
            'TotalCharges': np.random.uniform(20, 8000, n_samples),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
            'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n_samples),
            'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
            'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
        }
        
        # Churn 타겟 생성 (특성과 연관성 추가)
        churn_prob = (
            (data['Contract'] == 'Month-to-month').astype(int) * 0.3 +
            (data['tenure'] < 12).astype(int) * 0.2 +
            (data['MonthlyCharges'] > 80).astype(int) * 0.2 +
            np.random.random(n_samples) * 0.3
        )
        data['Churn'] = (churn_prob > 0.5).astype(int)
        
        self.data = pd.DataFrame(data)
        print(f"✓ 샘플 데이터 생성 완료: {self.data.shape}")
        print(f"  - Churn 비율: {self.data['Churn'].mean()*100:.2f}%")
        return self.data
    
    def get_data_info(self):
        """데이터 기본 정보 출력"""
        if self.data is None:
            print("데이터가 로드되지 않았습니다.")
            return
        
        print("\n" + "="*80)
        print("데이터 기본 정보")
        print("="*80)
        print(f"Shape: {self.data.shape}")
        print(f"\n데이터 타입:\n{self.data.dtypes}")
        print(f"\n결측치:\n{self.data.isnull().sum()}")
        
        # 숫자형 컬럼만 기술통계
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            print(f"\n기술 통계:\n{self.data[numeric_cols].describe()}")
        
        if 'Churn' in self.data.columns:
            print(f"\nChurn 분포:\n{self.data['Churn'].value_counts()}")


class DataPreprocessor:
    """데이터 전처리 클래스"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
    
    def preprocess(self, data, target_column='Churn'):
        """전체 전처리 파이프라인"""
        print("\n[데이터 전처리] 전처리 시작...")
        
        # 데이터 복사
        df = data.copy()
        
        # 초기 shape 출력
        print(f"  - 초기 데이터: {df.shape}")
        
        # customerID 제거 (있는 경우)
        if 'customerID' in df.columns:
            print("  - customerID 컬럼 제거")
            df = df.drop('customerID', axis=1)
        
        # 타겟 변수가 없으면 에러
        if target_column not in df.columns:
            raise ValueError(f"타겟 컬럼 '{target_column}'을 찾을 수 없습니다. 사용 가능한 컬럼: {df.columns.tolist()}")
        
        # 타겟 변수 먼저 처리 (오염되지 않은 상태에서)
        print(f"  - {target_column} 컬럼 처리 중...")
        y = df[target_column].copy()
        
        # 타겟 변수 변환 (Yes/No -> 1/0 또는 문자열 -> 숫자)
        if y.dtype == 'object':
            print(f"    → {target_column}을 숫자로 변환 중...")
            unique_values = y.unique()
            print(f"    → 고유값: {unique_values[:10]}")  # 처음 10개만 출력
            
            # Yes/No 매핑
            if 'Yes' in unique_values or 'No' in unique_values:
                y = y.map({'Yes': 1, 'No': 0})
                converted_count = y.notna().sum()
                print(f"    → Yes/No 변환 완료: {converted_count}개")
            
            # NaN 확인 및 제거
            if y.isnull().sum() > 0:
                print(f"    ⚠ 경고: 변환할 수 없는 값 {y.isnull().sum()}개 발견, 해당 행 제거")
                valid_idx = ~y.isnull()
                y = y[valid_idx]
                df = df[valid_idx]
        
        # 타겟 변수를 int로 명시적 변환
        y = y.astype(int)
        print(f"    ✓ {target_column} 변환 완료: {y.value_counts().to_dict()}")
        
        # 특성 분리
        X = df.drop(target_column, axis=1)
        
        # ★★★ 중요: TotalCharges를 숫자형으로 먼저 변환 ★★★
        X = self._convert_numeric_columns(X)

        # 결측치 처리
        X = self._handle_missing_values(X)

        # 범주형 변수 인코딩
        X = self._encode_categorical(X)

        # 특성 이름 저장
        self.feature_names = X.columns.tolist()

        print(f"✓ 전처리 완료: {X.shape[1]}개의 특성, {len(y)}개의 샘플")

        return X, y

    def _convert_numeric_columns(self, df):
        """숫자형으로 변환되어야 하는 컬럼을 강제로 변환"""
        print("  - 숫자형 컬럼 변환 중...")

        # TotalCharges 특별 처리
        if 'TotalCharges' in df.columns:
            print(f"    → TotalCharges 현재 타입: {df['TotalCharges'].dtype}")

            if df['TotalCharges'].dtype == 'object':
                print("    → TotalCharges를 숫자로 변환 중...")

                # 1. 공백 및 빈 문자열을 NaN으로 변환
                df['TotalCharges'] = df['TotalCharges'].replace(r'^\s*$', np.nan, regex=True)
                df['TotalCharges'] = df['TotalCharges'].replace('', np.nan)

                # 2. 숫자가 아닌 값들을 강제로 NaN으로 변환
                df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

                missing_count = df['TotalCharges'].isnull().sum()
                print(f"    → 변환 후 결측치: {missing_count}개")

                # 3. tenure가 0이면 TotalCharges도 0으로 설정
                if 'tenure' in df.columns:
                    zero_tenure_mask = (df['tenure'] == 0)
                    zero_count = zero_tenure_mask.sum()
                    if zero_count > 0:
                        df.loc[zero_tenure_mask, 'TotalCharges'] = 0
                        print(f"    → tenure=0인 {zero_count}개 행의 TotalCharges를 0으로 설정")

                print(f"    ✓ TotalCharges 변환 완료: {df['TotalCharges'].dtype}")

        # 다른 숫자형 컬럼도 확인
        numeric_like_columns = ['MonthlyCharges', 'tenure', 'SeniorCitizen']
        for col in numeric_like_columns:
            if col in df.columns and df[col].dtype == 'object':
                print(f"    → {col}을 숫자로 변환 중...")
                df[col] = pd.to_numeric(df[col], errors='coerce')

        return df

    def _handle_missing_values(self, df):
        """결측치 처리"""
        print("  - 결측치 처리 중...")

        initial_missing = df.isnull().sum().sum()
        if initial_missing == 0:
            print("    ✓ 결측치 없음")
            return df

        print(f"    → 총 {initial_missing}개의 결측치 발견")

        # TotalCharges 결측치 처리
        if 'TotalCharges' in df.columns and df['TotalCharges'].isnull().sum() > 0:
            missing_count = df['TotalCharges'].isnull().sum()
            median_val = df['TotalCharges'].median()
            df['TotalCharges'].fillna(median_val, inplace=True)
            print(f"    → TotalCharges: {missing_count}개를 중앙값({median_val:.2f})으로 대체")

        # 다른 숫자형 컬럼의 결측치 처리
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                median_val = df[col].median()
                count = df[col].isnull().sum()
                df[col].fillna(median_val, inplace=True)
                print(f"    → {col}: {count}개를 중앙값({median_val:.2f})으로 대체")

        # 범주형 컬럼의 결측치 처리
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown'
                count = df[col].isnull().sum()
                df[col].fillna(mode_val, inplace=True)
                print(f"    → {col}: {count}개를 최빈값({mode_val})으로 대체")

        final_missing = df.isnull().sum().sum()
        print(f"    ✓ 결측치 처리 완료 ({initial_missing} → {final_missing}개)")

        return df

    def _encode_categorical(self, X):
        """범주형 변수 인코딩"""
        print("  - 범주형 변수 인코딩 중...")

        categorical_cols = X.select_dtypes(include=['object']).columns

        if len(categorical_cols) == 0:
            print("    ✓ 범주형 변수 없음")
            return X

        print(f"    → {len(categorical_cols)}개의 범주형 변수 발견: {list(categorical_cols)}")

        for col in categorical_cols:
            unique_values = X[col].nunique()

            if unique_values == 2:
                # 이진 변수는 Label Encoding
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.label_encoders[col] = le
                print(f"    → {col}: Label Encoding (2개 값)")
            else:
                # 다중 범주는 One-Hot Encoding
                print(f"    → {col}: One-Hot Encoding ({unique_values}개 값)")
                X = pd.get_dummies(X, columns=[col], prefix=col, drop_first=True)

        print(f"  ✓ 인코딩 완료: 최종 {X.shape[1]}개 특성")

        return X

    def split_data(self, X, y, test_size=None, random_state=None):
        """데이터 분할"""
        if test_size is None:
            test_size = DATA_CONFIG['test_size']
        if random_state is None:
            random_state = DATA_CONFIG['random_state']

        print(f"\n[데이터 분할] Train/Test 분할 중 (test_size={test_size})...")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"✓ Train set: {X_train.shape}")
        print(f"✓ Test set: {X_test.shape}")
        print(f"  - Train Churn 비율: {y_train.mean()*100:.2f}%")
        print(f"  - Test Churn 비율: {y_test.mean()*100:.2f}%")

        return X_train, X_test, y_train, y_test

    def scale_features(self, X_train, X_test):
        """특성 스케일링"""
        print("\n[특성 스케일링] StandardScaler 적용 중...")

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print("✓ 스케일링 완료")

        return X_train_scaled, X_test_scaled

    def get_feature_names(self):
        """특성 이름 반환"""
        return self.feature_names


def prepare_data(data_path=None, use_sample=True):
    """
    데이터 준비 및 전처리 (통합 함수)

    Args:
        data_path: CSV 파일 경로 (None이면 샘플 데이터 사용)
        use_sample: 샘플 데이터 사용 여부

    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test, preprocessor
    """
    # 데이터 로드
    loader = DataLoader()

    if use_sample or data_path is None:
        data = loader.create_sample_data()
    else:
        data = loader.load_from_csv(data_path)

    # 데이터 정보 출력
    loader.get_data_info()

    # 전처리
    preprocessor = DataPreprocessor()
    X, y = preprocessor.preprocess(data)

    # 데이터 분할
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)

    # 스케일링
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, preprocessor