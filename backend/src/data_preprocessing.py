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
            encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252']
            for encoding in encodings:
                try:
                    self.data = pd.read_csv(filepath, encoding=encoding)
                    print(f"✓ 데이터 로드 완료 ({encoding} 인코딩): {self.data.shape}")
                    break
                except UnicodeDecodeError:
                    continue
            else:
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

        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            print(f"\n기술 통계:\n{self.data[numeric_cols].describe()}")

        if 'Churn' in self.data.columns:
            print(f"\nChurn 분포:\n{self.data['Churn'].value_counts()}")


class DataPreprocessor:
    """
    데이터 전처리 클래스 (sklearn 스타일 fit/transform)

    데이터 누수 방지를 위해 결측치 통계와 인코더는 train 에서만 fit 하고
    test 에는 transform 만 적용한다.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.numeric_medians = {}
        self.categorical_modes = {}
        self.train_columns = None
        self.feature_names = None

    def prepare_raw(self, data, target_column='Churn'):
        """
        누수 없는 사전 처리: customerID 제거, 타겟 분리/변환, dtype 강제 변환.

        분할 전에 안전하게 수행 가능한 것만 한다.
        결측치 대치/범주형 인코딩은 분할 후 fit_transform/transform 에서 수행.
        """
        print("\n[데이터 전처리] 사전 처리 (누수 없음)...")
        df = data.copy()
        print(f"  - 초기 데이터: {df.shape}")

        if 'customerID' in df.columns:
            print("  - customerID 컬럼 제거")
            df = df.drop('customerID', axis=1)

        if target_column not in df.columns:
            raise ValueError(
                f"타겟 컬럼 '{target_column}'을 찾을 수 없습니다. "
                f"사용 가능한 컬럼: {df.columns.tolist()}"
            )

        print(f"  - {target_column} 컬럼 처리 중...")
        y = df[target_column].copy()

        if y.dtype == 'object':
            unique_values = y.unique()
            print(f"    → 고유값: {unique_values[:10]}")

            if 'Yes' in unique_values or 'No' in unique_values:
                y = y.map({'Yes': 1, 'No': 0})
                print(f"    → Yes/No 변환 완료: {y.notna().sum()}개")

            if y.isnull().sum() > 0:
                print(f"    ⚠ 변환 불가 값 {y.isnull().sum()}개 — 해당 행 제거")
                valid_idx = ~y.isnull()
                y = y[valid_idx]
                df = df[valid_idx]

        y = y.astype(int)
        print(f"    ✓ {target_column} 분포: {y.value_counts().to_dict()}")

        X = df.drop(target_column, axis=1)
        X = self._convert_numeric_columns(X)
        X = self._engineer_features(X)

        return X, y

    def _engineer_features(self, df):
        """
        도메인 기반 파생 변수 추가 (행 단위 결정적 변환 — 누수 없음).
        Telco 컬럼이 일부만 존재하는 경우(샘플 데이터)도 안전하게 동작.
        """
        print("  - 특성 엔지니어링 중...")

        # 부가 서비스 'Yes' 카운트
        service_cols = [
            'PhoneService', 'OnlineSecurity', 'OnlineBackup',
            'DeviceProtection', 'TechSupport',
            'StreamingTV', 'StreamingMovies',
        ]
        present_services = [c for c in service_cols if c in df.columns]
        if present_services:
            df['num_services'] = sum(
                (df[c] == 'Yes').astype(int) for c in present_services
            )
            print(f"    → num_services ({len(present_services)}개 컬럼 합산)")

        # 평균 월 지출 (계약 변경/할인 효과 캡처)
        if 'TotalCharges' in df.columns and 'tenure' in df.columns:
            df['avg_monthly'] = df['TotalCharges'] / df['tenure'].clip(lower=1)
            print("    → avg_monthly = TotalCharges / max(tenure, 1)")

        # tenure 그룹 (비선형성)
        if 'tenure' in df.columns:
            df['tenure_group'] = pd.cut(
                df['tenure'],
                bins=[-0.1, 12, 24, 48, float('inf')],
                labels=['0-12', '13-24', '25-48', '49+'],
            ).astype(str)
            print("    → tenure_group (4 buckets)")

        # 자동 결제 여부 (Telco PaymentMethod 에 'automatic' 포함)
        if 'PaymentMethod' in df.columns:
            df['is_auto_payment'] = df['PaymentMethod'].astype(str) \
                .str.contains('automatic', case=False, na=False).astype(int)
            print("    → is_auto_payment")

        # 인터넷 가입 여부
        if 'InternetService' in df.columns:
            df['has_internet'] = (df['InternetService'] != 'No').astype(int)
            print("    → has_internet")

        return df

    def split_data(self, X, y, test_size=None, random_state=None):
        """데이터 분할"""
        if test_size is None:
            test_size = DATA_CONFIG['test_size']
        if random_state is None:
            random_state = DATA_CONFIG['random_state']

        print(f"\n[데이터 분할] Train/Test 분할 (test_size={test_size})...")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"✓ Train set: {X_train.shape}")
        print(f"✓ Test set: {X_test.shape}")
        print(f"  - Train Churn 비율: {y_train.mean()*100:.2f}%")
        print(f"  - Test Churn 비율: {y_test.mean()*100:.2f}%")

        return X_train, X_test, y_train, y_test

    def fit_transform(self, X_train):
        """Train 에서 결측 통계/인코더 fit 후 변환"""
        print("\n[전처리 fit_transform] Train 데이터 학습 중...")
        X = X_train.copy()

        X = self._fit_impute(X)
        X = self._fit_encode(X)

        self.train_columns = X.columns.tolist()
        self.feature_names = self.train_columns
        print(f"✓ Train 변환 완료: {X.shape}")
        return X

    def transform(self, X_test):
        """Test 에 fit된 통계/인코더 적용"""
        if self.train_columns is None:
            raise RuntimeError("fit_transform()을 먼저 호출하세요.")

        print("\n[전처리 transform] Test 데이터 변환 중...")
        X = X_test.copy()

        X = self._apply_impute(X)
        X = self._apply_encode(X)

        # train 과 동일한 컬럼 순서/구성으로 정렬 (없는 OneHot 컬럼은 0)
        X = X.reindex(columns=self.train_columns, fill_value=0)

        print(f"✓ Test 변환 완료: {X.shape}")
        return X

    def _convert_numeric_columns(self, df):
        """숫자형으로 변환되어야 하는 컬럼을 강제로 변환 (행 단위 결정적 변환)"""
        print("  - 숫자형 컬럼 변환 중...")

        if 'TotalCharges' in df.columns and df['TotalCharges'].dtype == 'object':
            df['TotalCharges'] = df['TotalCharges'].replace(r'^\s*$', np.nan, regex=True)
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

            if 'tenure' in df.columns:
                zero_tenure_mask = (df['tenure'] == 0)
                zero_count = int(zero_tenure_mask.sum())
                if zero_count > 0:
                    df.loc[zero_tenure_mask, 'TotalCharges'] = 0
                    print(f"    → tenure=0인 {zero_count}개 행의 TotalCharges=0 설정")

            print(f"    ✓ TotalCharges → {df['TotalCharges'].dtype}")

        for col in ['MonthlyCharges', 'tenure', 'SeniorCitizen']:
            if col in df.columns and df[col].dtype == 'object':
                df[col] = pd.to_numeric(df[col], errors='coerce')
                print(f"    → {col} → numeric")

        return df

    def _fit_impute(self, df):
        """Train 에서 median/mode 계산 후 적용"""
        print("  - 결측치 처리 (train 통계로 fit)...")
        self.numeric_medians = {}
        self.categorical_modes = {}

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            median_val = df[col].median()
            self.numeric_medians[col] = median_val
            if df[col].isnull().any():
                count = int(df[col].isnull().sum())
                df[col] = df[col].fillna(median_val)
                print(f"    → {col}: {count}개를 median({median_val:.2f})으로 대체")

        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            mode_series = df[col].mode()
            mode_val = mode_series[0] if len(mode_series) > 0 else 'Unknown'
            self.categorical_modes[col] = mode_val
            if df[col].isnull().any():
                count = int(df[col].isnull().sum())
                df[col] = df[col].fillna(mode_val)
                print(f"    → {col}: {count}개를 mode({mode_val})으로 대체")

        return df

    def _apply_impute(self, df):
        """Train 에서 학습한 median/mode 로 test 의 결측 처리"""
        for col, median_val in self.numeric_medians.items():
            if col in df.columns:
                df[col] = df[col].fillna(median_val)

        for col, mode_val in self.categorical_modes.items():
            if col in df.columns:
                df[col] = df[col].fillna(mode_val)

        return df

    def _fit_encode(self, df):
        """Train 에서 LabelEncoder fit + One-Hot 컬럼 학습"""
        print("  - 범주형 인코딩 (train 으로 fit)...")
        self.label_encoders = {}

        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        if not categorical_cols:
            print("    ✓ 범주형 변수 없음")
            return df

        # 이진은 LabelEncoder, 다중은 One-Hot
        binary_cols = [c for c in categorical_cols if df[c].nunique() == 2]
        multi_cols = [c for c in categorical_cols if df[c].nunique() > 2]

        for col in binary_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
            print(f"    → {col}: Label Encoding")

        if multi_cols:
            df = pd.get_dummies(df, columns=multi_cols, drop_first=True)
            for col in multi_cols:
                print(f"    → {col}: One-Hot Encoding")

        print(f"  ✓ 인코딩 완료: 최종 {df.shape[1]}개 특성")
        return df

    def _apply_encode(self, df):
        """fit 된 인코더로 test 변환"""
        for col, le in self.label_encoders.items():
            if col not in df.columns:
                continue
            # train 에 없던 값은 mode 로 치환 (LabelEncoder 는 unseen 처리 안함)
            mode_val = self.categorical_modes.get(col)
            known = set(le.classes_)
            df[col] = df[col].astype(str).where(df[col].astype(str).isin(known), str(mode_val))
            df[col] = le.transform(df[col].astype(str))

        # 남은 object 컬럼 = 다중 범주형 → One-Hot
        remaining_object = df.select_dtypes(include=['object']).columns.tolist()
        if remaining_object:
            df = pd.get_dummies(df, columns=remaining_object, drop_first=True)

        return df

    def scale_features(self, X_train, X_test):
        """특성 스케일링 — train 에서 fit, test 에 transform"""
        print("\n[특성 스케일링] StandardScaler 적용 중...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        print("✓ 스케일링 완료")
        return X_train_scaled, X_test_scaled

    def transform_inference(self, raw_df):
        """
        예측용 변환: target 없이 raw 입력 한 건/여러 건을 fit 된 파이프라인으로 처리.
        반환: scaler 까지 적용된 numpy 배열.
        """
        if self.train_columns is None:
            raise RuntimeError("학습이 완료된 preprocessor 가 필요합니다.")

        df = raw_df.copy()
        if 'customerID' in df.columns:
            df = df.drop('customerID', axis=1)
        df = self._convert_numeric_columns(df)
        df = self._engineer_features(df)
        df = self._apply_impute(df)
        df = self._apply_encode(df)
        df = df.reindex(columns=self.train_columns, fill_value=0)
        return self.scaler.transform(df)

    def get_feature_names(self):
        """특성 이름 반환"""
        return self.feature_names


def prepare_data(data_path=None, use_sample=True):
    """
    데이터 준비 및 전처리 (통합 함수)

    누수 방지를 위해 train/test 분할을 결측치 대치/인코딩보다 먼저 수행한다.

    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test, preprocessor
    """
    loader = DataLoader()

    if use_sample or data_path is None:
        data = loader.create_sample_data()
    else:
        data = loader.load_from_csv(data_path)

    loader.get_data_info()

    preprocessor = DataPreprocessor()

    # 1. 누수 없는 사전 처리 (target/customerID/numeric dtype)
    X, y = preprocessor.prepare_raw(data)

    # 2. 분할
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)

    # 3. train 에서 fit, test 에 transform
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    # 4. 스케일링
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, preprocessor
