"""프로젝트 공통 함수: 데이터 로드·정제, 전처리 파이프라인, 모델, 교차검증 평가."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.metrics import make_scorer, fbeta_score, precision_score, recall_score, f1_score, accuracy_score, average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTENC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'E Commerce Dataset.xlsx'
RESULTS = ROOT / 'results'
SEED = 42
TARGET = 'Churn'

NUM_COLS = ['Tenure', 'CityTier', 'WarehouseToHome', 'HourSpendOnApp', 'NumberOfDeviceRegistered',
            'SatisfactionScore', 'NumberOfAddress', 'Complain', 'OrderAmountHikeFromlastYear',
            'CouponUsed', 'OrderCount', 'DaySinceLastOrder', 'CashbackAmount']
CAT_COLS = ['PreferredLoginDevice', 'PreferredPaymentMode', 'Gender', 'PreferedOrderCat', 'MaritalStatus']
NA_COLS = ['Tenure', 'WarehouseToHome', 'HourSpendOnApp', 'OrderAmountHikeFromlastYear',
           'CouponUsed', 'OrderCount', 'DaySinceLastOrder']

# 같은 의미인데 표기만 다른 범주 통일
LABEL_MAP = {
    'PreferredLoginDevice': {'Phone': 'Mobile Phone'},
    'PreferredPaymentMode': {'CC': 'Credit Card', 'COD': 'Cash on Delivery'},
    'PreferedOrderCat': {'Mobile': 'Mobile Phone'},
}


def load_raw():
    return pd.read_excel(DATA, sheet_name='E Comm')


def clean(df):
    """표기 통일 → CustomerID 제외 → (ID 외) 완전 중복 행 제거. 결측은 여기서 채우지 않음(누수 방지)."""
    out = df.copy()
    for col, mp in LABEL_MAP.items():
        out[col] = out[col].replace(mp)
    out = out.drop(columns='CustomerID')
    out = out.drop_duplicates(keep='first').reset_index(drop=True)
    return out


def split(df, test_size=0.2):
    X, y = df.drop(columns=TARGET), df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def add_features(X):
    """도전 C: 의미가 분명한 파생 변수 + 결측 여부 플래그(결측이 이탈과 관련 있음)."""
    X = X.copy()
    X['CashbackPerOrder'] = X['CashbackAmount'] / X['OrderCount']
    X['CouponPerOrder'] = X['CouponUsed'] / X['OrderCount']
    X['IsNewCustomer'] = (X['Tenure'] <= 1).astype(float).where(X['Tenure'].notna())
    X['LowSatisfaction_Complain'] = ((X['SatisfactionScore'] <= 2) & (X['Complain'] == 1)).astype(int)
    return X


FE_NUM = ['CashbackPerOrder', 'CouponPerOrder', 'IsNewCustomer', 'LowSatisfaction_Complain']


# ---------------- 전처리 ----------------
def _impute_encode(num_cols, cat_cols):
    """1단계: 수치형 중앙값 대체(+결측 플래그), 범주형 최빈값 대체 후 정수 인코딩. 출력 순서 = [수치, 플래그, 범주]."""
    return ColumnTransformer([
        ('num', SimpleImputer(strategy='median', add_indicator=True), num_cols),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))]), cat_cols),
    ], verbose_feature_names_out=False)


def _scale_onehot(n_cont, n_cat):
    """2단계: 연속형(수치+플래그) 표준화, 범주형 원-핫."""
    return ColumnTransformer([
        ('cont', StandardScaler(), list(range(n_cont))),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), list(range(n_cont, n_cont + n_cat))),
    ])


def n_indicators(X, num_cols):
    return int(X[num_cols].isna().any().sum())


def make_pipeline(model, sampler=None, num_cols=NUM_COLS, cat_cols=CAT_COLS, X_ref=None):
    """[대체·인코딩] → (샘플러, 학습 fold에만 적용) → [표준화·원핫] → 모델."""
    n_flag = n_indicators(X_ref, num_cols) if X_ref is not None else len([c for c in NA_COLS if c in num_cols])
    n_cont = len(num_cols) + n_flag
    steps = [('impute', _impute_encode(num_cols, cat_cols))]
    if sampler is not None:
        steps.append(('sampler', sampler))
    steps += [('encode', _scale_onehot(n_cont, len(cat_cols))), ('model', model)]
    return Pipeline(steps)


def make_sampler(kind, ratio, n_num, n_flag, n_cat):
    """ratio = 이탈:비이탈 = 1:k → sampling_strategy = 1/k (소수/다수 비율)."""
    if kind == 'RUS':
        return RandomUnderSampler(sampling_strategy=ratio, random_state=SEED)
    if kind == 'SMOTENC':
        cat_idx = list(range(n_num, n_num + n_flag + n_cat))  # 결측 플래그(0/1)와 범주형은 보간하지 않음
        return SMOTENC(categorical_features=cat_idx, sampling_strategy=ratio, k_neighbors=5, random_state=SEED)
    raise ValueError(kind)


# ---------------- 모델 ----------------
def base_models(pos_weight=None):
    """pos_weight가 주어지면 Class Weight 버전."""
    cw = 'balanced' if pos_weight else None
    return {
        'LogisticRegression': LogisticRegression(max_iter=2000, class_weight=cw, random_state=SEED),
        'DecisionTree': DecisionTreeClassifier(max_depth=6, class_weight=cw, random_state=SEED),
        'RandomForest': RandomForestClassifier(n_estimators=300, class_weight=cw, n_jobs=-1, random_state=SEED),
        'XGBoost': XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=5, eval_metric='logloss',
                                 scale_pos_weight=pos_weight or 1.0, n_jobs=2, random_state=SEED, verbosity=0),
        'LightGBM': LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                   scale_pos_weight=pos_weight or 1.0, random_state=SEED, verbose=-1, n_jobs=2),
    }


# ---------------- 평가 ----------------
f2_scorer = make_scorer(fbeta_score, beta=2)
SCORING = {
    'accuracy': 'accuracy', 'precision': 'precision', 'recall': 'recall', 'f1': 'f1', 'f2': f2_scorer,
    'pr_auc': 'average_precision', 'roc_auc': 'roc_auc',
}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def cv_eval(pipe, X, y, cv=CV):
    r = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=1)
    return {k: float(np.mean(r[f'test_{k}'])) for k in SCORING} | {'f2_std': float(np.std(r['test_f2']))}


def test_metrics(y_true, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {'accuracy': accuracy_score(y_true, pred), 'precision': precision_score(y_true, pred, zero_division=0),
            'recall': recall_score(y_true, pred), 'f1': f1_score(y_true, pred), 'f2': fbeta_score(y_true, pred, beta=2),
            'pr_auc': average_precision_score(y_true, proba), 'roc_auc': roc_auc_score(y_true, proba)}
