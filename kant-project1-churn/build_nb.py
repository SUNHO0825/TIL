"""노트북 생성 스크립트. MD 딕셔너리의 해석 텍스트는 실행 결과를 확인한 뒤 작성."""
import json, nbformat as nbf
from pathlib import Path

MD = json.loads(Path('md_notes.json').read_text()) if Path('md_notes.json').exists() else {}

def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
    out = []
    for c in cells:
        if c.startswith('md:'):
            out.append(nbf.v4.new_markdown_cell(c[3:]))
        elif c.startswith('note:'):
            key = c[5:]
            out.append(nbf.v4.new_markdown_cell(MD.get(key, f'_(해석: {key})_')))
        else:
            out.append(nbf.v4.new_code_cell(c))
    n.cells = out
    return n

SETUP = """import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))   # notebooks/ 에서 실행
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.churn_utils import *
pd.set_option('display.float_format', lambda v: f'{v:.4f}')
RESULTS.mkdir(exist_ok=True); (RESULTS / 'figures').mkdir(exist_ok=True)
sns.set_theme(style='whitegrid')"""

# ======================================================= 01 EDA
nb1 = [
"md:# 01. 문제 정의 · 데이터 이해 · 품질 점검\n\n**프로젝트**: 이커머스 고객 이탈 예측 (불균형 이진 분류)\n\n이 노트북은 STEP 1(문제 정의), STEP 2(데이터 이해·탐색), STEP 4의 품질 점검 부분을 다룹니다.",
"note:problem",
SETUP,
"md:## 1. 데이터 구조",
"""raw = load_raw()
print(raw.shape)
info = pd.DataFrame({'dtype': raw.dtypes.astype(str), 'n_missing': raw.isna().sum(),
                     'missing_%': (raw.isna().mean() * 100).round(2), 'n_unique': raw.nunique()})
info""",
"raw.describe().T",
"md:## 2. Target 클래스 분포",
"""cnt = raw[TARGET].value_counts().sort_index()
dist = pd.DataFrame({'count': cnt, 'ratio_%': (cnt / cnt.sum() * 100).round(2)}, index=[0, 1])
dist.index = ['0 (비이탈)', '1 (이탈)']
print(f'불균형 비율(IR) = 비이탈/이탈 = {cnt[0] / cnt[1]:.2f}')
display(dist)
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.bar(['Non-churn (0)', 'Churn (1)'], cnt.values, color=['#8da0cb', '#fc8d62'])
for i, v in enumerate(cnt.values):
    ax.text(i, v, f'{v:,}\\n({v / cnt.sum():.1%})', ha='center', va='bottom')
ax.set_title('Target distribution'); ax.set_ylim(0, cnt.max() * 1.2)
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'class_distribution.png', dpi=120); plt.show()""",
"note:class",
"md:## 3. 데이터 품질 점검\n### 3-1. 범주형 표기 불일치",
"""for c in CAT_COLS:
    print(c, raw[c].value_counts().to_dict())""",
"note:labels",
"md:### 3-2. 중복 데이터",
"""feat = raw.drop(columns='CustomerID')
print('CustomerID 중복:', raw['CustomerID'].duplicated().sum())
print('CustomerID 제외 완전 중복 행:', feat.duplicated().sum())
grp = feat[feat.duplicated(keep=False)].groupby(list(feat.columns.drop(TARGET)), dropna=False)[TARGET].nunique()
print('같은 특성인데 Churn이 다른 그룹:', int((grp > 1).sum()))
# 표기 통일 후 다시 확인
cleaned_tmp = raw.copy()
for col, mp in LABEL_MAP.items():
    cleaned_tmp[col] = cleaned_tmp[col].replace(mp)
print('표기 통일 후 완전 중복 행:', cleaned_tmp.drop(columns='CustomerID').duplicated().sum())""",
"md:**(참고) 중복을 남기면 성능이 얼마나 부풀까?** 같은 행이 학습 fold와 검증 fold 양쪽에 들어가면 모델이 '외운 답'으로 맞히게 됩니다. **Test는 쓰지 않고**, 각 데이터의 Train 부분(80%)에서 같은 모델·같은 5-Fold CV로 비교합니다.",
"""from lightgbm import LGBMClassifier
def train_cv(df_):
    Xa, _, ya, _ = split(df_)          # Test 20%는 사용하지 않음
    p = make_pipeline(LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=SEED, verbose=-1), X_ref=Xa)
    return cv_eval(p, Xa, ya)
with_dup = cleaned_tmp.drop(columns='CustomerID')
no_dup = clean(raw)
leak = pd.DataFrame({'중복 유지': train_cv(with_dup), '중복 제거': train_cv(no_dup)}).T
leak.insert(0, 'n_rows', [len(with_dup), len(no_dup)])
leak[['n_rows', 'precision', 'recall', 'f1', 'f2', 'pr_auc']]""",
"note:dups",
"md:### 3-3. 결측치: 분포와 이탈률",
"""na = pd.DataFrame({
    'n_missing': raw[NA_COLS].isna().sum(),
    'missing_%': (raw[NA_COLS].isna().mean() * 100).round(2),
    'churn_if_missing': [raw.loc[raw[c].isna(), TARGET].mean() for c in NA_COLS],
    'churn_if_present': [raw.loc[raw[c].notna(), TARGET].mean() for c in NA_COLS]})
print('행당 결측 개수 분포:', raw.isna().sum(axis=1).value_counts().to_dict())
na""",
"note:missing",
"md:### 3-4. 이상치",
"""num_desc = raw[NUM_COLS].describe(percentiles=[.01, .5, .99]).T[['min', '1%', '50%', '99%', 'max']]
display(num_desc)
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for ax, c in zip(axes.ravel(), ['WarehouseToHome', 'Tenure', 'NumberOfAddress', 'CouponUsed', 'OrderCount', 'DaySinceLastOrder', 'CashbackAmount', 'HourSpendOnApp']):
    sns.boxplot(data=raw, x=TARGET, y=c, ax=ax, palette=['#8da0cb', '#fc8d62']); ax.set_title(c)
plt.tight_layout(); plt.show()
print('WarehouseToHome 상위 5개:', sorted(raw['WarehouseToHome'].dropna())[-5:])""",
"note:outlier",
"md:### 3-5. 데이터 누수 가능성 검토",
"note:leakage",
"md:## 4. 주요 변수와 이탈의 관계",
"""df = clean(raw)
print('정제 후:', df.shape, '| 이탈률', round(df[TARGET].mean(), 4))
num_cmp = df.groupby(TARGET)[NUM_COLS].median().T
num_cmp.columns = ['median_non_churn', 'median_churn']
num_cmp['mean_non_churn'] = df[df[TARGET] == 0][NUM_COLS].mean()
num_cmp['mean_churn'] = df[df[TARGET] == 1][NUM_COLS].mean()
num_cmp""",
"""fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, c in zip(axes.ravel(), CAT_COLS + ['Complain']):
    rate = df.groupby(c)[TARGET].agg(['mean', 'size']).sort_values('mean', ascending=False)
    ax.bar(rate.index.astype(str), rate['mean'], color='#fc8d62')
    for i, (m, n) in enumerate(zip(rate['mean'], rate['size'])):
        ax.text(i, m, f'{m:.0%}\\n(n={n})', ha='center', va='bottom', fontsize=8)
    ax.axhline(df[TARGET].mean(), ls='--', c='gray'); ax.set_title(f'Churn rate by {c}'); ax.tick_params(axis='x', rotation=25)
    ax.set_ylim(0, rate['mean'].max() * 1.35)
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'churn_by_category.png', dpi=120); plt.show()""",
"""fig, axes = plt.subplots(1, 3, figsize=(15, 4))
tb = df.assign(TenureBin=pd.cut(df['Tenure'], [-1, 0, 1, 3, 6, 12, 24, 61], labels=['0', '1', '2-3', '4-6', '7-12', '13-24', '25+']))
r = tb.groupby('TenureBin', observed=True)[TARGET].mean(); axes[0].bar(r.index.astype(str), r.values, color='#fc8d62'); axes[0].set_title('Churn rate by Tenure (months)')
r = df.groupby('SatisfactionScore')[TARGET].mean(); axes[1].bar(r.index.astype(str), r.values, color='#fc8d62'); axes[1].set_title('Churn rate by SatisfactionScore')
sns.kdeplot(data=df, x='CashbackAmount', hue=TARGET, common_norm=False, ax=axes[2]); axes[2].set_title('CashbackAmount density')
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'churn_by_numeric.png', dpi=120); plt.show()
print(tb.groupby('TenureBin', observed=True)[TARGET].agg(['mean', 'size']).round(4).T)""",
"""corr = df[NUM_COLS + [TARGET]].corr(method='spearman')[TARGET].drop(TARGET).sort_values()
plt.figure(figsize=(6, 5)); corr.plot.barh(color=np.where(corr > 0, '#fc8d62', '#8da0cb'))
plt.title('Spearman correlation with Churn'); plt.tight_layout(); plt.show()
corr.round(4)""",
"note:relations",
"md:## 5. EDA 요약과 다음 단계",
"note:summary",
]

# ======================================================= 02 baseline
nb2 = [
"md:# 02. 데이터 분할 · 전처리 · Baseline 모델\n\nSTEP 3(평가 기준), STEP 4(전처리), STEP 5(Baseline: 불균형 처리 없음).",
SETUP,
"md:## 1. 평가 기준 설정 (모델 결과를 보기 전에 결정)",
"note:metric",
"md:## 2. 정제와 분할\n- 정제: 표기 통일 → CustomerID 제외 → 완전 중복 제거 (01 노트북 근거)\n- 분할: Train 80% / Test 20%, Target 비율을 유지하는 stratify, random_state=42\n- **Test는 최종 모델 평가 전까지 사용하지 않습니다.** 모델 비교와 튜닝은 Train 내부 5-Fold Stratified CV로만 합니다.",
"""df = clean(load_raw())
X_train, X_test, y_train, y_test = split(df)
print('Train', X_train.shape, '이탈률', round(y_train.mean(), 4))
print('Test ', X_test.shape, '이탈률', round(y_test.mean(), 4))
X_train.assign(Churn=y_train).to_csv(RESULTS / 'train_split.csv', index=False)
X_test.assign(Churn=y_test).to_csv(RESULTS / 'test_split.csv', index=False)""",
"md:## 3. 전처리 파이프라인\n\n| 단계 | 대상 | 처리 | 이유 |\n| --- | --- | --- | --- |\n| 대체 | 수치형 7개 결측 | 중앙값 + **결측 플래그** 추가 | 오른쪽 꼬리 분포라 평균보다 중앙값, 결측 여부 자체가 이탈과 관련(01 노트북) |\n| 대체 | 범주형 | 최빈값 (현재 결측 없음, 안전장치) | — |\n| 인코딩 | 범주형 5개 | One-Hot | 순서 없는 명목형 |\n| 스케일링 | 연속형 | StandardScaler | 로지스틱 회귀의 계수 규제·수렴. 트리는 영향 없음 |\n| 이상치 | WarehouseToHome 126·127 | 유지 | 2건뿐이고 트리 모델은 분할 기준이라 영향이 작음. 중앙값·표준화 외 별도 처리 안 함 |\n\n모든 단계는 `Pipeline` 안에 있어 **교차검증의 각 학습 fold에서만 fit**됩니다(검증 fold 정보 누수 방지).",
"""pipe_demo = make_pipeline(base_models()['LogisticRegression'], X_ref=X_train)
pipe_demo""",
"""Xt = pipe_demo[:-1].fit_transform(X_train, y_train)
print('전처리 후 Train 행렬:', Xt.shape)""",
"md:## 4. Baseline: 불균형 처리 없이 5개 모델\n\n5-Fold Stratified CV(Train 내부) 평균. 기본 임계값 0.5.",
"""rows = []
for name, model in base_models().items():
    rows.append({'model': name, 'treatment': 'None', **cv_eval(make_pipeline(model, X_ref=X_train), X_train, y_train)})
baseline = pd.DataFrame(rows).set_index('model')
baseline.to_csv(RESULTS / 'baseline_cv.csv')
baseline.drop(columns='treatment').sort_values('f2', ascending=False)""",
"md:### Baseline 오류 분석 (CV 예측 기반 Confusion Matrix)\n각 샘플은 자신이 검증 fold에 있을 때의 예측(out-of-fold)을 사용합니다.",
"""from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix
cms = {}
fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
for ax, (name, model) in zip(axes, base_models().items()):
    pred = cross_val_predict(make_pipeline(model, X_ref=X_train), X_train, y_train, cv=CV)
    cm = confusion_matrix(y_train, pred); cms[name] = cm.ravel()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax, xticklabels=['Pred 0', 'Pred 1'], yticklabels=['True 0', 'True 1'])
    ax.set_title(name)
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'baseline_confusion.png', dpi=120); plt.show()
cm_tbl = pd.DataFrame(cms, index=['TN', 'FP', 'FN', 'TP']).T
cm_tbl['놓친 이탈 고객 비율(FN/실제 이탈)'] = cm_tbl['FN'] / (cm_tbl['FN'] + cm_tbl['TP'])
cm_tbl""",
"note:baseline",
]

# ======================================================= 03 imbalance
nb3 = [
"md:# 03. 클래스 불균형 처리와 처리 전후 비교\n\nSTEP 6·7. 비교 조건은 모두 동일합니다: 같은 Train, 같은 5-Fold(random_state=42), 같은 전처리, 기본 임계값 0.5.",
SETUP,
"""df = clean(load_raw())
X_train, X_test, y_train, y_test = split(df)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
n_flag = n_indicators(X_train, NUM_COLS)
print(f'Train 비이탈:이탈 = {(y_train==0).sum()}:{(y_train==1).sum()} → scale_pos_weight = {pos_weight:.4f}')""",
"md:## 1. 적용한 방법과 선택 이유\n\n| 방법 | 적용 | 선택 이유 |\n| --- | --- | --- |\n| **Class Weight** | LR·DT·RF `class_weight='balanced'`, XGB·LGBM `scale_pos_weight=비이탈/이탈≈5.03` | 데이터를 바꾸지 않고 이탈 오분류의 손실만 키움. 정보 손실·합성 노이즈 없음 |\n| **Random Under-Sampling** | 이탈:비이탈 = 1:3, 1:2, 1:1 | 가장 단순한 기준선. 비이탈 데이터를 버리므로 정보 손실이 있는지 확인 |\n| **SMOTENC** | 이탈:비이탈 = 1:3, 1:2, 1:1 | 범주형 5개와 결측 플래그를 보간하면 'Gender=0.4' 같은 무의미한 값이 생기므로, 범주형은 이웃의 최빈값으로 채우는 SMOTE 변형 사용 |\n\n- 샘플러는 `imblearn.Pipeline` 안에 있어 **CV의 학습 fold에만** 적용되고, 검증 fold와 Test는 실제 분포(이탈 약 16.6%)를 유지합니다.\n- `sampling_strategy`는 소수/다수 비율이므로 1:3 → 0.333, 1:2 → 0.5, 1:1 → 1.0.\n- Random Over-Sampling은 SMOTENC와 같은 '늘리기' 계열이고 단순 복제라 과적합 위험이 커서 제외했습니다.",
"md:## 2. 실험",
"""rows = []
for treat, models in [('None', base_models()), ('ClassWeight', base_models(pos_weight))]:
    for name, model in models.items():
        rows.append({'model': name, 'treatment': treat, **cv_eval(make_pipeline(model, X_ref=X_train), X_train, y_train)})
for kind in ['RUS', 'SMOTENC']:
    for label, ratio in [('1:3', 1/3), ('1:2', 1/2), ('1:1', 1.0)]:
        for name, model in base_models().items():
            sampler = make_sampler(kind, ratio, len(NUM_COLS), n_flag, len(CAT_COLS))
            rows.append({'model': name, 'treatment': f'{kind} {label}',
                         **cv_eval(make_pipeline(model, sampler, X_ref=X_train), X_train, y_train)})
res = pd.DataFrame(rows)
res.to_csv(RESULTS / 'cv_results.csv', index=False)
print(len(res), '개 조합')""",
"md:## 3. 모델별 처리 전후 비교표 (CV 평균)",
"""cols = ['accuracy', 'precision', 'recall', 'f1', 'f2', 'pr_auc']
order = ['None', 'ClassWeight', 'RUS 1:3', 'RUS 1:2', 'RUS 1:1', 'SMOTENC 1:3', 'SMOTENC 1:2', 'SMOTENC 1:1']
tbl = res.set_index(['model', 'treatment'])[cols].unstack('model').reindex(order)
for m in ['LightGBM', 'XGBoost', 'RandomForest', 'LogisticRegression', 'DecisionTree']:
    print(f'\\n=== {m} ===')
    display(tbl.xs(m, axis=1, level=1).style.format('{:.4f}').highlight_max(subset=['recall', 'f1', 'f2'], color='#ffe0b3'))""",
"md:### 처리 전 대비 변화량 (처리 후 − 처리 전, %p)",
"""base = res[res.treatment == 'None'].set_index('model')[cols]
delta = (res[res.treatment != 'None'].set_index(['model', 'treatment'])[cols] - base) * 100
delta.round(2).sort_values(['model', 'f2'], ascending=[True, False])""",
"""fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for ax, metric in zip(axes, ['precision', 'recall', 'f2']):
    piv = res.pivot(index='treatment', columns='model', values=metric).reindex(order)
    piv.plot(marker='o', ax=ax); ax.set_title(f'CV {metric} by treatment'); ax.tick_params(axis='x', rotation=35); ax.set_xlabel('')
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'treatment_lines.png', dpi=120); plt.show()""",
"""fig, ax = plt.subplots(figsize=(8, 6))
for m, g in res.groupby('model'):
    ax.scatter(g['recall'], g['precision'], label=m, s=50)
    b = g[g.treatment == 'None'].iloc[0]; ax.scatter(b['recall'], b['precision'], marker='*', s=250, edgecolor='k', c='none')
ax.set_xlabel('Recall (churn)'); ax.set_ylabel('Precision (churn)'); ax.set_title('Precision-Recall trade-off (star = no treatment)'); ax.legend()
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'pr_tradeoff.png', dpi=120); plt.show()""",
"note:compare",
"md:## 4. 오분류 건수 변화 — 5개 모델 × 대표 처리 (Train out-of-fold)\n각 샘플이 검증 fold에 있을 때의 예측으로 Confusion Matrix를 만듭니다. 처리는 처리 없음 / Class Weight / RUS 1:1 / SMOTENC 1:2.",
"""from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix
def oof_cm(model, sampler=None):
    pred = cross_val_predict(make_pipeline(model, sampler, X_ref=X_train), X_train, y_train, cv=CV)
    return confusion_matrix(y_train, pred).ravel()
treat_cases = {'None': lambda n: (base_models()[n], None),
               'ClassWeight': lambda n: (base_models(pos_weight)[n], None),
               'RUS 1:1': lambda n: (base_models()[n], make_sampler('RUS', 1.0, len(NUM_COLS), n_flag, len(CAT_COLS))),
               'SMOTENC 1:2': lambda n: (base_models()[n], make_sampler('SMOTENC', .5, len(NUM_COLS), n_flag, len(CAT_COLS)))}
rows = []
for name in base_models():
    for t, f in treat_cases.items():
        tn, fp, fn, tp = oof_cm(*f(name)); rows.append({'model': name, 'treatment': t, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})
errs = pd.DataFrame(rows)
base_err = errs[errs.treatment == 'None'].set_index('model')
errs['ΔFN'] = errs.apply(lambda r: r.FN - base_err.loc[r.model, 'FN'], axis=1)
errs['ΔFP'] = errs.apply(lambda r: r.FP - base_err.loc[r.model, 'FP'], axis=1)
errs['추가 FP / 줄인 FN'] = (errs['ΔFP'] / -errs['ΔFN']).where(errs['ΔFN'] < 0).round(2)
errs.to_csv(RESULTS / 'oof_error_counts.csv', index=False)
errs""",
"""fig, axes = plt.subplots(len(base_models()), 4, figsize=(15, 17))
for i, name in enumerate(base_models()):
    for j, t in enumerate(treat_cases):
        r = errs[(errs.model == name) & (errs.treatment == t)].iloc[0]
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[i, j], xticklabels=['Pred 0', 'Pred 1'], yticklabels=['True 0', 'True 1'])
        axes[i, j].set_title(f'{name} | {t}', fontsize=9)
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'oof_confusion_grid.png', dpi=100); plt.show()""",
"note:errors",
"md:## 5. 모델별로 불균형 처리 효과가 다른 이유",
"note:why",
]

# ======================================================= 04 tuning/final
nb4 = [
"md:# 04. 교차검증 기반 튜닝 · 도전 실습(Feature Engineering, Threshold) · 최종 모델 선정과 Test 평가\n\n모든 선택은 Train 내부 CV로만 하고, Test는 마지막에 한 번만 사용합니다.",
SETUP + "\nfrom sklearn.model_selection import RandomizedSearchCV, cross_val_predict\nfrom sklearn.metrics import confusion_matrix, precision_recall_curve, fbeta_score\nfrom scipy.stats import randint, uniform, loguniform\nimport joblib",
"""df = clean(load_raw())
X_train, X_test, y_train, y_test = split(df)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
cvres = pd.read_csv(RESULTS / 'cv_results.csv')
cvres.sort_values('f2', ascending=False).head(6)[['model', 'treatment', 'precision', 'recall', 'f1', 'f2', 'pr_auc']]""",
"md:## 1. 튜닝 후보\n03의 CV F2 상위 조합에서 처리 방법이 겹치지 않게 후보를 고릅니다: **LightGBM·XGBoost·RandomForest + Class Weight**. (RUS·SMOTENC 최고 조합은 같은 모델의 Class Weight보다 F2가 낮았음.)\n\nRandomizedSearchCV, 5-Fold Stratified, 탐색 30회, scoring=F2, refit=F2.",
"""spaces = {
    'LightGBM': (base_models(pos_weight)['LightGBM'], {
        'model__n_estimators': randint(200, 800), 'model__learning_rate': loguniform(0.01, 0.2),
        'model__num_leaves': randint(15, 80), 'model__min_child_samples': randint(5, 50),
        'model__subsample': uniform(0.6, 0.4), 'model__subsample_freq': [1], 'model__colsample_bytree': uniform(0.5, 0.5),
        'model__reg_lambda': loguniform(1e-3, 10)}),
    'XGBoost': (base_models(pos_weight)['XGBoost'], {
        'model__n_estimators': randint(200, 800), 'model__learning_rate': loguniform(0.01, 0.2),
        'model__max_depth': randint(3, 10), 'model__min_child_weight': randint(1, 10),
        'model__subsample': uniform(0.6, 0.4), 'model__colsample_bytree': uniform(0.5, 0.5), 'model__reg_lambda': loguniform(1e-3, 10)}),
    'RandomForest': (base_models(pos_weight)['RandomForest'], {
        'model__n_estimators': randint(200, 800), 'model__max_depth': [None, 8, 12, 16, 24],
        'model__min_samples_leaf': randint(1, 8), 'model__max_features': ['sqrt', 'log2', 0.5]}),
}
searches, tune_rows = {}, []
for name, (model, space) in spaces.items():
    s = RandomizedSearchCV(make_pipeline(model, X_ref=X_train), space, n_iter=30, scoring=SCORING, refit='f2',
                           cv=CV, random_state=SEED, n_jobs=1)
    s.fit(X_train, y_train); searches[name] = s
    i = s.best_index_; cvr = s.cv_results_
    before = cvres[(cvres.model == name) & (cvres.treatment == 'ClassWeight')].iloc[0]
    tune_rows.append({'model': name, 'f2_before': before['f2'], 'f2_after': cvr['mean_test_f2'][i], 'f2_std': cvr['std_test_f2'][i],
                      'recall': cvr['mean_test_recall'][i], 'precision': cvr['mean_test_precision'][i], 'f1': cvr['mean_test_f1'][i],
                      'pr_auc': cvr['mean_test_pr_auc'][i],
                      'best_params': {k.replace('model__', ''): (round(v, 4) if isinstance(v, float) else v) for k, v in s.best_params_.items()}})
tune = pd.DataFrame(tune_rows).set_index('model')
# 기본 설정(Class Weight)도 탐색 공간의 한 점이므로, 탐색 결과가 기본값보다 낮으면 기본값을 후보로 유지
chosen = {}
for name in spaces:
    default_pipe = make_pipeline(base_models(pos_weight)[name], X_ref=X_train)
    if tune.loc[name, 'f2_after'] >= tune.loc[name, 'f2_before']:
        chosen[name] = searches[name].best_estimator_; tune.loc[name, 'selected'] = 'tuned'
    else:
        chosen[name] = default_pipe; tune.loc[name, 'selected'] = 'default (탐색 결과가 더 낮음)'
tune['selected_f2'] = tune[['f2_before', 'f2_after']].max(axis=1)
tune.to_csv(RESULTS / 'tuning_results.csv')
tune""",
"note:tuning",
"md:## 2. 도전 C — Feature Engineering\n\n의미가 분명한 파생 변수만 추가합니다(Feature 정의서 기준).\n\n| 변수 | 정의 | 근거 |\n| --- | --- | --- |\n| CashbackPerOrder | CashbackAmount / OrderCount | 주문당 혜택 체감도 |\n| CouponPerOrder | CouponUsed / OrderCount | 쿠폰 의존도 |\n| IsNewCustomer | Tenure ≤ 1 | 01에서 가입 0~1개월 이탈률이 압도적으로 높음 |\n| LowSatisfaction_Complain | 만족도 ≤ 2 이면서 불만 제기 | 불만 고객 중 만족도 낮은 그룹 |\n\n행 단위 계산이라 다른 행·Test 정보를 쓰지 않아 누수가 없습니다. 튜닝된 최상위 모델로 같은 CV에서 전후를 비교합니다.",
"""best_name = tune['selected_f2'].idxmax()
print('비교 대상:', best_name, '|', tune.loc[best_name, 'selected'])
Xtr_fe = add_features(X_train)
fe_pipe = make_pipeline(chosen[best_name].named_steps['model'], num_cols=NUM_COLS + FE_NUM, X_ref=Xtr_fe)
fe_cmp = pd.DataFrame({
    'FE 적용 전': cv_eval(chosen[best_name], X_train, y_train),
    'FE 적용 후': cv_eval(fe_pipe, Xtr_fe, y_train)}).T
fe_cmp.to_csv(RESULTS / 'fe_comparison.csv')
fe_cmp""",
"note:fe",
"md:## 3. 도전 A — Classification Threshold 조정 (Train out-of-fold 확률로 결정)\n\nTest를 보지 않고 임계값을 정하기 위해, 최종 후보 파이프라인의 **CV out-of-fold 예측 확률**로 임계값별 성능을 계산합니다. 모델별로 최적 임계값이 다르므로 후보 3개 모두 계산합니다.",
"""use_fe = fe_cmp.loc['FE 적용 후', 'f2'] > fe_cmp.loc['FE 적용 전', 'f2']
print('FE 채택:', use_fe)
thr_grid = np.round(np.arange(0.10, 0.91, 0.01), 2)
thr_rows, oof = [], {}
for name in spaces:
    pipe = chosen[name]
    Xc = X_train
    if use_fe and name == best_name:
        pipe, Xc = fe_pipe, Xtr_fe
    proba = cross_val_predict(pipe, Xc, y_train, cv=CV, method='predict_proba')[:, 1]
    oof[name] = proba
    for t in thr_grid:
        m = test_metrics(y_train, proba, t); thr_rows.append({'model': name, 'threshold': t, **m})
thr = pd.DataFrame(thr_rows)
thr.to_csv(RESULTS / 'threshold_oof.csv', index=False)
best_thr = thr.loc[thr.groupby('model')['f2'].idxmax(), ['model', 'threshold', 'precision', 'recall', 'f1', 'f2']].set_index('model')
at05 = thr[thr.threshold == 0.5].set_index('model')[['precision', 'recall', 'f1', 'f2']].add_suffix('@0.5')
best_thr.join(at05)""",
"""fig, axes = plt.subplots(1, 3, figsize=(18, 4.2), sharey=True)
for ax, (name, g) in zip(axes, thr.groupby('model')):
    for m in ['precision', 'recall', 'f1', 'f2']:
        ax.plot(g.threshold, g[m], label=m)
    ax.axvline(0.5, ls=':', c='gray'); ax.axvline(best_thr.loc[name, 'threshold'], ls='--', c='red')
    ax.set_title(f'{name} (OOF) — best F2 thr={best_thr.loc[name, "threshold"]:.2f}'); ax.set_xlabel('threshold')
axes[0].legend(); plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'threshold_curves.png', dpi=120); plt.show()""",
"note:threshold",
"md:## 4. 최종 모델 선정",
"note:selection",
"""final_name = best_thr['f2'].idxmax()   # 임계값까지 조정한 OOF F2 기준
if final_name != best_name: use_fe = False
final_thr = float(best_thr.loc[final_name, 'threshold'])
final_pipe = fe_pipe if use_fe else chosen[final_name]
Xtr_final, Xte_final = (Xtr_fe, add_features(X_test)) if use_fe else (X_train, X_test)
final_pipe.fit(Xtr_final, y_train)
joblib.dump({'pipe': final_pipe, 'threshold': final_thr, 'use_fe': bool(use_fe), 'name': final_name, 'config': tune.loc[final_name, 'selected']}, RESULTS / 'final_model.joblib')
print(final_name, '| threshold', final_thr, '| FE', use_fe)""",
"md:## 5. Test 평가 (최초이자 마지막 사용)\n\n처리 전후 비교를 위해 **같은 모델의 Baseline(처리 없음, 기본 설정, 0.5)** 도 같은 Train으로 학습해 Test에서 함께 평가합니다. 선택은 이미 끝났으므로 이 비교는 보고용입니다.",
"""base_pipe = make_pipeline(base_models()[final_name], X_ref=X_train).fit(X_train, y_train)
cw_pipe = make_pipeline(base_models(pos_weight)[final_name], X_ref=X_train).fit(X_train, y_train)
p_base = base_pipe.predict_proba(X_test)[:, 1]
p_cw = cw_pipe.predict_proba(X_test)[:, 1]
p_final = final_pipe.predict_proba(Xte_final)[:, 1]
test_tbl = pd.DataFrame({
    f'Baseline ({final_name}, 처리 없음, thr 0.5)': test_metrics(y_test, p_base, 0.5),
    f'+ Class Weight (thr 0.5)': test_metrics(y_test, p_cw, 0.5),
    f'최종 파이프라인 (thr 0.5)': test_metrics(y_test, p_final, 0.5),
    f'최종 파이프라인 (thr {final_thr:.2f})': test_metrics(y_test, p_final, final_thr),
}).T
test_tbl.to_csv(RESULTS / 'test_results.csv')
test_tbl""",
"""cm_items = {'Baseline (0.5)': (p_base, 0.5), 'Class Weight (0.5)': (p_cw, 0.5), f'Final ({final_thr:.2f})': (p_final, final_thr)}
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
cm_rows = {}
for ax, (k, (p, t)) in zip(axes, cm_items.items()):
    cm = confusion_matrix(y_test, (p >= t).astype(int)); cm_rows[k] = cm.ravel()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax, xticklabels=['Pred 0', 'Pred 1'], yticklabels=['True 0', 'True 1'])
    ax.set_title(f'Test — {k}')
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'test_confusion.png', dpi=120); plt.show()
cm_test = pd.DataFrame(cm_rows, index=['TN', 'FP', 'FN', 'TP']).T
cm_test.to_csv(RESULTS / 'test_confusion.csv')
cm_test""",
"""from sklearn.metrics import roc_curve
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for k, p in {'Baseline': p_base, 'Class Weight': p_cw, 'Final': p_final}.items():
    pr, rc, _ = precision_recall_curve(y_test, p); axes[0].plot(rc, pr, label=f'{k} (AP={test_metrics(y_test, p)["pr_auc"]:.3f})')
    fpr, tpr, _ = roc_curve(y_test, p); axes[1].plot(fpr, tpr, label=f'{k} (AUC={test_metrics(y_test, p)["roc_auc"]:.3f})')
axes[0].axhline(y_test.mean(), ls=':', c='gray', label='random'); axes[0].set_xlabel('Recall'); axes[0].set_ylabel('Precision'); axes[0].set_title('Test PR curve'); axes[0].legend()
axes[1].plot([0, 1], [0, 1], ls=':', c='gray'); axes[1].set_xlabel('FPR'); axes[1].set_ylabel('TPR'); axes[1].set_title('Test ROC curve'); axes[1].legend()
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'test_curves.png', dpi=120); plt.show()
pd.DataFrame({'y_true': y_test.values, 'p_baseline': p_base, 'p_classweight': p_cw, 'p_final': p_final}).to_csv(RESULTS / 'test_predictions.csv', index=False)""",
"note:test",
]

# ======================================================= 05 SHAP
nb5 = [
"md:# 05. 도전 B — SHAP 모델 해석 · 오분류 사례 · 고객 유지 전략\n\nSHAP 값은 **모델이 예측에 각 Feature를 어떻게 사용했는지**를 설명하며, Feature와 이탈 사이의 인과관계를 뜻하지 않습니다.",
SETUP + "\nimport joblib, shap",
"""df = clean(load_raw())
X_train, X_test, y_train, y_test = split(df)
art = joblib.load(RESULTS / 'final_model.joblib')
pipe, thr, use_fe = art['pipe'], art['threshold'], art['use_fe']
Xte = add_features(X_test) if use_fe else X_test
pre = pipe[:-1]; model = pipe.named_steps['model']
Xte_t = pre.transform(Xte)
imp_names = list(pipe.named_steps['impute'].get_feature_names_out())
n_cont = len(imp_names) - len(CAT_COLS)
oh = pipe.named_steps['encode'].named_transformers_['cat']
cat_names = [f'{c}={v}' for c, cats in zip(CAT_COLS, oh.categories_) for v in cats]
cat_names = [n.split('=')[0] + '=' + str(pipe.named_steps['impute'].named_transformers_['cat'].named_steps['ord'].categories_[CAT_COLS.index(n.split('=')[0])][int(float(n.split('=')[1]))]) for n in cat_names]
feat_names = [n.replace('missingindicator_', 'Missing_') for n in imp_names[:n_cont]] + cat_names
print(art['name'], '| features:', len(feat_names), Xte_t.shape)""",
"""explainer = shap.TreeExplainer(model)
sv = explainer(pd.DataFrame(Xte_t, columns=feat_names))
vals = sv.values[:, :, 1] if sv.values.ndim == 3 else sv.values
sv1 = shap.Explanation(values=vals, base_values=(sv.base_values[:, 1] if np.ndim(sv.base_values) == 2 else sv.base_values),
                       data=sv.data, feature_names=feat_names)
plt.figure(); shap.plots.beeswarm(sv1, max_display=15, show=False); plt.title('Global SHAP (Test)'); plt.tight_layout()
plt.savefig(RESULTS / 'figures' / 'shap_beeswarm.png', dpi=120, bbox_inches='tight'); plt.show()
glob = pd.Series(np.abs(vals).mean(0), index=feat_names).sort_values(ascending=False)
glob.head(15).to_frame('mean|SHAP|').to_csv(RESULTS / 'shap_global.csv')
glob.head(15).to_frame('mean|SHAP|')""",
"""# Feature Importance(분할 기반)와 비교
fi = pd.Series(model.feature_importances_, index=feat_names).sort_values(ascending=False)
cmp = pd.DataFrame({'SHAP rank': glob.rank(ascending=False), 'FI(split) rank': fi.rank(ascending=False)}).loc[glob.index[:12]].astype(int)
cmp""",
"note:shap_global",
"md:## 개별 고객 설명 (Local SHAP): 맞힌 이탈 / 놓친 이탈(FN) / 잘못 경보(FP)",
"""proba = pipe.predict_proba(Xte)[:, 1]
pred = (proba >= thr).astype(int)
yv = y_test.values
idx = {'TP (맞힌 이탈)': np.where((yv == 1) & (pred == 1))[0][np.argmax(proba[(yv == 1) & (pred == 1)])],
       'FN (놓친 이탈)': np.where((yv == 1) & (pred == 0))[0][np.argmax(proba[(yv == 1) & (pred == 0)])] if ((yv == 1) & (pred == 0)).any() else None,
       'FP (잘못 경보)': np.where((yv == 0) & (pred == 1))[0][np.argmax(proba[(yv == 0) & (pred == 1)])] if ((yv == 0) & (pred == 1)).any() else None}
for k, i in idx.items():
    if i is None: continue
    print(f'{k}: index {i}, 예측확률 {proba[i]:.3f}, 실제 {yv[i]}')
    shap.plots.waterfall(sv1[i], max_display=10, show=False); plt.title(k); plt.tight_layout(); plt.show()""",
"""# 오분류 고객의 특성: FN vs TP 비교
case = Xte.assign(y=yv, p=proba, pred=pred)
case['type'] = np.select([(case.y == 1) & (case.pred == 1), (case.y == 1) & (case.pred == 0), (case.y == 0) & (case.pred == 1)], ['TP', 'FN', 'FP'], 'TN')
print(case['type'].value_counts().to_dict())
case.groupby('type')[['Tenure', 'Complain', 'SatisfactionScore', 'DaySinceLastOrder', 'CashbackAmount', 'NumberOfAddress', 'p']].median().round(2)""",
"note:local",
"md:## 고객 유지 전략 제안",
"note:strategy",
]


# ======================================================= 06 decision validation
nb6 = [
"md:# 06. 의사결정 검증 — 반복 교차검증 신뢰구간 · 확률 보정 · 비용 기반 임계값 · Test 부트스트랩\n\n04에서 고른 최종 모델이 **통계적으로도, 비즈니스적으로도** 타당한지 확인합니다. 1~3은 Train만 사용하고, 4는 선정이 끝난 뒤의 Test 보고용입니다.",
SETUP + "\nimport ast, joblib\nfrom scipy import stats\nfrom sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict, cross_validate\nfrom sklearn.calibration import calibration_curve, CalibratedClassifierCV\nfrom sklearn.metrics import brier_score_loss",
"""df = clean(load_raw())
X_train, X_test, y_train, y_test = split(df)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
n_flag = n_indicators(X_train, NUM_COLS)
tune = pd.read_csv(RESULTS / 'tuning_results.csv', index_col=0)
def tuned_params(name):
    return {f'model__{k}': v for k, v in eval(tune.loc[name, 'best_params'], {'np': np}).items()}
art = joblib.load(RESULTS / 'final_model.joblib')
print('최종 모델:', art['name'], '| threshold', art['threshold'])""",
"md:## 1. 반복 교차검증(5-Fold × 5회)으로 본 성능 차이의 신뢰도\n\n한 번의 5-Fold는 분할 운에 따라 결과가 흔들립니다. 분할을 5번 바꿔 25개 점수를 얻고, **모든 후보를 같은 25개 분할에서** 평가해 쌍(paired)으로 비교합니다. 95% 구간은 25개 점수의 t-구간이며, fold끼리 데이터가 겹쳐 실제보다 다소 좁을 수 있다는 점을 감안합니다.",
"""RCV = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
configs = {
    'LightGBM None': make_pipeline(base_models()['LightGBM'], X_ref=X_train),
    'LightGBM ClassWeight (최종)': make_pipeline(base_models(pos_weight)['LightGBM'], X_ref=X_train),
    'XGBoost ClassWeight tuned': make_pipeline(base_models(pos_weight)['XGBoost'], X_ref=X_train).set_params(**tuned_params('XGBoost')),
    'RandomForest ClassWeight tuned': make_pipeline(base_models(pos_weight)['RandomForest'], X_ref=X_train).set_params(**tuned_params('RandomForest')),
    'LightGBM RUS 1:1': make_pipeline(base_models()['LightGBM'], make_sampler('RUS', 1.0, len(NUM_COLS), n_flag, len(CAT_COLS)), X_ref=X_train),
    'LightGBM SMOTENC 1:2': make_pipeline(base_models()['LightGBM'], make_sampler('SMOTENC', .5, len(NUM_COLS), n_flag, len(CAT_COLS)), X_ref=X_train),
}
scores = {}
for k, p in configs.items():
    r = cross_validate(p, X_train, y_train, cv=RCV, scoring={'f2': SCORING['f2'], 'recall': 'recall', 'precision': 'precision'}, n_jobs=1)
    scores[k] = r
def ci(a):
    m = a.mean(); h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)); return m, m - h, m + h
rows = []
ref = scores['LightGBM ClassWeight (최종)']['test_f2']
for k, r in scores.items():
    m, lo, hi = ci(r['test_f2']); d = r['test_f2'] - ref; dm, dlo, dhi = ci(d)
    rows.append({'config': k, 'F2 mean': m, 'F2 95% lo': lo, 'F2 95% hi': hi, 'recall': r['test_recall'].mean(), 'precision': r['test_precision'].mean(),
                 'Δ vs 최종 (mean)': dm, 'Δ 95% lo': dlo, 'Δ 95% hi': dhi, '최종이 더 높은 분할 수 /25': int((d < 0).sum())})
rcv = pd.DataFrame(rows).set_index('config')
rcv.to_csv(RESULTS / 'repeated_cv.csv')
rcv""",
"""fig, ax = plt.subplots(figsize=(9, 4))
order = rcv.sort_values('F2 mean').index
ax.errorbar(rcv.loc[order, 'F2 mean'], range(len(order)), xerr=[rcv.loc[order, 'F2 mean'] - rcv.loc[order, 'F2 95% lo'], rcv.loc[order, 'F2 95% hi'] - rcv.loc[order, 'F2 mean']], fmt='o', capsize=4)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order); ax.set_xlabel('Repeated CV F2 (mean, 95% CI)')
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'repeated_cv_ci.png', dpi=120); plt.show()""",
"note:rcv",
"md:## 2. 확률 보정(Calibration) 확인\n\nClass Weight는 이탈 샘플의 손실을 키워 학습하므로 **예측 확률이 실제 이탈 빈도보다 높게** 나올 수 있습니다. 확률을 '이탈 가능성 점수'로 순위에만 쓰면 문제가 없지만, 기대 비용 계산에 그대로 쓰면 왜곡됩니다. Train OOF 확률로 확인합니다.",
"""lgb_none = configs['LightGBM None']; lgb_cw = configs['LightGBM ClassWeight (최종)']
oof_none = cross_val_predict(lgb_none, X_train, y_train, cv=CV, method='predict_proba')[:, 1]
oof_cw = cross_val_predict(lgb_cw, X_train, y_train, cv=CV, method='predict_proba')[:, 1]
cal_cw = CalibratedClassifierCV(lgb_cw, method='isotonic', cv=3)
oof_cal = cross_val_predict(cal_cw, X_train, y_train, cv=CV, method='predict_proba')[:, 1]
fig, ax = plt.subplots(figsize=(5.5, 5))
for lab, p in [('LGBM None', oof_none), ('LGBM ClassWeight', oof_cw), ('LGBM CW + isotonic', oof_cal)]:
    fr, mp = calibration_curve(y_train, p, n_bins=10, strategy='quantile')
    ax.plot(mp, fr, marker='o', label=f'{lab} (Brier {brier_score_loss(y_train, p):.4f})')
ax.plot([0, 1], [0, 1], ls=':', c='gray'); ax.set_xlabel('mean predicted probability'); ax.set_ylabel('observed churn rate'); ax.legend(fontsize=8); ax.set_title('Calibration (Train OOF)')
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'calibration.png', dpi=120); plt.show()
calib = pd.DataFrame({'평균 예측확률': [oof_none.mean(), oof_cw.mean(), oof_cal.mean()], '실제 이탈률': y_train.mean(),
                      'Brier': [brier_score_loss(y_train, p) for p in [oof_none, oof_cw, oof_cal]],
                      'PR-AUC': [test_metrics(y_train, p)['pr_auc'] for p in [oof_none, oof_cw, oof_cal]]},
                     index=['LGBM None', 'LGBM ClassWeight', 'LGBM CW + isotonic'])
pd.DataFrame({'y': y_train.values, 'p_cw': oof_cw, 'p_cw_calibrated': oof_cal}).to_csv(RESULTS / 'oof_final_proba.csv', index=False)
calib""",
"note:calib",
"md:## 3. 비용 기반 임계값 (기대 순이익 최대화)\n\n**가정** (실제 값이 없어 시나리오로 분석)\n- C = 유지 혜택 1건 비용(쿠폰·캐시백), 단위로 사용\n- V = 이탈 고객 1명을 지켰을 때 얻는 이익(향후 구매 마진)\n- s = 혜택을 받은 이탈 예정 고객이 실제로 남는 비율(유지 성공률)\n\n혜택을 준 고객 1명당 순이익: 실제 이탈 고객이면 **s·V − C**, 비이탈 고객이면 **−C** (어차피 남을 고객에게 준 비용). 혜택을 주지 않은 고객은 0.\n\n→ **순이익 = TP·(s·V − C) − FP·C**. 판단에 필요한 건 비율 **k = s·V / C** 하나입니다. 예: 쿠폰 1만 원, 고객 가치 10만 원, 성공률 30%이면 k = 3.\n\n보정된 확률이라면 이론상 'p > 1/k이면 혜택 제공'이 최적입니다. Class Weight 확률은 부풀어 있으므로(2번), **최종 모델의 원래 확률에서 OOF 순이익이 최대가 되는 임계값**을 직접 찾습니다.",
"""thr_grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
def net_benefit(y, p, t, k):
    pred = p >= t; tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum()
    return tp * (k - 1) - fp          # 단위: C
yv = y_train.values
rows = []
for k in [1.5, 2, 3, 5, 10]:
    nb_ = np.array([net_benefit(yv, oof_cw, t, k) for t in thr_grid]); best = thr_grid[nb_.argmax()]
    m = test_metrics(y_train, oof_cw, best); pred = oof_cw >= best
    rows.append({'k = sV/C': k, '최적 임계값': best, '이론 임계값 1/k (보정 확률 기준)': round(1 / k, 3),
                 '타깃 비율': pred.mean(), 'precision': m['precision'], 'recall': m['recall'], 'f2': m['f2'],
                 '순이익 (C 단위, 고객 1,000명당)': nb_.max() / len(yv) * 1000,
                 '임계값 0.19 순이익': net_benefit(yv, oof_cw, 0.19, k) / len(yv) * 1000,
                 '임계값 0.5 순이익': net_benefit(yv, oof_cw, 0.5, k) / len(yv) * 1000,
                 '전원 타깃 순이익': net_benefit(yv, oof_cw, 0.0, k) / len(yv) * 1000})
cost = pd.DataFrame(rows).set_index('k = sV/C')
cost.to_csv(RESULTS / 'cost_threshold.csv')
cost""",
"""fig, ax = plt.subplots(figsize=(9, 4.5))
for k in [1.5, 2, 3, 5, 10]:
    nb_ = np.array([net_benefit(yv, oof_cw, t, k) for t in thr_grid]) / len(yv) * 1000
    ax.plot(thr_grid, nb_, label=f'k={k}'); ax.scatter(thr_grid[nb_.argmax()], nb_.max(), s=30)
ax.axhline(0, c='k', lw=.6); ax.axvline(art['threshold'], ls='--', c='red', label=f"F2 기준 {art['threshold']:.2f}")
ax.set_xlabel('threshold'); ax.set_ylabel('net benefit per 1,000 customers (×C)'); ax.set_title('Expected net benefit by threshold (Train OOF)'); ax.legend(ncol=3, fontsize=8)
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'cost_curves.png', dpi=120); plt.show()""",
"note:cost",
"md:## 4. Test 부트스트랩 신뢰구간 (보고용)\n\nTest 1,015명을 2,000번 복원 추출해, 같은 표본에서 최종 모델(임계값 0.19)과 Baseline(처리 없음, 0.5)의 차이를 쌍으로 계산합니다.",
"""from sklearn.metrics import recall_score, precision_score, fbeta_score
pred_df = pd.read_csv(RESULTS / 'test_predictions.csv')
yt = pred_df['y_true'].values; pf = (pred_df['p_final'].values >= art['threshold']).astype(int); pb = (pred_df['p_baseline'].values >= 0.5).astype(int)
rng = np.random.default_rng(SEED); B = 2000; rec = {m: [] for m in ['recall', 'precision', 'f2', 'FN', 'FP']}
for _ in range(B):
    i = rng.integers(0, len(yt), len(yt)); y_, a, b = yt[i], pf[i], pb[i]
    rec['recall'].append(recall_score(y_, a) - recall_score(y_, b))
    rec['precision'].append(precision_score(y_, a, zero_division=0) - precision_score(y_, b, zero_division=0))
    rec['f2'].append(fbeta_score(y_, a, beta=2) - fbeta_score(y_, b, beta=2))
    rec['FN'].append(((y_ == 1) & (a == 0)).sum() - ((y_ == 1) & (b == 0)).sum())
    rec['FP'].append(((y_ == 0) & (a == 1)).sum() - ((y_ == 0) & (b == 1)).sum())
boot = pd.DataFrame({m: {'관측 차이 (최종 − Baseline)': {'recall': recall_score(yt, pf) - recall_score(yt, pb), 'precision': precision_score(yt, pf) - precision_score(yt, pb),
                                                    'f2': fbeta_score(yt, pf, beta=2) - fbeta_score(yt, pb, beta=2), 'FN': int(((yt == 1) & (pf == 0)).sum() - ((yt == 1) & (pb == 0)).sum()),
                                                    'FP': int(((yt == 0) & (pf == 1)).sum() - ((yt == 0) & (pb == 1)).sum())}[m],
                         '95% 하한': np.percentile(v, 2.5), '95% 상한': np.percentile(v, 97.5), '최종이 유리한 비율': np.mean(np.array(v) < 0) if m in ['FN', 'FP'] else np.mean(np.array(v) > 0)}
                     for m, v in rec.items()}).T
boot.to_csv(RESULTS / 'test_bootstrap.csv')
boot""",
"note:boot",
"md:## 5. 종합",
"note:wrap",
]

# ======================================================= 07 tuning extension
nb7 = [
"md:# 07. 하이퍼파라미터 탐색 확장 (Optuna) — 탐색 범위가 작았다는 한계 보완\n\n04에서는 RandomizedSearchCV 30회로 탐색했고, LightGBM은 튜닝 최고점(0.8801)이 기본값(0.8839)보다 낮아 기본값을 유지했습니다. 30회는 7~8차원 공간에 비해 적어서 '튜닝이 안 통한 것'인지 '덜 찾은 것'인지 구분할 수 없었습니다.\n\n이 노트북에서는\n1. **Optuna(TPE) 80회**로 더 넓은 공간을 탐색하고, **Class Weight 강도(scale_pos_weight)도 탐색 대상**에 넣습니다.\n2. 탐색에 쓴 CV 분할에 과적합됐을 수 있으므로, **다른 시드의 5-Fold × 5회 반복 CV**에서 기본값과 쌍 비교합니다.\n3. 채택 기준(사전에 정함): 평균 F2 차이 ≥ +0.005 **그리고** 95% 구간 하한 > 0. 둘 다 만족할 때만 최종 모델을 바꿉니다. Test는 이 노트북에서 사용하지 않습니다.",
SETUP + "\nimport optuna, joblib, time\nfrom scipy import stats\nfrom sklearn.model_selection import cross_val_score, RepeatedStratifiedKFold, cross_val_predict\nfrom lightgbm import LGBMClassifier\noptuna.logging.set_verbosity(optuna.logging.WARNING)",
"""df = clean(load_raw())
X_train, X_test, y_train, y_test = split(df)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f'Train {X_train.shape}, pos_weight={pos_weight:.2f}')""",
"md:## 1. 탐색 공간 (04 대비 확장)\n\n| 파라미터 | 04 (Randomized 30회) | 07 (Optuna 80회) |\n|---|---|---|\n| n_estimators | 200~800 | 100~1,200 |\n| learning_rate | 0.01~0.2 | 0.005~0.3 (log) |\n| num_leaves | 15~80 | 8~200 |\n| max_depth | 제한 없음 고정 | -1 또는 3~12 |\n| min_child_samples | 5~50 | 5~100 |\n| subsample / colsample | 0.6~1 / 0.5~1 | 0.5~1 / 0.4~1 |\n| reg_alpha | 없음 | 1e-4~10 (log) |\n| reg_lambda | 1e-3~10 | 1e-4~20 (log) |\n| min_split_gain | 없음 | 0~1 |\n| **scale_pos_weight** | 5.03 고정 | **1~10 (Class Weight 강도도 탐색)** |",
"""def make_model(p):
    return LGBMClassifier(n_estimators=p['n_estimators'], learning_rate=p['learning_rate'], num_leaves=p['num_leaves'],
                          max_depth=p['max_depth'], min_child_samples=p['min_child_samples'], subsample=p['subsample'],
                          subsample_freq=1, colsample_bytree=p['colsample_bytree'], reg_alpha=p['reg_alpha'],
                          reg_lambda=p['reg_lambda'], min_split_gain=p['min_split_gain'], scale_pos_weight=p['scale_pos_weight'],
                          random_state=SEED, verbose=-1, n_jobs=2)

def objective(trial):
    p = {'n_estimators': trial.suggest_int('n_estimators', 100, 1200, step=50),
         'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
         'num_leaves': trial.suggest_int('num_leaves', 8, 200, log=True),
         'max_depth': trial.suggest_categorical('max_depth', [-1, 3, 4, 5, 6, 8, 10, 12]),
         'min_child_samples': trial.suggest_int('min_child_samples', 5, 100, log=True),
         'subsample': trial.suggest_float('subsample', 0.5, 1.0),
         'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
         'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10, log=True),
         'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 20, log=True),
         'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
         'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1.0, 10.0)}
    return cross_val_score(make_pipeline(make_model(p), X_ref=X_train), X_train, y_train, cv=CV, scoring=SCORING['f2'], n_jobs=1).mean()

study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
# 기준점: 04의 기본값 설정을 첫 시도로 넣어 '기본값보다 나은 곳'을 찾게 함
study.enqueue_trial({'n_estimators': 300, 'learning_rate': 0.05, 'num_leaves': 31, 'max_depth': -1, 'min_child_samples': 20,
                     'subsample': 1.0, 'colsample_bytree': 1.0, 'reg_alpha': 1e-4, 'reg_lambda': 1e-4, 'min_split_gain': 0.0,
                     'scale_pos_weight': float(pos_weight)})
t0 = time.time(); study.optimize(objective, n_trials=80); print(f'{time.time() - t0:.0f}초')
trials = study.trials_dataframe().sort_values('value', ascending=False)
trials.to_csv(RESULTS / 'optuna_trials.csv', index=False)
print('첫 시도(기본값 + 규제 1e-4) F2:', round(study.trials[0].value, 4), '| 실제 기본값(규제 0) F2: 0.8839 (04)')
print('탐색 최고 F2:', round(study.best_value, 4))
pd.Series(study.best_params)""",
"""fig, axes = plt.subplots(1, 2, figsize=(12, 4))
vals = trials.sort_values('number')['value'].values
axes[0].plot(vals, '.', alpha=.5, label='trial'); axes[0].plot(np.maximum.accumulate(vals), 'r-', label='best so far')
axes[0].axhline(study.trials[0].value, ls='--', c='gray', label='default (trial 0)'); axes[0].set_xlabel('trial'); axes[0].set_ylabel('CV F2'); axes[0].legend()
imp = optuna.importance.get_param_importances(study)
pd.Series(imp).sort_values().plot.barh(ax=axes[1]); axes[1].set_title('param importance (fANOVA)')
plt.tight_layout(); plt.savefig(RESULTS / 'figures' / 'optuna_history.png', dpi=120); plt.show()
pd.Series(imp).round(3)""",
"note:optuna",
"md:## 2. 탐색 분할 과적합 확인 — 다른 시드의 반복 CV(5-Fold × 5회)에서 쌍 비교\n\n탐색 최고점은 같은 5개 fold를 80번 들여다본 결과라 낙관적으로 부풀 수 있습니다(선택 편향). 탐색에 쓰지 않은 분할(시드 7)에서 기본값과 상위 3개 설정을 같은 25개 분할로 비교합니다.",
"""RCV2 = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7)
# 주의: 탐색 공간의 reg_alpha·reg_lambda 하한(1e-4)이 작은 규제를 만들어 첫 시도 점수(0.8783)가 실제 기본값(0.8839)보다 낮다.
# 비교의 기준은 실제 최종 모델과 같은 '규제 0' 설정으로 둔다.
default_p = {**study.trials[0].params, 'reg_alpha': 0.0, 'reg_lambda': 0.0}
top = [t for t in sorted([t for t in study.trials if t.value is not None], key=lambda t: -t.value) if t.number != 0][:3]
cands = {'기본값 (현재 최종)': default_p, **{f'Optuna #{t.number}': t.params for t in top}}
sc = {k: cross_val_score(make_pipeline(make_model(p), X_ref=X_train), X_train, y_train, cv=RCV2, scoring=SCORING['f2'], n_jobs=1) for k, p in cands.items()}
def ci(a):
    m = a.mean(); h = stats.t.ppf(.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)); return m, m - h, m + h
base = sc['기본값 (현재 최종)']; rows = []
for k, a in sc.items():
    m, lo, hi = ci(a); d = a - base; dm, dlo, dhi = ci(d)
    rows.append({'설정': k, '탐색 CV F2 (시드 42)': next((t.value for t in study.trials if t.params == cands[k]), np.nan),
                 '검증 CV F2 평균 (시드 7)': m, '95% 하한': lo, '95% 상한': hi, 'Δ vs 기본값': dm, 'Δ 하한': dlo, 'Δ 상한': dhi,
                 '기본값보다 높은 분할 /25': int((d > 0).sum()),
                 '채택 기준 충족': bool(dm >= 0.005 and dlo > 0) if k != '기본값 (현재 최종)' else None})
check = pd.DataFrame(rows).set_index('설정')
check.to_csv(RESULTS / 'optuna_recheck.csv')
check""",
"""params_tbl = pd.DataFrame(cands).T[['n_estimators', 'learning_rate', 'num_leaves', 'max_depth', 'min_child_samples',
                                     'subsample', 'colsample_bytree', 'reg_lambda', 'scale_pos_weight']]
params_tbl""",
"note:recheck",
"md:## 3. 결정",
"""adopt = check['채택 기준 충족'].dropna()
winner = adopt[adopt].index.tolist()
if winner:
    best_name = check.loc[winner, '검증 CV F2 평균 (시드 7)'].idxmax()
    print('채택:', best_name, cands[best_name])
else:
    print('채택 기준을 만족한 설정 없음 → 최종 모델(LightGBM + Class Weight 기본값, 임계값 0.19) 유지')
json_out = {'adopted': bool(winner), 'best_search_f2': study.best_value, 'default_search_f2': study.trials[0].value}
pd.Series(json_out)""",
"note:tune_decision",
]

import sys
ONLY = sys.argv[1:]
for name, cells in [('01_EDA_품질점검', nb1), ('02_전처리_Baseline', nb2), ('03_불균형처리_비교', nb3),
                    ('04_튜닝_최종모델_도전AC', nb4), ('05_SHAP_해석_도전B', nb5), ('06_의사결정_검증', nb6), ('07_튜닝_확장', nb7)]:
    if ONLY and not any(name.startswith(o) for o in ONLY):
        continue
    nbf.write(nb(cells), f'notebooks/{name}.ipynb')
print('ok')
