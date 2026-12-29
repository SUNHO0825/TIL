"""이커머스 고객 이탈 예측 — 분석·모델 성능 비교 대시보드.
실행: 프로젝트 루트에서 `streamlit run app/streamlit_app.py`
노트북 01~05를 실행해 results/ 폴더에 저장된 실제 실험 결과만 사용합니다(재학습 없음)."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
FIG = RES / 'figures'

st.set_page_config(page_title='E-commerce Churn Dashboard', layout='wide')


@st.cache_data
def load(name, **kw):
    return pd.read_csv(RES / name, **kw)


def fig_or_note(name, caption=None):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption, width='stretch')
    else:
        st.info(f'{name} 없음 — 노트북을 먼저 실행하세요.')


st.title('이커머스 고객 이탈 예측 대시보드')
st.caption('Kaggle "Ecommerce Customer Churn Analysis and Prediction" · 불균형 이진 분류 · 핵심 지표: 이탈 클래스 F2 (Recall 가중)')

train = load('train_split.csv'); test = load('test_split.csv')
data = pd.concat([train, test], ignore_index=True)
cv = load('cv_results.csv', keep_default_na=False)
test_res = load('test_results.csv', index_col=0)
cm_test = load('test_confusion.csv', index_col=0)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(['① 데이터·클래스 분포', '② 모델별 성능 비교', '③ 불균형 처리 전후', '④ 최종 모델 (Test)', '⑤ 해석·전략', '⑥ 의사결정 검증'])

# ---------------- ① 데이터
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('정제 후 고객 수', f'{len(data):,}', '-557 중복 제거')
    c2.metric('이탈 고객', f'{int(data.Churn.sum()):,}', f'{data.Churn.mean():.1%}')
    c3.metric('비이탈:이탈', f'{(data.Churn == 0).sum() / data.Churn.sum():.2f} : 1')
    c4.metric('Train / Test', f'{len(train):,} / {len(test):,}', 'stratified 8:2')
    left, right = st.columns([1, 1.4])
    with left:
        fig, ax = plt.subplots(figsize=(4, 3))
        cnt = data.Churn.value_counts().sort_index()
        ax.bar(['Non-churn', 'Churn'], cnt.values, color=['#8da0cb', '#fc8d62'])
        for i, v in enumerate(cnt.values):
            ax.text(i, v, f'{v:,} ({v / cnt.sum():.1%})', ha='center', va='bottom', fontsize=9)
        ax.set_ylim(0, cnt.max() * 1.2); ax.set_title('Target distribution')
        st.pyplot(fig)
    with right:
        col = st.selectbox('변수별 이탈률', ['PreferedOrderCat', 'MaritalStatus', 'PreferredPaymentMode', 'Complain', 'CityTier',
                                       'SatisfactionScore', 'PreferredLoginDevice', 'Gender'])
        rate = data.groupby(col)['Churn'].agg(['mean', 'size']).sort_values('mean', ascending=False)
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(rate.index.astype(str), rate['mean'], color='#fc8d62'); ax.axhline(data.Churn.mean(), ls='--', c='gray')
        ax.set_ylabel('churn rate'); ax.tick_params(axis='x', rotation=20)
        st.pyplot(fig)
        st.dataframe(rate.rename(columns={'mean': '이탈률', 'size': '고객 수'}).style.format({'이탈률': '{:.1%}'}))
    st.subheader('이용 기간(Tenure)·만족도·캐시백과 이탈')
    fig_or_note('churn_by_numeric.png')
    st.markdown('**데이터 품질 처리 요약**: 표기 통일(Phone→Mobile Phone, CC→Credit Card, COD→Cash on Delivery, Mobile→Mobile Phone) · '
                'CustomerID 제외 · 완전 중복 557행 제거(Train/Test 누수 방지) · 수치형 7개 결측은 중앙값 대체 + 결측 플래그(결측 고객의 이탈률이 다름)')

# ---------------- ② 모델 비교
with tab2:
    metric = st.radio('지표', ['f2', 'recall', 'precision', 'f1', 'accuracy', 'pr_auc', 'roc_auc'], horizontal=True)
    treatments = st.multiselect('불균형 처리', list(cv.treatment.unique()), default=['None', 'ClassWeight', 'RUS 1:1', 'SMOTENC 1:2'])
    sub = cv[cv.treatment.isin(treatments)]
    piv = sub.pivot(index='model', columns='treatment', values=metric)[treatments]
    fig, ax = plt.subplots(figsize=(10, 4))
    piv.plot.bar(ax=ax); ax.set_ylabel(f'CV {metric}'); ax.set_ylim(max(0, piv.min().min() - 0.1), 1); ax.tick_params(axis='x', rotation=0)
    ax.legend(ncol=4, fontsize=8)
    st.pyplot(fig)
    st.caption('Train 내부 5-Fold Stratified CV 평균 · 임계값 0.5 · Test 미사용')
    st.dataframe(cv.sort_values(metric, ascending=False).reset_index(drop=True).style.format(precision=4)
                 .background_gradient(subset=[metric], cmap='Oranges'), width='stretch', height=420)
    tune_p = RES / 'tuning_results.csv'
    if tune_p.exists():
        st.subheader('Hyperparameter Tuning (RandomizedSearchCV, F2)')
        st.dataframe(load('tuning_results.csv'), width='stretch')

# ---------------- ③ 처리 전후
with tab3:
    model = st.selectbox('모델', ['LightGBM', 'XGBoost', 'RandomForest', 'LogisticRegression', 'DecisionTree'])
    g = cv[cv.model == model].set_index('treatment')
    base = g.loc['None']
    d = (g.drop('None')[['precision', 'recall', 'f1', 'f2', 'accuracy']] - base[['precision', 'recall', 'f1', 'f2', 'accuracy']]) * 100
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4))
        d[['precision', 'recall', 'f2']].plot.barh(ax=ax, color=['#66c2a5', '#fc8d62', '#8da0cb'])
        ax.axvline(0, c='k', lw=.8); ax.set_xlabel('change vs. no treatment (%p)'); ax.set_title(f'{model}: before → after')
        st.pyplot(fig)
    with c2:
        st.dataframe(d.round(2).rename(columns=lambda c: c + ' Δ%p'), width='stretch')
    st.markdown('Recall이 오르면 Precision이 내려가는 **Trade-off**가 처리 방법·비율마다 다르게 나타납니다. 1:1에 가까울수록 Recall↑·Precision↓가 커집니다.')
    fig_or_note('pr_tradeoff.png', 'Precision–Recall trade-off (★ = 처리 없음)')
    err_p = RES / 'oof_error_counts.csv'
    if err_p.exists():
        st.subheader('오분류 건수 변화 (Train out-of-fold)')
        err = load('oof_error_counts.csv', keep_default_na=False)
        st.dataframe(err[err.model == model].set_index('treatment'), width='stretch')
        fig_or_note('oof_confusion_grid.png', '5개 모델 × 처리별 Confusion Matrix (OOF)')

# ---------------- ④ 최종 모델
with tab4:
    meta = {}
    if (RES / 'final_model.joblib').exists():
        import joblib, sys
        sys.path.insert(0, str(ROOT))
        art = joblib.load(RES / 'final_model.joblib')
        meta = {k: art.get(k) for k in ['name', 'threshold', 'use_fe', 'config']}
    if meta:
        cfg = '기본 하이퍼파라미터(튜닝 탐색 결과가 더 낮아 유지)' if str(meta.get('config', '')).startswith('default') else 'RandomizedSearchCV 튜닝'
        st.markdown(f"**최종 모델**: {meta['name']} · Class Weight · {cfg}{' · Feature Engineering' if meta['use_fe'] else ''} · 임계값 **{meta['threshold']:.2f}** (Train OOF F2 최대)")
        st.caption('모델·처리 방법 선택은 Train 5-Fold CV 기준. Test는 선택 후 1회만 평가(이탈 168명이라 지표 변동이 큼).')
    last = test_res.iloc[-1]; first = test_res.iloc[0]
    c = st.columns(5)
    for col, m in zip(c, ['recall', 'precision', 'f1', 'f2', 'accuracy']):
        col.metric(f'Test {m}', f'{last[m]:.3f}', f'{(last[m] - first[m]) * 100:+.1f}%p vs Baseline')
    st.dataframe(test_res.style.format('{:.4f}').highlight_max(color='#ffe0b3'), width='stretch')
    c1, c2 = st.columns(2)
    with c1:
        fig_or_note('test_confusion.png', 'Test Confusion Matrix')
    with c2:
        st.dataframe(cm_test, width='stretch')
        b, f = cm_test.iloc[0], cm_test.iloc[-1]
        st.markdown(f"- 놓친 이탈 고객(FN): **{int(b.FN)} → {int(f.FN)}명**\n- 잘못 경보(FP): **{int(b.FP)} → {int(f.FP)}명**\n- 실제 이탈 {int(b.FN + b.TP)}명 중 {int(f.TP)}명 포착")
    fig_or_note('test_curves.png')
    thr_p = RES / 'threshold_oof.csv'
    if thr_p.exists():
        st.subheader('임계값에 따른 성능 (Train OOF)')
        thr = load('threshold_oof.csv')
        mname = st.selectbox('모델 ', thr.model.unique())
        t = st.slider('threshold', 0.10, 0.90, 0.50, 0.01)
        row = thr[(thr.model == mname) & (np.isclose(thr.threshold, t))].iloc[0]
        cc = st.columns(4)
        for col, m in zip(cc, ['precision', 'recall', 'f1', 'f2']):
            col.metric(m, f'{row[m]:.3f}')
        fig_or_note('threshold_curves.png')

# ---------------- ⑤ 해석
with tab5:
    fig_or_note('shap_beeswarm.png', 'Global SHAP (Test) — 예측에 대한 기여이며 인과관계가 아님')
    if (RES / 'shap_global.csv').exists():
        st.dataframe(load('shap_global.csv', index_col=0), width='stretch')
    st.markdown("""
**고객 유지 전략 (모델 예측 활용)**
1. **신규 고객 온보딩**: 가입 0~1개월 고객의 이탈률이 약 50%로 가장 높음 → 첫 달 웰컴 쿠폰·첫 구매 가이드
2. **불만 제기 고객 즉시 대응**: Complain=1 고객 이탈률 31% vs 11% → 불만 접수 후 24시간 내 해결·보상
3. **이탈 위험 점수 기반 차등 혜택**: 확률 상위 고객에게 캐시백·쿠폰을 집중 (FP 비용 = 혜택비, FN 비용 = 고객 생애가치 손실)
4. **임계값은 캠페인 예산에 맞춰 조정**: 예산이 크면 낮은 임계값(Recall↑), 작으면 높은 임계값(Precision↑)
""")

# ---------------- ⑥ 의사결정 검증
with tab6:
    st.subheader('반복 교차검증(5-Fold × 5회) F2 신뢰구간')
    if (RES / 'repeated_cv.csv').exists():
        st.dataframe(load('repeated_cv.csv', index_col=0).style.format(precision=4), width='stretch')
        fig_or_note('repeated_cv_ci.png')
    st.subheader('확률 보정 (Calibration)')
    fig_or_note('calibration.png', 'Class Weight는 확률을 부풀림 → 기대 비용 계산 시 보정 필요')
    st.subheader('비용 기반 임계값 시뮬레이터 (Train OOF 확률)')
    if (RES / 'oof_final_proba.csv').exists():
        oofp = load('oof_final_proba.csv')
        c1, c2, c3 = st.columns(3)
        C = c1.number_input('혜택 1건 비용 C (원)', 1000, 100000, 10000, 1000)
        V = c2.number_input('지킨 고객 1명의 가치 V (원)', 10000, 2000000, 100000, 10000)
        s_ = c3.slider('유지 성공률 s', 0.05, 1.0, 0.30, 0.05)
        k = s_ * V / C
        grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
        y = oofp['y'].values; p = oofp['p_cw'].values
        nb = np.array([((p >= t) & (y == 1)).sum() * (s_ * V - C) - ((p >= t) & (y == 0)).sum() * C for t in grid]) / len(y) * 1000
        best = grid[nb.argmax()]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('k = sV/C', f'{k:.2f}')
        m2.metric('최적 임계값', f'{best:.2f}')
        pred = p >= best
        m3.metric('타깃 고객 비율', f'{pred.mean():.1%}')
        m4.metric('고객 1,000명당 기대 순이익', f'{nb.max():,.0f}원')
        tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum(); fn = ((~pred) & (y == 1)).sum()
        st.caption(f'최적 임계값에서 Precision {tp / max(tp + fp, 1):.3f} · Recall {tp / (tp + fn):.3f} · '
                   f'임계값 0.19 순이익 {nb[np.argmin(abs(grid - 0.19))]:,.0f}원 · 0.5 순이익 {nb[np.argmin(abs(grid - 0.5))]:,.0f}원 (1,000명당)')
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.plot(grid, nb); ax.axvline(best, ls='--', c='red'); ax.axhline(0, c='k', lw=.6)
        ax.set_xlabel('threshold'); ax.set_ylabel('net benefit / 1,000 customers')
        st.pyplot(fig)
    if (RES / 'test_bootstrap.csv').exists():
        st.subheader('Test 부트스트랩 95% 구간 (최종 − Baseline)')
        st.dataframe(load('test_bootstrap.csv', index_col=0).style.format(precision=4), width='stretch')
