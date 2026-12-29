# 이커머스 고객 이탈 예측 — 불균형 데이터 분류 모델링

KANT 데이터 사이언스 2기 **[프로젝트 1] ML 분류 모델링 w. 불균형 데이터** · 주제: [이커머스] 고객 이탈 예측

> 핵심 결과: **LightGBM + Class Weight + 임계값 0.19**로 Test에서 실제 이탈 고객 168명 중 **163명(Recall 0.970)** 을 찾았습니다. 처리 전 Baseline보다 놓친 이탈 고객(FN)은 **15명에서 5명**으로 줄었고, 대가로 오경보(FP)가 8명에서 57명으로 늘었습니다. 반복 교차검증(25개 분할)에서 Class Weight 효과는 일관되게 확인됐고, 임계값 0.19는 '지킨 고객 가치 × 유지 성공률 ≥ 혜택 비용의 5배'일 때 순이익이 최대가 되는 값임을 비용 시나리오로 검증했습니다.

---

## 1. 문제 정의

| 항목 | 내용 |
| --- | --- |
| 상황 | 이커머스 기업 데이터 분석 TF. 이탈 가능성이 높은 고객을 미리 찾아 유지 캠페인 대상을 선정 |
| Target | `Churn`: **1 = 이탈(Positive)**, 0 = 비이탈 |
| FN (이탈 → 비이탈로 예측) | 유지 조치 없이 고객 이탈 → 향후 구매(고객 생애가치) 손실 |
| FP (비이탈 → 이탈로 예측) | 떠나지 않을 고객에게 쿠폰·캐시백 지급 → 혜택 비용 |
| 우선 관리할 오류 | **FN**. 단 FP가 과하면 캠페인 예산이 낭비되므로 Precision도 함께 관리 |

## 2. 데이터

- 출처: Kaggle [Ecommerce Customer Churn Analysis and Prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) (Ankit Verma), `E Commerce Dataset.xlsx`의 `E Comm` 시트
- 원본 5,630명 × 20컬럼 → 정제 후 **5,073명 × 18 Feature**

| | 원본 | 정제 후 | Train (80%) | Test (20%) |
| --- | --- | --- | --- | --- |
| 이탈 | 948 (16.84%) | 841 (16.58%) | 673 | 168 |
| 비이탈 | 4,682 | 4,232 | 3,385 | 847 |

비이탈:이탈 = 약 5 : 1. 전부 '비이탈'로 찍어도 Accuracy가 83%라 **Accuracy로는 평가할 수 없습니다.**

![class distribution](results/figures/class_distribution.png)

## 3. 데이터 품질 점검과 전처리

| 항목 | 확인 결과 | 처리와 근거 |
| --- | --- | --- |
| 범주 표기 불일치 | `Phone`/`Mobile Phone`, `CC`/`Credit Card`, `COD`/`Cash on Delivery`, `Mobile`/`Mobile Phone` | 같은 의미로 통일 |
| **중복** | CustomerID만 다르고 나머지가 완전히 같은 행 557개(라벨 충돌 0) | **분할 전 제거**. Train 5-Fold CV로 확인하니 남기면 F1 0.861 → 0.871, Precision 0.906 → 0.925로 실제보다 좋게 보임(Test는 사용하지 않음) |
| 결측 | 7개 수치형에 각 4.5~5.5%, 한 행에 최대 1개 | 삭제하면 33% 손실 → **중앙값 대체 + 결측 플래그**. Tenure 결측 고객의 이탈률 30.7%(있을 때 16.2%)처럼 결측 여부 자체가 정보 |
| 이상치 | WarehouseToHome 126·127(다음 값 36) 등 | 2건뿐이고 트리는 영향이 작아 유지 |
| 식별자·누수 | CustomerID | 제외. '최근 한 달' 변수는 측정 시점이 문서화되지 않은 점을 한계로 기록 |
| 범주형 5개 | 명목형 | One-Hot (SMOTENC에서는 범주로 취급) |
| 스케일링 | 연속형 | StandardScaler (로지스틱 회귀용) |

모든 학습형 전처리(대체·스케일링·인코딩)와 샘플링은 `imblearn.Pipeline` 안에 넣어 **CV의 학습 fold에서만 fit**되도록 했습니다.

**EDA 주요 발견**: 이용 기간 0~1개월 고객의 이탈률이 50%대(2개월 이후 8% 이하), 불만 제기 고객 31% vs 11%, 미혼 27% vs 기혼 11%, 선호 카테고리 Mobile Phone 26% vs Grocery 4%. 만족도 5점 고객의 이탈률(23%)이 1점(12%)보다 높아 직관과 반대인 패턴도 있었습니다.

![churn by category](results/figures/churn_by_category.png)

## 4. 평가 기준

| 지표 | 역할 |
| --- | --- |
| **F2 (Churn=1)** | 모델·처리 방법·하이퍼파라미터·임계값 **선택 기준**. Recall을 Precision보다 더 무겁게(β=2) 반영해 'FN이 더 비싸다'는 문제 정의를 수치화 |
| Recall / Precision | 놓친 이탈(FN) / 오경보(FP) 관리 |
| F1, PR-AUC | 균형 참고 / 임계값과 무관한 순위 성능 |
| Accuracy, ROC-AUC | 참고용 |

검증: Train 내부 **5-Fold Stratified CV**로 모든 비교·튜닝을 하고, Test는 최종 모델 선정 후 1회만 사용했습니다.

## 5. Baseline (불균형 처리 없음, CV 평균)

| 모델 | Precision | Recall | F1 | F2 | 놓친 이탈 (OOF) |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 0.9055 | 0.8217 | 0.8612 | **0.8370** | 120 / 673 |
| XGBoost | 0.9001 | 0.8158 | 0.8556 | 0.8312 | 124 |
| RandomForest | 0.9196 | 0.7311 | 0.8140 | 0.7620 | 181 |
| DecisionTree | 0.7640 | 0.5319 | 0.6259 | 0.5657 | 315 |
| LogisticRegression | 0.7471 | 0.5305 | 0.6203 | 0.5631 | 316 |

선형·단일 트리 모델은 Accuracy가 0.89인데도 이탈 고객의 47%를 놓쳤습니다(정확도의 함정). 모든 모델에서 Precision > Recall로, 다수 클래스 쪽으로 기울어 있었습니다.

## 6. 클래스 불균형 처리와 처리 전후 비교

적용: **Class Weight**(`class_weight='balanced'` / `scale_pos_weight≈5.03`), **Random Under-Sampling**, **SMOTENC**(범주형을 보간하지 않는 SMOTE). 샘플링은 이탈:비이탈 **1:3, 1:2, 1:1** 세 비율로 각각 실험했습니다(총 40개 조합).

| 모델 | 처리 | Precision | Recall | F1 | F2 | ΔF2 (vs 처리 없음) |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 없음 | 0.9055 | 0.8217 | 0.8612 | 0.8370 | — |
| LightGBM | **Class Weight** | 0.8610 | 0.8901 | 0.8751 | **0.8839** | **+4.70%p** |
| LightGBM | RUS 1:1 | 0.6430 | 0.9109 | 0.7535 | 0.8405 | +0.35%p |
| LightGBM | SMOTENC 1:2 | 0.8915 | 0.8395 | 0.8645 | 0.8493 | +1.23%p |
| XGBoost | Class Weight | 0.8555 | 0.8648 | 0.8597 | 0.8627 | +3.15%p |
| XGBoost | SMOTENC 1:2 | 0.8802 | 0.7994 | 0.8376 | 0.8142 | −1.70%p |
| RandomForest | Class Weight | 0.8550 | 0.8589 | 0.8566 | 0.8579 | +9.59%p |
| LogisticRegression | Class Weight | 0.4745 | 0.8322 | 0.6044 | 0.7231 | +16.00%p |

![trade-off](results/figures/pr_tradeoff.png)

**Trade-off 분석**
- 비율을 1:1에 가깝게 맞출수록 Recall↑·Precision↓가 커집니다. LightGBM RUS 1:3 → 1:1에서 Recall +3.4 → +8.9%p, Precision −7.3 → −26.3%p.
- 오분류 건수(OOF, **5개 모델 × 4개 처리 전부**): 부스팅 + Class Weight가 가장 효율적이었습니다. LightGBM은 FN −46명 / FP +39명(이탈 1명당 오경보 0.85명), XGBoost는 FN −33 / FP +38. 반면 **RUS 1:1은 모든 모델에서 FP +284 ~ +513명**, LR·DT는 어떤 처리를 해도 FN 100명대·FP 300~600명대로 남았습니다. XGBoost SMOTENC 1:2는 FN이 오히려 11명 늘었습니다.

![oof confusion grid](results/figures/oof_confusion_grid.png)
- 처리 효과는 모델마다 다릅니다. 다수결·선형 경계로 다수 클래스에 끌려가는 LR·DT는 F2가 +16~17%p 올랐지만, 앞선 트리의 오답에 집중하는 부스팅은 이미 Recall이 높아 개선 폭이 작았고, XGBoost는 SMOTENC에서 오히려 떨어졌습니다.
- RUS는 학습 fold마다 비이탈 약 1,100~2,200명을 버려 Precision과 PR-AUC가 크게 떨어졌습니다.

## 7. 교차검증 기반 튜닝 (RandomizedSearchCV, 30회, scoring=F2)

| 모델 (Class Weight) | 기본값 CV F2 | 탐색 최고 CV F2 | 채택 |
| --- | --- | --- | --- |
| LightGBM | **0.8839** | 0.8801 | 기본값 (탐색 결과가 더 낮음) |
| XGBoost | 0.8627 | **0.8834** | 튜닝값 |
| RandomForest | 0.8579 | **0.8617** | 튜닝값 |

탐색 범위와 최적 파라미터는 `results/tuning_results.csv`와 노트북 04에 있습니다. 세 후보의 차이는 fold 간 표준편차(약 2.9%p)보다 작았습니다.

## 8. 도전 실습

- **A. Threshold 조정 (Train OOF 확률로 결정)**: 모델별 F2 최대 임계값은 LightGBM 0.19(F2 0.8913), XGBoost 0.36(0.8891), RandomForest 0.37(0.8782)로 모두 달랐습니다. F2 곡선이 0.2~0.5 구간에서 평평해, 이 구간에서는 캠페인 예산이 실제 임계값을 정하는 기준이 됩니다.
- **B. SHAP**: 예측 기여 1위 Tenure(짧을수록 이탈↑), 2위 Complain, 3위 NumberOfAddress, 4위 CashbackAmount(낮을수록 이탈↑). 분할 기반 Feature Importance는 연속형 변수를 과대평가했습니다(Complain이 9위). SHAP은 인과가 아니라 모델의 사용 패턴으로 해석했습니다.
- **C. Feature Engineering**: 주문당 캐시백, 주문당 쿠폰, 신규 고객 플래그, 저만족×불만 플래그를 추가했더니 CV F2가 0.8839 → 0.8754로 낮아져 **미채택**했습니다. 부스팅이 이미 조합을 학습하고 있어 중복 정보가 됐다고 판단합니다.

![shap](results/figures/shap_beeswarm.png)

## 9. 최종 모델과 Test 결과

**LightGBM + Class Weight (기본 하이퍼파라미터) + 임계값 0.19**
- 선정 근거: 임계값까지 조정한 OOF F2가 최고(0.8913), 0.5에서도 CV F2 최고(0.8839), 데이터를 버리거나 합성하지 않는 처리 방식, 단순하고 재현이 쉬움.
- 대안: 오경보 비용이 크면 XGBoost(튜닝, 0.36)가 비슷한 F2에서 Precision이 더 높습니다(0.84 vs 0.75).

| Test (이탈 168 / 비이탈 847) | Recall | Precision | F1 | F2 | FN | FP |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (LightGBM, 처리 없음, 0.5) | 0.9107 | 0.9503 | 0.9301 | 0.9184 | 15 | 8 |
| + Class Weight (0.5) | 0.9167 | 0.8851 | 0.9006 | 0.9102 | 14 | 20 |
| **최종 (Class Weight, 0.19)** | **0.9702** | 0.7409 | 0.8402 | 0.9137 | **5** | 57 |

PR-AUC 0.9685, ROC-AUC 0.9902.

![test confusion](results/figures/test_confusion.png)

**해석**: 놓친 이탈 고객은 15명에서 5명으로 줄었지만, Test F2는 Baseline과 거의 같습니다(0.914 vs 0.918). 우열은 CV로 판단하고 Test는 확인용으로 썼으며, Test를 보고 설정을 바꾸지 않았습니다. 이 차이가 의미 있는지는 아래 11장의 부트스트랩으로 따로 확인했습니다.

## 11. 의사결정 검증 (노트북 06)

선정한 모델이 **통계적으로도, 비즈니스적으로도** 타당한지 네 가지로 다시 확인했습니다.

**① 반복 교차검증 (5-Fold × 5회, 같은 25개 분할에서 쌍 비교)**

| 설정 | F2 평균 | 95% 구간 | 최종 모델과의 차이 | 최종이 앞선 분할 |
| --- | --- | --- | --- | --- |
| **LightGBM Class Weight (최종)** | **0.880** | 0.867 ~ 0.893 | — | — |
| XGBoost Class Weight (튜닝) | 0.874 | 0.861 ~ 0.887 | −0.006 (−0.010 ~ −0.002) | 17 / 25 |
| RandomForest Class Weight (튜닝) | 0.864 | 0.853 ~ 0.875 | −0.016 | 22 / 25 |
| LightGBM SMOTENC 1:2 | 0.841 | 0.828 ~ 0.854 | −0.040 | 25 / 25 |
| LightGBM 처리 없음 | 0.839 | 0.825 ~ 0.853 | −0.041 | 25 / 25 |
| LightGBM RUS 1:1 | 0.835 | 0.827 ~ 0.844 | −0.045 | 24 / 25 |

→ Class Weight의 효과(+0.04)는 분할 운이 아니라 일관된 차이입니다. 다만 **XGBoost와의 차이는 실무적으로 동급** 수준이며, LightGBM을 고른 실제 이유는 기본 설정으로 같은 성능이 나와 튜닝·유지보수 부담이 적다는 점입니다.

![repeated cv](results/figures/repeated_cv_ci.png)

**② 확률 보정 (Calibration)** — Class Weight 모델의 평균 예측확률은 0.182로 실제 이탈률 0.166보다 높습니다. 순위 점수로 쓰는 데는 문제가 없지만, 확률을 그대로 기대 비용 계산에 쓰면 과대평가됩니다. isotonic 보정은 Train을 다시 쪼개 학습하다 과적합되어 Brier가 오히려 나빠졌습니다(0.034 → 0.040). 그래서 ③에서는 이론식 대신 OOF 순이익을 직접 최대화했습니다.

**③ 비용 기반 임계값** — 혜택 비용 C, 지킨 고객 가치 V, 유지 성공률 s를 두면 순이익 = TP·(sV − C) − FP·C이고, 판단에 필요한 값은 **k = sV / C** 하나입니다.

| k = sV/C | 순이익 최대 임계값 | Precision | Recall | 1,000명당 순이익 (C 단위) | 0.19 사용 시 |
| --- | --- | --- | --- | --- | --- |
| 1.5 | 0.74 | 0.92 | 0.82 | 55.9 | 25.4 |
| 2 | 0.65 | 0.89 | 0.85 | 124.9 | 103.0 |
| 3 | 0.52 | 0.86 | 0.89 | 271.6 | 258.3 |
| 5 | **0.19** | 0.75 | 0.94 | 568.8 | 568.8 |
| 10 | **0.19** | 0.75 | 0.94 | 1,345.0 | 1,345.0 |

→ **F2 기준 임계값 0.19는 'k ≥ 5'라는 가정과 같습니다.** 마진이 얇으면(k = 2~3) 최적은 0.5~0.65입니다. 임계값은 모델이 아니라 비즈니스가 정하는 값이므로, 대시보드 ⑥ 탭에 C·V·s를 넣으면 바로 다시 고를 수 있는 시뮬레이터를 두었습니다.

![cost curves](results/figures/cost_curves.png)

**④ Test 부트스트랩 (2,000회, 최종 − Baseline)**

| 지표 | 관측 차이 | 95% 구간 |
| --- | --- | --- |
| Recall | +0.060 | +0.026 ~ +0.096 |
| 놓친 이탈(FN) | −10명 | −16 ~ −4명 |
| 오경보(FP) | +49명 | +36 ~ +63명 |
| Precision | −0.209 | −0.265 ~ −0.159 |
| F2 | −0.005 | **−0.039 ~ +0.028 (0 포함)** |

→ 확실한 것은 **'이탈 10명을 더 잡는 대신 오경보 49명을 감수한다'**는 교환이고, F2로는 Baseline보다 낫다고 말할 수 없습니다. 이 교환이 이익인지는 ③의 k로 결정됩니다.

## 12. 활용 방안과 한계

**고객 유지 전략**
1. 가입 첫 달 고객 대상 온보딩(첫 구매 쿠폰, 2·4주차 리마인드). 이탈 위험이 가장 높은 구간입니다.
2. 불만 제기 고객은 24시간 내 처리하고 사과 캐시백을 줍니다. FP여도 CS 개선 효과가 있습니다.
3. 이탈 확률 순위로 예산 안에서 캐시백·쿠폰을 차등 제공합니다. 고객 가치가 혜택 비용보다 충분히 크면(k ≥ 5) 임계값 0.19, 마진이 얇으면(k = 2~3) 0.5~0.65로 운영합니다(11장 ③).
4. 놓친 고객(FN)은 불만이 없고 이용 기간이 중간(약 7.5개월)인 '조용한 이탈'이라, 방문·주문 빈도 감소 같은 행동 변화 데이터를 추가 수집해야 합니다.

**한계와 개선 방향**
- '최근 한 달' 변수의 측정 시점과 이탈 판정 시점의 관계가 문서화되지 않았습니다. 시점 정보가 있다면 시간 기준 분할로 재검증이 필요합니다.
- 중복 557행이 실제 다른 고객일 가능성은 배제하지 못했습니다(라벨 충돌 0, ID만 다름).
- 만족도·최근 주문 경과일이 직관과 반대 방향이라 데이터 생성 과정 확인이 필요합니다.
- **데이터가 지나치게 잘 분리됩니다**(ROC-AUC 0.99). 이용 기간·불만 여부 같은 강한 변수가 이탈 '결과'에 가깝게 측정됐을 수 있어, 실제 운영 성능은 이보다 낮을 가능성이 큽니다.
- Test 표본이 작아(이탈 168명) Test F2의 차이는 통계적으로 구분되지 않습니다(11장 ④).
- C·V·s는 가정값입니다. 실제 쿠폰 비용·고객 생애가치·과거 캠페인 유지율을 받아 임계값을 확정해야 합니다.
- **예측 ≠ 개입 효과.** '이탈할 고객'과 '혜택을 주면 남을 고객'은 다릅니다. 다음 단계는 상위 위험군 일부에만 혜택을 주는 **A/B 테스트**로 유지 성공률 s를 실측하고, 데이터가 쌓이면 **Uplift 모델**로 '개입하면 달라질 고객'을 직접 고르는 것입니다.

---

## 실행 방법

```bash
pip install -r requirements.txt
# 노트북 실행 (notebooks/ 폴더에서 01 → 06 순서, 각 노트북은 위에서 아래로 실행)
jupyter notebook notebooks/
# 대시보드 (프로젝트 루트에서)
streamlit run app/streamlit_app.py
```

- 데이터: `data/E Commerce Dataset.xlsx` (Kaggle에서 내려받아 이 위치에 저장)
- 노트북 04가 가장 오래 걸립니다(튜닝, 2코어 기준 약 10분). 대시보드는 `results/`의 저장된 결과만 읽으며 모델을 다시 학습하지 않습니다.
- 재현성: 분할·CV·샘플링·모델 모두 `random_state=42`

## 대시보드 구성 (`app/streamlit_app.py`)

| 탭 | 내용 |
| --- | --- |
| ① 데이터·클래스 분포 | 클래스 분포, 변수별 이탈률(선택), 품질 처리 요약 |
| ② 모델별 성능 비교 | 지표·처리 방법을 골라 40개 조합 CV 결과 비교, 튜닝 결과 |
| ③ 불균형 처리 전후 | 모델을 골라 처리별 Precision·Recall·F2 변화량(%p), 오분류 건수 변화, 5×4 Confusion Matrix 격자 |
| ④ 최종 모델 (Test) | Test 지표, Confusion Matrix, PR/ROC 곡선, 임계값 슬라이더(OOF) |
| ⑤ 해석·전략 | SHAP, 고객 유지 전략 |
| ⑥ 의사결정 검증 | 반복 CV 신뢰구간, Calibration, **비용 기반 임계값 시뮬레이터**(C·V·s 입력), Test 부트스트랩 |

| | |
| --- | --- |
| ![](results/figures/dashboard_1.png) | ![](results/figures/dashboard_3.png) |
| ![](results/figures/dashboard_4.png) | ![](results/figures/dashboard_7_simulator.png) |

## 폴더 구조

```
├── data/                     # E Commerce Dataset.xlsx
├── notebooks/
│   ├── 01_EDA_품질점검.ipynb          # 문제 정의, EDA, 결측·중복·이상치·누수 점검
│   ├── 02_전처리_Baseline.ipynb       # 평가 기준, 분할, Pipeline, Baseline 5개 모델
│   ├── 03_불균형처리_비교.ipynb        # Class Weight·RUS·SMOTENC(1:3·1:2·1:1), 처리 전후 비교
│   ├── 04_튜닝_최종모델_도전AC.ipynb   # 튜닝, Feature Engineering, Threshold, 최종 모델, Test 평가
│   ├── 05_SHAP_해석_도전B.ipynb       # SHAP, 오분류 사례, 고객 유지 전략
│   └── 06_의사결정_검증.ipynb         # 반복 CV 신뢰구간, Calibration, 비용 기반 임계값, Test 부트스트랩
├── src/churn_utils.py        # 공통 함수 (정제, Pipeline, 모델, CV 평가)
├── app/streamlit_app.py      # Streamlit 대시보드
├── results/                  # 실험 결과 CSV, 그림, 최종 모델(joblib)
└── requirements.txt
```

## 환경

Python 3.13 · pandas 3.0 · scikit-learn 1.9.1 · imbalanced-learn 0.14.2 · XGBoost 3.5.0 · LightGBM 4.7.0 · SHAP 0.54.1 · Streamlit 1.69.0
