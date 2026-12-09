# [KANT 2기] 기초통계 & ML 개인과제

온라인 쇼핑몰 고객 데이터를 활용해 기술통계·단순회귀(기초통계)와 데이터 전처리·EDA·구매 예측 모델링(ML)을 수행한 과제입니다.

## 폴더 구조

```
├── README.md
├── 기초통계/
│   ├── online_shopping_customer_data.csv        # 원본 데이터 (500행 × 13열)
│   ├── Part1_기술통계_이상치분석.ipynb           # 기술통계량, 히스토그램·박스플롯, IQR 이상치
│   └── Part2_방문횟수_구매금액_회귀.ipynb         # 단순 선형회귀, R², 구매금액 예측
└── ML/
    ├── 전자상거래_고객구매_원본데이터.csv           # 원본 데이터 (1,560행 × 15열)
    ├── 전자상거래_고객구매_전처리완료.csv           # Part1 결과물 (1,500행 × 17열)
    ├── Part1_데이터전처리.ipynb                   # 품질 진단, 정제, 파생변수, 저장
    ├── Part2_EDA및시각화.ipynb                    # 고객군 집계, 시각화, Feature 후보
    └── Part3_머신러닝모델링.ipynb                  # 구매 여부 분류 모델, 개선, 심화 검토
```

## 실행 방법

- 환경: Python 3.13 이상, pandas, numpy, matplotlib, seaborn, scikit-learn
- 각 노트북은 같은 폴더의 CSV를 파일 이름으로 읽습니다. 폴더 안에서 노트북을 열고 위에서부터 순서대로 실행하면 됩니다.
- ML은 `Part1 → Part2 → Part3` 순서로 실행합니다. (Part1이 `전처리완료.csv`를 생성합니다.)

## 주요 결과

### 기초통계
| 항목 | 결과 |
|---|---|
| 구매금액 평균 vs 중앙값 | 229,962원 > 216,450원 → 오른쪽 꼬리 분포 |
| IQR 이상치 | 상한 463,975원 초과 10명 (모두 고액) |
| 회귀식 | 예측 구매금액 = 26,060 + 19,053 × 월 방문횟수 |
| R² | 0.331 (방문횟수가 구매금액 변동의 약 33% 설명) |

### ML
| 단계 | 핵심 내용 |
|---|---|
| 전처리 | 형 변환, 범주 표기 통일, 중복 60행 제거, 결측(중앙값·'Unknown'), IQR capping, AgeGroup·PurchaseGrade 파생 |
| EDA | 구매율 VIP 81.5% > Gold 60.5% > Silver 43.2% > Basic 42.4%, 모든 등급에서 쿠폰 사용 고객 구매율이 3~9%p 높음 |
| 모델 | Logistic Regression (C=10, class_weight='balanced') 최종 선택 — 검증 F1 0.657, Recall 0.646, 학습·검증 F1 차이 0.026 |
| 심화 | Decision Tree 과적합 확인(depth 제한 없을 때 Train F1 1.000 / Valid 0.580), GridSearchCV, 예측 기준값 0.4 제안(Recall 0.735) |

### 데이터 누수 검토
- `PurchaseGrade`, `TotalPurchaseAmount`는 구매 결과가 반영되었을 가능성이 있어 모델 입력에서 제외했습니다.
- `LastPurchaseDate`는 기준일(2026-06-01) 이후 날짜가 256건 있어 사용하지 않았습니다.
