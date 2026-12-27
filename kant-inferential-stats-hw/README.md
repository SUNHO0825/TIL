# 추론 통계 & 실험 설계 과제

KANT 데이터 사이언스 2기 「추론 통계 & 실험 설계」 과제 제출물입니다. 주택 분석 컨설팅(Part 1~3)과 게임 A/B 테스트(Part 4)를 다룹니다.

## 파일 구성
| 파일 | 내용 |
| --- | --- |
| `Part1_주방품질_두집단비교.ipynb` | Part 0 데이터 점검 + 1-1~1-3 (Welch t검정, Cohen's d, 안내 권고) |
| `Part2_주방품질_다집단비교.ipynb` | 2-1~2-3 (n=20 추출, ANOVA, Tukey HSD, 상담 가이드) |
| `Part3_건축연도_회귀분석.ipynb` | 3-1~3-3 (NumPy 최소제곱, R², 잔차 진단, 활용 의견) |
| `Part4_게임_AB테스트.ipynb` | 4-1~4-4 (실험 계획, 품질·배정비 점검, 카이제곱 검정, 운영 권고) |
| `추가연습_선택.ipynb` | 추가 A(단일표본·대응표본·상관·카이제곱), 추가 B(검정력·모집 일정) |
| `의사결정_요약.md` | 업무별 핵심 결과·권고, 심화 수행 내용 구분 |
| `data/` | 과제 데이터와 컬럼 정의서 |

## 실행 순서
1. 저장소 루트에서 Jupyter를 실행합니다. 노트북은 `data/` 폴더의 CSV를 상대 경로로 읽습니다.
2. Part1 → Part2 → Part3 → Part4 → 추가연습 순서로 엽니다(서로 독립적이라 어느 것부터 실행해도 됩니다).
3. 각 노트북은 **커널 재시작 후 위에서 아래로 전체 실행**하면 같은 결과가 나오도록 작성했습니다(표본 추출은 `random_state=18` 고정).

## 실행 환경 (제출 버전 실행 기준)
- Python 3.13
- pandas 3.0.5, numpy 2.5.3, scipy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2

```bash
pip install pandas numpy scipy statsmodels matplotlib jupyter
```

## 데이터 저장 위치·출처
- `data/ames_housing.csv`, `data/ames_housing 컬럼정의서.xlsx`: Ames Housing 주택 판매 데이터 (1,460행)
- `data/cookie_cats.csv`, `data/cookie_cats 컬럼정의서.xlsx`: Cookie Cats 게임 A/B 테스트 사용자 데이터 (90,189행)
- 출처: KANT DS 2기 추론통계 과제 데이터 폴더(Google Drive). 두 데이터는 결합하지 않고 따로 분석했습니다.

## 공통 기준
- 유의수준은 0.05이고, 판단에는 반올림 전 값을 사용합니다.
- 표시 규칙: 가격은 소수점 둘째 자리, 통계량·p-value·효과 크기·R²는 소수점 넷째 자리입니다. 매우 작은 p-value는 과학적 표기법으로 씁니다.
- 표본 표준편차는 `ddof=1`, Levene 검정은 `center="median"`을 씁니다.
- 원자료는 보존하고, 결측·제외 처리는 하지 않았습니다(결측 0건).
