/*
===============================================================================
SQL & 데이터베이스 통합 개인과제

Part 6. 윈도우 함수를 활용한 영업부서별 판매 상위 제품 분석
===============================================================================

[과제 개요 및 실무 시나리오]
부서별 제품 판매 실적과 순위, 판매 비중을 분석하여 주요 관리 제품을 파악합니다.

[과제 목표]
GROUP BY, DENSE_RANK, 윈도우 SUM 및 CTE 또는 서브쿼리 활용

[사용 환경]
- PostgreSQL, DBeaver

[데이터베이스 준비 안내]
Part 0 SQL을 실행하여 관계형 테이블을 준비하세요.
분석 기간: 2025-04-01 이상, 2025-07-01 미만
반품을 제외한 모든 판매 거래를 분석합니다. 결제 상태는 제한하지 않습니다.
할인 등이 반영된 sale_amount를 사용하며 기존 테이블을 수정하거나 삭제하지 않습니다.

[사용 데이터]
- 원본 파일: 제약회사_제품판매_데이터.csv
- 테이블: sales, products, product_groups, customers, sales_departments

[제출 결과물]
- 문제별 SQL 코드, 실행 결과 또는 화면 캡처
- 검증 결과 및 판단 근거, 필수 설명(주석)
- 기존 Part 1~3과 동일한 GitHub 저장소에 제출

[실행 전 확인]
Part 4를 먼저 완료하고 base_sales View가 존재하는지 확인하세요.
===============================================================================
*/

/* ============================================================================
문제 6-1. 윈도우 함수를 활용한 영업부서별 판매 상위 제품 분석
===============================================================================
[필수 요구사항]
1. base_sales View를 사용하세요.
2. GROUP BY로 영업부서별·제품별 판매금액 합계(product_sales)를 계산하세요.
3. DENSE_RANK()로 부서별 독립 순위(product_rank)를 계산하세요.
   판매금액 내림차순으로 순위를 부여하고 동점은 동일 순위로 처리하세요.
4. SUM() 윈도우 함수로 제품별 판매 비중을 계산하세요.
   product_sales_ratio = (부서별 제품 판매금액 / 부서 전체 판매금액) * 100
5. CTE 또는 서브쿼리로 순위 3위 이내 제품만 조회하세요. 공동 순위는 모두 포함하세요.
6. 다음 7개 컬럼을 출력하세요.
   sales_dept_id, sales_dept_name, product_id, product_name,
   product_sales, product_rank, product_sales_ratio
7. 판매 비중은 소수점 둘째 자리까지 표시하세요.
8. sales_dept_id, product_rank, product_id 순으로 모두 오름차순 정렬하세요.

[참고 SQL]
GROUP BY, SUM(), DENSE_RANK() OVER (...), PARTITION BY, WITH ... AS (...)
===============================================================================
*/

-- 6-1. 영업부서별 판매 상위 제품 분석 SQL 작성
-- 비중의 분모는 상위 3개가 아닌 부서 전체 제품 판매금액(순위 필터 전에 계산)
-- 실행 결과: 21행 (7개 부서 × 3개, 공동 순위 없음)
WITH dept_product_sales AS (
    SELECT
        sales_dept_id,
        sales_dept_name,
        product_id,
        product_name,
        SUM(sale_amount) AS product_sales
    FROM base_sales
    GROUP BY sales_dept_id, sales_dept_name, product_id, product_name
),
ranked AS (
    SELECT
        sales_dept_id,
        sales_dept_name,
        product_id,
        product_name,
        product_sales,
        DENSE_RANK() OVER (PARTITION BY sales_dept_id
                           ORDER BY product_sales DESC)      AS product_rank,
        ROUND(product_sales::NUMERIC * 100
              / NULLIF(SUM(product_sales) OVER (PARTITION BY sales_dept_id), 0), 2)
                                                             AS product_sales_ratio
    FROM dept_product_sales
)
SELECT
    sales_dept_id,
    sales_dept_name,
    product_id,
    product_name,
    product_sales,
    product_rank,
    product_sales_ratio
FROM ranked
WHERE product_rank <= 3
ORDER BY sales_dept_id ASC,
         product_rank  ASC,
         product_id    ASC;


-- 해석에 필요한 추가 확인 SQL 작성 (필요한 경우)
-- 여러 부서에서 상위권에 오른 제품의 거래 건수와 평균 판매금액
SELECT
    product_id,
    product_name,
    COUNT(*)                   AS transaction_count,
    COUNT(DISTINCT sales_dept_id) AS dept_count,
    SUM(sale_amount)           AS total_sales,
    ROUND(AVG(sale_amount), 2) AS avg_sale_amount
FROM base_sales
WHERE product_id IN ('P004', 'P020')
GROUP BY product_id, product_name;


/* ============================================================================
[필수 설명 및 결과 해석]
1. 각 영업부서에서 판매금액이 가장 높은 제품을 제시하세요.
답변: 수도권병원1팀·호남영업팀·충청영업팀은 인펙트주(각각 3,455,625원 / 4,092,915원 / 4,074,000원), 수도권병원2팀은 프로바이오캡슐(2,995,655원), 영남영업팀은 글루코밸런스정(6,620,504원), 강원영업팀과 온라인사업팀은 리피다운정 20mg(1,887,600원 / 7,622,472원)이 1위다.

2. 여러 부서에서 높은 순위를 나타내는 동일 제품과 판매 특성을 설명하세요.
답변: 리피다운정 20mg은 4개 부서(강원·온라인 1위, 영남 2위, 호남 3위)에서 상위 3위 안에 들었다. 2분기 9건, 총 17,145,700원으로 여러 부서에서 꾸준히 팔리는 제품이다. 인펙트주는 3개 부서에서 1위지만 2분기 거래가 4건뿐이고 평균 판매금액이 3,645,260원으로 높아, 건당 금액이 큰 대형 거래 한 건이 부서 1위를 만든 경우다.

3. 1위 제품 판매 비중이 가장 높은 부서를 확인하고 판매 집중도 관점에서 설명하세요.
답변: 1위 제품 비중이 가장 높은 부서는 온라인사업팀으로 리피다운정 20mg이 부서 판매금액의 28.08%를 차지하고, 2위 뉴로패치(15.65%)까지 더하면 약 44%다. 판매가 한 제품에 집중되어 있어 해당 제품의 공급·가격·경쟁 변화에 실적이 크게 영향을 받을 수 있다. 반대로 호남영업팀은 1위 비중이 11.87%로 가장 낮아 여러 제품에 고르게 분산되어 있다.

4. 판매금액이 높은 제품을 수익성이 높다고 판단할 수 있는지와 필요한 추가 데이터를 설명하세요.
답변: 판단할 수 없다. sale_amount는 할인이 반영된 매출액일 뿐이고 이익이 아니다. 수익성을 보려면 제품별 제조원가(매출원가), 판촉·물류비, 할인율과 리베이트, 반품률, 결제 상태(미수금) 데이터가 추가로 필요하며, 이를 바탕으로 매출총이익률이나 공헌이익을 계산해야 한다.

===============================================================================
*/

/*
[제출 전 확인]
[ ] 부서 및 제품 기준으로 집계했다.
[ ] 부서별 순위를 윈도우 함수로 계산하고 동점은 동일 순위로 처리했다.
[ ] 윈도우 함수 계산 후 3위 이내 제품을 추출했다.
[ ] 판매 비중의 분모는 상위 제품만이 아닌 부서 전체 판매금액이다.
[ ] 출력 컬럼, 반올림 및 정렬 조건을 충족했다.
[ ] 실제 지표를 근거로 해석하고 활용 조건과 한계를 설명했다.
[ ] 실행 결과 또는 화면 캡처와 SQL 파일을 GitHub에 제출했다.
*/
