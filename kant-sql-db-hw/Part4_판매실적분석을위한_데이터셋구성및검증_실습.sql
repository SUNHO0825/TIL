/*
===============================================================================
SQL & 데이터베이스 통합 개인과제

Part 4. 판매 실적 분석을 위한 데이터셋 구성 및 검증
===============================================================================

[과제 개요 및 실무 시나리오]
판매 거래와 제품·제품군·거래처·영업부서 정보를 결합하고 분석용 View를 구성합니다.

[과제 목표]
복수 테이블 JOIN, View 생성 및 데이터 정합성 검증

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
===============================================================================
*/

/* ============================================================================
문제 4-1. 판매 실적 분석을 위한 데이터셋 구성 및 검증
===============================================================================
[필수 요구사항]
1. sales를 기준으로 products, product_groups, customers, sales_departments를 결합하세요. PK와 FK를 확인하여 JOIN 조건을 작성하세요.
2. 공통 기간 및 반품 제외 조건을 적용하세요.
3. 다음 14개 컬럼을 출력하세요.
   sale_id, sale_date, product_id, product_name, product_group_name,
   sales_dept_id, sales_dept_name, customer_name, customer_type,
   customer_region, sales_type, quantity, sale_amount, payment_status
4. 조회 쿼리를 base_sales라는 View로 생성하세요.
5. View 조회 결과를 sale_date 오름차순, sale_id 오름차순으로 정렬하세요.
6. 아래 검증 항목을 SQL로 확인하세요.

[참고 SQL]
INNER JOIN, LEFT JOIN, WHERE, CREATE VIEW, COUNT(*), COUNT(DISTINCT ...), IS NULL, SUM()
===============================================================================
*/

-- 4-1. View 생성 SQL 작성
DROP VIEW IF EXISTS base_sales;

CREATE VIEW base_sales AS
SELECT
    s.sale_id,
    s.sale_date,
    s.product_id,
    p.product_name,
    pg.product_group_name,
    s.sales_dept_id,
    d.sales_dept_name,
    c.customer_name,
    c.customer_type,
    c.customer_region,
    s.sales_type,
    s.quantity,
    s.sale_amount,
    s.payment_status
FROM sales AS s
INNER JOIN products AS p
        ON s.product_id = p.product_id
INNER JOIN product_groups AS pg
        ON p.product_group_id = pg.product_group_id
INNER JOIN customers AS c
        ON s.customer_id = c.customer_id
INNER JOIN sales_departments AS d
        ON s.sales_dept_id = d.sales_dept_id
WHERE s.sale_date >= DATE '2025-04-01'
  AND s.sale_date <  DATE '2025-07-01'
  AND s.sales_type <> '반품';


-- View 조회 및 정렬 SQL 작성 (실행 결과: 140행)
SELECT *
FROM base_sales
ORDER BY sale_date ASC, sale_id ASC;


-- 검증 1. 결합 전 거래 건수 (동일 기간 및 반품 제외 조건)
-- 결과: 140
SELECT COUNT(*) AS before_join_count
FROM sales
WHERE sale_date >= DATE '2025-04-01'
  AND sale_date <  DATE '2025-07-01'
  AND sales_type <> '반품';


-- 검증 2. 결합 후 거래 건수
-- 결과: 140
SELECT COUNT(*) AS after_join_count
FROM base_sales;


-- 검증 3. 전체 행 수와 고유 sale_id 개수 비교
-- 결과: total_rows 140 / distinct_sale_id 140
SELECT COUNT(*)                AS total_rows,
       COUNT(DISTINCT sale_id) AS distinct_sale_id
FROM base_sales;


-- 검증 4. 제품명, 제품군명, 거래처명, 영업부서명, 판매금액의 NULL 건수
-- 결과: 5개 컬럼 모두 0
SELECT
    COUNT(*) FILTER (WHERE product_name       IS NULL) AS null_product_name,
    COUNT(*) FILTER (WHERE product_group_name IS NULL) AS null_product_group_name,
    COUNT(*) FILTER (WHERE customer_name      IS NULL) AS null_customer_name,
    COUNT(*) FILTER (WHERE sales_dept_name    IS NULL) AS null_sales_dept_name,
    COUNT(*) FILTER (WHERE sale_amount        IS NULL) AS null_sale_amount
FROM base_sales;


-- 검증 5. 동일 조건의 결합 전후 판매금액 합계 비교
-- 결과: 결합 전 164,379,915 / 결합 후 164,379,915
SELECT
    (SELECT SUM(sale_amount)
       FROM sales
      WHERE sale_date >= DATE '2025-04-01'
        AND sale_date <  DATE '2025-07-01'
        AND sales_type <> '반품')               AS before_join_amount,
    (SELECT SUM(sale_amount) FROM base_sales)   AS after_join_amount;


/* ============================================================================
[필수 설명 및 결과 해석]
1. 각 JOIN 키를 선택한 이유를 PK/FK 관계 중심으로 설명하세요.
답변: sales의 product_id·customer_id·sales_dept_id는 각각 products·customers·sales_departments의 PK를 참조하는 FK이고, product_groups는 sales가 아니라 products의 product_group_id(FK)를 통해 product_groups.product_group_id(PK)와 연결된다. 그래서 sales → products → product_groups 순서로 잇고, 거래처와 영업부서는 sales에서 바로 연결했다. 각 FK가 상대 테이블의 PK(유일값) 하나에만 매칭되므로 판매 1건이 결합 후에도 1행으로 유지된다.

2. INNER JOIN 또는 LEFT JOIN 선택 이유와 분석 목적에 대한 적합성을 설명하세요.
답변: INNER JOIN을 사용했다. 분석 목적은 제품·제품군·거래처·부서 정보가 모두 확인되는 판매 거래로 실적을 보는 것이고, Part 0의 FK 제약 때문에 매칭되지 않는 거래가 생길 수 없다. 실제로 검증 1과 2가 모두 140건이므로 LEFT JOIN을 써도 결과는 같으며, INNER JOIN을 써도 누락이 없음을 수치로 확인했다.

3. 반품 제외 이유와 반품 포함 시 판매금액의 의미를 설명하세요.
답변: 반품 거래는 수량과 판매금액이 음수로 기록된다(2분기 반품 3건, 합계 -1,161,700원). 이번 분석은 실제 판매가 일어난 거래의 규모와 실적을 보는 것이 목적이므로 반품을 빼야 거래 건수·평균 판매금액이 왜곡되지 않는다. 반품을 포함하면 2분기 판매금액 합계가 163,218,215원이 되는데, 이는 반품을 차감한 순매출(Net Sales) 의미가 되고 평균 판매금액도 음수 거래 때문에 낮아진다.

4. 실제 검증 수치를 근거로 거래 누락 및 중복 여부를 판단하세요.
답변: 결합 전 거래 140건과 결합 후 140건이 같아 누락이 없고, 전체 행 수 140과 고유 sale_id 140이 같아 중복도 없다. 주요 컬럼의 NULL 건수가 모두 0이고 결합 전후 판매금액 합계가 164,379,915원으로 일치하므로, base_sales는 판매 거래 1건이 1행인 분석용 데이터셋으로 적절하게 구성되었다.

===============================================================================
*/

/*
[제출 전 확인]
[ ] 5개 테이블을 정확한 키로 결합했다.
[ ] 제품과 제품군의 연결 관계를 확인했다.
[ ] 기간 및 반품 제외 조건과 14개 컬럼을 충족했다.
[ ] base_sales를 생성하고 지정된 순서로 조회했다.
[ ] 거래 단위, 중복, NULL, 판매금액 합계를 검증했다.
[ ] 실제 수치와 JOIN 및 필터링 선택 근거를 설명했다.
[ ] 실행 결과 또는 화면 캡처와 SQL 파일을 GitHub에 제출했다.
*/
