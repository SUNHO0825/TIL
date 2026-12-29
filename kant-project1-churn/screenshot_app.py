"""Streamlit 대시보드 탭별 스크린샷 (README용). 실행 중인 앱(localhost:8599)을 headless Chrome으로 촬영."""
import asyncio
from playwright.async_api import async_playwright

TABS = ['① 데이터·클래스 분포', '② 모델별 성능 비교', '③ 불균형 처리 전후', '④ 최종 모델 (Test)', '⑤ 해석·전략', '⑥ 의사결정 검증']


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox'])
        pg = await b.new_page(viewport={'width': 1400, 'height': 1000}, device_scale_factor=1)
        await pg.goto('http://localhost:8599', wait_until='networkidle')
        await pg.wait_for_selector('text=이커머스 고객 이탈 예측 대시보드', timeout=60000)
        await pg.wait_for_timeout(4000)
        for i, t in enumerate(TABS, 1):
            await pg.get_by_role('tab', name=t).click()
            await pg.wait_for_timeout(3500)
            await pg.screenshot(path=f'results/figures/dashboard_{i}.png', full_page=False)
            print('saved', i)
        await b.close()

asyncio.run(main())
