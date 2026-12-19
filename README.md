# Motor Vibration AI Harness

GitHub Copilot 기반 Author/Reviewer/Evaluator 팀이 안전하게 개선하도록 준비한 모터 진동 연구 앱입니다. 기존 Option B 원칙(ROSS 계산 + Matplotlib 렌더링)을 유지하면서, 에이전트 계약·명세·ADR·백로그·프롬프트·CI·자동 평가 리포트를 추가했습니다.

## 에이전트 시작 순서
1. `AGENTS.md` 읽기
2. `docs/specification.md`와 `docs/architecture.md` 읽기
3. `docs/backlog.md`에서 한 항목 선택
4. `.github/prompts/implement.prompt.md`로 Author 실행
5. `.github/prompts/review.prompt.md`로 독립 리뷰
6. `python tools/harness.py`로 Evaluator 실행

## 로컬 실행
```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e .
python tools/harness.py
python -m motor_vibration_lab.gui
```

## 핵심 원칙
- 합성/계산/실측 데이터를 명확히 구분합니다.
- SI 단위를 내부 표준으로 사용합니다.
- ROSS의 Plotly 출력 API를 호출하지 않습니다.
- 실제 모터 정량 판단에는 CAD, 물성, 경계조건, 베어링 강성/감쇠, 실측 데이터가 필요합니다.

## 우선 개선 권고
현재 Plotly 7 호환을 위해 ROSS import 시 제한적 monkey-patch가 남아 있습니다. 이것이 P0 기술 부채입니다. 검증된 ROSS 의존성 조합이나 upstream fix로 대체한 뒤, 회귀 테스트로 Campbell 수치 배열의 단위와 방향을 고정하세요.
