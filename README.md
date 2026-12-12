# laser-tracker

Raspberry Pi 3 + 파이 카메라 + MG90S 팬틸트로 주황색 공을 추적하고 레이저로 조준하는 임베디드 기말 프로젝트.

- 검출: OpenCV HSV 색 검출 + 칼만 필터
- 제어: PID → 하드웨어 PWM 서보
- 동작: 추적 → 놓치면 광역 스캔 → 재포착

자세한 하드웨어·배선·진행 상황은 [CLAUDE.md](CLAUDE.md) 참고.
