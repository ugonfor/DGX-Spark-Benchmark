---
paths:
  - "**/*"
---

# Planning Workflow Rules

## Critique Agent 사용 규칙

Plan 모드에서 **ExitPlanMode를 실행하기 전**에 반드시 critique subagent를 통해 계획을 검증합니다.

### 프로세스

1. **초기 계획 작성 (Draft)**
   - 요구사항 분석
   - 구현 방향 설계
   - 파일/컴포넌트 목록 작성

2. **Critique Agent 검증**
   - Task tool로 critique agent 호출
   - 계획의 약점, 누락사항, 개선점 평가 요청

3. **피드백 반영 및 토론**
   - critique agent 피드백 검토
   - 합리적인 피드백 수용
   - 필요시 재평가 요청 (최대 3회)

4. **ExitPlanMode 실행**
   - 양측이 계획에 동의한 후 ExitPlanMode

### Critique Agent 호출 예시

```
Task tool 사용:
- subagent_type: "critique"
- prompt: "다음 구현 계획을 평가해주세요: [계획 내용]"
```

### 평가 기준

Critique agent는 다음을 검토합니다:
- 요구사항 충족 여부
- 누락된 케이스나 엣지 케이스
- 보안 고려사항
- 확장성 및 유지보수성
- 불필요한 복잡성
