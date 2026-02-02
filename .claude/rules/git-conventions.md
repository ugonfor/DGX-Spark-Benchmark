---
paths:
  - "**/*"
---

# Git Conventions

## Conventional Commits

커밋 메시지는 Conventional Commits 형식을 따릅니다.

### 형식
```
<type>(<scope>): <description>

[optional body]

[optional footer(s)]
```

### 타입 (Types)
- `feat`: 새로운 기능 추가
- `fix`: 버그 수정
- `docs`: 문서 변경
- `style`: 코드 포맷팅 (기능 변경 없음)
- `refactor`: 코드 리팩토링 (기능 변경 없음)
- `test`: 테스트 추가/수정
- `chore`: 빌드, 설정 등 기타 변경

### 예시
```
feat(auth): add password reset functionality
fix(api): handle null response from server
docs(readme): update installation instructions
refactor(utils): simplify date formatting logic
```

## 브랜치 명명 규칙

- `feature/*` - 새 기능 개발
- `bugfix/*` - 버그 수정
- `hotfix/*` - 긴급 수정
- `release/*` - 릴리스 준비

### 예시
```
feature/user-authentication
bugfix/login-validation-error
hotfix/security-patch
```

## Atomic Commits (목적별 커밋)

하나의 커밋에는 하나의 논리적 목적만 포함합니다.

### 이점
- 코드 리뷰 시 변경사항 이해 용이
- 버그 발생 시 문제 커밋 식별 간소화
- 특정 변경사항만 선택적으로 revert 가능

### 원칙
- 기능 추가, 버그 수정, 리팩토링 등을 분리하여 커밋
- 관련 없는 변경사항을 하나의 커밋에 섞지 않음
- 각 커밋은 빌드 가능하고 독립적으로 이해 가능해야 함

### 실천 방법
- `git add -p`로 관련 변경사항만 선택적으로 스테이징
- 실수로 섞였다면 `git reset`으로 다시 분리

### 예시

**좋은 패턴:**
```bash
git commit -m "feat(auth): add login validation"
git commit -m "test(auth): add validation test cases"
git commit -m "fix(auth): handle empty password case"
```

**나쁜 패턴:**
```bash
git commit -m "feat(auth): add login and fix bugs and refactor"
# → 세 가지 목적이 섞여 있음
```

### 예외 상황
- **대규모 리팩토링**: 하나의 커밋으로 관리 (단, 기능 변경 없음 명시)
- **종속 변경**: API 변경 시 호출부 수정은 같은 커밋 가능
