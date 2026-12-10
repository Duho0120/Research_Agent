# trial_001 실험 계획

| 항목 | 값 |
|---|---|
| 계획 유형 | `초기 전체 계획` |
| 계획명 | Titanic logistic-regression baseline with known safe columns |
| 기준 trial | `-` |
| 개선축 | `baseline` |
| 평가 지표 | `accuracy` |
| 목표 방향 | `maximize` |

## 목적

- 첫 회차 기준선으로 사용할 재현 가능한 baseline을 만들고 제출 파일 형식을 검증합니다.
- 원본 목표: Build a reproducible first-cycle binary classification baseline for Survived and verify submission format.

## 왜 하는가

- 복잡한 탐색 전에 데이터 처리, 검증 방식과 제출 형식을 고정해 후속 실험의 비교 기준을 만듭니다.
- 근거: - Use mandatory data profile: target Survived, id PassengerId, metric accuracy.
- Start with stable mixed-tabular preprocessing and logistic regression.
- Exclude high-cardinality/sparse columns Name, Ticket, Cabin in first trial.
- Do not persist trained model; preserve metrics, submission, code snapshot, and pipeline summary.

## 초기 파이프라인 설계

- Train File: data/train.csv
- Test File: data/test.csv
- Sample Submission File: data/gender_submission.csv
- Id Column: PassengerId
- Target Column: Survived
- Submission Columns: PassengerId
- Submission Columns: Survived
- Method: train_test_split
- Validation Size: 0.2
- Random Seed: 42
- Stratify: Survived
- Numeric: Pclass
- Numeric: Age
- Numeric: SibSp
- Numeric: Parch
- Numeric: Fare
- Categorical: Sex
- Categorical: Embarked
- Deferred: Name
- Deferred: Ticket
- Deferred: Cabin
- Excluded: PassengerId
- Excluded: Survived
- Numeric: SimpleImputer(strategy='median') + StandardScaler
- Categorical: SimpleImputer(strategy='most_frequent') + OneHotEncoder(handle_unknown='ignore')
- Type: LogisticRegression
- Max Iter: 1000
- Solver: lbfgs
- Random State: 42
- 지표 파일: outputs/metrics.json
- 제출 파일: outputs/submission.csv
- 파이프라인 요약: outputs/pipeline_summary.json
- 코드 스냅샷: outputs/code_snapshot.json
- 모델 파일: None

## 성공 기준

- train_step.py completes and writes outputs/metrics.json with validation_accuracy, validation_size, random_seed, feature lists, and model name.
- `submission.csv`에 `PassengerId`, `Survived` 컬럼과 테스트 데이터와 같은 행 수가 기록됩니다.
- submission row count equals test.csv row count and Survived values are binary integers 0/1.
- pipeline_summary records split, preprocessing, included/deferred/excluded columns, model parameters, and no saved model artifact.
- test_step.py passes without modifying data files.
