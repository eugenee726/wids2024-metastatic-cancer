# Metastatic TNBC — 90일 진단 예측 분석

**WiDS Datathon 2024** 수상작을 기반으로, 통계 검정·도메인 지식·피처 엔지니어링을 보강한 **전이성 유방암 90일 이내 진단 예측** 프로젝트입니다.  
핵심 노트북: [`TNBC_DEVELOPED.ipynb`](TNBC_DEVELOPED.ipynb)

---

## 목차

1. [프로젝트 개요](#프로젝트-개요)
2. [문제 정의](#문제-정의)
3. [데이터](#데이터)
4. [노트북 구조](#노트북-구조)
5. [가설 및 EDA 요약](#가설-및-eda-요약)
6. [전처리 파이프라인](#전처리-파이프라인)
7. [모델링](#모델링)
8. [실행 방법](#실행-방법)
9. [관련 파일](#관련-파일)
10. [개선 포인트 요약](#개선-포인트-요약)

---

## 프로젝트 개요

| 항목 | 내용 |
|------|------|
| **목표** | 선별 검사 후 **90일 이내** 전이성 암 진단 여부(`DiagPeriodL90D`) 예측 |
| **배경** | WiDS 2024 수상작은 인구·환경 변수로 예측했으나, **통계 검정 부재**와 **임상·형평성 관점** 보완 여지가 있음 |
| **접근** | EDA → 가설 설정 → 논문 기준 기반 전처리 → **CatBoost / RF / XGBoost + Logistic 메타 앙상블** |
| **부가 목표** | **의료 형평성**(인종 결측·분포)과 **환경·임상 변수**의 설명 가능성 강화 |

---

## 문제 정의

- **타겟**: `DiagPeriodL90D`
  - `0`: 90일 **초과** 후 진단
  - `1`: 90일 **이내** 진단
- **의미**: 조기 진단 실패는 사망 위험과 연관되므로, 인구·환경·진단 코드 정보로 조기 실패를 예측하는 것이 과제의 핵심입니다.
- **본 분석의 방향**: 수상작 변수를 재검토하고, χ²·t-test·문헌(Luo et al. 2023 등)에 근거해 **파생 변수**를 설계한 뒤 모델 중요도로 가설을 검증합니다.

---

## 데이터

노트북은 `data/` 디렉터리의 CSV를 사용합니다.

| 파일 | 설명 | 규모 (노트북 기준) |
|------|------|-------------------|
| `data/training.csv` | 학습 데이터 (타겟 포함) | 12,906행 × 83열 |
| `data/test.csv` | 테스트 데이터 | 5,792행 × 82열 |
| `data/sample_submission.csv` | 제출 형식 | — |

### 주요 변수 그룹

- **환자**: `patient_id`, `patient_race`, `patient_age`, `patient_zip3`, `payer_type`, `bmi` 등
- **진단**: `breast_cancer_diagnosis_code/desc`, `metastatic_cancer_diagnosis_code`, ICD 체계
- **지역·인구통계**: ZIP3 단위 인구·소득·교육·인종 비율 등 (다수 수치형)
- **환경**: `N02`, `PM25`, `Ozone`, `commute_time`
- **타겟**: `DiagPeriodL90D`


---

## 노트북 구조

`TNBC_DEVELOPED.ipynb`는 대략 다음 순서로 구성됩니다.

```mermaid
flowchart LR
    A[데이터 로드] --> B[EDA 및 수상작 변수 검토]
    B --> C[가설 설정 H1–H5]
    C --> D[전처리]
    D --> E[인코딩 및 피처 선택]
    E --> F[10-Fold 스태킹 학습]
    F --> G[Feature Importance 및 인사이트]
```

| 섹션 | 내용 |
|------|------|
| **Load Datasets** | `training` / `test` / `sample_submission` 로드, 타겟 정의 |
| **EDA** | 결측·타겟 분포, ZIP3·인종·종양 위치·환경 변수, χ² / t-test |
| **가설 설정** | H1~H5 표로 EDA 근거·검증 방향 정리 |
| **전처리** | 결측 대체, 파생 변수, Naive Bayes 인종 보간, 중복 컬럼 제거 |
| **모델링** | 3개 베이스 모델 + Logistic Regression 메타 레이어 |
| **시각화 및 인사이트** | CatBoost 상위 20개 피처 중요도 (가설별 색상) |

---

## 가설 및 EDA 요약

| 가설 | 내용 | EDA 근거 (요약) | 전처리·모델 반영 |
|------|------|-----------------|------------------|
| **H1** | `patient_race`와 90일 이내 진단 연관 | Black·Asian 약 0.61–0.63, White 약 0.66; χ² p≈0.049; 결측 **~49.5%** | Naive Bayes 보간 (확률 ≥ 0.7만 대체) |
| **H2** | 종양 위치(`tumor_site`)별 비율 차이 | Overlapping **~0.81**, Unspecified **~0.57**; χ² 매우 유의 | `breast_cancer_diagnosis_desc` → 7개 `tumor_site` + 순서 라벨 인코딩 |
| **H3** | **NO₂×PM2.5×commute_time** 복합 지수 | commute 포함 복합 Welch t-test **p≈0.023**; O₃ 포함 복합은 비유의 | ZIP2 평균 결측 대체 후 MinMax 곱 `N02xPM25xcommute_time` |
| **H4** | 전이 코드 신뢰성 | 5자리 코드 χ²는 유의하나 Selvin 기준 미충족 (기대빈도 &lt;5 셀 43%) | 4자리 `meta_code4` (22%로 개선) |
| **H5** | ICD-10 vs ICD-9 혼재 | ICD-10 환자 90일 이내 비율 **~78%**, ICD-9 **~9.5%** | `ICD_version` 플래그 (C로 시작 → ICD-10) |

### 환경 변수 비교 (EDA 결론)

- **Ozone** 단독·O₃ 포함 복합: 타겟 그룹 간 **유의하지 않음**
- **commute_time** 포함 복합: **유의** → H3의 핵심 피처로 채택

---

## 전처리 파이프라인

### 1. 환경 변수 결측

- `patient_zip2` = `patient_zip3` 앞 2자리
- `N02`, `PM25`, `commute_time`: ZIP2 그룹 **평균** 대체

### 2. 복합 환경 지수

- MinMaxScaler로 세 변수 정규화 (train `fit`, test `transform`)
- `N02xPM25xcommute_time` = 정규화된 NO₂ × PM2.5 × commute_time

### 3. Train + Test 병합

- 범주형 일관 처리를 위해 학습·테스트를 `concat` 후 공통 전처리

### 4. 수상작 파생 변수

| 변수 | 설명 |
|------|------|
| `clust` | 전이 진단 코드 **4자리 여부** (1=4자리) |
| `is_female` | `breast_cancer_diagnosis_desc`에 `"female"` 포함 여부 |

### 5. `meta_code4`

- `metastatic_cancer_diagnosis_code` **앞 4자리** (Selvin·기대빈도 개선)
- 원 5자리 컬럼은 제거

### 6. `ICD_version`

- 유방암 코드가 `C`로 시작 → ICD-10, 그 외 → ICD-9

### 7. `tumor_site`

- Luo et al.(2023) 기준 7위치 + Unspecified: 진단 설명문 키워드 매칭
- **순서 라벨 인코딩** (`tumor_site_encoded`): 임상적 영향 순서 반영 (예: Overlapping=6, Unspecified=0)

### 8. `patient_race` 결측 — Naive Bayes

\[
P(\text{race} \mid \text{tumor\_site}, \text{zip3}) \propto P(\text{tumor\_site}\mid\text{race}) \times P(\text{zip3}\mid\text{race}) \times P(\text{race})
\]

- **P(tumor_site | race)**: 논문 기반 인종별 종양 위치 확률표
- **P(zip3 | race)**: 결측 없는 행으로 추정한 조건부 확률
- **P(race)**: 관측 인종 분포
- 정규화 후 **최대 확률 ≥ 0.7**일 때만 대체 (약 **40.6%** 결측 보간, 나머지는 결측 유지)

### 9. 중복·불필요 컬럼 제거

- `(patient_zip3, N02xPM25xcommute_time)` 조합 내 **상수**인 컬럼 다수 제거 (인구통계·환경 원시값 등)
- `Region`, `patient_zip3`, `breast_cancer_diagnosis_code` 등 추가 drop

### 10. 인코딩

- 범주형(문자열): `get_dummies(..., drop_first=True)` — `tumor_site` 제외
- `tumor_site`: 위 순서 매핑 후 `tumor_site_encoded`
- 테스트용 `cat_cols`: `LabelEncoder` (수상작 호환)

### 11. 학습·추론 분리

- `df`: 타겟 있음 (12,906)
- `tdf`: 타겟 NaN (5,792)
- 최종 학습 피처 수: **147개** (모델링 섹션 기준)

---

## 모델링

### 아키텍처 (수상작 대비 개선)

| 구분 | 수상작(기존) | 본 노트북(개선) |
|------|-------------|----------------|
| 베이스 모델 | CatBoost 2개 + XGBoost | **CatBoost + RandomForest + XGBoost** |
| 메타 결합 | 앙상블 (다양성 부족) | **Logistic Regression** (OOF 예측 3개 입력) |
| 검증 | — | **StratifiedKFold, 10 folds** |

### 하이퍼파라미터 (요약)

```python
CatBoostClassifier(iterations=500, learning_rate=0.05, depth=10, eval_metric='AUC')
RandomForestClassifier(n_estimators=200, n_jobs=-1)
XGBClassifier(learning_rate=0.1, max_depth=6, n_estimators=100, subsample=0.9)
LogisticRegression()  # meta: pred1, pred2, pred3
```

### 학습 흐름

1. 각 fold에서 train으로 3개 모델 학습 → validation에 `pred1~3` 생성
2. 동일 fold 모델로 test 예측 → meta LR로 `pred` 산출
3. 10 fold test 예측을 `concat` (앙상블 평균 효과)

**제외 컬럼**: `patient_id`, `DiagPeriodL90D`, `patient_zip3`, `patient_state`

### Feature Importance (CatBoost, 상위 피처)

- **기존 수상작**: 유방암 진단 관련 변수가 대부분
- **개선 후**: `N02xPM25xcommute_time`, `patient_race` 관련 더미, `ICD_version`, `meta_code4`, `tumor_site_encoded` 등 **가설 변수** 비중 증가
- 시각화 저장: `feature_importance_portfolio.png` (H1~H5 색상 범례)

---

## 실행 방법

### 요구 사항

- Python **3.13** (노트북 메타데이터 기준) 또는 3.10+
- Windows에서 한글 플롯: **맑은 고딕** (`Malgun Gothic`) — 다른 OS는 폰트 설정 변경 필요

### 패키지

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn catboost xgboost
```

### 데이터 배치

```text
Metastatic TNBC/
├── data/
│   ├── training.csv
│   ├── test.csv
│   └── sample_submission.csv
├── TNBC_DEVELOPED.ipynb
└── README.md
```

### 실행

1. Jupyter / VS Code / Cursor에서 `TNBC_DEVELOPED.ipynb` 열기
2. 위에서 아래 순서로 **Run All** (전처리·학습에 수 분 소요 가능)
3. CatBoost importance 셀 실행 시 `feature_importance_portfolio.png` 생성


---

## 개선 포인트 요약

1. **통계적 근거**: χ², Welch t-test, Selvin 기준으로 변수·코드 축약 정당화  
2. **임상·문헌**: 종양 위치 7분류, ICD 버전, 4자리 전이 코드  
3. **의료 형평성**: 인종 결측에 대한 **보수적** Naive Bayes 보간 (고확률만)  
4. **환경 지표**: 단일 O₃가 아닌 **통근 포함 복합 지수**  
5. **모델 다양성**: RF 추가 + LR 스태킹으로 수상작 대비 앙상블 구조 개선  
6. **해석**: Feature importance로 H1~H5 가설과 모델 행동 연결  

---

## 라이선스·데이터

- WiDS Datathon 2024 데이터 사용 시 **대회/제공처 이용 약관**을 따릅니다.
- 본 README는 코드·노트북 구조 설명용이며, 의료적 결론은 연구·임상 맥락에서 별도 검증이 필요합니다.
