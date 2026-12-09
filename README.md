<img width="612" height="697" alt="image" src="https://github.com/user-attachments/assets/59ccc9ff-a0d2-460d-872c-69446a6ecac4" /># 🩺 의료 불평등 완화 전이성 유방암 진단 예측  — 90일 이내 전이성 유방암 진단 예측
> **WiDS Datathon 2024** 수상작의 한계(통계적 근거 부재, 임상·형평성 간과)를 도메인 기반 피처 엔지니어링과 스태킹 앙상블로 개선한 프로젝트입니다.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-Ensemble-FFCC00)
![XGBoost](https://img.shields.io/badge/XGBoost-Ensemble-15B097)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Stacking-F7931E?logo=scikitlearn&logoColor=white)

---

## 📌 1. 프로젝트 요약 (TL;DR)

* **문제 정의:** 선별 검사 후 90일 이내 전이성 암 진단 여부(`DiagPeriodL90D`) 예측을 통한 조기 진단 실패 고위험군 식별
* **핵심 성과:**
  * 환경 변수 복합 지수 설계를 통해 통계적 유의성 확보 (**p = 0.82 → 0.02**)
  * 기존 수상작 대비 **Recall [0.957 → 0.962] 향상** 및 교내 데이터마이닝 프로젝트 **1위 달성**
* **역할 및 구성:** 6인 팀 프로젝트 (팀장 / 가설 수립, 통계 검정, 도메인 피처 엔지니어링, 스태킹 모델링 총괄)

---

## 🔍 2. 핵심 가설 및 해결 전략 (EDA → Feature Engineering)

기존 수상작이 단순 변수 조합에 의존했던 것과 달리, 통계 검정($\chi^2$, Welch t-test)과 의학 문헌(Luo et al., 2023)을 근거로 **5가지 핵심 피처**를 도출했습니다.

| 가설 | 데이터 문제점 (EDA) | 해결 전략 (Feature Engineering) | 검증 결과 |
| :--- | :--- | :--- | :--- |
| **H1. 의료 형평성** | 인종(`patient_race`) 결측치 약 **49.5%**, 인종별 진단율 차이 확인 | 논문 기반 조건부 확률을 적용한 **보수적 Naive Bayes 보간** (확률 $\ge 0.7$만 대체하여 왜곡 최소화) | 전체 결측의 **40.6%** 신뢰성 있게 복원 |
| **H2. 종양 위치** | 진단 설명문(`desc`) 텍스트가 비정형화되어 임상적 중증도 미반영 | 문헌 기준 **7개 종양 위치** 분류 후 임상적 영향 순으로 **순서 인코딩** (`tumor_site_encoded`) | $\chi^2$ 검정 유의, 주요 피처로 반영 |
| **H3. 환경·통근** | 단일 대기오염 변수(`Ozone` 등)는 타겟과 통계적 유의성 없음 | `NO₂ × PM2.5 × commute_time` 정규화 **복합 환경 지수** 생성 | Welch t-test 유의성 확보 (**$p \approx 0.023$**) |
| **H4. 전이 코드** | 5자리 전이 코드의 기대빈도 5 미만 셀이 **43%**로 과적합 위험 | Selvin 기준 충족을 위해 앞 **4자리(`meta_code4`)**로 차원 축소 | 희소 셀 비율 **22%**로 개선 |
| **H5. 진단 코드 체계** | ICD-9(진단율 9.5%)과 ICD-10(진단율 78%) 데이터 혼재 | 코드 체계 구분 파생변수(`ICD_version`) 생성 | 모델 내 코드 체계별 편향 제어 |

---

## ⚙️ 3. 모델 아키텍처 및 주요 결과

### 10-Fold Stratified Stacking Ensemble
* **Base Models:** `CatBoost` + `RandomForest` + `XGBoost` (트리 계열 모델 다양성 확보)
* **Meta Model:** `Logistic Regression` (OOF 예측값 기반 최종 확률 산출)

### Feature Importance 인사이트
<img width="705" height="467" alt="image" src="https://github.com/user-attachments/assets/f588185e-a81d-4a1c-82df-2b7136161990" /><img width="612" height="697" alt="image" src="https://github.com/user-attachments/assets/3e7d2e4e-64c8-4f5d-a4ff-355a2d1c6ef1" />

