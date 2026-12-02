# 🧬 다중 유전자 포화 돌연변이 & 치명도 분석기

단백질 암호화 DNA 서열(CDS)의 모든 염기 위치에 대해 가능한 단일 염기 치환을 시뮬레이션하고, **돌연변이 유형 비율·코돈 위치별 취약성·ClinVar 실제 질병 변이 검증**까지 수행하는 생물정보학 분석 도구 및 Streamlit 웹 앱입니다.

## 주요 기능

1. **NCBI 표준 전사체(`RefSeq Select`) 자동 수집 & 3'UTR 추출**
   - 기본 6종 유전자(`INS`, `HBB`, `KRAS`, `TP53`, `CFTR`, `BRCA1`) 또는 사용자 입력 유전자의 표준 전사체 CDS와 3'UTR을 자동 수집합니다.
2. **코돈 단위 고속 분류 및 3'UTR 연장 길이 계산**
   - `Start-loss`, `Silent`, `Missense`, `Nonsense`, `Stop-loss` 5가지 유형을 고속 판정하고, 종결소실 시 3'UTR까지 이어 번역한 실제 연장 길이를 계산합니다.
3. **치명도 점수(0~100점) 및 코돈별 평균 취약성 평가**
   - BLOSUM62 점수 하락폭, 아미노산 화학적 성질 변화, 조기 종결 손실 길이를 반영하고, 코돈 1개당 9가지 치환 평균으로 가장 취약한 위치 Top 10과 아미노산별 평균 치명도를 산출합니다.
4. **이중 검증 (`ATGAAGTAA` + ClinVar 5종)**
   - 9bp 테스트 서열(`27/27 일치`)과 ClinVar 실제 병원성 변이(`HBB E7V`, `KRAS G12D`, `TP53 R175H`, `CFTR G542*`, `BRCA1 R1443*`) 일치 여부를 자동 검증합니다.
5. **한국어 시각화 4종 & Streamlit 웹 앱 제공**
   - 유전자별 비율 비교, 코돈 위치별 Wobble 효과, 위험 구간 히트맵(ClinVar `▼` 표시), 치명적 코돈 Top 10 & 아미노산별 치명도 그래프를 생성합니다.

## 실행 방법

### 1) 패키지 설치
```bash
pip install -r requirements.txt
```

### 2) 웹 앱(Streamlit)으로 실행
```bash
streamlit run app.py
```

### 3) 터미널(CLI)로 실행
```bash
python mutation_final_v2.py
```