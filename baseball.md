# 세이버메트릭스로 분석하는 오타니 선수의 다음 시즌 OPS

## 1. 실습 목표

- 세이버메트릭스 기본 지표를 이해한다.
- `sabermetrics_2024.csv` 데이터를 불러와 구조를 확인한다.
- OPS 기준으로 2024년 주요 타자를 비교한다.
- 오타니 선수의 과거 OPS 흐름을 확인한다.
- 머신러닝 없이 최근 시즌 기준의 단순 시나리오 예측을 만든다.
- Tableau에 연결할 수 있는 CSV 파일을 생성한다.

---

## Data Info.

⚾ 세이버메트릭스(Sabermetrics)란?

- 세이버메트릭스(Sabermetrics)는 야구에서 선수의 **성과를 수치화하여 분석**하는 통계적 방법론입니다.
전통적인 타율(AVG), 타점(RBI) 같은 단순 지표를 넘어, **출루율(OBP)**, **장타율(SLG)**, **OPS**, **wOBA**, **WAR** 등
보다 정밀한 지표를 통해 **선수의 실질적인 기여도와 가치를 평가**하는 것이 특징입니다.

주요 지표 설명

| 지표 | 설명 |
| --- | --- |
| **AVG** | Batting Average: 안타 / 타수, 전통적인 타율 |
| **OBP** | On-base Percentage: 출루율 (안타 + 볼넷 + 사구) / 타석 |
| **SLG** | Slugging Percentage: 장타율 (총 루타 / 타수) |
| **OPS** | On-base Plus Slugging: 출루율 + 장타율, 공격력 종합 지표 |
| **WAR** | Wins Above Replacement: 대체 선수 대비 승리 기여도 |

왜 중요한가?

- 선수의 **진짜 가치**를 파악하여 계약, 영입, 전략 수립에 활용
- 단순한 감이나 경험보다 **데이터 기반의 객관적 평가** 가능
- 메이저리그에서 구단 운영, MVP 선정 등 실무적으로 활용되는 기준

| 컬럼명 | 설명 | 예시값 |
| --- | --- | --- |
| Player | 선수 이름 | AaronJudge |
| Position | 수비 포지션 (e.g., CF: 중견수, 1B: 1루수 등) | CF |
| Team | 소속 팀 (MLB 팀 약자) | NYY |
| G | 경기 수 (Games Played) | 158 |
| AB | 타수 (At Bats) | 559 |
| R | 득점 (Runs) | 122 |
| H | 안타 (Hits) | 180 |
| 2B | 2루타 (Doubles) | 36 |
| 3B | 3루타 (Triples) | 1 |
| HR | 홈런 (Home Runs) | 58 |
| RBI | 타점 (Runs Batted In) | 144 |
| BB | 볼넷 (Base on Balls / Walks) | 133 |
| SO | 삼진 (Strikeouts) | 171 |
| SB | 도루 (Stolen Bases) | 10 |
| CS | 도루 실패 (Caught Stealing) | 0 |
| AVG | 타율 (Batting Average) | .322 |
| OBP | 출루율 (On-base Percentage) | .458 |
| SLG | 장타율 (Slugging Percentage) | .701 |
| OPS | 출루율 + 장타율 (On-base Plus Slugging) | 1.159 |

---

## 2. 데이터 불러오기

```python
# Warnings 제거
import warnings
warnings.filterwarnings('ignore')

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Google Colab에서 Drive 파일을 사용하는 경우
try:
    from google.colab import drive
    drive.mount('/content/drive')
    os.chdir('/content/drive/MyDrive/Colab Notebooks/Data')
except Exception:
    pass

# 데이터 불러오기
df = pd.read_csv('sabermetrics_2024.csv')
df.head()
```

---

## 3. 데이터 구조 확인

```python
print('데이터 크기:', df.shape)
print('\\n데이터 타입:')
print(df.dtypes)
print('\\n결측치 개수:')
print(df.isnull().sum())

df.head()
```

데이터 구조 요약

- 총 51명의 선수
- 20개 컬럼
- 결측치 없음

---

## 5. Data EDA — OPS 기준 상위 선수 확인

```python
sns.set(style='whitegrid')

# OPS 기준 상위 10명
top_ops = df.sort_values(by='OPS', ascending=False).head(10)[['Player', 'Team', 'Position', 'OPS', 'OBP', 'SLG', 'HR', 'RBI']]

top_ops
```

```python
plt.figure(figsize=(10, 6))
plt.barh(top_ops['Player'], top_ops['OPS'])
plt.gca().invert_yaxis()
plt.title('Top 10 Players by OPS')
plt.xlabel('OPS')
plt.ylabel('Player')
plt.tight_layout()
plt.show()
```

OPS 기준 Top 10 선수

- Aaron Judge가 압도적인 OPS로 1위
- Shohei Ohtani, Yordan Alvarez, Freddie Freeman 등이 상위권에 위치
- OPS가 높은 선수들은 출루율과 장타율을 함께 갖춘 공격형 선수로 볼 수 있음

---

## 6. OPS와 주요 지표의 관계

```python
metric_cols = ['OPS', 'AVG', 'OBP', 'SLG', 'HR', 'BB', 'SO']
correlation = df[metric_cols].corr()

plt.figure(figsize=(8, 5))
sns.heatmap(correlation, annot=True, cmap='Blues', fmt='.2f')
plt.title('Correlation Matrix: OPS and Key Metrics')
plt.tight_layout()
plt.show()

correlation
```

상관계수는 두 숫자형 지표가 함께 움직이는 정도를 나타냅니다.

```
+1에 가까움: 함께 증가하는 경향이 강함
 0에 가까움: 뚜렷한 관계가 약함
-1에 가까움: 한쪽이 증가할 때 다른 쪽이 감소하는 경향이 강함
```

OPS는 계산 구조상 OBP와 SLG를 더한 지표이므로 두 지표와 강한 관련성을 보입니다.

---

## 7. 오타니 선수 과거 성적 데이터

```python
# 오타니 선수 연도별 타격 성적 데이터
# 2025년 데이터는 33경기 기준 부분 시즌 데이터

data = [
    [2025, 6, 'Shohei Ohtani', 'DH', 'LAD', 33, 128, 37, 38, 5, 3, 9, 13, 23, 39, 10, 1, .297, .404, .594, .998],
    [2024, 2, 'Shohei Ohtani', 'DH', 'LAD', 159, 636, 134, 197, 38, 7, 54, 130, 81, 162, 59, 4, .310, .390, .646, 1.036],
    [2023, 4, 'Shohei Ohtani', 'DH', 'LAA', 135, 497, 102, 151, 26, 8, 44, 95, 91, 143, 20, 6, .304, .412, .654, 1.066],
    [2022, 11, 'Shohei Ohtani', 'DH', 'LAA', 157, 586, 90, 160, 30, 6, 34, 95, 72, 161, 11, 9, .273, .356, .519, .875],
    [2021, 3, 'Shohei Ohtani', 'DH', 'LAA', 158, 537, 103, 138, 26, 8, 46, 100, 96, 189, 26, 10, .257, .372, .592, .964],
]

columns = [
    'Year', 'Rank', 'Player', 'Position', 'Team', 'G', 'AB', 'R', 'H', '2B', '3B', 'HR', 'RBI',
    'BB', 'SO', 'SB', 'CS', 'AVG', 'OBP', 'SLG', 'OPS'
]

df_ohtani = pd.DataFrame(data, columns=columns)
df_ohtani
```

---

## 8. 오타니 OPS 연도별 추세

```python
# 시즌 구분 생성
# 100경기 이상은 Full Season, 그 미만은 Partial Season으로 구분

df_ohtani['season_type'] = np.where(df_ohtani['G'] >= 100, 'Full Season', 'Partial Season')
df_ohtani['season_note'] = np.where(df_ohtani['G'] >= 100, '100경기 이상 시즌', '부분 시즌 데이터')

plt.figure(figsize=(8, 5))
sns.lineplot(x='Year', y='OPS', data=df_ohtani.sort_values('Year'), marker='o')
plt.title('Shohei Ohtani - OPS Trend')
plt.ylabel('OPS')
plt.xlabel('Year')
plt.ylim(0.80, 1.10)
plt.grid(True)
plt.tight_layout()
plt.show()

df_ohtani[['Year', 'Team', 'G', 'OBP', 'SLG', 'OPS', 'season_type']]
```

OPS 연도별 추세

- 2023년 OPS 1.066으로 가장 높음
- 2024년 OPS 1.036으로 높은 수준 유지
- 2025년은 33경기 기준 부분 시즌 데이터이므로 풀시즌과 직접 비교할 때 주의 필요

---

## 9. 모델링 없이 다음 시즌 OPS 예상하기

이 단계는 머신러닝이 아닙니다.

최근 풀시즌 기록을 기준으로 다음 시즌 OPS를 단순 계산합니다.

```
기준 1. 최근 3개 풀시즌 평균
기준 2. 최근 시즌에 더 높은 비중을 주는 가중평균
기준 3. 보수적 / 기준 / 낙관적 시나리오
```

---

## 10. 최근 3개 풀시즌 기준 계산

### 10-1. 예측 기준 설정

오타니 선수의 다음 시즌 OPS를 예상하기 위해 최근 시즌 기록을 사용한다.

이번 실습은 머신러닝 모델이 아니라, 최근 풀시즌 기록을 바탕으로 사람이 기준을 정해 계산하는 **단순 시나리오 예측**이다.

```
목표:
오타니 선수의 최근 OPS 흐름을 보고 다음 시즌 OPS 범위를 예상한다.

사용 기준:
1. 100경기 이상 시즌만 풀시즌으로 간주한다.
2. 최근 3개 풀시즌을 사용한다.
3. 최근 시즌일수록 더 높은 가중치를 준다.
4. OPS 변동성을 반영해 보수적 / 기준 / 낙관적 시나리오를 만든다.
```

---

### 10-2. 왜 100경기 이상 시즌만 사용하는가

경기 수가 적은 시즌은 선수의 실력을 안정적으로 보여주기 어렵다.

```
경기 수가 적은 시즌
→ 컨디션, 부상, 표본 수, 짧은 기간의 타격감에 영향을 크게 받을 수 있음

100경기 이상 시즌
→ 한 시즌 전체 흐름을 비교적 안정적으로 볼 수 있음
```

따라서 이번 실습에서는 다음 기준을 사용한다.

```
100경기 이상 시즌 → 예측 기준에 사용
100경기 미만 시즌 → 참고용으로만 사용
```

---

### 10-3. 최근 3개 풀시즌 선택

```python
# 부분 시즌을 제외하고 100경기 이상 시즌만 사용
full_seasons = df_ohtani[df_ohtani['G'] >= 100].sort_values('Year').copy()

# 최근 3개 풀시즌 선택
recent_3 = full_seasons.tail(3).copy()

recent_3[['Year', 'G', 'AVG', 'OBP', 'SLG', 'OPS', 'HR', 'RBI', 'BB', 'SO']]
```

확인할 내용

```
최근 3개 풀시즌은 어느 연도인가?
OPS가 상승, 유지, 하락 중 어디에 가까운가?
OBP와 SLG 중 어떤 지표가 OPS 변화에 더 큰 영향을 주었는가?
```

---

### 10-4. 단순 평균과 가중평균

최근 3개 시즌을 사용하는 방법은 크게 두 가지가 있다.

| 방식 | 의미 |
| --- | --- |
| 단순 평균 | 최근 3개 시즌을 동일한 비중으로 반영 |
| 가중평균 | 최근 시즌일수록 더 높은 비중으로 반영 |

단순 평균은 모든 시즌을 똑같이 본다.

```
단순 평균 = (시즌1 OPS + 시즌2 OPS + 시즌3 OPS) / 3
```

가중평균은 최근 시즌을 더 중요하게 본다.

```
가중평균 = 시즌1 OPS 20% + 시즌2 OPS 30% + 시즌3 OPS 50%
```

이번 실습에서는 최근 시즌 정보가 다음 시즌 예측에 더 중요하다고 보고, `20% → 30% → 50%` 가중치를 사용한다.

---

### 10-5. 최근 3개 풀시즌 평균, 가중평균, 변동성 계산

```python
# 최근 3개 풀시즌 단순 평균
recent_3_avg_ops = recent_3['OPS'].mean()

# 최근 시즌에 더 높은 비중을 주는 가중평균
weights = np.array([0.2, 0.3, 0.5])
weighted_ops = np.average(recent_3['OPS'], weights=weights)
weighted_obp = np.average(recent_3['OBP'], weights=weights)
weighted_slg = np.average(recent_3['SLG'], weights=weights)

# 변동성 기준
ops_std = recent_3['OPS'].std()

print('최근 3개 풀시즌 평균 OPS:', round(recent_3_avg_ops, 3))
print('최근 3개 풀시즌 가중평균 OPS:', round(weighted_ops, 3))
print('최근 3개 풀시즌 OPS 표준편차:', round(ops_std, 3))
print('최근 3개 풀시즌 가중평균 OBP:', round(weighted_obp, 3))
print('최근 3개 풀시즌 가중평균 SLG:', round(weighted_slg, 3))
```

---

### 10-6. 표준편차를 사용하는 이유

표준편차는 값이 얼마나 흔들렸는지 보는 지표다.

```
표준편차가 작다
→ 최근 시즌 OPS가 비교적 안정적이었다.

표준편차가 크다
→ 최근 시즌 OPS 변동이 컸다.
```

이번 실습에서는 표준편차를 이용해 예측 범위를 만든다.

```
OPS 변동성이 작으면 → 예측 범위가 좁아짐
OPS 변동성이 크면 → 예측 범위가 넓어짐
```

---

### 10-7. 계산 결과 요약 테이블

```python
projection_base = pd.DataFrame({
    'Metric': ['OBP', 'SLG', 'OPS'],
    'Simple_Average': [
        recent_3['OBP'].mean(),
        recent_3['SLG'].mean(),
        recent_3['OPS'].mean()
    ],
    'Weighted_Average': [weighted_obp, weighted_slg, weighted_ops],
    'Std': [
        recent_3['OBP'].std(),
        recent_3['SLG'].std(),
        recent_3['OPS'].std()
    ]
})

projection_base = projection_base.round(3)
projection_base
```

---

## 11. 보수적 / 기준 / 낙관적 시나리오 만들기

### 11-1. 시나리오 예측의 목적

예측은 하나의 숫자로 단정하기 어렵다.

선수 성적은 다음 요인에 따라 달라질 수 있다.

```
부상 여부
출전 경기 수
팀 환경
타순
리그 환경
선수 나이
상대 투수 대응
컨디션
```

따라서 이번 실습에서는 하나의 정답 대신 3가지 시나리오로 다음 시즌 OPS를 예상한다.

| 시나리오 | 의미 |
| --- | --- |
| 보수적 | 최근 흐름보다 조금 낮게 나올 가능성 |
| 기준 | 최근 풀시즌 가중평균 수준 |
| 낙관적 | 최근 흐름보다 조금 높게 나올 가능성 |

---

### 11-2. 시나리오 계산 구조

이번 실습의 예측 구조는 다음과 같다.

```
기준 시나리오 = 최근 3개 풀시즌 OPS 가중평균
보수적 시나리오 = 기준 OPS - 불확실성
낙관적 시나리오 = 기준 OPS + 불확실성
```

불확실성은 최근 OPS 변동성을 이용해 만든다.

```python
uncertainty = max(0.02, ops_std * 0.5)
```

해석

```
ops_std: 최근 3개 풀시즌 OPS가 얼마나 흔들렸는지 나타내는 값
ops_std * 0.5: 변동성을 절반 정도만 반영한 완만한 예측 범위
0.02: 변화 폭이 너무 작게 나오지 않도록 둔 최소 기준
```

---

### 11-3. 시나리오 데이터 생성

```python
next_year = int(df_ohtani['Year'].max() + 1)
uncertainty = max(0.02, ops_std * 0.5)

scenario_df = pd.DataFrame({
    'Year': [next_year, next_year, next_year],
    'Player': ['Shohei Ohtani', 'Shohei Ohtani', 'Shohei Ohtani'],
    'Scenario': ['보수적', '기준', '낙관적'],
    'Expected_OPS': [
        weighted_ops - uncertainty,
        weighted_ops,
        weighted_ops + uncertainty
    ],
    'Expected_OBP': [
        weighted_obp - uncertainty * 0.35,
        weighted_obp,
        weighted_obp + uncertainty * 0.35
    ],
    'Expected_SLG': [
        weighted_slg - uncertainty * 0.65,
        weighted_slg,
        weighted_slg + uncertainty * 0.65
    ]
})

scenario_df[['Expected_OPS', 'Expected_OBP', 'Expected_SLG']] = scenario_df[['Expected_OPS', 'Expected_OBP', 'Expected_SLG']].round(3)
scenario_df
```

---

### 11-4. 시나리오 시각화

```python
plt.figure(figsize=(7, 5))
plt.bar(scenario_df['Scenario'], scenario_df['Expected_OPS'])
plt.title(f'{next_year} OPS Scenario Projection')
plt.xlabel('Scenario')
plt.ylabel('Expected OPS')
plt.ylim(max(0, scenario_df['Expected_OPS'].min() - 0.1), scenario_df['Expected_OPS'].max() + 0.1)
plt.grid(axis='y')
plt.tight_layout()
plt.show()
```

---

### 11-5. 전년 대비 해석 문장 생성

```python
last_full_season = full_seasons.iloc[-1]
last_ops = last_full_season['OPS']
expected_change = weighted_ops - last_ops

if expected_change >= 0.02:
    change_label = '전년 대비 상승 가능성'
elif expected_change <= -0.02:
    change_label = '전년 대비 하락 가능성'
else:
    change_label = '전년과 유사한 수준 유지 가능성'

insight_text = f'''
선수: Shohei Ohtani
최근 풀시즌: {int(last_full_season['Year'])}년 OPS {last_ops:.3f}
다음 시즌 기준 시나리오 OPS: {weighted_ops:.3f}
전년 대비 차이: {expected_change:.3f}
해석: {change_label}
'''

print(insight_text)
```

---

### 11-6. 해석 기준

```
기준 시나리오 OPS가 최근 풀시즌 OPS보다 0.02 이상 높음
→ 상승 가능성

기준 시나리오 OPS가 최근 풀시즌 OPS와 -0.02 ~ +0.02 범위
→ 유지 가능성

기준 시나리오 OPS가 최근 풀시즌 OPS보다 0.02 이상 낮음
→ 하락 가능성
```

`0.02`는 실습용 해석 기준이다.

```
0.005 차이 → 해석하기 어려운 작은 차이
0.020 차이 → 흐름 변화로 설명 가능한 차이
0.050 이상 차이 → 뚜렷한 변화 가능성
```

---

## 12. Tableau용 데이터 생성

### 12-1. 시즌별 실제 성적 + 예측 시나리오 데이터

```python
# 실제 연도별 데이터
actual_ops = df_ohtani[[
    'Year', 'Player', 'Team', 'G', 'AVG', 'OBP', 'SLG', 'OPS', 'HR', 'RBI', 'BB', 'SO', 'season_type', 'season_note'
]].copy()

actual_ops['data_type'] = 'Actual'
actual_ops['Scenario'] = '실제 성적'
actual_ops['Expected_OPS'] = actual_ops['OPS']
actual_ops['Expected_OBP'] = actual_ops['OBP']
actual_ops['Expected_SLG'] = actual_ops['SLG']
actual_ops['projection_note'] = '실제 시즌 성적'
actual_ops['recent_full_season_ops'] = last_ops
actual_ops['baseline_weighted_ops'] = weighted_ops
actual_ops['expected_change'] = expected_change

# 시나리오 데이터
scenario_for_tableau = scenario_df.copy()
scenario_for_tableau['Team'] = 'TBD'
scenario_for_tableau['G'] = np.nan
scenario_for_tableau['AVG'] = np.nan
scenario_for_tableau['OBP'] = np.nan
scenario_for_tableau['SLG'] = np.nan
scenario_for_tableau['OPS'] = np.nan
scenario_for_tableau['HR'] = np.nan
scenario_for_tableau['RBI'] = np.nan
scenario_for_tableau['BB'] = np.nan
scenario_for_tableau['SO'] = np.nan
scenario_for_tableau['season_type'] = 'Projection'
scenario_for_tableau['season_note'] = '최근 3개 풀시즌 가중평균 기반 시나리오'
scenario_for_tableau['data_type'] = 'Projection'
scenario_for_tableau['projection_note'] = change_label
scenario_for_tableau['recent_full_season_ops'] = last_ops
scenario_for_tableau['baseline_weighted_ops'] = weighted_ops
scenario_for_tableau['expected_change'] = expected_change

common_cols = [
    'Year', 'Player', 'Team', 'G', 'AVG', 'OBP', 'SLG', 'OPS', 'HR', 'RBI', 'BB', 'SO',
    'season_type', 'season_note', 'data_type', 'Scenario', 'Expected_OPS', 'Expected_OBP', 'Expected_SLG',
    'projection_note', 'recent_full_season_ops', 'baseline_weighted_ops', 'expected_change'
]

tableau_ops = pd.concat([
    actual_ops[common_cols],
    scenario_for_tableau[common_cols]
], ignore_index=True)

tableau_ops.to_csv('ohtani_ops_tableau_ready.csv', index=False, encoding='utf-8-sig')
tableau_ops
```

---

### 12-2. 지표별 Long Format 데이터

Tableau에서 지표 선택 Parameter를 만들기 위해 Long Format 데이터를 생성한다.

```python
metric_long = df_ohtani.melt(
    id_vars=['Year', 'Player', 'Team', 'G', 'season_type', 'season_note'],
    value_vars=['AVG', 'OBP', 'SLG', 'OPS', 'HR', 'RBI', 'BB', 'SO'],
    var_name='Metric',
    value_name='Value'
)

metric_long.to_csv('ohtani_metrics_long_tableau_ready.csv', index=False, encoding='utf-8-sig')
metric_long.head()
```

---

### 12-3. 2024 전체 선수 비교 데이터

2024년 OPS 상위권에서 오타니 선수의 위치를 비교하기 위한 데이터다.

```python
# sabermetrics_2024.csv가 이미 df로 불러와져 있으면 이 코드는 생략 가능
try:
    df_2024 = df.copy()
except NameError:
    df_2024 = pd.read_csv('sabermetrics_2024.csv')

# 선수 이름 공백 정리
if 'Player' in df_2024.columns:
    df_2024['Player'] = df_2024['Player'].str.replace(r'(?<=[a-z])(?=[A-Z])', ' ', regex=True)

selected_player = 'Shohei Ohtani'

context_2024 = df_2024.copy()
context_2024['selected_player'] = np.where(context_2024['Player'] == selected_player, 'Selected Player', 'Other Players')
context_2024['OPS_rank_calc'] = context_2024['OPS'].rank(ascending=False, method='min').astype(int)
context_2024['OPS_percentile'] = (context_2024['OPS'].rank(pct=True) * 100).round(1)
context_2024['OPS_vs_average'] = context_2024['OPS'] - context_2024['OPS'].mean()
context_2024['ops_level'] = pd.cut(
    context_2024['OPS'],
    bins=[
        0,
        context_2024['OPS'].quantile(0.25),
        context_2024['OPS'].quantile(0.5),
        context_2024['OPS'].quantile(0.75),
        context_2024['OPS'].max() + 0.001
    ],
    labels=['Q1 낮음', 'Q2 중하', 'Q3 중상', 'Q4 높음']
)

context_2024.to_csv('ohtani_2024_context_tableau_ready.csv', index=False, encoding='utf-8-sig')
context_2024.head()
```

---

### 12-4. Colab에서 CSV 다운로드

```python
try:
    from google.colab import files
    files.download('ohtani_ops_tableau_ready.csv')
    files.download('ohtani_metrics_long_tableau_ready.csv')
    files.download('ohtani_2024_context_tableau_ready.csv')
except Exception:
    print('CSV 파일이 현재 작업 폴더에 저장되었습니다.')
```

---

## 13. Tableau에 연결할 파일

| 파일 | 용도 |
| --- | --- |
| `ohtani_ops_tableau_ready.csv` | 시즌별 실제 성적과 다음 시즌 예측 시나리오 |
| `ohtani_metrics_long_tableau_ready.csv` | 지표별 연도 흐름 |
| `ohtani_2024_context_tableau_ready.csv` | 2024년 전체 선수와 오타니 비교 |

---

## 14. 대시보드 제목과 구성 방향

대시보드 제목

```
오타니는 다음 시즌에도 OPS 최상위권을 유지할 수 있을까?
```

대시보드 핵심 질문

```
1. 오타니의 최근 OPS 흐름은 상승, 유지, 하락 중 어디에 가까운가?
2. 다음 시즌 OPS는 보수적 / 기준 / 낙관적 시나리오에서 어느 범위인가?
3. 오타니는 2024년 OPS 상위권에서 어느 위치에 있는가?
4. OPS는 OBP와 SLG 중 어떤 흐름의 영향을 받았는가?
```

적용할 Tableau 기능

```
1. KPI 카드
2. Dual Axis
3. Parameter
4. Reference Line
5. Top N Parameter
6. Viz in Tooltip
7. Dashboard Action
8. Layout Container
```

---

## 15. Sheet 1 — KPI 카드

사용 파일

```
ohtani_ops_tableau_ready.csv
```

목적

```
최근 풀시즌 OPS, 다음 시즌 기준 OPS, 예상 흐름을 한눈에 보여준다.
```

---

### KPI 1. 최근 실제 OPS

| Tableau 위치 | 넣을 필드 | 설정 |
| --- | --- | --- |
| Filters | `data_type` | Actual 선택 |
| Filters | `season_type` | Full Season 선택 |
| Text | `Expected_OPS` | Maximum |

시트 이름

```
KPI_최근풀시즌_OPS
```

제목

```
최근 풀시즌 OPS
```

---

### KPI 2. 다음 시즌 기준 OPS

| Tableau 위치 | 넣을 필드 | 설정 |
| --- | --- | --- |
| Filters | `data_type` | Projection 선택 |
| Filters | `Scenario` | 기준 선택 |
| Text | `Expected_OPS` | Maximum |

시트 이름

```
KPI_다음시즌_기준_OPS
```

제목

```
다음 시즌 기준 OPS
```

---

### KPI 3. 예상 흐름

| Tableau 위치 | 넣을 필드 | 설정 |
| --- | --- | --- |
| Filters | `data_type` | Projection 선택 |
| Filters | `Scenario` | 기준 선택 |
| Text | `projection_note` | Attribute |

시트 이름

```
KPI_예상흐름
```

제목

```
예상 흐름
```

---

## 16. Sheet 2 — 실제 OPS와 예측 시나리오 Dual Axis

사용 파일

```
ohtani_ops_tableau_ready.csv
```

목적

```
과거 실제 OPS 흐름과 다음 시즌 예측 시나리오를 하나의 시트에서 구분해 보여준다.
```

---

### 계산 필드 1. Actual OPS

계산 필드 이름

```
Actual OPS
```

계산식

```
IF [data_type] = "Actual" THEN [Expected_OPS] END
```

---

### 계산 필드 2. Projection OPS

계산 필드 이름

```
Projection OPS
```

계산식

```
IF [data_type] = "Projection" THEN [Expected_OPS] END
```

---

### Tableau 설정

| Tableau 위치 | 넣을 필드 | 설정 |
| --- | --- | --- |
| Columns | `Year` | 연도 |
| Rows | `Actual OPS` | 첫 번째 축 |
| Rows | `Projection OPS` | 두 번째 축 |
| Marks - Actual OPS | Line | 실제 시즌 흐름 |
| Marks - Projection OPS | Circle | 예측 시나리오 점 |
| Color | `Scenario` | 실제 성적 / 보수적 / 기준 / 낙관적 |
| Label | `Projection OPS` | 예측 시나리오만 값 표시 |
| Tooltip | `Year`, `Scenario`, `Expected_OPS`, `season_note`, `projection_note` | 문장형 설명 |

작업 순서

```
1. Year를 Columns에 배치
2. Actual OPS를 Rows에 배치
3. Projection OPS를 Rows에 추가 배치
4. 두 번째 축 우클릭 → Dual Axis 선택
5. 축 우클릭 → Synchronize Axis 선택
6. Actual OPS Marks는 Line으로 설정
7. Projection OPS Marks는 Circle로 설정
8. Projection OPS에만 Label 표시
9. Tooltip을 문장형으로 수정
```

추천 제목

```
실제 OPS 흐름과 다음 시즌 예측 시나리오
```

Tooltip 예시

```
<Year>년
구분: <Scenario>
OPS: <Expected_OPS>
설명: <season_note>
예상 흐름: <projection_note>
```

---

## 17. Sheet 3 — Parameter로 지표 선택하기

사용 파일

```
ohtani_metrics_long_tableau_ready.csv
```

목적

```
사용자가 OPS, OBP, SLG, AVG 중 하나를 선택해 연도별 추세를 볼 수 있게 만든다.
```

---

### Parameter 생성

Data Pane 빈 공간 우클릭

```
Create Parameter
```

Parameter 이름

```
p_metric
```

설정

| 항목 | 값 |
| --- | --- |
| Data type | String |
| Allowable values | List |
| 값 | AVG, OBP, SLG, OPS |
| Current value | OPS |

생성 후 `p_metric` 우클릭

```
Show Parameter
```

---

### 계산 필드 생성

계산 필드 이름

```
선택 지표 필터
```

계산식

```
[Metric] = [p_metric]
```

---

### Tableau 설정

| Tableau 위치 | 넣을 필드 | 설정 |
| --- | --- | --- |
| Columns | `Year` | 연도 |
| Rows | `Value` | 선택 지표 값 |
| Filters | `선택 지표 필터` | True 선택 |
| Marks Type | Line | 선 그래프 |
| Color | `season_type` | Full Season / Partial Season 구분 |
| Label | `Value` | 필요 시 표시 |
| Tooltip | `Year`, `Metric`, `Value`, `season_note` | 문장형 설명 |

추천 제목

```
선택 지표별 최근 시즌 흐름
```

---

## 18. Sheet 4 — 다음 시즌 OPS 시나리오 막대 차트

사용 파일

```
ohtani_ops_tableau_ready.csv
```

목적

```
보수적, 기준, 낙관적 시나리오별 다음 시즌 OPS 범위를 비교한다.
```

| Tableau 위치 | 넣을 필드 | 설정 |
| --- | --- | --- |
| Filters | `data_type` | Projection 선택 |
| Columns | `Scenario` | 보수적 / 기준 / 낙관적 |
| Rows | `Expected_OPS` | 예상 OPS |
| Marks Type | Bar | 막대 차트 |
| Label | `Expected_OPS` | 값 표시 |
| Tooltip | `Scenario`, `Expected_OPS`, `Expected_OBP`, `Expected_SLG`, `projection_note` | 문장형 설명 |

정렬

```
보수적 → 기준 → 낙관적
```

추천 제목

```
다음 시즌 OPS는 어느 범위에서 예상되는가?
```

---

### Reference Line 추가

최근 실제 풀시즌 OPS와 예측 시나리오를 비교하기 위해 기준선을 추가한다.

```
Analytics Pane
→ Reference Line
→ Table 기준으로 추가
→ Value: Average(recent_full_season_ops)
→ Label: 최근 풀시즌 OPS 기준선
```

`recent_full_season_ops`는 Colab에서 미리 만든 기준값 컬럼이다.

이 기준선을 넣으면 보수적 / 기준 / 낙관적 시나리오가 최근 실제 풀시즌 OPS보다 높은지 낮은지 쉽게 비교할 수 있다.

---

## 19. Sheet 5 — 2024 전체 선수 대비 오타니 위치

사용 파일

```
ohtani_2024_context_tableau_ready.csv
```

목적

```
2024년 OPS 상위권에서 오타니 선수가 어느 위치에 있는지 확인한다.
```

---

### 기본 막대 차트

| Tableau 위치 | 넣을 필드 | 설정 |
| --- | --- | --- |
| Columns | `OPS` | OPS 값 |
| Rows | `Player` | 선수 이름 |
| Marks Type | Bar | 막대 차트 |
| Color | `selected_player` | 오타니 강조 |
| Label | `OPS` | 값 표시 |
| Filters | `ops_level` | 필요 시 Q4 높음 선택 |

추천 제목

```
2024년 OPS 상위권에서 오타니의 위치
```

---

### Reference Line 추가

OPS 평균선을 추가한다.

```
Analytics Pane
→ Reference Line
→ Table
→ Value: Average(OPS)
→ Label: 평균 OPS
```

상위권 기준을 보여주려면 75% 분위 기준선을 추가한다.

```
Analytics Pane
→ Distribution Band 또는 Reference Line
→ Percentile 75%
→ Label: 상위 25% 기준
```

해석 기준

```
오타니가 평균선보다 위에 있는가?
오타니가 상위 25% 기준선보다 위에 있는가?
오타니와 OPS 1위 선수 간 차이는 어느 정도인가?
```

---

## 20. Sheet 6 — 홈런과 OPS 관계 산점도

사용 파일

```
ohtani_2024_context_tableau_ready.csv
```

목적

```
OPS가 홈런 수만으로 설명되는지 확인한다.
```

| Tableau 위치 | 넣을 필드 | 설정 |
| --- | --- | --- |
| Columns | `HR` | 홈런 수 |
| Rows | `OPS` | OPS |
| Marks Type | Circle | 산점도 |
| Color | `selected_player` | 오타니 강조 |
| Size | `RBI` | 타점 규모 |
| Detail | `Player` | 선수별 점 표시 |
| Tooltip | `Player`, `Team`, `HR`, `RBI`, `OPS`, `OBP`, `SLG`, `OPS_percentile` | 상세 설명 |

추천 제목

```
홈런 수만으로 OPS를 설명할 수 있을까?
```

---

### Reference Line 추가

```
X축 HR 평균선
Y축 OPS 평균선
```

두 기준선을 추가하면 선수 유형을 네 구역으로 나눠볼 수 있다.

```
우상단: 홈런도 많고 OPS도 높은 선수
좌상단: 홈런은 적지만 OPS가 높은 선수
우하단: 홈런은 많지만 OPS가 상대적으로 낮은 선수
좌하단: 홈런과 OPS 모두 낮은 선수
```

---

## 21. Sheet 7 — Top N OPS 랭킹 Parameter

사용 파일

```
ohtani_2024_context_tableau_ready.csv
```

목적

```
사용자가 Top 10, Top 20, Top 30처럼 랭킹 범위를 조절할 수 있게 만든다.
```

---

### Parameter 생성

Parameter 이름

```
p_top_n
```

설정

| 항목 | 값 |
| --- | --- |
| Data type | Integer |
| Current value | 20 |
| Allowable values | Range |
| Minimum | 5 |
| Maximum | 50 |
| Step size | 5 |

생성 후 `p_top_n` 우클릭

```
Show Parameter
```

---

### Tableau 설정

| Tableau 위치 | 넣을 필드 | 설정 |
| --- | --- | --- |
| Rows | `Player` | 선수 이름 |
| Columns | `OPS` | OPS 값 |
| Marks Type | Bar | 막대 차트 |
| Color | `selected_player` | 오타니 강조 |
| Label | `OPS` | 값 표시 |
| Filters | `Player` | Top N 필터 적용 |

Top N 필터 설정

```
Player를 Filters에 드래그
→ Top 탭 선택
→ By field
→ Top [p_top_n] by Average(OPS)
```

추천 제목

```
2024 OPS Top N 랭킹
```

---

## 22. Sheet 8 — Viz in Tooltip용 선수 상세 정보

사용 파일

```
ohtani_2024_context_tableau_ready.csv
```

목적

```
산점도에서 선수 점에 마우스를 올렸을 때 상세 정보를 보여준다.
```

시트 이름

```
T_선수상세_Tooltip
```

| Tableau 위치 | 넣을 필드 | 설정 |
| --- | --- | --- |
| Text | `Player`, `Team`, `Position`, `OPS`, `OBP`, `SLG`, `HR`, `RBI`, `OPS_percentile` | 텍스트 테이블 |

Tooltip용 문장 예시

```
<Player>
팀: <Team>
포지션: <Position>
OPS: <OPS>
OBP: <OBP>
SLG: <SLG>
HR: <HR>
RBI: <RBI>
OPS 백분위: <OPS_percentile>%
```

`Sheet 6 — 홈런과 OPS 관계 산점도`의 Tooltip에 이 시트를 삽입한다.

```
Tooltip 편집
→ Insert
→ Sheets
→ T_선수상세_Tooltip 선택
```

---

## 23. Dashboard 구성

권장 크기

```
Desktop Browser 기준: 1200 × 900
```

권장 배치

```
상단: 제목 + 핵심 질문
상단 KPI: 최근 풀시즌 OPS / 다음 시즌 기준 OPS / 예상 흐름
중앙 왼쪽: 실제 OPS와 예측 시나리오 Dual Axis
중앙 오른쪽: 다음 시즌 OPS 시나리오 막대 차트
하단 왼쪽: Parameter 기반 지표 추세
하단 중앙: 2024 전체 선수 대비 오타니 위치
하단 오른쪽: 홈런과 OPS 관계 산점도
```

대시보드 설명 문장

```
최근 시즌 OPS 흐름과 2024년 리그 내 위치를 바탕으로, 오타니의 다음 시즌 OPS를 보수적·기준·낙관적 시나리오로 비교했다.
```

---

## 24. Layout Container 구성

대시보드는 Container를 사용해 정렬한다.

```
Vertical Container
├── Title 영역
├── KPI Horizontal Container
├── Main Chart Horizontal Container
└── Detail Chart Horizontal Container
```

작업 순서

```
1. 새 Dashboard 생성
2. Size를 1200 × 900으로 설정
3. Vertical Container를 먼저 배치
4. Title 텍스트 박스 배치
5. KPI용 Horizontal Container 배치
6. 주요 차트용 Horizontal Container 배치
7. 상세 차트용 Horizontal Container 배치
8. 각 Container 안에 시트를 넣고 여백을 정리
```

레이아웃 원칙

```
상단은 결론
중앙은 근거
하단은 탐색
```

---

## 25. Dashboard Action 설정

### Action 1. 산점도 선택 시 랭킹 차트 필터링

사용 시트

```
Source Sheet: Sheet 6 — 홈런과 OPS 관계 산점도
Target Sheet: Sheet 7 — Top N OPS 랭킹
```

설정

```
Dashboard
→ Actions
→ Add Action
→ Filter
→ Source Sheet: 홈런과 OPS 관계 산점도
→ Target Sheet: Top N OPS 랭킹
→ Run action on: Select
→ Clearing the selection: Show all values
```

효과

```
산점도에서 선수를 클릭하면 랭킹 차트가 해당 선수 중심으로 필터링된다.
선택을 해제하면 전체 랭킹이 다시 표시된다.
```

---

### Action 2. 산점도와 랭킹 차트 간 Highlight

설정

```
Dashboard
→ Actions
→ Add Action
→ Highlight
→ Source Sheet: Top N OPS 랭킹
→ Target Sheet: 홈런과 OPS 관계 산점도
→ Run action on: Hover
→ Highlight by: Player
```

효과

```
랭킹 차트에서 선수 위에 마우스를 올리면 산점도에서 같은 선수가 강조된다.
```

---

## 26. 대시보드 고급화 체크리스트

```
□ KPI 카드가 결론을 먼저 보여주는가?
□ 실제 성적과 예측 시나리오가 시각적으로 구분되는가?
□ Parameter로 지표를 바꿔볼 수 있는가?
□ Reference Line으로 평균선이나 기준선이 표시되는가?
□ Top N Parameter로 랭킹 범위를 조절할 수 있는가?
□ Tooltip이 단순 숫자가 아니라 해석에 필요한 정보를 제공하는가?
□ Dashboard Action으로 시트 간 상호작용이 가능한가?
□ Container로 시트 정렬과 여백이 정돈되어 있는가?
□ 제목이 인사이트형 문장으로 작성되었는가?
```

---

## 27. Tableau Public 게시

```
File
→ Save to Tableau Public
→ 계정 로그인
→ 대시보드 게시
→ Share 링크 복사
```

게시 후 복사할 링크

```
Tableau Public 대시보드 링크
```

---

## 28. GitHub 포트폴리오 기록

### 28-1. GitHub 폴더 구조

```
ohtani-ops-scenario-project/
│
├── README.md
├── notebooks/
│   └── ohtani_ops_analysis.ipynb
├── data/
│   ├── raw/
│   │   └── sabermetrics_2024.csv
│   └── processed/
│       ├── ohtani_ops_tableau_ready.csv
│       ├── ohtani_metrics_long_tableau_ready.csv
│       └── ohtani_2024_context_tableau_ready.csv
└── assets/
    └── dashboard_thumbnail.png
```

---

### 28-2. README 템플릿

```markdown
# 오타니 다음 시즌 OPS 시나리오 분석

## 1. 프로젝트 개요

이 프로젝트는 Shohei Ohtani의 최근 시즌 성적과 2024년 OPS 상위권 데이터를 활용해 다음 시즌 OPS를 단순 시나리오 방식으로 예상한 분석 프로젝트입니다.

## 2. 분석 질문

- 오타니는 2024년 OPS 기준으로 어느 위치에 있는가?
- 최근 시즌 OPS 흐름은 상승, 유지, 하락 중 어디에 가까운가?
- 다음 시즌 OPS는 어느 범위에서 예상할 수 있는가?
- OPS 상승 또는 하락은 OBP와 SLG 중 어떤 지표와 관련이 있는가?

## 3. 사용 데이터

- sabermetrics_2024.csv
- Shohei Ohtani 2021~2025 연도별 성적 데이터

## 4. 주요 지표

| 지표 | 설명 |
|---|---|
| AVG | 타율 |
| OBP | 출루율 |
| SLG | 장타율 |
| OPS | 출루율 + 장타율 |
| HR | 홈런 |
| RBI | 타점 |

## 5. 분석 방법

1. 2024년 OPS 상위 선수 데이터 확인
2. 오타니의 2024년 리그 내 위치 비교
3. 오타니의 최근 시즌 OPS 추세 분석
4. 최근 3개 풀시즌 기준 가중평균 계산
5. 보수적 / 기준 / 낙관적 시나리오 생성
6. Tableau 대시보드 제작

## 6. 핵심 인사이트

1. 오타니는 2024년 OPS 기준 상위권에 위치했다.
2. 최근 풀시즌 OPS 흐름을 보면 높은 수준의 공격력을 유지하고 있다.
3. 다음 시즌 기준 시나리오에서도 OPS 상위권 수준을 기대할 수 있다.

## 7. 다음 시즌 예상

| 시나리오 | 예상 OPS | 해석 |
|---|---:|---|
| 보수적 | 0.000 | 최근 흐름보다 낮은 경우 |
| 기준 | 0.000 | 최근 풀시즌 가중평균 수준 |
| 낙관적 | 0.000 | 최근 흐름보다 높은 경우 |

## 8. Tableau Dashboard

- Tableau Public 링크:

## 9. 사용 기술

- Python
- Pandas
- Matplotlib
- Seaborn
- Tableau
- GitHub

## 10. 한계점

- 단순 가중평균 기반 예측이므로 선수 부상, 팀 이동, 타순 변화, 리그 환경 변화는 반영하지 못함
- 2025년 데이터가 부분 시즌이면 풀시즌 성적과 직접 비교할 때 주의가 필요함
- 머신러닝 모델이 아니라 설명 가능한 기초 시나리오 예측임
```

---

## 29. 인사이트 문장 템플릿

```
1. 오타니는 2024년 OPS [값]로 데이터 내 [순위]위에 위치했다.
2. 전체 데이터 평균 OPS [값]와 비교했을 때 오타니의 OPS는 높은 수준이다.
3. 최근 시즌 OPS 흐름을 보면 [상승/유지/하락] 경향이 나타났다.
4. OPS 변화는 주로 [OBP/SLG/HR/BB] 변화와 관련되어 있다.
5. 최근 3개 풀시즌 가중평균 기준 다음 시즌 OPS는 약 [값] 수준으로 예상된다.
6. 보수적 시나리오에서도 [값] 이상을 유지한다면 여전히 상위권 공격력을 기대할 수 있다.
```

---

## 30. 개인 프로젝트로 전환하기

오타니 실습을 완료한 뒤에는 동일한 구조로 다른 선수 1명을 선택해 개인 포트폴리오 프로젝트를 만든다.

교체해야 할 항목

| 오타니 실습 | 개인 프로젝트 |
| --- | --- |
| `df_ohtani` | `player_history` |
| `Shohei Ohtani` | 선택 선수명 |
| `ohtani_ops_tableau_ready.csv` | `selected_player_season_tableau_ready.csv` |
| `ohtani_metrics_long_tableau_ready.csv` | `selected_player_metrics_long_tableau_ready.csv` |
| `ohtani_2024_context_tableau_ready.csv` | `selected_player_2024_context_tableau_ready.csv` |
| 오타니 대시보드 제목 | 선택 선수 대시보드 제목 |
| 오타니 README | 선택 선수 README |

개인 프로젝트 제목 예시

```
Aaron Judge는 다음 시즌에도 OPS 최상위권을 유지할 수 있을까?
Freddie Freeman의 OPS는 다음 시즌에도 안정적으로 유지될까?
Yordan Alvarez는 다음 시즌 장타력을 바탕으로 OPS 상위권을 유지할까?
```

---

## 31. 최종 체크리스트

```
□ 최근 3개 풀시즌을 선택했다.
□ 단순 평균과 가중평균을 계산했다.
□ OPS 표준편차로 변동성을 확인했다.
□ 보수적 / 기준 / 낙관적 시나리오를 만들었다.
□ Tableau용 CSV 3개를 생성했다.
□ KPI 카드를 만들었다.
□ Dual Axis 시트를 만들었다.
□ Parameter 기반 지표 선택 시트를 만들었다.
□ Reference Line을 추가했다.
□ Top N Parameter를 만들었다.
□ Viz in Tooltip을 적용했다.
□ Dashboard Action을 적용했다.
□ Tableau Public에 게시했다.
□ GitHub README를 작성했다.
□ 같은 구조를 다른 선수 개인 프로젝트에 적용할 준비가 되었다.
```