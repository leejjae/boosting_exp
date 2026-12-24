# GUIDE_ERSC: 환경이 주는 중간 점수를 읽을 때와 읽지 않을 때

Jericho 3게임(library, zork1, zork3)을 25 trial씩 돌려, 점수 정보가 있을 때와 없을 때 방법 V를 비교한다.
`GUIDE_ERV.md`의 실험은 **멈춰 두고 이것을 먼저** 돌린다. 끝나면 `bash tools/erv.sh <server> run`으로 이어서 돌린다.

## 1. 비교

| | case 1 (`sc0`) | case 2 (`sc1`) |
|---|---|---|
| 게임이 출력하는 점수 문구 | 지운다 | 지우고, 점수가 바뀐 step의 응답 앞에 `[score +5]`를 붙인다 |
| 보이는 곳 | – | 현재 관찰, 최근 step, 다음 trial이 읽는 기록 |

case마다 A, V, D를 돌린다(정의는 `GUIDE_ERV.md` 1절). 식, 계수, 질문은 두 case에서 같고, 점수를 식에 숫자로 더하지 않는다. injection은 쓰지 않는다.

- trial 1은 모든 arm과 case가 같은 것을 공유한다(기존 self-teacher의 복사). 그 응답은 읽을 때 case에 맞게 바꾼다.
- 기록이 45,000자를 넘으면 지금 후보의 기록, 현재 장소의 기록, 나머지 최근 기록 순으로 남긴다. 모든 arm에 똑같이 적용한다.

## 2. 배정

| 서버 | 게임 | 동시 실행 |
|---|---|---|
| a3090 | library, zork1 | 12개 |
| r4090 | zork3 | 6개 |

한 게임은 모든 arm과 case를 한 서버에서 돌린다.

## 3. 실행 (`<server>` = a3090 또는 r4090)

```bash
git pull --rebase                     # 먼저 받는다. 아래 stop 기능이 이 버전에 있다
bash tools/erv.sh <server> stop       # GUIDE_ERV.md 큐를 돌리고 있었다면 멈춘다. 저장된 trial은 남는다
bash tools/ersc.sh <server> check     # CHECK PASSED
bash tools/ersc.sh <server> smoke     # SMOKE PASSED, 몇 분
bash tools/ersc.sh <server> run       # background
bash tools/ersc.sh <server> status
```

- 끝나면 `results/ersc__<server>.tar.gz`를 만들어 commit한다. push는 직접 한다.
- 멈추면 `run`을 다시 실행한다. 저장된 trial 다음부터 이어진다.
- check나 smoke가 실패하면 `run`을 하지 말고 출력을 보고한다. 코드, 배정, 계수를 고치지 않는다.

## 4. 결과 읽기

두 서버의 결과가 push되면 a3090에서 `python3 tools/ersc.py table`. 게임마다 trial 2~25의 평균 점수, 5 trial씩 나눈 평균, 최고 점수를 낸다.

- **V의 효과:** 같은 case에서 V와 A, V와 D의 차이.
- **점수 정보의 효과:** 같은 방법에서 case 2와 case 1의 차이.

3게임뿐이고 한 게임의 trial들은 서로 이어져 있어 통계적 판정은 하지 않는다. 세 게임에서 방향이 같은지를 본다. 방법의 채택 여부는 `GUIDE_ERV.md`의 기준으로 정한다.

## 5. 추가: 가산점 없는 V (V2)

2026-12-24 a3090의 중간 결과(library 20 trial, zork1 25 trial)를 보고 추가했다. V는 해 본 행동에 큰 가산점(`v − 2`가 평균 +3~6)을 주어 이전 trial을 그대로 반복했다.

- **V2:** `log π(a|s,f) + min(v(a) − 2, 0)`, 해 본 행동에만. 가산점을 주지 않고 벌점만 조절한다. 나머지는 V와 같다.
- 같은 게임을 보고 만든 규칙이므로, 여기서 좋아도 근거가 아니라 **개발용 결과**다. 채택 판단에는 보지 않은 게임이나 벤치마크가 필요하다.
- a3090은 비어 있는 :8002에서 library와 zork1을, r4090은 3절의 실험이 끝난 뒤 zork3를 돌린다.

```bash
bash tools/ersc_cap.sh <server> smoke     # SMOKE PASSED
bash tools/ersc_cap.sh <server> run       # background, 끝나면 results/ersc_cap__<server>.tar.gz를 commit
bash tools/ersc_cap.sh <server> status
```
