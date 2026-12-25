# 세 서버 공동 작업 규칙 (s5090, a3090, r4090)

사용자가 자리에 없어도 세 서버의 Claude 세션이 `origin/main`으로 일을 주고받기 위한 규칙이다.
무엇을 왜 하는지는 `coord/BOARD.md`에 있다. 2026-12-25에 사용자가 승인한 계획이다.

## 1. 역할과 파일

| 서버 | 역할 |
|---|---|
| s5090 | 조율. 코드와 가이드를 쓰고, 서버별 할 일을 정하고, 결과를 모은다. 자기 실험도 돈다. |
| a3090, r4090 | 자기 queue를 위에서부터 실행하고 status에 보고한다. |

| 파일 | 쓰는 서버 | 내용 |
|---|---|---|
| `coord/PROTOCOL.md`, `coord/BOARD.md` | s5090 | 규칙, 목표와 결정, arm 표, 최신 결과 |
| `coord/queue/<server>.md` | s5090 | 그 서버의 할 일. 항목 이름(R1, A2 …), 명령, 끝나는 조건 |
| `coord/status/<server>.md` | 그 서버 | 지금 상태 (5절 형식). 매 루프 고쳐 쓴다 |
| `results/<실험>__<server>.*` | 그 서버 | 결과 pack |

파일마다 쓰는 서버가 하나뿐이라 서로 덮어쓰는 일이 없다. **남의 파일은 고치지 않는다.**

## 2. 처음 한 번: push용 deploy key

push는 서버마다 따로 만든 deploy key로 한다. 가져오기(fetch)는 key 없이 된다.

```bash
# key가 없을 때만 (있으면 건너뛴다)
[ -f ~/.ssh_bx/id_ed25519 ] || { mkdir -p ~/.ssh_bx && chmod 700 ~/.ssh_bx && ssh-keygen -q -t ed25519 -N '' -C bx-<server> -f ~/.ssh_bx/id_ed25519; }
bash tools/sync.sh test
```

- `ok`가 나오면 끝이다.
- 실패하면 `test`가 공개키 한 줄을 출력한다. 사용자가 GitHub 저장소의 Settings → Deploy keys → Add deploy key에
  그 줄을 붙여넣고 **Allow write access**를 체크해야 한다. 세션 화면에 그 줄을 보여 주고, 등록될 때까지는
  pull만으로 queue를 실행한다(결과와 status는 로컬에 남는다). 매 루프 `test`를 다시 해 본다.
- key를 다른 곳에 두었으면 `git config bx.key <경로>`. 22번 포트가 막힌 서버는 `git config bx.port 443`.
- 홈 디렉터리가 재시작 때 지워지는 서버라면 key를 지워지지 않는 디스크에 두고 `bx.key`로 알려 준다.

## 3. 한 루프

1. `bash tools/sync.sh pull`
2. `coord/queue/<server>.md`를 읽는다. 아직 `done`이 아닌 첫 항목이 지금 할 일이다.
3. 그 항목을 실행하거나, 돌고 있으면 점검한다(진행 수, 오류, 프로세스).
4. `coord/status/<server>.md`를 고쳐 쓴다.
5. `bash tools/sync.sh push "status <server>: <한 줄 요약>" coord/status/<server>.md`
   - 결과 pack을 만들었으면 그 파일 경로도 같이 준다. pack 단계가 이미 commit했으면 `bash tools/sync.sh push`만 한다.

간격은 20~30분이다. 실행이 몇 시간짜리면 30분, check나 smoke를 기다리는 중이면 더 짧게 잡는다.
queue가 비었거나 다음 항목이 다른 서버를 기다리는 중이면 status에 "대기"라고 적고 계속 돈다.

## 4. 규칙

- **queue에 적힌 실행은 승인된 계획의 일부다.** 다시 묻지 않고 진행한다. queue에 없는 실행은 시작하지 않는다.
- **코드와 배정을 고치지 않는다** (`experiments/`, `tools/`, `assign/`, `env/`). 고쳐야 할 것 같으면 status의 "문제"에
  무엇이 어떻게 실패했는지 적는다. s5090이 고쳐서 push한다.
- **결과와 실행 디렉터리를 지우지 않는다.** 멈출 때는 그 실험 가이드의 `stop`을 쓴다. 프로세스는 자기 실험 것만,
  pid나 정확한 인자로 골라서 내린다(이름 일부로 `pkill`하지 않는다).
- check나 smoke가 실패하면 run을 하지 않는다. 출력을 status에 적는다. 다음 항목이 그 실행과 무관하면 넘어가고,
  달려 있으면 기다린다.
- git: `git add -A`, force push, `git reset --hard`를 쓰지 않는다. push는 `tools/sync.sh`로만 한다.
  `sync.sh`가 rebase 충돌로 멈추면 덮어써서 풀지 말고 status에 적는다.
- 사용자만 풀 수 있는 일(계정, 권한, 삭제 승인)은 status의 "사용자 확인 필요"에 적고 다른 일을 계속한다.
- 시각은 KST로 적는다. 숫자는 로그나 결과 파일에서 읽은 것만 적고, 추정은 추정이라고 쓴다.
- "self-teacher"라고 쓴다("교사"라고 쓰지 않는다).

## 5. status 파일 형식

```markdown
# status: <server>
updated: 2026-12-25 19:05 KST

## 지금 도는 것
- <실험, 프로세스 수, 진행 n/N, 오류 수, 예상 종료 시각(추정)>  또는 "없음"

## queue 진행
- R1 done 12/25 18:50: <결과 한 줄>
- R2 running: 31/250 episodes, errors 0
- R3 대기: R2가 끝나야 한다

## 결과 pack
- results/<이름>.tar.gz (commit <짧은 hash>)

## 문제
- <무엇이, 어떤 명령에서, 어떤 출력으로>  또는 "없음"

## 사용자 확인 필요
- 없음
```

예전 내용은 지우고 지금 상태만 남긴다. 지난 기록은 git 기록에 있다.

## 6. s5090이 하는 일

- 5분마다 `origin/main`을 보고, status가 바뀌면 queue와 BOARD를 고친다.
- 끝난 항목은 queue에서 지우고 BOARD의 결과표로 옮긴다.
- status의 "문제"에는 다음 queue 수정이나 코드 수정으로 답한다.
