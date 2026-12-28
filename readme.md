# wavefield

가정을 최소로 둔 파동방정식 (∇² + k²)ψ = 0 을 벽 둘레에서 푼다. 재료도 손실도 절대 크기도 없다.

| 프로그램 | 받는 것 | 내는 것 |
|---|---|---|
| `python -m wavefield shape` | 닫힌 윤곽 하나 | 그 둘레의 파동, 벽의 신호 |
| `python -m wavefield arrangement` | 윤곽이 서 있는 자리들 | 서로 튕긴 파동, 혼자일 때 대비 신호 |

배치 쪽은 윤곽이 어떻게 생겼는지 모른다. 형상 쪽이 낸 산란행렬 T 만 받는다.

## 실행

```sh
uv sync --extra window            # 창까지. 시스템에 GTK 4 가 있어야 한다
uv run python -m wavefield arrangement
uv run python -m wavefield shape --outline folded --opened 0.3
uv run python -m wavefield arrangement --order 1,2,3,4,4,3,2,1 --pattern rings --picture a.png --sweep a.csv   # 창 없이
```

아래 곡선을 누르거나 끌면 그 주파수의 파동이 보인다. 설정은 모두 명령줄에도 같은 이름으로 있다(`--help`).

- 계산은 프로세서의 1/4 만 쓴다. 바꾸려면 `WAVEFIELD_WORKERS=8` 처럼 준다.
- 벽 조건 `zero`: 파동이 벽에서 0 (전기장이 기둥과 나란할 때, 갇힌 전자). `free`: 기울기가 0 (전기장이 기둥을 가로지를 때).
- 길이 단위: `shape` 는 둘레가 같은 원의 반지름, `arrangement` 는 이웃 간격.
- `folded` 는 접힌 껍질이 둘레를 지키며 원으로 펴진다(`--opened` 0 → 1).
- `--outline file --file o.csv` (x,y), `--pattern file --places-file p.csv` (x,y[,크기[,각도]]) 로 아무 형상과 배치나 넣는다.

## 푸는 법과 믿는 근거

- 형상: 경계적분방정식을 Kress 구적으로 푼다. 마디를 늘리면 오차가 지수적으로 준다.
- 배치: 각도 성분으로 나눠 서로 튕기는 것을 한 번에 푼다(Foldy–Lax). 필요한 성분 수는 k·반지름에서 정한다.
- 손실이 없으므로 들어온 만큼 나가야 한다. 그 어긋남을 상태줄에 `Unbalanced` 로 항상 적는다.

## 아직 없는 것

2차원이다. 기둥의 **높이는 없다**: `order` 의 1,2,3,4 는 높이가 아니라 굵기의 순서다. 두 윤곽을 감싼 원이 겹치는 배치도 받지 않는다.
