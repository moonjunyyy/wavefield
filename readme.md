# wavefield

가정을 최소로 둔 파동방정식 (∇² + k²)ψ = 0 을 벽 둘레에서 푼다. 재료도 손실도 절대 크기도 없다.

| 프로그램 | 받는 것 | 내는 것 |
|---|---|---|
| `python -m wavefield shape` | 닫힌 윤곽 하나 | 그 둘레의 파동, 벽의 신호 |
| `python -m wavefield arrangement` | 윤곽이 서 있는 자리들 | 서로 튕긴 파동, 혼자일 때 대비 신호 |
| `python -m wavefield pillars` | 윤곽, 자리, **기둥마다의 높이** | 바닥에 선 기둥 사이의 3차원 파동, 끝(팁)의 신호와 혼자일 때의 신호 |

앞의 둘은 2차원(기둥이 끝없이 길 때)이다. 배치 쪽은 윤곽이 어떻게 생겼는지 모른다. 형상 쪽이 낸 산란행렬 T 만 받는다.

## 실행

```sh
uv sync                           # 파이썬은 free-threaded(3.14t)가 기본. GIL 있는 것으로도 돈다
uv run python -m wavefield arrangement
uv run python -m wavefield shape --outline folded --opened 0.3
uv run python -m wavefield arrangement --order 1,2,3,4,4,3,2,1 --pattern rings --picture a.png --sweep a.csv   # 창 없이
uv run python -m wavefield pillars --heights 1,2 --height 5 --hollow 0.5       # 높낮높낮, 윗면이 오목
```

아래 곡선을 누르거나 끌면 그 주파수의 파동이 보인다. 설정은 모두 명령줄에도 같은 이름으로 있다(`--help`).

- 높이가 있는 기둥들의 연립방정식은 `m00nny_utils.blocks`, 그림의 파동 합은 `m00nny_utils.waves`(둘 다 C++)가 한다. 기본은 프로세서의 벡터 명령어(AVX-512·AVX2, 없으면 기본형)이고, `M00NNY_DEVICE=opencl` 또는 `cuda` 면 둘 다 카드에서 한다.
- 창과 그림은 `m00nny_utils.gui`(C++)다. 처음 import 할 때 한 번 빌드하므로 C++20 컴파일러와 CMake 가 있어야 하고, 창에는 시스템의 GTK 4 개발 패키지(4.10 이상: `libgtk-4-dev`, `gtk4-devel`, `brew install gtk4`)가 있어야 한다. 없으면 `--picture` 와 `--sweep` 만 된다.
- 여러 주파수는 GIL 이 꺼져 있으면 스레드로, 켜져 있으면 프로세스로 나눠 푼다.
- 계산은 프로세서의 1/4 만 쓴다. 바꾸려면 `WAVEFIELD_WORKERS=8` 처럼 준다.
- 벽 조건 `zero`: 파동이 벽에서 0 (전기장이 기둥과 나란할 때, 갇힌 전자). `free`: 기울기가 0 (전기장이 기둥을 가로지를 때).
- 길이 단위: `shape` 는 둘레가 같은 원의 반지름, `arrangement` 는 이웃 간격.
- `folded` 는 접힌 껍질이 둘레를 지키며 원으로 펴진다(`--opened` 0 → 1).
- `--outline file --file o.csv` (x,y), `--pattern file --places-file p.csv` (x,y[,크기[,각도]]) 로 아무 형상과 배치나 넣는다.

## 푸는 법과 믿는 근거

- 형상: 경계적분방정식을 Kress 구적으로 푼다. 마디를 늘리면 오차가 지수적으로 준다.
- 높이: 세로 방향을 유한요소로 나누고 위는 열어 둔다(PML). 세로 모드마다 평면 문제를 푼 뒤 기둥의 옆면을 위로 이은 면에서 맞춘다. 모난 테와 서로 다른 높이는 요소를 그 높이에서 끊어 담는다. 바닥에 놓은 반구의 정확한 해와 대조한다.
- 배치: 각도 성분으로 나눠 서로 튕기는 것을 한 번에 푼다(Foldy–Lax). 필요한 성분 수는 k·반지름에서 정한다.
- 손실이 없으므로 들어온 만큼 나가야 한다. 그 어긋남을 상태줄에 `Unbalanced` 로 항상 적는다.

## `pillars` 의 설정

- `--heights 1,2` 는 높이의 순서, `--order 1,2` 는 굵기의 순서다. 둘을 함께 쓸 수 있다. 제일 높은 것이 `--height`(간격 단위).
- `--hollow` 는 윗면이 파인 깊이(반지름 단위). 둥근 기둥에만 된다.
- 파동은 위에서 내려온다. `--tilt` 는 곧게 내려오는 데서 기운 각. `--ground` 는 바닥의 벽 조건.
- 끝의 신호: 기둥 테 위로 반지름만큼의 높이에서 잰 파동의 제곱평균제곱근(내려오는 파동이 1). 혼자일 때의 값을 나란히 적는다.
- `--cut side` 는 옆에서 자른 그림, `--cut above --level 5` 는 그 높이에서 자른 그림.
- `--pattern file` 의 표는 x,y,크기,각도,높이.
- `folded` 같은 윤곽은 둥근 기둥보다 수십 배 느리다.

## 시험

`uv run pytest`. Xvfb 가 있으면 창 셋을 보이지 않는 화면에 띄워 조작까지 해 본다(`WAVEFIELD_SHOTS=폴더` 면 창 그림을 남긴다).

## 아직 없는 것

재료와 손실이 없다. 파동은 스칼라라서 두 편광이 섞이는 것을 담지 않는다. 두 윤곽을 감싼 원이 겹치는 배치는 받지 않는다. 접힌 윤곽의 윗면은 평평하다.
