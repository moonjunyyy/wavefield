# wavefield

가정을 최소로 둔 파동방정식 (∇² + k²)ψ = 0 을 벽 둘레에서 푸는 프로그램이다. 재료도 손실도 절대 크기도 없다. 벽 하나의 둘레, 여러 벽이 선 배치, 바닥에 선 높이가 있는 기둥들 사이의 파동을 풀고, 창에서 주파수를 훑으며 본다.

| 프로그램 | 받는 것 | 내는 것 |
|---|---|---|
| `python -m wavefield shape` | 닫힌 윤곽 하나 | 그 둘레의 파동, 벽의 신호 |
| `python -m wavefield arrangement` | 윤곽이 서 있는 자리들 | 서로 튕긴 파동, 혼자일 때 대비 신호 |
| `python -m wavefield pillars` | 윤곽, 자리, **기둥마다의 높이** | 바닥에 선 기둥 사이의 3차원 파동, 끝(팁)의 신호와 혼자일 때의 신호 |

앞의 둘은 2차원(기둥이 끝없이 길 때)이다. 배치 쪽은 윤곽이 어떻게 생겼는지 모르고, 형상 쪽이 낸 산란행렬 T 만 받는다.

## 필요한 것

- Python 3.13 이상. free-threaded(3.13t, 3.14t)를 권한다. GIL 있는 것으로도 돈다.
- C++20 컴파일러와 CMake 3.18 이상. 기둥의 연립방정식, 그림의 파동 합, 창은 C++ 이고 처음 import 할 때 한 번 빌드된다.
- 창을 띄우려면 시스템의 GTK 4 개발 패키지(4.10 이상): `libgtk-4-dev`(Debian · Ubuntu), `gtk4-devel`(Fedora), `brew install gtk4`(macOS). 없으면 `--picture` 와 `--sweep` 만 된다.
- 그림(`--picture`)은 창이 없어도 OpenGL 로 그린다. Linux 에서는 EGL 이나 GL 라이브러리가 있어야 한다: `libegl1`(Debian · Ubuntu), `mesa-libEGL`(Fedora). macOS 는 시스템의 것을 쓴다. 없으면 `--sweep` 만 된다.
- 카드에서 계산하려면(골라서) OpenCL 이나 CUDA.
- [m00nny_utils](https://github.com/moonjunyyy/m00nny_utils) 가 연립방정식(`m00nny_utils.blocks`), 파동 합(`m00nny_utils.waves`), 창과 그림(`m00nny_utils.gui`)을 맡는다. numpy, scipy 와 함께 의존성으로 적혀 있어 GitHub 에서 함께 받아진다.

## 설치

```sh
git clone https://github.com/moonjunyyy/wavefield
cd wavefield
uv sync --python 3.14t
```

uv 가 없으면:

```sh
python3.14t -m venv .venv && . .venv/bin/activate
pip install -e .
```

## 실행

```sh
uv run python -m wavefield arrangement
uv run python -m wavefield shape --outline folded --opened 0.3
uv run python -m wavefield arrangement --order 1,2,3,4,4,3,2,1 --pattern rings --picture a.png --sweep a.csv   # 창 없이
uv run python -m wavefield pillars --heights 1,2 --height 5 --hollow 0.5       # 높낮높낮, 윗면이 오목
uv run python -m wavefield pillars --help                                      # 그 프로그램의 모든 설정과 기본값
```

창 아래 곡선을 누르거나 끌면 그 주파수의 파동이 보인다. 설정은 모두 명령줄에도 같은 이름으로 있다. `--picture` 는 한 주파수의 파동을 PNG 로, `--sweep` 은 주파수를 훑은 곡선을 CSV 로 내고 창은 띄우지 않는다.

### 셋에 공통인 것

- 벽 조건 `--wall zero`: 파동이 벽에서 0 (전기장이 기둥과 나란할 때, 갇힌 전자). `free`: 기울기가 0 (전기장이 기둥을 가로지를 때).
- 길이 단위: `shape` 는 둘레가 같은 원의 반지름, `arrangement` 와 `pillars` 는 이웃 간격.
- 윤곽 `--outline`: `circle`, `polygon`, `folded`, `crescent`, `file`. `folded` 는 접힌 껍질이 둘레를 지키며 원으로 펴진다(`--opened` 0 → 1). `--outline file --file o.csv` (한 줄에 x,y) 로 아무 윤곽이나 넣는다.

### `arrangement`

- `--pattern lattice` 는 `--columns`, `--rows`, `--slant`(90: 정사각, 60: 삼각), `rings` 는 `--sides`, `--rings`, `--twist`.
- `--order 1,2,3,4` 는 굵기의 순서다. 제일 큰 것이 `--size`(반지름/간격).
- `--shift`, `--turn`, `--seed` 로 자리와 각도에 오차를 준다.
- `--pattern file --places-file p.csv` (한 줄에 x,y[,크기[,각도]]) 로 아무 배치나 넣는다.

### `pillars`

- `--heights 1,2` 는 높이의 순서, `--order 1,2` 는 굵기의 순서다. 둘을 함께 쓸 수 있다. 제일 높은 것이 `--height`(간격 단위).
- `--hollow` 는 윗면이 파인 깊이(반지름 단위). 둥근 기둥에만 된다.
- 파동은 위에서 내려온다. `--tilt` 는 곧게 내려오는 데서 기운 각. `--ground` 는 바닥의 벽 조건.
- 끝의 신호: 기둥 테 위로 반지름만큼의 높이에서 잰 파동의 제곱평균제곱근(내려오는 파동이 1). 혼자일 때의 값을 나란히 적는다.
- `--cut side` 는 옆에서 자른 그림, `--cut above --level 5` 는 그 높이에서 자른 그림.
- `--pattern file` 의 표는 x,y,크기,각도,높이.
- `folded` 같은 윤곽은 둥근 기둥보다 수십 배 느리다.

### 계산 자원

- 기본은 프로세서의 벡터 명령어(AVX-512 · AVX2, 없으면 기본형)다. `M00NNY_DEVICE=opencl` 또는 `cuda` 면 기둥의 연립방정식과 그림의 파동 합을 카드에서 한다.
- 여러 주파수는 GIL 이 꺼져 있으면 스레드로, 켜져 있으면 프로세스로 나눠 푼다.
- 계산은 프로세서의 1/4 만 쓴다. 바꾸려면 `WAVEFIELD_WORKERS=8` 처럼 준다.

## 푸는 법과 믿는 근거

- 형상: 경계적분방정식을 Kress 구적으로 푼다. 마디를 늘리면 오차가 지수적으로 준다.
- 배치: 각도 성분으로 나눠 서로 튕기는 것을 한 번에 푼다(Foldy–Lax). 필요한 성분 수는 k·반지름에서 정한다. 두 윤곽을 감싼 원이 겹치지 않는 한 정확하다.
- 높이: 세로 방향을 유한요소로 나누고 위는 열어 둔다(PML). 세로 모드마다 평면 문제를 푼 뒤 기둥의 옆면을 위로 이은 면에서 맞춘다. 모난 테와 서로 다른 높이는 요소를 그 높이에서 끊어 담는다. 바닥에 놓은 반구의 정확한 해와 대조한다.
- 손실이 없으므로 들어온 만큼 나가야 한다. 그 어긋남을 상태줄에 `Unbalanced` 로 항상 적는다.

`uv run pytest` 가 확인하는 것: 원의 정확한 해, 마디를 늘릴 때의 자릿수, 방정식과 벽 조건, 에너지 수지, 회전 불변, 혼자 · 멀리 떨어진 자리의 극한, 반구의 정확한 해, 열린 위쪽의 영향 없음, 연립방정식을 통째로 푼 것과의 일치(이 기계에 있는 모든 장치에서). Xvfb 가 있으면 창 셋을 보이지 않는 화면에 띄워 조작까지 해 본다(`WAVEFIELD_SHOTS=폴더` 면 창 그림을 남긴다).

## 아직 없는 것

재료와 손실이 없다. 파동은 스칼라라서 두 편광이 섞이는 것을 담지 않는다. 두 윤곽을 감싼 원이 겹치는 배치는 받지 않는다. 접힌 윤곽의 윗면은 평평하다.

## 저장소 구성

| 자리 | 하는 일 |
|---|---|
| `wavefield/curves.py` | 닫힌 윤곽(푸리에 계수로 둔 매끈한 곡선) |
| `wavefield/outline.py` | 한 윤곽 위의 경계적분(Kress 분리) |
| `wavefield/shape.py` | 윤곽 하나 둘레의 파동과 그 산란행렬 T |
| `wavefield/arrangement.py` | 여러 윤곽 사이의 파동(Foldy–Lax) |
| `wavefield/vertical.py` | 기둥 방향의 유한요소와 열린 위쪽(PML) |
| `wavefield/pillar.py` | 바닥에 선 기둥 하나 |
| `wavefield/standing.py` | 높이가 저마다인 기둥들 사이의 파동 |
| `wavefield/model.py` | 세 프로그램이 설정에서 계산하는 것: 한 주파수의 해, 그림, 훑기 |
| `wavefield/window.py` | 창 |
| `tests/` | 시험 |
