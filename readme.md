# wavefield

기둥과 같은 구조가 장과 전자에 무엇을 하는지 푸는 프로그램 넷이다. 창과 쓰는 순서가 같다.

| 실행 | 무엇을 푸나 | 단위 |
|---|---|---|
| `python -m wavefield` | **[구조](#구조)**: 영역과 접점을 적은 상자의 전위와 전계. 유전체와 도체, 2차원 · 축 둘레 · 3차원 | µm, V, V/µm |
| `python -m wavefield tips` | **[계면](#계면)**: 위에서 전계를 건 기둥들의 표면 전하와 그것이 만드는 전위 · 전계. 위와 옆이 열린 공간 | µm, V, V/µm |
| `python -m wavefield wave` | **[파동](#파동)**: 이상적인 벽 앞에 크기 1 인 파동을 보낸다. (∇² + k²)ψ = 0. 전계를 거는 것이 아니다 | 간격 = 준 길이(µm) |
| `python -m wavefield octagon` | **[전자](#전자가-있는-소자)**: 재료 · 형상 · 전압을 코드로 적은 소자 안에서 전자가 어디에 얼마나 있을지 | nm, eV |

창과 쓰는 법은 [m00nny_utils](https://github.com/moonjunyyy/m00nny_utils) 의 시뮬레이터 그대로라서 [flowfield](https://github.com/moonjunyyy/fluidflow) 와 같다.

## 필요한 것

- Python 3.13 이상. free-threaded(3.13t, 3.14t)를 권한다. GIL 있는 것으로도 돈다.
- C++20 컴파일러와 CMake 3.18 이상. 기둥의 연립방정식, 그림의 파동 합, 창은 C++ 이고 처음 import 할 때 한 번 빌드된다.
- 창을 띄우려면 시스템의 GTK 4 개발 패키지(4.10 이상): `libgtk-4-dev`(Debian · Ubuntu), `gtk4-devel`(Fedora), `brew install gtk4`(macOS). 없으면 `--picture` 와 `--sweep` 만 된다.
- 그림(`--picture`)은 창이 없어도 OpenGL 로 그린다. Linux 에서는 EGL 이나 GL 라이브러리가 있어야 한다: `libegl1`(Debian · Ubuntu), `mesa-libEGL`(Fedora). macOS 는 시스템의 것을 쓴다. 없으면 `--sweep` 만 된다.
- 카드에서 계산하려면 OpenCL 이나 CUDA 드라이버. 맥은 그대로 된다(Metal, `mps`). 고르지 않으면 CPU 에서 푼다.
- [m00nny_utils](https://github.com/moonjunyyy/m00nny_utils) 가 연립방정식(`m00nny_utils.blocks`), 파동 합(`m00nny_utils.waves`), 시뮬레이터의 틀(`m00nny_utils.simulator`)을 맡는다. numpy, scipy 와 함께 의존성으로 적혀 있어 GitHub 에서 함께 받아진다.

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
uv run python -m wavefield                                                     # 창: 구조
uv run python -m wavefield my.py                                              # 내 스크립트. 다른 편집기에서 저장하면 창이 따라온다
uv run python -m wavefield my.py --picture a.png --table a.csv  # 창 없이: 그림은 PNG, 곡선은 CSV
uv run python -m wavefield wave --example octagon                              # 파동
uv run python -m wavefield --help                                              # 모든 설정, 단위, 기본값
```

## 창

왼쪽이 모델 트리와 그 아래의 속성, 가운데가 결과, 오른쪽이 스크립트다. 구조 창에서는 트리에서 상자, 재료, 형상, 전압, 전자의 파동, 빛, 메시를 고르면 속성 칸이 나오고, 칸에 적은 것이 스크립트의 그 줄에 적힌다. + 는 새로 넣는 것이다. 스크립트를 직접 고쳐도 트리가 따라온다. 판은 제목을 끌어 다른 판의 가장자리나 가운데에 놓아 옮기고, 제목 줄의 ▾ 로 창 안의 작은 창이나 따로 뜬 창으로 뗀다. 스크립트를 쓰는 법, 파일로 나누기(`import`, `place`), 조각(`# %%`)은 [m00nny_utils 의 창](https://github.com/moonjunyyy/m00nny_utils#창)에 있다. 그림 위의 단추는 무엇을 볼지다. 포인터를 대면 그 자리의 값이 단위와 함께 나온다. 판 사이의 경계는 끌어서 옮긴다.

## 구조

어디부터 어디까지 무엇이 있고 어디에 몇 볼트가 걸려 있는지를 적는다. 단위는 µm, V 이고 x 는 옆, y 는 위, z 는 안쪽이다.

```python
size(x=2, y=1.2)

region("substrate", silicon, y=(0, 0.5))                     # x 를 빼면 끝까지
region("oxide",     oxide,   y=(0.5, 0.6))
region("gate",      gold,    x=(0.7, 1.3), y=(0.6, 0.8), round=0.02)

contact("bottom", 0)
contact("gate", 5)
side(left="mirror", right="mirror")
```

| 말 | 뜻 |
|---|---|
| `size(x, y, z)` | 상자. 길이, 또는 `(어디부터, 어디까지)`. `z` 를 주면 3차원, 없으면 z 로 끝없이 긴 구조 |
| `region(이름, 재료, x, y, z, round)` | 네모난 영역. 나중에 쓴 것이 앞의 것을 덮는다. `round` 는 모서리의 반지름 |
| `circle(이름, 재료, at, diameter)`, `polygon(이름, 재료, 점들, round)`, `cylinder(이름, 재료, at=(x, z), diameter, y)`, `drawing(이름, 재료, 파일, x, y)` | 다른 모양. `drawing` 은 PNG, SVG |
| `contact(이름, 볼트)` | 영역이나 변(`left` `right` `bottom` `top` `front` `back`)에 거는 전압. 접점이 없는 도체는 떠 있다 |
| `side(left="mirror", ..)` | 접점이 없는 변: `open`(처음), `mirror`, `repeat` |
| `mesh(칸, cylindrical=False)`, `refine(칸, x, y, z)` | 가장 큰 칸. 모서리는 알아서 촘촘해진다. `cylindrical` 이면 x 가 반지름이다 |
| `sweep(이름, 어디부터, 어디까지, 몇 개)`, `measure("charge")` | 수를 바꿔 가며 푼 결과를 그래프로. [쓰는 법](https://github.com/moonjunyyy/m00nny_utils#값을-바꿔-가며-그래프로). 재는 것: `"field"` `"charge"` `"levels"` `"light"`, 또는 `lambda s:` 에서 `s.field(x, y)` `s.volts(x, y)` `s.charge("gate")` `s.levels[0]` `s.light.absorbed`. 모서리의 `"field"` 는 둥글기와 칸에 달렸으니 정한 자리의 `s.field` 가 견주기 좋다 |
| `compute(precision="double", device="opencl")` | 이 스크립트를 풀 정밀도와 장치. 적지 않은 것은 설정 창을 따른다 |
| `ambient(재료)` | 아무것도 없는 곳. 처음은 `air` |
| 재료 | `gold` `metal` 같은 도체, `oxide` `silica` `nitride` `alumina` `hafnia` `silicon` `gaas` `cdse` `cds` `zns` `polymer` `cmc` `pvp` `water`, 또는 `material(유전율)` |

### 그림에서 고치기

도구 **선택**(처음 켜져 있다)으로 그림 위의 것을 누르면 손잡이가 나온다. 끌면 스크립트의 그 줄에 있는 수가 바뀐다. 스크립트에서 줄에 커서를 두어도 그것이 골라진다.

| 손 | 하는 일 |
|---|---|
| 끌기, 화살표 | 옮기기. 가까운 변에 붙는다(Alt 를 누르면 안 붙는다). Shift 는 곧게 |
| 네모난 손잡이 | 늘이기. 다각형은 꼭짓점 옮기기 |
| 둥근 손잡이 | 돌리기. Shift 는 15° 씩 |
| Ctrl+D, Delete | 복제, 지우기 |
| Ctrl+Z, Ctrl+Shift+Z | 되돌리기, 다시 하기 |

`for` 로 늘어놓은 것은 한 줄에서 나왔으므로 함께 움직인다. 하나만 옮기려면 그 하나를 따로 적는다. 3차원은 결과 단계의 `위에서 보기` 를 켜면 x–z 에서 같은 손으로 기둥을 옮긴다.

### 재료의 값

| 계산 | 재료에서 쓰는 것 |
|---|---|
| 전위, 전계 | 유전율. 금속은 도체 |
| 전자의 파동, 들어오는 전자 | 전자친화도(벽의 높이), 유효질량. 금속은 막힌 곳 |
| 빛 | 그 파장의 굴절률 n 과 소멸계수 k. 17가지 재료의 측정값(`wavefield/optical.txt`, refractiveindex.info, CC0) |

직접 줄 때는 `material(3.9, affinity=0.9, mass=0.5)`, `material(n=1.5, k=0.1)`. 보기 **구조** 의 아래 줄에 지금 쓰이는 값이 나온다.

### 빛

```python
size(x=(-6, 6), y=(-3, 5))
region("base", silicon, y=(-3, 0))
region("bar", gold, x=(-1.5, 1.5), y=(0, 0.3))
light(10, angle=0, polarization="p", spectrum=(8, 14, 25))      # 파장, 도, 편광, 훑을 파장
```

- 위에서 들어오는 평면파의 맥스웰 방정식을 푼다. `p` 는 E 가 그림 안에, `s` 는 그림에 수직이다. `size` 에 z 가 있으면 3차원(수직 입사만)이고, 없으면 z 로 끝없이 긴 구조다.
- 보기 **빛** 은 \|E\|² 이 들어온 빛의 몇 배인지, **빛의 파동** 은 그 순간의 E, **위상**. 아래 줄에 흡수 · 산란 단면적, `side(left="repeat", right="repeat")` 의 격자면 반사 · 투과 · 흡수. 흡수에서 끝까지 이어진 바닥층 혼자 먹는 몫은 뺀다. 3차원은 `위에서 보기` 로 x–z 단면을 본다.
- 정확한 해(원기둥과 공)와 맞춘 차이: 2차원은 1 %, 은의 플라즈몬 근처만 3 %. 3차원은 처음 칸에서 2 ~ 4 %, 금 공의 흡수는 10 %. **은의 플라즈몬 근처를 3차원으로 풀면 15 % 넘게 틀리므로** `mesh` 를 줄여 값이 멎는지 본다.

### 파동함수

영역 안에 갇힌 파동을 그 자리에서 이어 푼다: −(ħ²/2m)∇²ψ + Uψ = Eψ. U 는 건 전압이 만든 전위와 `floor` 의 합이고, 평면에서만 푼다.

```python
unit("nm")
size(x=(-9, 9), y=(-9, 9))
circle("ring", cdse, diameter=14)
circle("hole", air, diameter=8)
wave("ring", about=(0, 0))                       # 질량과 벽은 재료의 값
```

- 재료의 값 대신 `wave("ring", mass=0.13, wall=3)` 처럼 질량과 벽(eV, 또는 `"ideal"`)을 직접 줄 수 있다. 재료의 값을 쓰면 준위는 진공에서 재고, 질량이 바뀌는 경계에서는 ψ′/m 이 이어진다.
- 보기 **확률**, **위상**. `몇 번째 상태` 로 고른다. 높이가 같은 두 상태는 도는 하나로 묶어 보여 준다.
- `about` 은 고리가 둘러싼 점이다. 그 점으로 자속을 넣어 준위가 움직이면 파동이 고리를 도는 것이고, 안 움직이면 형상이 고리여도 파동은 고리를 느끼지 못한다. 곡선 `고리를 지나는 자속` 이 이것이다.
- `floor={"a": 0, "b": -0.02}` 는 영역의 바닥 eV 다. 세운 기둥의 높이 차이를 평면에서 이렇게 넣는다.
- 크기의 법칙은 `python studies/scales.py out.json`. 벽이 꺾인 각도가 α 이면 크기 ℓ 의 특이점은 준위를 (ℓ/파장)^(2π/α) 만큼 바꾼다.

### 들어오는 전자

`wave` 는 머무는 전자, `electron` 은 밖에서 들어오는 전자다. 한 스크립트에 하나만 적는다.

```python
unit("nm")
size(x=(0, 8), y=(0, 16))
ambient(cdse)
side(left="repeat", right="repeat")              # 층이 옆으로 끝없이 이어진다
region("one", cds, y=(6, 7))
region("two", cds, y=(10, 11))
electron(0.1, energies=(0.01, 0.4, 80))          # 위에서, 운동에너지 0.1 eV. 0.01 ~ 0.4 eV 를 80개
```

옆변이 어떤가에 따라 답의 꼴이 다르다.

| 옆변 | 무엇인가 | 나오는 것 |
|---|---|---|
| 전자가 있을 수 없다(벽, 금속, 에너지보다 높은 곳) | 길. 들어오는 단면의 양 끝이 막혀 있으면 저절로 이것이 된다 | 통로마다 투과와 반사, 모든 통로의 합(전도도, 2e²/h 단위) |
| `repeat` | 층이나 격자. `angle` 을 줄 수 있다 | 투과와 반사 |
| 열려 있다 | 홀로 선 것 | 산란 폭과 방향. 끝에서 끝까지 막은 층의 틈이면 빠져나온 폭 |

- 에너지는 들어오는 곳에서의 운동에너지다. 재료마다의 파장은 설정의 **들어오는 전자** 아래에 나온다.
- 보기 **확률** 은 \|ψ\|² 이 들어온 파동의 몇 배인지, **움직임** 은 그 순간의 파동. 곡선은 스펙트럼, 자속, 각도.
- 고리에 `about=(0, 0)` 을 주면 그 점으로 자속을 넣어 투과가 어떻게 바뀌는지 그린다. 양 팔이 같은 고리는 반 양자에서 완전히 막힌다.
- 투과와 반사의 합은 반올림 오차 안에서 1 이다. 정확한 해와 견준 차이: 장벽 0.3 %, 둥근 기둥의 산란 폭 1 %, 방향마다 3 % 안(`tests/test_passage.py`).
- 전자 하나의 파동이다. 전자끼리 밀치는 것, 열로 잃는 것, 3차원은 없다. 투과한 몫에서 전류를 내려면 전극의 온도와 페르미 준위가 따로 있어야 한다.

푸는 식은 −∇·(ε∇V) = 0 이다. **전위 풀이에는 전자와 정공이 없다**: 반도체도 유전율만 있는 물질이라 공핍층, 문턱 전압, 전류는 나오지 않는다. 그것이 필요하면 [전자](#전자가-있는-소자)를 쓴다.
칸 사이를 지나는 경계는 얼마나 지나는지까지 셈에 넣어, 둥글거나 비스듬한 면이 계단이 되지 않는다. 유전체 층, 동축 원통, 둥근 기둥(`tips` 의 격자 없는 풀이)과 맞춰 본다(`tests/test_structure.py`): 기둥 하나의 전위는 0.5 %, 3차원 기둥 줄은 3 % 안에 든다. 뾰족한 모서리의 가장 센 전계는 `round` 와 메시에 달려 있다.

## 계면

`python -m wavefield tips`, 스크립트는 `python -m wavefield tips my.py`. 접지된 바닥(0 V)에 둥근 기둥이 서 있고, 멀리서 고른 전계가 위에서 아래로 걸린다. 모르는 것은 표면 전하 하나다. 계산 상자가 없어서 위와 옆은 정말로 열려 있다.

무엇이 어디에 서 있고 무엇을 거는지는 전부 스크립트로 적는다. 파이썬 그대로이고, 아래 말이 미리 들어 있다.

```python
field(1.0)                                          # V/µm, 위에서 아래로
high = pillar(diameter=1, height=10, hollow=0.3, rim=0.05)     # µm

for i, (x, y) in enumerate(rows(5, 1, 5)):
    put(high if i % 2 else high.but(height=5), x, y)

# 내 윤곽: 바닥에서 축까지의 선을 축 둘레로 돌린다. 세 번째 수는 그 모서리의 둥근 반지름
put(turned([(0.5, 0), (0.3, 6), (0.5, 9), (0.3, 8.5, 0.2), (0, 8.5)], rim=0.04), 0, 8, dielectric(3.4))
```

| 말 | 뜻 |
|---|---|
| `field(세기)` | 거는 전계, V/µm |
| `pillar(diameter, height, hollow, rim)` | 기둥. `hollow` 윗면이 파인 깊이, `rim` 테두리의 곡률 반지름. `.but(height=5)` 는 몇 가지만 바꾼 것 |
| `turned([(r, z), ..], rim)` | 아무 윤곽이나 축 둘레로 돌린 것 |
| `put(형상, x, y, 재료)` | 바닥에 세운다. 재료를 빼면 도체 |
| `conductor`, `dielectric(ε, loss=0)` | 재료. 기둥마다 달라도 된다 |
| `rows(열, 행, 간격, slant=90)`, `around(수, 반지름, turn=0)`, `in_turn("1,2,3,4", 수)` | 자리와 순서 |

틀리면 몇 번째 줄이 왜 틀렸는지 아래에 나오고, 앞의 결과는 그대로 남는다. 스크립트는 그냥 실행되는 파이썬이니 모르는 사람의 파일은 읽어 보고 연다.

- **팁 가까이 / 전체 / 위에서**: 전체나 위에서 기둥을 누르면 그 팁으로 간다.
- **전계**, **전위**, **구조가 만든 것**(계면 전하가 전위에 보탠 것), **서로의 몫**(저마다 혼자일 때를 더한 것과의 차이).
- 표면의 털은 그 자리 계면 전계의 크기다. 아래 곡선은 팁 가운데에서 계면을 따라 잰 전계이고, 혼자일 때와 이웃이 함께 나온다.
- 테두리가 날카로울수록(`rim`) 전계가 세지고 끝이 없다. 가장 센 값은 이 반지름에 달려 있으니 실제 값을 넣어야 한다.
- 재료를 유전율로 주고 0보다 작게 하면 계면이 공명한다. 어느 유전율에서 공명하는지는 형상만이 정한다(결과의 아래 곡선: 형상의 공명). 정전기 풀이라 구조가 파장보다 훨씬 작을 때만 맞다.

푸는 법: 표면 전하의 적분방정식 (ε+1)/(ε−1) σ/2 − K σ = E 를 둥근 축의 각도 성분마다 가우스 마디로 푼다. 멀리 있는 기둥끼리는 몇 안 되는 마디로 줄여 잇는다. 바닥 위 반구의 정확한 해와 6자리까지 맞고, 도체 위에서 전위가 0 에서 벗어난 정도를 상태줄에 적는다. 기둥은 둥근 것만 된다.

## 파동

가정을 최소로 둔 파동방정식이다. 재료도 손실도 절대 크기도 없다. 원, 접힌 윤곽, 아무 그림이나 놓고, 여럿을 늘어놓고, 높이를 주어 바닥에 세울 수 있다. 높이가 없으면 2차원(기둥이 끝없이 길 때)이다. 기둥을 세우면 파동이 위에서 내려와 바닥에서 튕기므로, 반파장마다 가로로 잔잔한 줄이 생긴다.

예전의 `shape`, `arrangement`, `pillars` 와 `--sweep` 도 그대로 된다: `python -m wavefield pillars --heights 1,2 --height 5 --hollow 0.5`.

### 파동의 창

- **시작**: 그림을 누르면 그 장면이 뜬다. **보기**: 파동(한 순간, 움직인다)이나 세기.
- **그림 위에 그리기**: 공 · 상자 · 선은 벽을 놓고, 파동 방향은 끈 쪽으로 파동을 보내고, 지우기는 누른 벽을 없앤다. 기둥을 옆에서 볼 때는 끈 높이가 기둥의 높이가 된다.
- 아래 곡선을 누르거나 끌면 그 주파수의 파동이 보인다.
- 그림(PNG, JPG ..), SVG, STL, OBJ, 장면 파일은 끌어다 놓거나 `파일 ..` 로 연다. 그림은 어두운 곳의 둘레가 벽이 된다.
- 단계마다 지금 뜻이 있는 설정만 보인다.

### 장면

```
pattern lattice                  # 놓은 것 말고 늘어놓을 것: none, one, lattice, rings, file
order 1,2,3,4
wall circle at 4 0 size 0.6      # 그 옆에 더 놓는 것
wall box at 0 4 size 1 0.5 turn 30
wall picture "star.svg" at -4 0 size 1.2
wall free                        # 벽 조건
frequency 0.5
```

- `standing yes` 면 모두 바닥에 선다. 놓은 것에는 `height 3` 을 붙일 수 있고, 없으면 설정의 높이다.
- 모양의 말은 flowfield 와 같다(`circle`, `box`, `line`, `polygon`, `where`, `picture`, `model`, `drawing`). 원과 타원은 정확하고, 나머지는 둘레를 따라 매끈한 곡선으로 바뀌어 모서리가 조금 둥글다.
- 두 벽을 감싼 원이 겹치면 풀지 않는다.

### 셋에 공통인 것

- 벽 조건 `--wall zero`: 파동이 벽에서 0 (전기장이 기둥과 나란할 때, 갇힌 전자). `free`: 기울기가 0 (전기장이 기둥을 가로지를 때).
- 길이 단위: 그림의 1. 격자와 고리는 이웃 간격이 1 이고, `one` 은 둘레가 같은 원의 반지름이 1 이다.
- 윤곽 `--outline`: `circle`, `polygon`, `folded`, `crescent`, `file`. `folded` 는 접힌 껍질이 둘레를 지키며 원으로 펴진다(`--opened` 0 → 1). `--outline file --outline-file o.csv` (한 줄에 x,y) 로 아무 윤곽이나 넣는다.

### 배치 (`pattern lattice`, `rings`, `file`)

- `--pattern lattice` 는 `--columns`, `--rows`, `--slant`(90: 정사각, 60: 삼각), `rings` 는 `--sides`, `--rings`, `--twist`.
- `--order 1,2,3,4` 는 굵기의 순서다. 제일 큰 것이 `--size`(반지름/간격).
- `--shift`, `--turn`, `--seed` 로 자리와 각도에 오차를 준다.
- `--pattern file --places-file p.csv` (한 줄에 x,y[,크기[,각도]]) 로 아무 배치나 넣는다.

### 높이가 있을 때 (`standing yes`)

- `--heights 1,2` 는 높이의 순서, `--order 1,2` 는 굵기의 순서다. 둘을 함께 쓸 수 있다. 제일 높은 것이 `--height`(간격 단위).
- `--hollow` 는 윗면이 파인 깊이(반지름 단위). 둥근 기둥에만 된다.
- 파동은 위에서 내려온다. `--tilt` 는 곧게 내려오는 데서 기운 각. `--ground` 는 바닥의 벽 조건.
- 끝의 신호: 기둥 테 위로 반지름만큼의 높이에서 잰 파동의 제곱평균제곱근(내려오는 파동이 1). 혼자일 때의 값을 나란히 적는다.
- `--cut side` 는 옆에서 자른 그림, `--cut above --level 5` 는 그 높이에서 자른 그림.
- `--pattern file` 의 표는 x,y,크기,각도,높이.
- `folded` 같은 윤곽은 둥근 기둥보다 수십 배 느리다.

### 계산 자원

- 프로세서의 벡터 명령어(AVX-512 · AVX2, 없으면 기본형)로 풀고, 고르면 카드에서 푼다: 기둥의 연립방정식, 그림의 파동 합, 3차원의 빛, 소자의 전자 준위와 전위. 편집 → 설정 → 계산, 스크립트의 `compute(device="cuda")`, `--device cuda`, `M00NNY_DEVICE` 로 고른다.
- 3차원의 빛은 CPU 에서도 카드에서도 단정밀도로 푼다. 전위는 배정밀도라야 해서, 배정밀도가 없는 카드면 CPU 에서 푼다.
- 여러 주파수는 GIL 이 꺼져 있으면 스레드로, 켜져 있으면 프로세스로 나눠 푼다.
- 계산은 프로세서의 1/4 만 쓴다. 바꾸려면 `WAVEFIELD_WORKERS=8` 처럼 준다.

## 전자가 있는 소자

벽 둘레의 파동은 이상적인 벽 앞의 파동 하나다. 이쪽은 물질 속의 전자를 푼다.

```sh
uv run python -m wavefield octagon             # 있는 소자: octagon, steps, gates, coil, composite (wavefield/devices/)
uv run python -m wavefield my.py               # 내 소자. python my.py 도 같다
uv run python -m wavefield octagon --radius 2.5 --show energy --energy 0.1 --picture a.png
uv run python -m wavefield octagon --over radius=2,2.5,3 --table a.csv     # 값을 훑어 한 줄씩: 준위, 자리마다 전자가 있을 확률
```

### 소자를 적는 법

```python
from wavefield.device import Device, around, circle, device, knob

@device
def ring(radius=knob(3.0, 1.0, 3.6, "nm"), height=knob(10, 2.0, 15.0, "nm"), band=knob(-0.5, -1, 1, "eV")):
    d = Device(width=30, height=18, step=0.6)                       # nm. 높이를 빼면 위아래로 끝없는 2차원
    d.fill(d.material("matrix", mass=0.067, permittivity=12.9))     # 전자의 질량, 유전율
    pillar = d.material("pillar", mass=0.067, permittivity=12.9, band=band)
    for i, place in enumerate(around(8, 9.5)):
        d.put(pillar, circle(radius), at=place, height=height)
        d.watch(f"{i + 1}", circle(radius), at=place, height=height)    # 여기 있을 확률을 따로 적는다
    d.electrons(16, donors=pillar, temperature=77)
    return d

if __name__ == "__main__":
    ring.run()
```

`knob(처음 값, 작게, 크게, 단위)` 은 창의 손잡이이자 명령줄의 `--radius` 다. 파이썬 안에서는 `ring(radius=2).solve()` 가 답을 준다: `.levels`, `.waves`, `.density`, `.chance`, `.field`.

| 적는 말 | 하는 일 |
|---|---|
| `d.put(재료, 형상, at, height, base)` | 형상을 올려 세운다. 나중에 놓은 것이 앞의 것을 대신한다. `hollow` 윗면 파기, `twist` 비틀기, `narrow` 위로 좁히기, `lean` 기울이기 |
| `d.sweep(재료, 형상, path)` | 형상을 궤적 `(x, y, z), ..` 을 따라 민다. `smooth`, `closed`, `twist`, `narrow` |
| `d.turn(재료, 형상)` | 선반처럼 세로축으로 돌린다. 형상의 x 는 축에서의 거리, y 는 높이다 |
| `d.model(재료, "a.stl", width)` | STL · OBJ 를 놓는다 |
| `d.gate(전압, 형상, ..)`, `d.ground(..)` | 금속과 전압, 0 V 인 바닥 |
| `d.dope(cm³ 마다, 형상, ..)` | 도너. 0보다 작으면 억셉터 |
| `d.electrons(수)` 또는 `(level=0.0)` | 정해진 수, 또는 밖에서 그 에너지까지 채워짐. `push=False` 는 서로 밀지 않음. `precision="single"` 은 준위를 단정밀도로 거르고 배정밀도로 잰다(기본은 전부 배정밀도) |

형상은 `circle`, `ring`, `box`, `polygon`, `folded`, `crescent`, `picture` 이고 `|` `&` `-` 로 잇고 자르며 `.turned(30)`, `.moved(1, 0)`, `.scaled(2)` 가 된다. 자리는 `around(8, 9.5)`, `rows(5, 1, 7)`, 되풀이는 `in_turn("1,2,3,4", 8)`.

그림은 `picture("mark.png", 6)` 처럼 폭(nm)을 준다. 점은 먼저 곡선이 되므로 계단이 남지 않는다. 바꾼 곡선은 `python -m m00nny_utils.simulator.vectors mark.png mark.svg` 로 남겨 두고 고쳐 쓸 수 있다. 가장자리에 회색이 있는 그림이 흑백 점만 있는 것보다 몇 배 정확하다.

### 재료와 혼합물

```python
from wavefield.device import Ball, Device, Rod
from wavefield.materials import blend, cadmium_selenide, carboxymethyl, cmc, gold, nanotube, pvp, silica

d = Device(width=18, height=18, step=0.45, edges="repeats")     # 되풀이하는 한 조각
d.fill(blend(cmc(), pvp(), 0.5))                                 # CMC 와 PVP 반반
coat = carboxymethyl(ds=0.75, ph=7, outward=0.1)                # 덮은 CMC: 중성이면 거의 다 COO-Na+, 그중 10 % 만큼 바깥을 향함
d.mix({Rod(nanotube(13, 0), length=14): 0.015,                  # 부피 비율
       Ball(cadmium_selenide, 1.8, surface=coat): 0.04,
       Ball(silica, 3.0, surface=coat): 0.06,
       Ball(gold, 1.5, surface=coat): 0.01}, seed=1)
d.electrons(4, donors=d.background, temperature=300)
```

- 모든 재료의 `band` 는 진공에서 잰 값(전자친화도에 음의 부호)이라 서로 바로 만난다. `material.source` 에 값의 출처가 있다. "usual" 은 흔히 쓰는 값이고 찾아 확인하지 않은 것이다. `replace(gold, metal=4.8)` 처럼 바꿔 쓴다. 금의 일함수는 공기 중에 어떻게 두었는지에 따라 4.75–5.25 eV 다.
- 나노튜브는 축을 따라 가볍고 가로로 무거운 실이다. 벽을 도는 움직임은 띠틈에 이미 들어 있으므로, 가장 낮은 파동이 튜브의 준위에 오도록 우물 깊이를 맞춘다. `n - m` 이 3의 배수면 금속이다. 두 골짜기를 따로 세지 않는다.
- 표면의 쌍극자는 밖이 양일 때 덮인 것 안의 에너지를 올린다. `ionised(pH)` 는 물속의 비율이다. 마른 뒤의 비율은 알려진 식이 없어 직접 준다. `free=True` 면 반대 이온이 떨어져 나가 음전하가 남는다.
- CMC 는 카르복시기가 사슬에 달려 있고 pH 7 이면 거의 다 COO⁻ 다. 씻어도 Na⁺ 는 짝으로 남는다. 준위를 정하는 것은 이온의 비율이 아니라 COO⁻→Na⁺ 가 어디를 얼마나 향하는가(`outward`)이고, 이것은 알려져 있지 않다. 전부 한쪽을 향하면 약 2.3 eV 인데, CdSe 점에서 표면만 바꾸어 잰 이동은 0.35 eV 까지다(Jasieniak 2011). 그러니 `outward` 는 0.15 안쪽이 그럴듯하다.
- CdSe 와 CdS 의 친화도는 리간드가 붙은 점을 잰 값이라 표면이 이미 들어 있다. 깨끗한 덩어리의 표 값(CdSe 4.95 eV)과 1 eV 넘게 다르다.
- 금속은 `d.electrons(level=..)` 면 그 준위에 맞고, 전자 수를 정하면 떠 있는 도체(유전율 1000)다. 금속 안의 전자는 풀지 않으므로 금으로 옮겨 가는 전자는 보이지 않는다.
- `d.effective()` 는 이 조각의 유전율(x, y), `d.effective(lambda m: ..)` 는 재료마다 준 전도도로 같은 것을 낸다. 접촉 저항이나 터널링은 들어 있지 않다.

### 창에서

- **확률**: 전자 하나가 그 자리에 있을 확률(찬 준위의 합). **한 에너지**: 그 에너지의 전자가 있을 확률. **파동**: 그 에너지에 가장 가까운 준위 하나. **퍼텐셜**: 재료의 에너지와 장의 합.
- 아래 곡선은 준위다. 누르면 그 에너지를 본다.
- 그림 위에 그린 것은 마지막으로 놓은 재료로 더 놓인다(`put circle at 3 0 size 2 height 5`). `d.drawn_in = 재료` 로 바꾼다.

### 믿는 근거와 한계

유한체적 격자에서 준위는 체비쇼프 거르기로, 되먹임은 준위가 장을 따라 움직인다고 보는 예측(Trellakis 1997)과 Anderson 섞기로 맞춘다. 상자, 질량이 다른 유한한 원 우물(베셀 함수의 해와 0.2 %), 축전기, 도너 층의 해와 대조한다. 상태줄의 어긋남은 장과 전자가 서로 맞지 않는 정도다.

- 전자 사이에는 평균한 정전기 힘만 있다(하트리). 교환과 상관이 없어서 전자가 한둘이면 자기 자신까지 민다.
- 질량은 나노튜브 같은 실에서만 방향을 가린다. 띠 사이의 섞임, 스핀 궤도, 자기장, 흐르는 전류, 빛은 없다.
- 준위는 400개까지다. 금속처럼 전자가 빽빽한 것은 담지 못한다. 그런 기둥은 유전율로 다루는 편이 맞다.
- 경계는 닫힌 벽이거나 옆으로 되풀이(`edges="repeats"`)다. 되풀이할 때 이웃 칸 사이의 위상은 0 하나만 센다.

## 푸는 법과 믿는 근거

- 형상: 경계적분방정식을 Kress 구적으로 푼다. 마디를 늘리면 오차가 지수적으로 준다.
- 배치: 각도 성분으로 나눠 서로 튕기는 것을 한 번에 푼다(Foldy–Lax). 필요한 성분 수는 k·반지름에서 정한다. 두 윤곽을 감싼 원이 겹치지 않는 한 정확하다.
- 높이: 세로 방향을 유한요소로 나누고 위는 열어 둔다(PML). 세로 모드마다 평면 문제를 푼 뒤 기둥의 옆면을 위로 이은 면에서 맞춘다. 모난 테와 서로 다른 높이는 요소를 그 높이에서 끊어 담는다. 바닥에 놓은 반구의 정확한 해와 대조한다.
- 손실이 없으므로 들어온 만큼 나가야 한다. 그 어긋남을 상태줄에 `Unbalanced` 로 항상 적는다.

`uv run pytest` 가 확인하는 것: 원의 정확한 해, 마디를 늘릴 때의 자릿수, 방정식과 벽 조건, 에너지 수지, 회전 불변, 혼자 · 멀리 떨어진 자리의 극한, 반구의 정확한 해, 열린 위쪽의 영향 없음, 연립방정식을 통째로 푼 것과의 일치(이 기계에 있는 모든 장치에서). Xvfb 가 있으면 창을 보이지 않는 화면에 띄워 조작까지 해 본다(`WAVEFIELD_SHOTS=폴더` 면 창 그림을 남긴다).

## 아직 없는 것

벽 둘레의 파동에는 재료와 손실이 없다. 파동은 스칼라라서 두 편광이 섞이는 것을 담지 않는다. 두 윤곽을 감싼 원이 겹치는 배치는 받지 않는다. 접힌 윤곽의 윗면은 평평하다.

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
| `wavefield/model.py` | 설정에서 계산하는 것: 한 주파수의 해, 그림, 훑기 |
| `wavefield/scene.py` | 장면에 놓인 모양을 벽의 윤곽으로 |
| `wavefield/program.py`, `wavefield/glyphs.py` | m00nny_utils 의 시뮬레이터로서의 프로그램과 작은 그림 |
| `wavefield/device.py` | 소자를 적는 말: 재료, 놓기, 게이트, 전자, 손잡이 |
| `wavefield/materials.py` | 재료, 표면, 섞는 것 |
| `wavefield/shapes.py`, `wavefield/bodies.py` | 위에서 본 형상, 그것을 3차원으로 만드는 법 |
| `wavefield/electrons.py`, `wavefield/csrc/` | 준위와 장을 맞추는 셈, 그 무거운 부분(C++) |
| `wavefield/workbench.py` | 소자의 창과 명령줄 |
| `wavefield/devices/` | 있는 소자 |
| `tests/` | 시험 |
