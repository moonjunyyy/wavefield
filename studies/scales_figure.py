"""python studies/scales_figure.py scales.json out.png    the numbers of scales.py as a picture (needs matplotlib)"""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt      # noqa: E402

_have = {_f.name for _f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": next((_n for _n in ("Noto Sans CJK KR", "NanumGothic", "NanumSquareRound", "Noto Sans CJK JP") if _n in _have), "DejaVu Sans"), "axes.unicode_minus": False,
                     "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left", "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
_all = json.load(open(sys.argv[1]))
_figure, _axes = plt.subplots(3, 1, figsize=(6, 11), layout="constrained")

_a = _axes[0]
_look = {"hole": ("구멍 하나 (로그)", "#8C2D04", "D"), "crack360": ("뾰족한 벽 끝 360° (1승)", "#D95F0E", "s"), "corner270": ("안으로 꺾인 모서리 270° (4/3승)", "#2B6CB0", "^"),
         "dent180": ("평평한 벽의 홈 180° (2승)", "#5B7F3A", "o"), "corner90": ("바깥 모서리 90° (4승)", "#6B6B6B", "v")}
for _name, _, _l, _de in sorted(_all["shapes"], key=lambda _s: list(_look).index(_s[0])):
    _label, _colour, _mark = _look[_name]
    _a.loglog(_l, 100 * np.array(_de), color=_colour, marker=_mark, ms=5, lw=1.5, label=_label)
_a.axhline(1, color="#999999", lw=0.8, ls=":")
_a.set(title="형태의 특이점: 크기에 따라 준위가 바뀌는 양", xlabel="특이점의 크기 / 파장", ylabel="준위의 변화 (%)", xlim=(2e-5, 0.6), ylim=(3e-4, 1e3))
_a.set_yticks([1e-3, 1e-2, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
_a.set_xticks([1e-4, 1e-3, 1e-2, 1e-1], ["1/10000", "1/1000", "1/100", "1/10"])
_a.legend(loc="lower left")

_a = _axes[1]
for (_wide, _rows), _colour, _mark in zip(_all["uneven"].items(), ("#8C2D04", "#2B6CB0", "#5B7F3A"), "os^"):
    _x, _y = np.array(_rows).T
    _in = (_x > 0) & (_y > 1e-3)
    _a.semilogx(100 * _x[_in], 100 * _y[_in], color=_colour, marker=_mark, ms=5, lw=1.5, label=f"띠 폭 / 반지름 {_wide}")
_a.set(title="고리: 띠 폭이 고르지 않으면 도는 파동이 갇힌다", xlabel="띠 폭이 어긋난 정도 (%)", ylabel="남은 도는 성질 (%)", ylim=(0, 65))
_a.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
_a.minorticks_off()
_a.legend(loc="upper right")

_a, _s = _axes[2], _all["sent"]
for _name, _label, _colour, _dash in (("same", "모두 같은 높이", "#6B6B6B", ":"), ("12345678 (45)", "12345678 (한 바퀴 감김)", "#D95F0E", "-"), ("12344321", "12344321 (안 감김)", "#5B7F3A", "-."), ("12341234", "1234 1234 (두 바퀴 감김)", "#2B6CB0", "--")):
    _a.semilogx(_s["radius"], _s[_name], color=_colour, ls=_dash, lw=1.8, label=_label)
_a.axhline(1, color="#BBBBBB", lw=0.8)
_a.set(title="배치: 높이 순서가 만든 무늬가 멀리 나가는 세기", xlabel="배열의 반지름 / 파장", ylabel="기둥이 따로일 때의 합 = 1", ylim=(0, 4))
_a.set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
_a.minorticks_off()
_a.legend(loc="upper right")
_figure.savefig(sys.argv[2], dpi=200)
