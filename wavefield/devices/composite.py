"""A piece of an ink that has dried: tubes, dots, silica and gold in a polymer, with carboxyl groups: python composite.py"""
from m00nny_utils.util.words import say

from wavefield.device import Ball, Device, Rod, device, knob
from wavefield.materials import cadmium_selenide, carboxyl, gold, nanotube, polymer, replace, silica


@device(begin={say("all", "모두"): {}, say("tubes", "튜브만"): {"dots": 0.0, "grains": 0.0, "metal": 0.0}, say("no COO-", "카르복시기 없이"): {"groups": 0.0},
               say("dots and gold", "점과 금"): {"tubes": 0.0, "grains": 0.0, "dots": 0.12}})
def composite(tubes=knob(0.015, 0.0, 0.05, "", say("Tubes, share of the volume", "CNT 부피 비율")),
              dots=knob(0.04, 0.0, 0.2, "", say("Dots", "양자점")),
              grains=knob(0.06, 0.0, 0.25, "", say("Silica", "실리카")),
              metal=knob(0.01, 0.0, 0.1, "", say("Gold", "금")),
              groups=knob(2.0, 0.0, 6.0, "/nm2", say("Carboxyl groups", "카르복시기")),
              ionised=knob(0.2, 0.0, 1.0, "", say("Share that is COO-", "COO- 가 된 비율")),
              count=knob(4, 1, 40, label=say("Electrons", "전자 수")),
              seed=knob(1, 0, 99, label=say("Draw of the places", "섞인 자리의 난수")),
              dot=knob(1.8, 1.0, 3.0, "nm", say("Radius of a dot", "양자점 반지름"), more=True),
              affinity=knob(2.0, 0.5, 4.0, "eV", say("Affinity of the polymer", "폴리머 전자친화도"), more=True),
              wet=knob(3.0, 2.0, 30.0, "", say("Permittivity of the polymer (more with water)", "폴리머 유전율 (물이 있으면 커짐)"), more=True),
              counter=knob(0.3, 0.1, 1.0, "nm", say("From COO- to its counterion", "COO- 와 반대 이온의 거리"), more=True),
              gold_work=knob(5.1, 4.6, 5.4, "eV", say("Work function of the gold", "금의 일함수"), more=True),
              level=knob(-4.4, -5.4, -3.0, "eV", say("Level of what it touches", "맞닿은 전극의 준위"), more=True),
              open_=knob(False, label=say("Electrons come from an electrode", "전극에서 전자가 들어옴"), more=True),
              temperature=knob(300.0, 20.0, 400.0, "K", say("Temperature", "온도"), more=True),
              step=knob(0.45, 0.3, 0.8, "nm", say("Grid", "격자 간격"), more=True)):
    """마른 잉크 한 조각 속의 전자"""
    d = Device(width=18, height=18, step=step, edges="repeats")
    d.fill(polymer(affinity, permittivity=wet))

    coat = carboxyl(per_nm2=groups, ionised=ionised, counter=counter, thickness=0.6)
    d.mix({Rod(nanotube(13, 0), length=14): tubes,
           Ball(cadmium_selenide, dot, spread=0.05, surface=coat): dots,
           Ball(silica, 3.0, surface=coat): grains,
           Ball(replace(gold, metal=gold_work), 1.5, surface=coat): metal}, seed=seed)

    if open_:
        d.electrons(level=level, temperature=temperature)
    else:
        d.electrons(count, donors=d.background, temperature=temperature)
    return d


if __name__ == "__main__":
    composite.run()
