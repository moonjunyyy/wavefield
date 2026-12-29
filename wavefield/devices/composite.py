"""A piece of an ink that has dried: tubes, dots, silica and gold in CMC and PVP: python composite.py"""
from m00nny_utils.util.words import say

from wavefield.device import Ball, Device, Rod, device, knob
from wavefield.materials import blend, cadmium_selenide, cadmium_sulfide, carboxymethyl, cmc, gold, nanotube, pvp, replace, silica


@device(begin={say("all", "모두"): {}, say("tubes", "튜브만"): {"dots": 0.0, "grains": 0.0, "metal": 0.0}, say("COO- inward", "COO- 가 바깥"): {"outward": -0.15},
               say("dots and gold", "점과 금"): {"tubes": 0.0, "grains": 0.0, "dots": 0.12}})
def composite(tubes=knob(0.015, 0.0, 0.05, "", say("Tubes, share of the volume", "CNT 부피 비율")),
              dots=knob(0.04, 0.0, 0.2, "", say("Dots", "양자점")),
              grains=knob(0.06, 0.0, 0.25, "", say("Silica", "실리카")),
              metal=knob(0.01, 0.0, 0.1, "", say("Gold", "금")),
              kind=knob("CdSe", choices=("CdSe", "CdS"), label=say("Dots of", "양자점 재료")),
              dot=knob(1.8, 1.0, 4.0, "nm", say("Radius of a dot", "양자점 반지름")),
              outward=knob(0.0, -1.0, 1.0, "", say("COO- to Na+ points outward", "COO-→Na+ 가 바깥을 향한 정도")),
              ds=knob(0.75, 0.0, 1.5, "", say("Carboxymethyls for each glucose", "CMC 치환도 (DS)")),
              count=knob(4, 1, 40, label=say("Electrons", "전자 수")),
              seed=knob(1, 0, 99, label=say("Draw of the places", "섞인 자리의 난수")),
              deeper=knob(0.0, -0.5, 1.5, "eV", say("Dots: more affinity than measured", "양자점 전자친화도 더하기"), more=True),
              other=knob(0.5, 0.0, 1.0, "", say("Share of PVP", "PVP 비율"), more=True),
              ph=knob(7.0, 2.0, 10.0, "", say("pH before it dried", "마르기 전 pH"), more=True),
              affinity=knob(2.0, 0.5, 3.4, "eV", say("Affinity of the polymer", "폴리머 전자친화도"), more=True),
              wet=knob(4.5, 2.0, 30.0, "", say("Permittivity of the polymer (more with water)", "폴리머 유전율 (물이 있으면 커짐)"), more=True),
              counter=knob(0.3, 0.1, 1.0, "nm", say("From COO- to its counterion", "COO- 와 반대 이온의 거리"), more=True),
              gold_work=knob(5.1, 4.6, 5.4, "eV", say("Work function of the gold", "금의 일함수"), more=True),
              level=knob(-4.4, -5.4, -3.0, "eV", say("Level of what it touches", "맞닿은 전극의 준위"), more=True),
              open_=knob(False, label=say("Electrons come from an electrode", "전극에서 전자가 들어옴"), more=True),
              temperature=knob(300.0, 20.0, 400.0, "K", say("Temperature", "온도"), more=True),
              step=knob(0.45, 0.3, 0.8, "nm", say("Grid", "격자 간격"), more=True)):
    """마른 잉크 한 조각 속의 전자"""
    d = Device(width=18, height=18, step=step, edges="repeats")
    d.fill(blend(cmc(affinity, wet), pvp(affinity, wet), other))

    coat = carboxymethyl(ds, ph, outward, counter, permittivity=wet, affinity=affinity)
    dots_of = {"CdSe": cadmium_selenide, "CdS": cadmium_sulfide}[kind]
    d.mix({Rod(nanotube(13, 0), length=14): tubes,
           Ball(replace(dots_of, band=dots_of.band - deeper), dot, spread=0.05, surface=coat): dots,
           Ball(silica, 3.0, surface=coat): grains,
           Ball(replace(gold, metal=gold_work), 1.5, surface=coat): metal}, seed=seed)

    if open_:
        d.electrons(level=level, temperature=temperature)
    else:
        d.electrons(count, donors=d.background, temperature=temperature)
    return d


if __name__ == "__main__":
    composite.run()
