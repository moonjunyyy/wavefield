"""A row of pillars, low and high in turn, their tops hollow: python steps.py"""
from m00nny_utils.util.words import say

from wavefield.device import Device, circle, device, in_turn, knob, rows


@device(look="side", begin={say("low, high", "높낮이"): {}, say("one height", "같은 높이"): {"heights": "1"}, "1,2,3": {"heights": "1,2,3", "pillars": 6}})
def steps(pillars=knob(5, 1, 8, label=say("Pillars", "기둥 수")),
          radius=knob(2.5, 1.0, 4.0, "nm", say("Radius", "반지름")),
          spacing=knob(7.0, 4.0, 10.0, "nm", say("Spacing", "간격")),
          height=knob(14.0, 3.0, 17.0, "nm", say("Height of the highest", "제일 높은 높이")),
          heights=knob("1,2", label=say("Order of heights", "높이 순서")),
          hollow=knob(2.0, 0.0, 4.0, "nm", say("Hollow of the top", "윗면이 파인 깊이")),
          band=knob(-0.5, -1.0, 1.0, "eV", say("Pillar: energy in it", "기둥 안의 에너지")),
          count=knob(12, 1, 60, label=say("Electrons", "전자 수")),
          temperature=knob(77.0, 4.0, 400.0, "K", say("Temperature", "온도"), more=True),
          step=knob(0.6, 0.3, 1.2, "nm", say("Grid", "격자 간격"), more=True)):
    """높낮이가 번갈아 선 기둥 속의 전자"""
    d = Device(width=max(20, pillars * spacing + 4), depth=14, height=20, step=step)
    d.fill(d.material("matrix", mass=0.067, permittivity=12.9))
    pillar = d.material("pillar", mass=0.067, permittivity=12.9, band=band)

    for i, (place, size) in enumerate(zip(rows(pillars, 1, spacing), in_turn(heights, pillars))):
        d.put(pillar, circle(radius), at=place, height=height * size, hollow=hollow)
        d.watch(f"{i + 1}", circle(radius), at=place, height=height * size)

    d.electrons(count, donors=pillar, temperature=temperature)
    return d


if __name__ == "__main__":
    steps.run()
