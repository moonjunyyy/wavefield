"""Eight pillars on a ring, from thin to thick and again: python octagon.py"""
from m00nny_utils.util.words import say

from wavefield.device import Device, around, circle, device, in_turn, knob


@device(begin={"1234·1234": {}, "1234·4321": {"order": "1,2,3,4,4,3,2,1"}, say("alike", "모두 같게"): {"order": "1"}})
def octagon(radius=knob(3.0, 1.0, 3.6, "nm", say("Thickest radius", "제일 굵은 반지름")),
            order=knob("1,2,3,4", label=say("Order of radii", "굵기 순서")),
            distance=knob(9.5, 5.0, 11.0, "nm", say("Radius of the ring", "고리 반지름")),
            height=knob(10.0, 2.0, 15.0, "nm", say("Height", "높이")),
            band=knob(-0.5, -1.0, 1.0, "eV", say("Pillar: energy in it", "기둥 안의 에너지")),
            count=knob(16, 1, 60, label=say("Electrons", "전자 수")),
            temperature=knob(77.0, 4.0, 400.0, "K", say("Temperature", "온도"), more=True),
            push=knob(True, label=say("They push each other", "전자끼리 밀기"), more=True),
            mass=knob(0.067, 0.02, 1.0, "", say("Mass in the pillar", "기둥 안의 질량"), more=True),
            step=knob(0.6, 0.3, 1.2, "nm", say("Grid", "격자 간격"), more=True)):
    """전자가 든 팔각 기둥"""
    d = Device(width=30, height=18, step=step)
    d.fill(d.material("matrix", mass=0.067, permittivity=12.9))
    pillar = d.material("pillar", mass=mass, permittivity=12.9, band=band)

    for i, (place, size) in enumerate(zip(around(8, distance), in_turn(order, 8))):
        d.put(pillar, circle(radius * size), at=place, height=height)
        d.watch(f"{i + 1}", circle(radius * size), at=place, height=height)

    d.electrons(count, donors=pillar, temperature=temperature, push=push)
    return d


if __name__ == "__main__":
    octagon.run()
