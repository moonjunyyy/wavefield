"""A wire wound into a coil, its cross-section any outline: python coil.py --outline mark.svg"""
import math

from m00nny_utils.util.words import say

from wavefield.device import Device, circle, device, folded, knob, picture


@device(look="side", begin={say("round wire", "둥근 선"): {}, say("folded, twisted", "접어서 비튼 선"): {"arms": 4, "twist": 720.0, "thick": 4.6}, say("straight", "곧은 선"): {"radius": 0.0}})
def coil(radius=knob(5.0, 0.0, 7.0, "nm", say("Radius of the coil", "감은 반지름")),
         turns=knob(1.5, 0.5, 2.5, "", say("Turns", "감은 횟수")),
         rise=knob(14.0, 4.0, 18.0, "nm", say("How high it rises", "올라가는 높이")),
         thick=knob(4.0, 2.0, 6.0, "nm", say("Thickness of the wire", "선의 굵기")),
         arms=knob(0, 0, 6, label=say("Folds of the wire (0: round)", "선의 접힌 팔 수 (0: 둥글게)")),
         twist=knob(0.0, 0.0, 1440.0, "deg", say("Twist from end to end", "끝에서 끝까지 비틀기"), step=10),
         outline=knob("", label=say("Its outline from a file (PNG, SVG)", "단면 파일 (PNG, SVG)"), more=True),
         band=knob(-0.6, -1.0, 1.0, "eV", say("Wire: energy in it", "선 안의 에너지")),
         count=knob(10, 1, 60, label=say("Electrons", "전자 수")),
         temperature=knob(77.0, 4.0, 400.0, "K", say("Temperature", "온도"), more=True),
         step=knob(0.6, 0.4, 1.2, "nm", say("Grid", "격자 간격"), more=True)):
    """궤적을 따라 감은 선 속의 전자"""
    d = Device(width=22, height=22, step=step)
    d.fill(d.material("matrix", mass=0.067, permittivity=12.9))
    wire = d.material("wire", mass=0.067, permittivity=12.9, band=band)

    across = picture(outline, thick) if outline else folded(thick / 2, arms) if arms > 1 else circle(thick / 2)
    path = [(radius * math.cos(a), radius * math.sin(a), 11 - rise / 2 + rise * i / 24) for i, a in ((i, 2 * math.pi * turns * i / 24) for i in range(25))]
    d.sweep(wire, across, path, twist=twist)

    d.electrons(count, temperature=temperature, donors=wire)
    return d


if __name__ == "__main__":
    coil.run()
