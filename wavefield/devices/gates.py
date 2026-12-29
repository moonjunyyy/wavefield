"""A doped layer under two pairs of metal fingers, whose voltage makes room for electrons or takes it: python gates.py"""
from m00nny_utils.util.words import say

from wavefield.device import Device, box, device, knob


@device(begin={say("open", "열림"): {}, say("pinched", "조임"): {"volts": -0.35}})
def gates(volts=knob(-0.2, -1.5, 0.5, "V", say("Voltage of the fingers", "게이트 전압")),
          gap=knob(12.0, 4.0, 24.0, "nm", say("Gap between them", "마주 보는 틈")),
          apart=knob(28.0, 12.0, 34.0, "nm", say("From pair to pair", "두 쌍 사이")),
          finger=knob(8.0, 2.0, 12.0, "nm", say("Width of a finger", "게이트 폭")),
          doping=knob(4.0, 0.0, 12.0, "1e18/cm3", say("Donors in the layer", "층의 도너")),
          layer=knob(5.0, 2.0, 8.0, "nm", say("Thickness of the layer", "층 두께")),
          barrier=knob(0.3, 0.0, 1.0, "eV", say("Barrier over and under it", "위아래 장벽"), more=True),
          temperature=knob(77.0, 20.0, 400.0, "K", say("Temperature", "온도"), more=True),
          step=knob(1.0, 0.5, 1.5, "nm", say("Grid", "격자 간격"), more=True)):
    """게이트로 전자를 가두기"""
    d = Device(width=48, depth=36, height=20, step=step)
    d.fill(d.material("barrier", mass=0.09, permittivity=12.2, band=barrier))
    d.put(d.material("layer", mass=0.067, permittivity=12.9), box(48, 36), base=7, height=layer)
    d.dope(doping * 1e18, box(48, 36), base=7, height=layer)

    for x in (-apart / 2, apart / 2):
        for y in (-1, 1):
            d.gate(volts, box(finger, 30), at=(x, y * (gap / 2 + 15)), base=16, height=4)
    d.watch("between", box(apart - finger, 36), base=7, height=layer)

    d.ground("")                                        # only the gates hold the field
    d.electrons(level=0.0, temperature=temperature)     # they come in from outside
    return d


if __name__ == "__main__":
    gates.run()
