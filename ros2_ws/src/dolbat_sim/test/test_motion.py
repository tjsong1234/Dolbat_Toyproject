import math
import pytest
from dolbat_sim.motion import Vehicle


@pytest.mark.parametrize('sign', (-1., 1.))
def test_bicycle_arc_and_steering_sign(sign):
    car = Vehicle(speed=.6)
    steering = sign * .2
    for _ in range(20):
        car.advance(steering, .6, .05)
    radius = .55 / math.tan(steering)
    assert car.distance == pytest.approx(.6)
    assert car.yaw == pytest.approx(.6 / radius)
    assert car.x == pytest.approx(radius * math.sin(car.yaw))
    assert car.y == pytest.approx(radius * (1 - math.cos(car.yaw)))
    assert car.y * sign > 0


def test_lost_control_brakes_to_rest_without_reusing_steering():
    car = Vehicle(speed=1., steering=.2)
    for _ in range(24):
        car.advance(None, 1., .042)
    assert car.speed == car.steering == car.y == 0.
    assert car.x == pytest.approx(.25, abs=.002)
