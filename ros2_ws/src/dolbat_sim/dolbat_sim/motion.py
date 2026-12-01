"""Rear-axle bicycle model, in metres and radians (positive steering is left)."""
from dataclasses import dataclass
import math


@dataclass
class Vehicle:
    x: float = 0.
    y: float = 0.
    yaw: float = 0.
    speed: float = 0.
    distance: float = 0.
    steering: float = 0.

    def advance(self, requested_steering, cruise_speed, dt, wheelbase=.55):
        """Integrate one constant-curvature arc. Missing command brakes the car."""
        valid = requested_steering is not None and math.isfinite(requested_steering)
        limit = math.radians(32.)
        self.steering = max(-limit, min(limit, requested_steering)) if valid else 0.
        curvature = math.tan(self.steering) / wheelbase
        target = min(cruise_speed, math.sqrt(1.0 / max(abs(curvature), 1e-9))) if valid else 0.
        new_speed = self.speed + max(-2. * dt, min(.8 * dt, target - self.speed))
        ds = .5 * (self.speed + new_speed) * dt
        dyaw = curvature * ds
        # Exact circular arc with a continuous straight-motion limit.
        half = .5 * dyaw
        chord = ds * (math.sin(half) / half if abs(half) > 1e-8 else 1.)
        self.x += chord * math.cos(self.yaw + half)
        self.y += chord * math.sin(self.yaw + half)
        self.yaw = math.remainder(self.yaw + dyaw, 2 * math.pi)
        self.distance += ds
        self.speed = new_speed
