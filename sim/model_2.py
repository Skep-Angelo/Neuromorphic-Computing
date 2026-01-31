import random
import math

class Memristor:
    def __init__(
        self,
        R_on=100,
        R_off=10_000,
        w=0.5,
        mu=1e-3,
        v_th=0.2,
        noise_std=0.01,
        drift_rate=1e-5,
    ):
        # Device-to-device variability
        self.R_on = R_on * random.uniform(0.9, 1.1)
        self.R_off = R_off * random.uniform(0.9, 1.1)

        self.w = w
        self.mu = mu * random.uniform(0.8, 1.2)

        self.v_th = v_th          # voltage threshold
        self.noise_std = noise_std
        self.drift_rate = drift_rate

    def resistance(self):
        # Nonlinear mapping from state to resistance
        return self.R_on * (self.w ** 2) + self.R_off * ((1 - self.w) ** 2)

    def step(self, voltage, dt):
        R = self.resistance()
        current = voltage / R

        # --- Plasticity (only if above threshold) ---
        if abs(voltage) > self.v_th:
            direction = math.copysign(1, voltage)

            # Asymmetric learning rates
            if direction > 0:
                delta = self.mu * abs(current) ** 1.5 * dt
            else:
                delta = 0.5 * self.mu * abs(current) ** 1.5 * dt

            # Stochasticity
            delta += random.gauss(0, self.noise_std)

            self.w += direction * delta

        # --- Drift (forgetting when idle) ---
        self.w += self.drift_rate * (0.5 - self.w) * dt

        # Soft saturation
        self.w = max(0.0, min(1.0, self.w))

        return current
