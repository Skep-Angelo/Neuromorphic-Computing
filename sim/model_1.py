class Memristor:
    def __init__(self, R_on=100, R_off=10_000, w=0.5, mu=1e-3):
        self.R_on = R_on
        self.R_off = R_off
        self.w = w          # internal state (0–1)
        self.mu = mu        # mobility / learning rate

    def resistance(self):
        return self.R_on * self.w + self.R_off * (1 - self.w)

    def step(self, voltage, dt):
        current = voltage / self.resistance()
        self.w += self.mu * current * dt
        self.w = max(0.0, min(1.0, self.w))
        return current