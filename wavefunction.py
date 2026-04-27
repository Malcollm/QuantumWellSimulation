import math
import cmath
import numpy as np

class StationaryState:
    def __init__(self, n, length, mass):
        self.h = 1
        self.l = length
        self.n = n
        self.m = mass

    def get(self, x, t) -> complex:
        if 0 < x < self.l:
            return math.sqrt(2/self.l)*math.sin(math.pi*self.n*x/self.l)*cmath.exp(-1j*(math.pi**2)*(self.n**2)*self.h*t/
                                                                                  (2*self.m*(self.l**2)))
        else:
            return 0

    def get_prob_den(self, x) -> float:
        if 0 < x < self.l:
            return (2/self.l)*(math.sin(math.pi*self.n*x/self.l)**2)
        else:
            return 0

    def get_prob_point(self, x) -> float:
        if 0 < x < self.l:
            return (x/self.l)-math.sin(2*math.pi*self.n*x/self.l)/(2*math.pi*self.n)
        elif x < 0:
            return 0
        else:
            return 1

    def get_prob(self, start, end) -> float:
        return self.get_prob_point(end) - self.get_prob_point(start)

class WaveFunction:
    def __init__(self, states: list[int],length, mass, probs=None):
        self.num_states = len(states)
        self.length = length
        self.mass = mass

        self.states = states
        self.functions = np.empty(self.num_states, dtype=object)
        for i in range(self.num_states):
            self.functions[i] = StationaryState(self.states[i], self.length, self.mass)

        if type(probs) is not list:
            self.probs = np.empty(self.num_states, dtype=float)
            for i in range(self.num_states):
                self.probs[i] = 1/math.sqrt(self.num_states)
        else:
            self.probs = probs

    def get(self, x, t) -> complex:
        total = 0
        for i in range(self.num_states):
            total += self.probs[i]*self.functions[i].get(x, t)
        return total

    def get_prob_den(self, x, t) -> float:
        return (self.get(x, t)*(self.get(x, t).conjugate())).real

    def get_expectation_value(self, t=float, dx=0.001) -> float:
        total = 0
        x = 0
        while x < self.length:
            state = self.get(x, t)
            total += x*state*dx*state.conjugate()
            x += dx
        return total
