from wavefunction import WaveFunction
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time


if __name__ == '__main__':
    length = 1
    mass = 1
    states = []
    for i in range(1,6):
        states.append(i)
    print(f"States: {states}")
    x_rez = 101
    time_bound = 2
    time_step = 0.001

    y_max = 0

    wave = WaveFunction(states, length, mass)

    x_points = np.linspace(0, length, round(x_rez*length))
    t_points = np.linspace(0, time_bound, round(time_bound * (1/time_step)))
    func_den = np.empty((len(t_points), len(x_points))) #  dtype=complex
    func_real = np.empty((len(t_points), len(x_points)))
    func_imag = np.empty((len(t_points), len(x_points)))
    func_expected = np.empty(len(t_points))

    print("Sampling functions")

    start_time = time.time()
    func_expected[0] = wave.get_expectation_value(t_points[0], 1 / x_rez).real
    for j in range(len(x_points)):
        temp = wave.get_prob_den(x_points[j], t_points[0])
        func_den[0, j] = temp
        if temp > y_max:
            y_max = temp
    end_time = time.time()
    print(f"Estimated wait time: {(end_time - start_time)*len(t_points)*1.6}")

    for i in range(1, len(t_points)):
        func_expected[i] = wave.get_expectation_value(t_points[i], 1/x_rez).real
        for j in range(len(x_points)):
            temp = wave.get_prob_den(x_points[j], t_points[i])
            func_den[i, j] = temp
            if temp > y_max:
                y_max = temp

            func_real[i, j] = wave.get(x_points[j], t_points[i]).real
            func_imag[i, j] = wave.get(x_points[j], t_points[i]).imag

    end_time2 = time.time()
    print(f"Time taken: {(end_time2-start_time)}")

    print("Initializing animation")
    fig = plt.figure()
    axis = plt.axes(xlim=(0, length), ylim=(0, y_max+0.5))
    text = axis.text(0, y_max*1.08, '', fontsize=6, ha='left')
    line1, = axis.plot([], [], lw=3)
    line2, = axis.plot([], [], lw=3)
    line3, = axis.plot([], [], lw=3)

    def init():
        line1.set_data([], [])
        line2.set_data([], [])
        line3.set_data([], [])
        return line3,
    def animate(frame):
        line1.set_data(x_points, func_real[frame])
        line2.set_data(x_points, func_imag[frame])
        line3.set_data(x_points, func_den[frame])

        text.set_text(f"Time = {str(round(frame*time_step, 3))}")
        return line3, text


    anim = FuncAnimation(fig, animate, init_func=init,
                         frames=round(time_bound * (1/time_step)), interval=1000*time_step, blit=True)

    print("Showing probability density")
    plt.show()

    print("Showing expectation value")
    plt.plot(t_points, func_expected)
    plt.show()

    print("Finished")

