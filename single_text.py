import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from Nv2NEnvironment import Environment



if __name__ == "__main__":
    for M in [5,10,15,20]:
        print(f"########### M={M} ###########")
        env = Environment(M=M, N=2*M)
        env.allocate_2step_test()
        print('\n')

        env = Environment(M=M, N=2*M)
        env.ADMM_2step_test()
        print('\n')

        env = Environment(M=M, N=2*M)
        env.greedy_2step_test()
        print('\n')
