import numpy as np
from catching_patch import maximize_t,t_value
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, minimize

def visualize(xP, xE1, xE2, f_P, f_E1, f_E2):
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, linestyle='--', alpha=0.4)

    # Draw points
    ax.scatter([xP[0]], [xP[1]], c='blue', s=50, label="P")
    ax.scatter([xE1[0]], [xE1[1]], c='red', s=50, label="E1")
    ax.scatter([xE2[0]], [xE2[1]], c='green', s=50, label="E2")

    # Add labels
    ax.text(xP[0],  xP[1],  "$\quad P$",  fontsize=12, color='blue')
    ax.text(xE1[0], xE1[1], "$\quad E_1$", fontsize=12, color='red')
    ax.text(xE2[0], xE2[1], "$\quad E_2$", fontsize=12, color='green')

    # Plot vectors starting at each point
    ax.arrow(xP[0],  xP[1],  f_P[0],  f_P[1],
             color='blue',  width=0.025, length_includes_head=True)
    ax.arrow(xE1[0], xE1[1], f_E1[0], f_E1[1],
             color='red',   width=0.025, length_includes_head=True)
    ax.arrow(xE2[0], xE2[1], f_E2[0], f_E2[1],
             color='green', width=0.025, length_includes_head=True)

    # Adjust plotting region
    all_pts = np.vstack([xP, xE1, xE2])
    xmin, ymin = all_pts.min(axis=0) - 1
    xmax, ymax = all_pts.max(axis=0) + 1
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    ax.legend()
    plt.show()


def unit(v):
    """Return unit vector of v (avoid division by zero)."""
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.zeros_like(v)
    return v / n

def compute_n(xP, xE1, xE2):
    """
    xP, xE1, xE2: numpy array shape (2,)
    """

    uP_E1 = unit(xP - xE1)
    uP_E2 = unit(xP - xE2)

    # Build n = [uP_E1 - uP_E2, -uP_E1, uP_E2]
    n = np.concatenate([
        uP_E1 - uP_E2,
        -uP_E1,
        uP_E2
    ])  # shape = (6,)

    return n

def get_strategy(alpha, xP, xE1, xE2):
    theta_star, t_star = maximize_t(alpha, xP, xE1, xE2)
    dPE1 = np.linalg.norm(xP-xE1)
    mid_target_x = (xE1[0]-alpha**2*xP[0])/(1-alpha**2)+alpha/(1-alpha**2)*dPE1*np.cos(theta_star)
    mid_target_y = (xE1[1]-alpha**2*xP[1])/(1-alpha**2)+alpha/(1-alpha**2)*dPE1*np.sin(theta_star)
    theta_P = np.arctan2(mid_target_y-xP[1], mid_target_x-xP[0])
    theta_E1 = np.arctan2(mid_target_y-xE1[1], mid_target_x-xE1[0])
    theta_E2 = np.arctan2(xE2[1]-mid_target_y, xE2[0]-mid_target_x)
    return theta_P, theta_E1, theta_E2, t_star

def get_control(theta,alpha):
    return alpha*np.array([np.cos(theta),np.sin(theta)], dtype=float)

def get_costate(thetaP,thetaPf,thetaE1,alpha):
    mu = -1/(1-alpha)*np.sin(thetaP-thetaPf)/np.sin(thetaP-thetaE1)
    lambdaE2 = 1/(1-alpha)*np.array([np.cos(thetaPf),np.sin(thetaPf)])
    lambdaE1 = mu*np.array([np.cos(thetaE1),np.sin(thetaE1)])
    lambdaP = -lambdaE2-lambdaE1
    return lambdaE1, lambdaE2, lambdaP

def find_theta(lambda_P, lambda_E1, lambda_E2, theta_P, phi, alpha):
    # 定义 f_x 和 f_y 作为函数
    def equations(theta):
        f_x = lambda_P[0] * np.cos(theta_P) + alpha * lambda_E1[0] * np.cos(theta - phi) + alpha * lambda_E2[0] * np.cos(-(theta - np.pi + phi))
        f_y = lambda_P[1] * np.sin(theta_P) + alpha * lambda_E1[1] * np.sin(theta - phi) + alpha * lambda_E2[1] * np.sin(-(theta - np.pi + phi))
        return f_x + f_y + 1  # 方程 f_x + f_y + 1 = 0
    
    # 使用 fsolve 求解方程的零点
    theta_guess = 0  # 初始猜测值
    theta_solution = fsolve(equations, theta_guess)
    return theta_solution

def judge_singular_surface(xP, xE1, xE2, alpha):
    # retrun 1: focal surface, 2: dispersal surface
    if np.abs(np.linalg.norm(xP-xE1) - np.linalg.norm(xP-xE2))>1e-5:
        return None
    # 先抓E1
    theta_P_1, theta_E1_1, theta_E2_1 = get_strategy(alpha, xP, xE1, xE2)

    # 先抓E1的方程
    f_P = get_control(theta_P_1,1)
    f_E1 = get_control(theta_E1_1,alpha)
    f_E2 = get_control(theta_E2_1,alpha)
    f = np.hstack([f_P,f_E1,f_E2])

    # 指向区域2的法向量
    n = compute_n(xP, xE1, xE2)

    # Dot product
    dot_value = np.dot(n, f)

    # print(f"yP = {yP},dot(n, other) = {dot_value}")
    if dot_value > 0:
        # print("由区域1进入区域2")
        return 1
    else:
        # print("由区域1返回区域1")
        return 2

def get_strategy_wsingular(xP,xE1,xE2,alpha):
    switch_flag = False
    if np.linalg.norm(xP-xE1) > np.linalg.norm(xP-xE2):
        switch_flag = True
        tmp = xE1
        xE1 = xE2
        xE2 = tmp
    ######### 判断曲面类型
    surface_type = judge_singular_surface(xP,xE1,xE2,alpha)
    t_min = 0
    if surface_type == None:
        # 正常情况
        theta_P, theta_E1, theta_E2, t_min = get_strategy(alpha, xP, xE1, xE2)
    elif surface_type == 2:
        # 散射曲面
        theta_P, theta_E1, theta_E2, t_min = get_strategy(alpha, xP, xE1, xE2)
    elif surface_type == 3:
        theta_P = np.arctan2(xE1[1]-xP[1],xE1[0]-xP[0])
        theta_E1 = theta_P
        theta_E2 = theta_P
    else:
        ############# 求解焦曲面情况下的策略
        theta_P = np.atan2((xE1[1]+xE2[1])/2-xP[1],(xE1[0]+xE2[0])/2-xP[0])
        phi = np.atan2(xE2[1]-xE1[1],xE2[0]-xE1[0])
        theta_P_1, theta_E1_1, theta_E2_1 = get_strategy(alpha, xP, xE1, xE2)
        lambdaE1, lambdaE2, lambdaP = get_costate(theta_P_1,theta_E2_1,theta_E1_1,alpha)
        theta = find_theta(lambdaP, lambdaE1, lambdaE2, theta_P, phi, alpha)
        theta = theta[0]
        theta_E1 = theta-phi
        theta_E2 = -(theta-np.pi+phi)
    if switch_flag:
        tmp = theta_E1
        theta_E1 = theta_E2
        theta_E2 = tmp
    return theta_P, theta_E1, theta_E2, t_min

# ---------------------- Example ----------------------
if __name__ == "__main__":
    for yP in [-5,-2,-1,0]:
    # for yP in [-2.2,-2.1,0,0.5,1]:
        xP  = np.array([0.0, yP])
        xE1 = np.array([-1.0, 1.0])
        xE2 = np.array([1.0, 1.0])

# 1-[ 0.06527024 -0.22435868], theta:1.6845605533698254, target 1:4-[ 0.10954808 -0.07085821], target 2:6-[0.29157462 0.11716228]
# 1-[ 0.06356745 -0.20945565], theta:0.739956151267037, target 1:4-[ 0.11190969 -0.06373973], target 2:6-[0.29586768 0.12331205]

        xP = np.array([ 0.06527024, -0.22435868])
        xE1 = np.array([ 0.10954808, -0.07085821])
        xE2 = np.array([0.29157462, 0.11716228])

        xP = np.array([ 0.06356745, -0.20945565])
        xE1 = np.array([ 0.11190969, -0.06373973])
        xE2 = np.array([0.29586768, 0.12331205])

        theta = np.linspace(0,2*np.pi,50)
        t = t_value(theta, 0.5, xP, xE1, xE2)
        plt.plot(theta,t)
        plt.show()

        xE = np.array([0,0])
        alpha = 0.5

        # dt = 0.01
        # t = 0

        # single_catch = None

        # theta_star, t_star = maximize_t(alpha, xP, xE1, xE2)
        # print(t_star)

        # # 初始化绘图窗口
        # plt.ion()
        # fig, ax = plt.subplots()
        # ax.set_xlim(-20, 20)
        # ax.set_ylim(-20, 20)
        # ax.set_aspect("equal")

        # # 三个点的 scatter
        # p_point = ax.scatter([], [], c='blue', s=70, label='P')
        # e1_point = ax.scatter([], [], c='red', s=60, label='E1')
        # e2_point = ax.scatter([], [], c='green', s=60, label='E2')

        # ax.legend()

        # # 轨迹线
        # p_traj, = ax.plot([], [], 'b--', linewidth=1)
        # e1_traj, = ax.plot([], [], 'r--', linewidth=1)
        # e2_traj, = ax.plot([], [], 'g--', linewidth=1)

        # # 储存轨迹
        # P_hist = []
        # E1_hist = []
        # E2_hist = []

        # while True:
        #     if single_catch is not None:
        #         theta = np.arctan2(xE[1]-xP[1],xE[0]-xP[0])
        #         f_P = get_control(theta, 1)
        #         f_E = get_control(theta,alpha)
        #         xP += f_P*dt
        #         xE += f_E*dt
        #         if single_catch == 1:
        #             xE1 = xE.copy()
        #         else:
        #             xE2 = xE.copy()
        #         if np.linalg.norm(xP-xE) < 1e-2:
        #             break
        #     else:
        #         if np.linalg.norm(xP-xE1) < 1e-2:
        #             xE = xE2.copy()
        #             single_catch = 2
        #         elif np.linalg.norm(xP-xE2) < 1e-2:
        #             xE = xE1.copy()
        #             single_catch = 1
                
        #         theta_P, theta_E1, theta_E2 = get_strategy_wsingular(xP,xE1,xE2,alpha)
        #         # if np.linalg.norm(xP-xE1) > np.linalg.norm(xP-xE2):
        #         #     theta_P, theta_E2, theta_E1 = get_strategy(alpha,xP,xE2,xE1)
        #         # else:
        #         #     theta_P, theta_E1, theta_E2 = get_strategy(alpha,xP,xE1,xE2)
        #         f_P = get_control(theta_P,1)
        #         f_E1 = get_control(theta_E1,alpha)
        #         f_E2 = get_control(theta_E2,alpha)

        #         xP += f_P*dt
        #         xE1 += f_E1*dt
        #         xE2 += f_E2*dt

        #     t += dt

        #     # --- 更新轨迹 ---
        #     P_hist.append(xP.copy())
        #     E1_hist.append(xE1.copy())
        #     E2_hist.append(xE2.copy())

        #     P_arr = np.array(P_hist)
        #     E1_arr = np.array(E1_hist)
        #     E2_arr = np.array(E2_hist)

        #     p_traj.set_data(P_arr[:, 0], P_arr[:, 1])
        #     e1_traj.set_data(E1_arr[:, 0], E1_arr[:, 1])
        #     e2_traj.set_data(E2_arr[:, 0], E2_arr[:, 1])

        #     # --- 更新散点 ---
        #     p_point.set_offsets([xP])
        #     e1_point.set_offsets([xE1])
        #     e2_point.set_offsets([xE2])

        #     plt.pause(0.0001)
        # print('time cost: ', t)

        surface_type = judge_singular_surface(xP,xE1,xE2,alpha)
        if surface_type == 1:
            print("焦曲面")
        elif surface_type == 2:
            print("散射曲面")
        
        # 策略绘图
        theta_P, theta_E1, theta_E2, t_min = get_strategy_wsingular(xP,xE1,xE2,alpha)
        print(f"theta P:{theta_P}, t:{t_min}")
        f_P = get_control(theta_P,1)
        f_E1 = get_control(theta_E1,alpha)
        f_E2 = get_control(theta_E2,alpha)
        visualize(xP,xE1,xE2,f_P,f_E1,f_E2)

        # # 先抓E1
        # theta_P_1, theta_E1_1, theta_E2_1 = get_strategy(alpha, xP, xE1, xE2)

        # # 先抓E1的方程
        # f_P = get_control(theta_P_1,1)
        # f_E1 = get_control(theta_E1_1,alpha)
        # f_E2 = get_control(theta_E2_1,alpha)
        # f = np.hstack([f_P,f_E1,f_E2])


        # # 指向区域2的法向量
        # n = compute_n(xP, xE1, xE2)

        # # Dot product
        # dot_value = np.dot(n, f)

        # print(f"yP = {yP},dot(n, other) = {dot_value}")
        # if dot_value > 0:
        #     print("由区域1进入区域2")
        # else:
        #     print("由区域1返回区域1")

        # # 先抓E2
        # theta_P_2, theta_E2_2, theta_E1_2 = get_strategy(alpha, xP, xE2, xE1)

        # # 先抓E2的方程
        # f_P = get_control(theta_P_2,1)
        # f_E1 = get_control(theta_E1_2,alpha)
        # f_E2 = get_control(theta_E2_2,alpha)
        # f = np.hstack([f_P,f_E1,f_E2])

        # # Dot product
        # dot_value = np.dot(n, f)
        # if dot_value > 0:
        #     print("由区域2返回区域2")
        # else:
        #     print("由区域2进入区域1")

        # #########
        # # P 采用策略1，E采用策略2
        # f_P = get_control(theta_P_1,1)
        # f_E1 = get_control(theta_E1_2,alpha)
        # f_E2 = get_control(theta_E2_2,alpha)
        # f = np.hstack([f_P,f_E1,f_E2])
        # dot_value1 = np.dot(n, f)
        # if dot_value1 < 0:
        #     print("f(x,P(1),E(2))进入1，看上去是EFS")
        # else:
        #     print("f(x,P(1),E(2))进入2，看上去是PFS")

        # # P 采用策略2，E采用策略1
        # f_P = get_control(theta_P_2,1)
        # f_E1 = get_control(theta_E1_1,alpha)
        # f_E2 = get_control(theta_E2_1,alpha)
        # f = np.hstack([f_P,f_E1,f_E2])
        # dot_value2 = np.dot(n, f)
        # if dot_value2 < 0:
        #     print("f(x,P(2),E(1))进入1，看上去是PFS")
        # else:
        #     print("f(x,P(2),E(1))进入2，看上去是EFS")

        # ############ 求解焦曲面情况下的策略
        # # 使用区域1协态求解E策略
        # theta_P_s = np.atan2((xE1[1]+xE2[1])/2-xP[1],(xE1[0]+xE2[0])/2-xP[0])
        # phi = np.atan2(xE2[1]-xE1[1],xE2[0]-xE1[0])

        # theta_P_1, theta_E1_1, theta_E2_1 = get_strategy(alpha, xP, xE1, xE2)
        # theta_P_2, theta_E2_2, theta_E1_2 = get_strategy(alpha, xP, xE2, xE1)

        # f_P_1 = get_control(theta_P_1,1)
        # f_E1_1 = get_control(theta_E1_1,alpha)
        # f_E2_1 = get_control(theta_E2_1,alpha)

        # f_P_2 = get_control(theta_P_2,1)
        # f_E1_2 = get_control(theta_E1_2,alpha)
        # f_E2_2 = get_control(theta_E2_2,alpha)

        # visualize(xP, xE1, xE2, f_P_1, f_E1_1, f_E2_1)
        # visualize(xP, xE1, xE2, f_P_2, f_E1_2, f_E2_2)

        # lambdaE1, lambdaE2, lambdaP = get_costate(theta_P_1,theta_E2_1,theta_E1_1,alpha)
        # lambdaE2_2, lambdaE1_2, lambdaP_2 = get_costate(theta_P_2,theta_E1_2,theta_E2_2,alpha)

        # f_x = lambdaP[0] * np.cos(theta_P_1) + alpha * lambdaE1[0] * np.cos(theta_E1_1) + alpha * lambdaE2[0] * np.cos(theta_E2_1)
        # f_y = lambdaP[1] * np.sin(theta_P_1) + alpha * lambdaE1[1] * np.sin(theta_E1_1) + alpha * lambdaE2[1] * np.sin(theta_E2_1)
        # f = f_x + f_y + 1
        # print("Hamiltonian1=",f)

        # f_x = lambdaP_2[0] * np.cos(theta_P_2) + alpha * lambdaE1_2[0] * np.cos(theta_E1_2) + alpha * lambdaE2_2[0] * np.cos(theta_E2_2)
        # f_y = lambdaP_2[1] * np.sin(theta_P_2) + alpha * lambdaE1_2[1] * np.sin(theta_E1_2) + alpha * lambdaE2_2[1] * np.sin(theta_E2_2)
        # f = f_x + f_y + 1
        # print("Hamiltonian2=",f)

        # theta = find_theta(lambdaP, lambdaE1, lambdaE2, theta_P_s, phi, alpha)
        # print('1, lambdaP:',lambdaP,'lambdaE1:',lambdaE1,'lambdaE2:',lambdaE2)
        # print(theta)

        # theta_E1_s = theta-phi
        # theta_E2_s = -(theta-np.pi+phi)
        # print(theta_E1_s,theta_E2_s)

        # def equations(vars):
        #     xthetaE1, xthetaE2 = vars

        #     f_x = lambdaP[0] * np.cos(theta_P_s) + alpha * lambdaE1[0] * np.cos(xthetaE1) + alpha * lambdaE2[0] * np.cos(xthetaE2)
        #     f_y = lambdaP[1] * np.sin(theta_P_s) + alpha * lambdaE1[1] * np.sin(xthetaE1) + alpha * lambdaE2[1] * np.sin(xthetaE2)
        #     f1 = f_x + f_y + 1

        #     f_x = lambdaP_2[0] * np.cos(theta_P_s) + alpha * lambdaE1_2[0] * np.cos(xthetaE1) + alpha * lambdaE2_2[0] * np.cos(xthetaE2)
        #     f_y = lambdaP_2[1] * np.sin(theta_P_s) + alpha * lambdaE1_2[1] * np.sin(xthetaE1) + alpha * lambdaE2_2[1] * np.sin(xthetaE2)
        #     f2 = f_x + f_y + 1

        #     return -(0.5*f1+(1-0.5)*f2)

        # initial_guess = [0,0]

        # solution = minimize(equations, initial_guess)

        # print("x1 =", solution.x[0])
        # print("x2 =", solution.x[1])

        # f_P_s = get_control(theta_P_s,1)
        # f_E1_s = get_control(solution.x[0],alpha)
        # f_E2_s = get_control(solution.x[1],alpha)
        # visualize(xP, xE1, xE2, f_P_s, f_E1_s, f_E2_s)

        # def equations(nu):
        #     H = -np.linalg.norm(nu*lambdaP+(1-nu)*lambdaP_2)+alpha*np.linalg.norm(nu*lambdaE1+(1-nu)*lambdaE1_2)+alpha*np.linalg.norm(nu*lambdaE2+(1-nu)*lambdaE2_2)
        #     return H+1
        
        # nu_vals = np.linspace(0, 1, 100)
        # H_vals = [equations(nu) for nu in nu_vals]

        # plt.figure(figsize=(8,4))
        # plt.plot(nu_vals, H_vals)
        # plt.xlabel("nu")
        # plt.ylabel("H(nu)")
        # plt.grid(True)
        # plt.show()

        # def equations(theta):
        #     f_x = lambdaP[0] * np.cos(theta_P_s) + alpha * lambdaE1[0] * np.cos(theta - phi) + alpha * lambdaE2[0] * np.cos(-(theta - np.pi + phi))
        #     f_y = lambdaP[1] * np.sin(theta_P_s) + alpha * lambdaE1[1] * np.sin(theta - phi) + alpha * lambdaE2[1] * np.sin(-(theta - np.pi + phi))
        #     return f_x + f_y + 1  # 方程 f_x + f_y + 1 = 0
        
        # theta_vals = np.linspace(0, 2*np.pi, 1000)
        # F_vals = [equations(th) for th in theta_vals]

        # plt.figure(figsize=(8,4))
        # plt.plot(theta_vals, F_vals)
        # plt.xlabel("theta")
        # plt.ylabel("F(theta)")
        # plt.title("F(theta) over [0, 2π]")
        # plt.grid(True)
        # plt.show()
    

