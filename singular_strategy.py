import numpy as np
from catching_patch import maximize_t
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, minimize
from catching_patch import get_strategy_from_mid_point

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
    theta_star, _ = maximize_t(alpha, xP, xE1, xE2)
    theta_P, theta_E1, theta_E2 = get_strategy_from_mid_point(alpha, xP, xE1, xE2, theta_star)
    return theta_P, theta_E1, theta_E2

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
    # retrun 1: focal surface, 2: dispersal surface, 3: focal surface(猜测，三个智能体在同一条直线上)
    if abs(np.arctan2(xE1[1]-xP[1],xE1[0]-xP[0])-np.arctan2(xE2[1]-xP[1],xE2[0]-xP[0]))<5*np.pi/180:
        return 3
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

def get_strategy_wsingular(xP,xE1,xE2,alpha,theta_star):
    switch_flag = False
    if np.linalg.norm(xP-xE1) > np.linalg.norm(xP-xE2):
        switch_flag = True
        tmp = xE1
        xE1 = xE2
        xE2 = tmp
    ######### 判断曲面类型
    surface_type = judge_singular_surface(xP,xE1,xE2,alpha)
    if surface_type == None:
        # 正常情况
        theta_P, theta_E1, theta_E2 = get_strategy_from_mid_point(alpha, xP, xE1, xE2, theta_star)
    elif surface_type == 2:
        # 散射曲面
        theta_P, theta_E1, theta_E2 = get_strategy_from_mid_point(alpha, xP, xE1, xE2, theta_star)
    else:
        # 焦曲面
        theta_P = np.atan2((xE1[1]+xE2[1])/2-xP[1],(xE1[0]+xE2[0])/2-xP[0])
    if switch_flag:
        tmp = theta_E1
        theta_E1 = theta_E2
        theta_E2 = tmp
    return theta_P

