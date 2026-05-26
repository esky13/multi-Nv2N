import numpy as np
import gurobipy
from gurobipy import GRB
import numpy.random as rnd
from scipy.optimize import minimize_scalar, minimize
import matplotlib.pyplot as plt

rnd = np.random

def get_single_t(xP, xE, alpha):
    t = np.linalg.norm(xP-xE)/(1-alpha)
    return t

def t_value(theta, alpha, xP, xE, xE2):
    """
    theta: 标量（弧度）
    xP, xE, xE2: numpy 数组 [x, y]
    """

    # 向量差
    dEP = xE - xP
    dEP_norm = np.linalg.norm(dEP)

    # φ = atan2(dy, dx)
    phi = np.arctan2(dEP[1], dEP[0])

    # -------------------- t1 部分 --------------------
    inner1 = 1 + alpha**2 + 2 * alpha * np.cos(theta - phi)
    t1 = dEP_norm / (1 - alpha**2) * np.sqrt(inner1)

    # -------------------- t2 部分 --------------------
    # p 向量
    p = xE - alpha**2 * xP - (1 - alpha**2) * xE2
    p_norm = np.linalg.norm(p)

    # φ2 = atan2(py, px)
    phi2 = np.arctan2(p[1], p[0])

    ratio = alpha * dEP_norm / p_norm
    inner2 = 1 + ratio**2 + 2 * ratio * np.cos(theta - phi2)

    t2 = p_norm / ((1 - alpha) * (1 - alpha**2)) * np.sqrt(inner2) + alpha/(1-alpha)*t1

    return t1 + t2


def maximize_t(alpha, xP, xE, xE2):
    """
    求 theta ∈ [-pi, pi] 上最大化 t(theta)
    返回 (theta*, t(theta*))
    """

    init_theta = np.arctan2(xE[1] - xP[1], xE[0] - xP[0])

    # 使用 minimize（需要将单变量包装成数组）
    result = minimize(
        lambda th: -t_value(th[0], alpha, xP, xE, xE2),  # th是数组，取第一个元素
        x0=[init_theta],  # 初始值作为数组
        bounds=[(-np.pi, np.pi)],  # 边界也是数组形式
        method='L-BFGS-B'  # 支持边界约束的方法
    )

    theta_opt = result.x
    t_opt = t_value(theta_opt, alpha, xP, xE, xE2)

    return theta_opt[0], t_opt[0]

def maximize_t_theta(alpha, xP, xE, xE2):
    """
    求 theta ∈ [-pi, pi] 上最大化 t(theta)
    返回 (theta*, t(theta*))
    """

    init_theta = np.arctan2(xE[1] - xP[1], xE[0] - xP[0])

    # 使用 minimize（需要将单变量包装成数组）
    result = minimize(
        lambda th: -t_value(th[0], alpha, xP, xE, xE2),  # th是数组，取第一个元素
        x0=[init_theta],  # 初始值作为数组
        bounds=[(-np.pi, np.pi)],  # 边界也是数组形式
        method='L-BFGS-B'  # 支持边界约束的方法
    )

    theta_opt = result.x
    A_circle_center = 1/(1-alpha**2)*(xE-alpha**2*xP)
    A_circle_radius = alpha/(1-alpha**2)*np.linalg.norm(xE-xP)
    target_x = A_circle_center[0] + A_circle_radius * np.sin(theta_opt)
    target_y = A_circle_center[1] + A_circle_radius * np.cos(theta_opt)
    theta = np.arctan2(target_y - xP[1], target_x - xP[0])
    return theta

def get_strategy_from_mid_point(alpha, xP, xE1, xE2, theta):
    dPE1 = np.linalg.norm(xP-xE1)
    mid_target_x = (xE1[0]-alpha**2*xP[0])/(1-alpha**2)+alpha/(1-alpha**2)*dPE1*np.cos(theta)
    mid_target_y = (xE1[1]-alpha**2*xP[1])/(1-alpha**2)+alpha/(1-alpha**2)*dPE1*np.sin(theta)
    theta_P = np.arctan2(mid_target_y-xP[1], mid_target_x-xP[0])
    theta_E1 = np.arctan2(mid_target_y-xE1[1], mid_target_x-xE1[0])
    theta_E2 = np.arctan2(xE2[1]-mid_target_y, xE2[0]-mid_target_x)
    return theta_P, theta_E1, theta_E2

def visualize_circle(alpha, xP, xE, xE2, theta):
    # 准备向量
    xP = np.array(xP)
    xE = np.array(xE)

    # 圆心 C = (xE - a^2 xP)/(1 - a^2)
    C = (xE - alpha**2 * xP) / (1 - alpha**2)

    # 半径 R = α/(1-α^2) * ||xE - xP||
    dEP = np.linalg.norm(xE - xP)
    R = alpha * dEP / (1 - alpha**2)

    # 计算 x(theta)
    x_theta = C + R * np.array([np.cos(theta), np.sin(theta)])

    # ================== 开始绘图 ==================
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect("equal")

    # 绘制三个点
    ax.scatter(xP[0], xP[1], c="blue", label="xP", s=80)
    ax.scatter(xE[0], xE[1], c="red", label="xE", s=80)
    ax.scatter(xE2[0], xE2[1], c="green", label="xE2", s=80)

    # 绘制关键点 x(theta)
    ax.scatter(x_theta[0], x_theta[1], c="black", s=100, marker="x", label="x(theta)")

    # 绘制圆
    phi = np.linspace(0, 2*np.pi, 300)
    circle_x = C[0] + R * np.cos(phi)
    circle_y = C[1] + R * np.sin(phi)
    ax.plot(circle_x, circle_y, "k--", linewidth=1.5, label="Circle")

    # 标注圆心
    ax.scatter(C[0], C[1], c="orange", s=100, label="Circle Center")

    # 设置显示范围
    all_x = [xP[0], xE[0], xE2[0], x_theta[0], C[0]]
    all_y = [xP[1], xE[1], xE2[1], x_theta[1], C[1]]
    margin = 0.5
    ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
    ax.set_ylim(min(all_y) - margin, max(all_y) + margin)

    ax.legend()
    ax.grid(True)
    plt.title("Visualization of xP, xE, xE2, x(theta) and Circle")
    plt.show()
