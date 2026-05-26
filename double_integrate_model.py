import numpy as np
import matplotlib.pyplot as plt
import os


def find_simple_PE(xP, yP, xE, yE, alpha):
    xc = 1 / (1 - alpha**2) * (xE - alpha**2 * xP)
    yc = 1 / (1 - alpha**2) * (yE - alpha**2 * yP)
    rc = alpha / (1 - alpha**2) * np.sqrt((xE - xP)**2 + (yE - yP)**2)

    angle = np.arctan2(yE - yP, xE - xP)
    tx = xc + np.cos(angle) * rc
    ty = yc + np.sin(angle) * rc

    thetaP = np.arctan2(ty - yP, tx - xP)
    thetaE = np.arctan2(ty - yE, tx - xE)

    return thetaP, thetaE, tx, ty

def simple_solve(
    pos_P,
    vel_P,
    pos_E,
    vel_E,
    mu,
    alpha
):

    xP, yP = pos_P[0], pos_P[1]     # [x, y, vx, vy]
    xE, yE = pos_E[0], pos_E[1]

    # ===== 求目标点 =====
    offset_x_P = vel_P[0]/mu
    offset_y_P = vel_P[1]/mu
    offset_x_E = vel_E[0]/mu
    offset_y_E = vel_E[1]/mu
    thetaP, thetaE, tx, ty = find_simple_PE(xP+offset_x_P, yP+offset_y_P, xE+offset_x_E, yE+offset_y_E, alpha)
    target = np.array([tx, ty])

    return thetaP, thetaE, target

def double_integrate_model_step(x,v,u,theta,dt,mu):
    pos_x = x[0]
    pos_y = x[1]
    vx = v[0]
    vy = v[1]

    ExpMu = np.exp(-mu * dt)

    newx = (1/mu * vx * (1 - ExpMu)
         + u * np.cos(theta) / mu * (dt - (1 - ExpMu)/mu)
         + pos_x)

    newy = (1/mu * vy * (1 - ExpMu)
         + u * np.sin(theta) / mu * (dt - (1 - ExpMu)/mu)
         + pos_y)
    
    newvx = vx * ExpMu + u * np.cos(theta) / mu * (1 - ExpMu)
    newvy = vy * ExpMu + u * np.sin(theta) / mu * (1 - ExpMu)

    return newx, newy, newvx, newvy

    

# ====== 示例运行 ======
if __name__ == "__main__":
    init_state_E = [5, 6, 2*np.pi/3, 0.3, 0, 0]
    init_state_P = [0, 0, 0, 0, 0, 0]
    alpha = 0.5


    dt = 0.1
    t = 0

    state_P = init_state_P.copy()
    state_E = init_state_E.copy()


    traj_P = []
    traj_E = []
    last_target = None
    while True:
        Tf_opt_P, X_opt_P, U_opt_P, Tf_opt_E, X_opt_E, U_opt_E, target = simple_solve(state_P, state_E, P_model_params, E_model_params, alpha, last_target, scale=10)
        last_target = target
        _, _, pure_U_opt_P, _, _, pure_U_opt_E = pure_simple(state_P, state_E, P_model_params, E_model_params, alpha)
        state_P = step(state_P,U_opt_P[:,0],dt,P_model_params)
        state_E = step(state_E,pure_U_opt_E[:,0],dt,E_model_params)
        traj_P.append(state_P)
        traj_E.append(state_E)
        print(f"At {state_P,state_E}, (x,y,psi,u,v,r)")
        t += dt
        if np.linalg.norm(state_P[:2]-state_E[:2])<2e-1:
            break
    traj_P = np.array(traj_P)
    traj_E = np.array(traj_E)

    np.savez("traj.npz", trajP=traj_P, trajE=traj_E)

    plt.figure()
    plt.axis('equal')
    plt.grid()
    plt.title("Trajectory")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.plot(traj_P[:,0], traj_P[:,1], 'b-', linewidth=2)
    plt.plot(traj_E[:,0], traj_E[:,1], 'r-', linewidth=2)
    plt.scatter(init_state_P[0], init_state_P[1], c='b', label='Pursuer initial position')
    plt.scatter(init_state_E[0], init_state_E[1], c='r', label='Evader initial position')
    plt.scatter(traj_P[-1,0], traj_P[-1,1], c='b', marker='*', label='Pursuer final position')
    plt.scatter(traj_E[-1,0], traj_E[-1,1], c='r', marker='*', label='Evader final position')

    save_path = f"./fig/python/USV/PE-planPsimpleE{t:.2f}.tex"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tikzplotlib.save(save_path)

    plt.show()