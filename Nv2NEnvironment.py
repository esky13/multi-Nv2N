import numpy as np
import matplotlib.pyplot as plt
import gurobipy
from gurobipy import GRB
import time
from gurobipy import Model, GRB, quicksum
from greedy import greedy_round, repair_conflicts_by_j, single_i_select

from catching_patch import maximize_t, get_single_t

# ================================================================
# 基础 Agent 类
# ================================================================
class Agent:
    def __init__(self, x, y, speed=0.05):
        self.pos = np.array([x, y], dtype=float)
        self.speed = speed
        self.history = [self.pos.copy()]
        self.alive = True

    def step(self, v, u):
        if not self.alive:
            return
        dx = v * self.speed * np.cos(u)
        dy = v * self.speed * np.sin(u)

        self.pos += np.array([dx, dy])
        self.history.append(self.pos.copy())


# ================================================================
# 捕者 Pursuer
# ================================================================
class Pursuer(Agent):
    def compute_action(self, env):
        return 0
        raise NotImplementedError


# ================================================================
# 逃者 Evader
# ================================================================
class Evader(Agent):
    def compute_action(self, env):
        posP = env.get_closest_p(self.pos)
        return np.atan2(self.pos[1]-posP[1],self.pos[0]-posP[0])


# ================================================================
# 环境 Environment
# ================================================================
class Environment:
    def __init__(self, M=3):

        np.random.seed(41)

        self.M = M
        self.N = 2*M
        self.pursuers = []
        self.evaders = []
        self.alpha = 0.5

        self.t = 0

        # 初始化捕者（随机）
        for _ in range(M):
            x, y = np.random.uniform(-1, 1), np.random.uniform(-1, 1)
            self.pursuers.append(Pursuer(x, y, speed=0.03))

        # 初始化逃者（随机）
        for _ in range(self.N):
            x, y = np.random.uniform(-1, 1), np.random.uniform(-1, 1)
            self.evaders.append(Evader(x, y, speed=0.03*self.alpha))

        self.capture_radius = 0.05

        self.x_np = np.zeros((M, self.N, self.N))
        self.y_np = np.zeros((M, self.N))
        self.z_np = np.zeros(M)

        self.x_relax = np.zeros((M, self.N, self.N))
        self.y_relax = np.zeros((M, self.N))
        self.z_relax = np.zeros(M)
        self.zeta = np.zeros((M,self.N))
        self.lambdaij = np.zeros((M,self.N))
        self.w = np.zeros(self.N)

    def check_capture(self):
        for p in self.pursuers:
            for j, e in enumerate(self.evaders):
                if e.alive and np.linalg.norm(p.pos - e.pos) < self.capture_radius:
                    e.alive = False  # 被抓捕
                    print("Evader captured at:", e.pos)
                    plt.savefig(f"./fig/mid/evader{j}_capture.png", dpi=300)

    def step(self):
        self.t += 0.05
        start = time.time()
        self.D, self.c, self.K = self.get_D()
        end = time.time()
        print('cost matrix computation time:', end-start)

        self.allocate()
        self.ADMM()
        self.greedy_allocate()

        self.get_xy_matches()

        for i in range(self.M):
            theta_P1, theta_E1, theta_E2, j, k = self.get_strategy(i)
            if theta_P1:
                self.pursuers[i].step(1, theta_P1)
        for j in range(self.N):
            thetaE = self.evaders[j].compute_action(self)
            self.evaders[j].step(1, thetaE)
        self.check_capture()
        
        Alive = False
        for e in self.evaders:
            Alive = Alive or e.alive
        return Alive

    def get_D(self):
        array_D = np.zeros((self.M, self.N, self.N), dtype=float)
        array_c = np.zeros((self.M, self.N), dtype=float)
        K = 100
        self.theta_matrix = np.zeros((self.M, self.N, self.N), dtype=float)
        for i, p in enumerate(self.pursuers):
            xP = p.pos
            for j, e1 in enumerate(self.evaders):
                if e1.alive == False:
                    array_c[i,j] = 0
                    array_D[i,j] = 0
                    continue
                xE = e1.pos
                array_c[i,j] = 2*K - get_single_t(xP,xE,self.alpha)
                for k, e2 in enumerate(self.evaders):
                    if e2.alive == False:
                        array_D[i,j,k] = 0
                        continue
                    xE2 = e2.pos
                    theta_star, t_star = maximize_t(self.alpha, xP, xE, xE2)
                    array_D[i,j,k] = 3*K - t_star
                    self.theta_matrix[i,j,k] = theta_star
        return array_D, array_c, K
    
    def get_closest_p(self,posE):
        dis = np.zeros(self.M)
        for i, p in enumerate(self.pursuers):
            posP = p.pos
            dis[i] = np.linalg.norm(posP - posE)
        closest_p = np.argmin(dis)
        return self.pursuers[closest_p].pos

    def get_strategy(self,i):
        j_list = [j for (ii, j) in self.x_matches if ii == i]

        # 找 y[i, k] = 1 的 k
        k_list = [k for (ii, k) in self.y_matches if ii == i]

        # 可能出现不存在的情况，安全处理
        j = j_list[0] if j_list else None
        k = k_list[0] if k_list else None

        theta_P1 = None
        theta_E1 = None
        theta_E2 = None

        xP = self.pursuers[i].pos

        if j is None:
            pass
        elif self.evaders[j].alive == False:
            pass
        elif k is None:
            xE1 = self.evaders[j].pos
            theta_P1 = np.arctan2(xE1[1]-xP[1],xE1[0]-xP[0])
            theta_E1 = theta_P1
        elif self.evaders[k].alive == False:
            xE1 = self.evaders[j].pos
            theta_P1 = np.arctan2(xE1[1]-xP[1],xE1[0]-xP[0])
            theta_E1 = theta_P1
        else:
            xE1 = self.evaders[j].pos
            xE2 = self.evaders[k].pos
            theta = self.theta_matrix[i,j,k]
            dPE1 = np.linalg.norm(xP-xE1)
            mid_target_x = (xE1[0]-self.alpha**2*xP[0])/(1-self.alpha**2)+self.alpha/(1-self.alpha**2)*dPE1*np.cos(theta)
            mid_target_y = (xE1[1]-self.alpha**2*xP[1])/(1-self.alpha**2)+self.alpha/(1-self.alpha**2)*dPE1*np.sin(theta)
            theta_P1 = np.arctan2(mid_target_y-xP[1], mid_target_x-xP[0])
            theta_E1 = np.arctan2(mid_target_y-xE1[1], mid_target_x-xE1[0])
            theta_E2 = np.arctan2(xE2[1]-mid_target_y, xE2[0]-mid_target_x)
        return theta_P1, theta_E1, theta_E2, j, k

    def allocate(self):
        M = self.M
        N = self.N
        start = time.time()
        mdl = gurobipy.Model('A')
        mdl.setParam('OutputFlag', 0)
        x = mdl.addVars(M,N,N, vtype=GRB.BINARY, name="x")
        y = mdl.addVars(M,N, vtype=GRB.BINARY, name="y")
        z = mdl.addVars(M, vtype=GRB.BINARY, name="z")

        for i in range(M):
            z[i].start = self.z_np[i]
            for j in range(N):
                y[i,j].start = self.y_np[i][j]
                for k in range(N):
                    x[i,j,k].start = self.x_np[i][j][k]

        lin_expr1 = gurobipy.quicksum(x[i,j,k]*self.D[i][j][k] for i in range(M) for j in range(N) for k in range(N))
        lin_expr2 = gurobipy.quicksum(y[i,j]*self.c[i][j] for i in range(M) for j in range(N))
        lin_expr3 = gurobipy.quicksum(z[i]*self.K for i in range(M))

        mdl.setObjective(lin_expr1+lin_expr2+lin_expr3, GRB.MAXIMIZE)
        for i in range(M):
            mdl.addConstr((gurobipy.quicksum(x[i,j,k] for j in range(N) for k in range(N))
                            + gurobipy.quicksum(y[i,j] for j in range(N))
                            + z[i])==1)
        for j in range(N):
            mdl.addConstr((gurobipy.quicksum(x[i,j,k] for i in range(M) for k in range(N))
                        + gurobipy.quicksum(x[i,k,j] for i in range(M) for k in range(N))
                        + gurobipy.quicksum(y[i,j] for i in range(M)))
                        <=1)    
        mdl.optimize()
        end = time.time()
        print('assignment time:', end-start)

        for i in range(M):
            self.z_np[i] = z[i].X
            for j in range(N):
                self.y_np[i, j] = y[i, j].X
                for k in range(N):
                    self.x_np[i, j, k] = x[i, j, k].X
        val = self.cal_val(self.x_np,self.y_np,self.z_np)
        print("Optimal value:", val)
        return
    
    def get_xy_matches(self):

        self.x_matches = []
        self.y_matches = []

        M = self.M
        N = self.N

        for i in range(M):
            for j in range(N):
                if self.y_np[i,j] > 0.5:
                    self.x_matches.append((i,j))
                for k in range(N):
                    if self.x_np[i,j,k] > 0.5:
                        self.x_matches.append((i,j))
                        self.y_matches.append((i,k))

        print(self.x_matches, self.y_matches)
        return self.x_matches, self.y_matches
    
    def cal_val(self,x_np,y_np,z_np):
        val = np.sum(self.D*x_np)+np.sum(self.c*y_np)+self.K*np.sum(z_np)
        return val
    
    def ADMM(self,rho = 2, epsilon_abs = 1e-2, epsilon_rel = 1e-3, max_iter = 500):
        P = self.M
        E = self.N
        K = self.K
        D = self.D
        c = self.c

        sigma = rho

        prev_zeta = self.zeta.copy()
        total_time = 0

        for iter in range(max_iter):
            # distributed part
            # x, y
            start = time.time()
            for i in range(P):
                mdl = Model('A')
                mdl.setParam('OutputFlag', 0)
                x = mdl.addVars(E,E,vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="x")
                y = mdl.addVars(E,vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="y")
                z = mdl.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="z")
                S = mdl.addVars(E, vtype=GRB.CONTINUOUS, name="S")

                for j in range(E):
                    y[j].Start = self.y_relax[i, j]
                    for k in range(E):
                        x[j, k].Start = self.x_relax[i, j, k]

                z.Start = self.z_relax[i]
                for j in range(E):
                    S_j_val = (
                        sum(self.x_relax[i, j, k] for k in range(E)) +
                        sum(self.x_relax[i, k, j] for k in range(E)) +
                        self.y_relax[i, j]
                    )
                    S[j].Start = S_j_val

                lin_expr1 = quicksum(D[i,j,k]*x[j,k] for j in range(E) for k in range(E))
                lin_expr2 = quicksum(c[i,j]*y[j] for j in range(E))
                quad_expr = quicksum(rho/2*(S[j]-self.zeta[i,j]+self.lambdaij[i,j]/rho)**2 
                                    for j in range(E))

                mdl.setObjective(-lin_expr1-lin_expr2-K*z+quad_expr, GRB.MINIMIZE)

                mdl.addConstr((quicksum(x[j,k] for j in range(E) for k in range(E))
                            +quicksum(y[j] for j in range(E))
                            +z)==1)
                for j in range(E):
                    mdl.addConstr(quicksum(x[j,k] for k in range(E))
                                + quicksum(x[k,j] for k in range(E))
                                + y[j]-S[j] == 0)
                    
                mdl.optimize()

                self.z_relax[i] = z.X
                for j in range(E):
                    self.y_relax[i, j] = y[j].X
                    for k in range(E):
                        self.x_relax[i, j, k] = x[j, k].X

            end = time.time()
            total_time += (end-start)/float(P)

            start = time.time()

            # consense part
            # zeta
            SUMx_k = np.sum(self.x_relax,2)
            SUMx_j = np.sum(self.x_relax,1)
            SUMj = SUMx_k+SUMx_j+self.y_relax
            tmp = SUMj+self.lambdaij/rho+sigma/rho-self.w/rho
            SUMz_i = np.sum(tmp,0)/(rho+P*sigma)
            zeta = tmp-sigma*SUMz_i

            # lambda w
            alpha = rho
            self.lambdaij = self.lambdaij + alpha*(SUMj-zeta)
            self.w = self.w + alpha*(np.maximum(np.sum(zeta,0),1)-1)

            end = time.time()
            total_time += (end-start)

            r_norm1 = np.linalg.norm(np.maximum(np.sum(zeta,0),1)-1)
            r_norm2 = np.linalg.norm(SUMj-zeta)
            r_norm = np.sqrt(r_norm1**2+r_norm2**2)
            s_norm = rho*np.linalg.norm(prev_zeta - zeta)
            epsilon_s = np.sqrt(P*E)*epsilon_abs + epsilon_rel*np.sqrt(np.linalg.norm(self.lambdaij)**2+np.linalg.norm(self.w)**2)
            epsilon_r = np.sqrt(P*E+E)*epsilon_abs + epsilon_rel*np.maximum(np.linalg.norm(SUMj),np.linalg.norm(zeta))
            # print(s_norm,'-',epsilon_s,r_norm,'-',epsilon_r)

            if s_norm < epsilon_s and r_norm < epsilon_r:
                break
            prev_zeta = zeta.copy()
        # print("############# <ADMM FINAL> ###############")
        self.zeta = zeta
        if iter == max_iter - 1:
            print("reached MAX_ITER")
        print("iter:", iter)
        print("time:", total_time)

        iteration_n = 5
        available_j_lst = list(range(0, E))
        x_np, y_np, z_np = greedy_round(P, E, -D, -c, -K, self.x_relax, self.y_relax, self.z_relax, available_j_lst, beta = 50)
        x_np, y_np, z_np, available_j_lst = repair_conflicts_by_j(x_np, y_np, z_np, -D, -c)
        val = self.cal_val(x_np,y_np,z_np)
        prev_optiv = val
        for iter in range(iteration_n):
            if len(available_j_lst) == 0:
                break
            for i in range(P):
                if z_np[i] == 1:
                    z_np[i] = 0
                    best_choice = single_i_select(i,-D, -c, -K, self.x_relax, self.y_relax, self.z_relax, available_j_lst, beta = 50)
                    if best_choice[0] == 'z':
                        z_np[i] = 1
                    elif best_choice[0] == 'y':
                        y_np[i, best_choice[1]] = 1
                    else:
                        j,k = best_choice[1]
                        x_np[i, j, k] = 1
            x_np, y_np, z_np, available_j_lst = repair_conflicts_by_j(x_np, y_np, z_np, -D, -c)
            val = self.cal_val(x_np,y_np,z_np)
            if np.abs(prev_optiv - val)<1e-2:
                break
            prev_optiv = val
        self.x_np = x_np
        self.y_np = y_np
        self.z_np = z_np
        print("ADMM value:", val)
        return

    def greedy_allocate(self):
        P = self.M
        E = self.N
        K = self.K
        D = self.D
        c = self.c

        available_j_lst = list(range(0, E))
        x_np, y_np, z_np = greedy_round(P, E, -D, -c, -K, self.x_relax, self.y_relax, self.z_relax, available_j_lst, beta = 0)
        x_np, y_np, z_np, available_j_lst = repair_conflicts_by_j(x_np, y_np, z_np, -D, -c)
        val = self.cal_val(x_np,y_np,z_np)
        prev_optiv = val
        while True:
            if len(available_j_lst) == 0:
                break
            for i in range(P):
                if z_np[i] == 1:
                    z_np[i] = 0
                    best_choice = single_i_select(i,-D, -c, -K, self.x_relax, self.y_relax, self.z_relax, available_j_lst, beta = 0)
                    if best_choice[0] == 'z':
                        z_np[i] = 1
                    elif best_choice[0] == 'y':
                        y_np[i, best_choice[1]] = 1
                    else:
                        j,k = best_choice[1]
                        x_np[i, j, k] = 1
            x_np, y_np, z_np, available_j_lst = repair_conflicts_by_j(x_np, y_np, z_np, -D, -c)
            val = self.cal_val(x_np,y_np,z_np)
            if np.abs(prev_optiv - val)<1e-2:
                break
            prev_optiv = val
        self.x_np = x_np
        self.y_np = y_np
        self.z_np = z_np
        print("greedy value:", val)
        return
