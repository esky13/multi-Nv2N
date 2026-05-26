import numpy as np
import matplotlib.pyplot as plt
import gurobipy
from gurobipy import GRB
import time
from gurobipy import Model, GRB, quicksum
from greedy import greedy_round, repair_conflicts_by_j, single_i_select

from catching_patch import maximize_t, get_single_t, get_strategy_from_mid_point, maximize_t_theta
from singular_strategy import get_strategy_wsingular

import copy

from double_integrate_model import simple_solve, double_integrate_model_step

# ================================================================
# 基础 Agent 类
# ================================================================
class Agent:
    def __init__(self, name, x, y, speed=0.05):
        self.pos = np.array([x, y], dtype=float)
        self.speed = speed
        self.history = [self.pos.copy()]
        self.alive = True
        self.name = name

        self.vel = np.array([0, 0], dtype=float)

    def step(self, v, u):
        if not self.alive:
            return
        dx = v * self.speed * np.cos(u)
        dy = v * self.speed * np.sin(u)

        self.pos += np.array([dx, dy])
        self.history.append(self.pos.copy())

    def state_update(self, pos_x, pos_y, vel_x, vel_y):
        self.pos = np.array([pos_x, pos_y], dtype=float).flatten()
        self.vel = np.array([vel_x, vel_y], dtype=float).flatten()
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
    def __init__(self, M=3, N=6):

        np.random.seed(41)

        self.M = M
        self.N = N
        self.extend_M = self.M
        if (self.N-2*self.M)>0:
            self.extend_M += self.N-2*self.M
        self.pursuers = []
        self.evaders = []
        self.alpha = 0.5
        self.mu = 1

        self.t = 0
        self.count = 0
        self.update = False
        self.val = 0

        map_size = float(self.M)/10
        offset = map_size/3
        # 初始化捕者（随机）
        for i in range(M):
            x, y = np.random.uniform(-map_size-offset, map_size-offset), np.random.uniform(-map_size-offset, map_size-offset)
            self.pursuers.append(Pursuer(str(i), x, y, speed=0.03))

        # 初始化逃者（随机）
        for j in range(self.N):
            x, y = np.random.uniform(-map_size+offset, map_size+offset), np.random.uniform(-map_size+offset, map_size+offset)
            self.evaders.append(Evader(str(j), x, y, speed=0.03*self.alpha))
        
        self.pursuers_vis = copy.deepcopy(self.pursuers)
        self.evaders_vis = copy.deepcopy(self.evaders)

        self.capture_radius = 0.05

        self.x_np = np.zeros((M, self.N, self.N))
        self.y_np = np.zeros((M, self.N))
        self.z_np = np.zeros(M)

        self.x_relax = np.zeros((self.extend_M, self.N, self.N))
        self.y_relax = np.zeros((self.extend_M, self.N))
        self.z_relax = np.zeros(self.extend_M)
        self.zeta = np.zeros((self.extend_M,self.N))
        self.lambdaij = np.zeros((self.extend_M,self.N))
        self.w = np.zeros(self.N)

    def check_capture(self):
        self.update = False
        for p in self.pursuers:
            for j in reversed(range(len(self.evaders))):
                e = self.evaders[j]
                if e.alive and np.linalg.norm(p.pos - e.pos) < self.capture_radius:
                    e.alive = False  # 被抓捕
                    self.evaders_vis[int(e.name)].alive = False
                    self.update = True
                    print("Evader ", e.name, " captured at:", e.pos, "T,", self.t)
                    plt.savefig(f"./fig/mid/evader{e.name}_capture.png", dpi=300,bbox_inches='tight')
                    if (self.N-2*self.M)>0:
                        self.extend_M -= 1
                        self.x_relax = self.x_relax[:-1]
                        self.y_relax = self.y_relax[:-1]
                        self.z_relax = self.z_relax[:-1]
                        self.zeta = self.zeta[:-1]
                        self.lambdaij = self.lambdaij[:-1]
                    self.N = self.N-1
                    del self.evaders[j]
                    self.x_np = np.delete(self.x_np, j, axis=1)
                    self.x_np = np.delete(self.x_np, j, axis=2)
                    self.y_np = np.delete(self.y_np, j, axis=1)
                    self.x_relax = np.delete(self.x_relax, j, axis=1)
                    self.x_relax = np.delete(self.x_relax, j, axis=2)
                    self.y_relax = np.delete(self.y_relax, j, axis=1)

                    self.zeta = np.delete(self.zeta, j, axis=1)
                    self.lambdaij = np.delete(self.lambdaij, j, axis=1)
                    self.w = np.delete(self.w, j)

    def allocate_2step_test(self):

        print("### optimal allocate round 1 ###")
        start = time.time()
        self.D, self.c, self.K, self.extend_D, self.extend_c = self.get_D()
        end = time.time()
        cost_maxtrix_time = (end-start)/self.M
        print('cost matrix computation time:', cost_maxtrix_time)

        start = time.time()
        self.allocate()
        end = time.time()
        allocate_time = end-start
        print('optimal allocate computation time:', allocate_time)

        print('total time:', cost_maxtrix_time + allocate_time)
        val = self.cal_val(self.x_np,self.y_np,self.z_np)
        print("score: ", val)

        self.get_xy_matches()
        for i in range(self.M):
            theta_P1 = self.get_strategy(i)
            if theta_P1:
                self.pursuers[i].step(2, theta_P1)
        for j in range(self.N):
            thetaE = self.evaders[j].compute_action(self)
            self.evaders[j].step(2, thetaE)
        self.check_capture()
        print("### optimal allocate round 2 ###")
        start = time.time()
        self.D, self.c, self.K, self.extend_D, self.extend_c = self.get_D()
        end = time.time()
        cost_maxtrix_time = (end-start)/self.M
        print('cost matrix computation time:', cost_maxtrix_time)

        start = time.time()
        self.allocate()
        end = time.time()
        allocate_time = end-start
        print('optimal allocate computation time:', allocate_time)

        print('total time:', cost_maxtrix_time + allocate_time)
        val = self.cal_val(self.x_np,self.y_np,self.z_np)
        print("score: ", val)

        self.get_xy_matches()
        for i in range(self.M):
            theta_P1 = self.get_strategy(i)
            if theta_P1:
                self.pursuers[i].step(2, theta_P1)
        for j in range(self.N):
            thetaE = self.evaders[j].compute_action(self)
            self.evaders[j].step(2, thetaE)
        self.check_capture()
        print("### optimal allocate round 3 ###")
        start = time.time()
        self.D, self.c, self.K, self.extend_D, self.extend_c = self.get_D()
        end = time.time()
        cost_maxtrix_time = (end-start)/self.M
        print('cost matrix computation time:', cost_maxtrix_time)

        start = time.time()
        self.allocate()
        end = time.time()
        allocate_time = end-start
        print('optimal allocate computation time:', allocate_time)

        print('total time:', cost_maxtrix_time + allocate_time)
        val = self.cal_val(self.x_np,self.y_np,self.z_np)
        print("score: ", val)

    def ADMM_2step_test(self):

        print("### ADMM round 1 ###")
        start = time.time()
        self.D, self.c, self.K, self.extend_D, self.extend_c = self.get_D()
        end = time.time()
        cost_maxtrix_time = (end-start)/self.M
        print('cost matrix computation time:', cost_maxtrix_time)

        ADMM_time = self.ADMM()
        print('ADMM computation time:', ADMM_time)

        print('total time:', cost_maxtrix_time + ADMM_time)
        val = self.cal_val(self.x_np,self.y_np,self.z_np)
        print("score: ", val)

        self.get_xy_matches()
        for i in range(self.M):
            theta_P1 = self.get_strategy(i)
            if theta_P1:
                self.pursuers[i].step(2, theta_P1)
        for j in range(self.N):
            thetaE = self.evaders[j].compute_action(self)
            self.evaders[j].step(2, thetaE)
        self.check_capture()
        print("### ADMM round 2 ###")
        start = time.time()
        self.D, self.c, self.K, self.extend_D, self.extend_c = self.get_D()
        end = time.time()
        cost_maxtrix_time = (end-start)/self.M
        print('cost matrix computation time:', cost_maxtrix_time)

        ADMM_time = self.ADMM()
        print('ADMM computation time:', ADMM_time)

        print('total time:', cost_maxtrix_time + ADMM_time)
        val = self.cal_val(self.x_np,self.y_np,self.z_np)
        print("score: ", val)

        self.get_xy_matches()
        for i in range(self.M):
            theta_P1 = self.get_strategy(i)
            if theta_P1:
                self.pursuers[i].step(2, theta_P1)
        for j in range(self.N):
            thetaE = self.evaders[j].compute_action(self)
            self.evaders[j].step(2, thetaE)
        self.check_capture()
        print("### ADMM round 3 ###")
        start = time.time()
        self.D, self.c, self.K, self.extend_D, self.extend_c = self.get_D()
        end = time.time()
        cost_maxtrix_time = (end-start)/self.M
        print('cost matrix computation time:', cost_maxtrix_time)

        ADMM_time = self.ADMM()
        print('ADMM computation time:', ADMM_time)

        print('total time:', cost_maxtrix_time + ADMM_time)
        val = self.cal_val(self.x_np,self.y_np,self.z_np)
        print("score: ", val)

    def greedy_2step_test(self):

        print("### greedy round 1 ###")
        start = time.time()
        self.D, self.c, self.K, self.extend_D, self.extend_c = self.get_D()
        end = time.time()
        cost_maxtrix_time = (end-start)/self.M
        print('cost matrix computation time:', cost_maxtrix_time)

        start = time.time()
        self.greedy_allocate()
        end = time.time()
        greedy_time = end-start
        print('greedy computation time:', greedy_time)

        print('total time:', cost_maxtrix_time + greedy_time)
        val = self.cal_val(self.x_np,self.y_np,self.z_np)
        print("score: ", val)

        self.get_xy_matches()
        for i in range(self.M):
            theta_P1 = self.get_strategy(i)
            if theta_P1:
                self.pursuers[i].step(2, theta_P1)
        for j in range(self.N):
            thetaE = self.evaders[j].compute_action(self)
            self.evaders[j].step(2, thetaE)
        self.check_capture()
        print("### greedy round 2 ###")
        start = time.time()
        self.D, self.c, self.K, self.extend_D, self.extend_c = self.get_D()
        end = time.time()
        cost_maxtrix_time = (end-start)/self.M
        print('cost matrix computation time:', cost_maxtrix_time)

        start = time.time()
        self.greedy_allocate()
        end = time.time()
        greedy_time = end-start
        print('greedy computation time:', greedy_time)

        print('total time:', cost_maxtrix_time + greedy_time)
        val = self.cal_val(self.x_np,self.y_np,self.z_np)
        print("score: ", val)

        self.get_xy_matches()
        for i in range(self.M):
            theta_P1 = self.get_strategy(i)
            if theta_P1:
                self.pursuers[i].step(2, theta_P1)
        for j in range(self.N):
            thetaE = self.evaders[j].compute_action(self)
            self.evaders[j].step(2, thetaE)
        self.check_capture()
        print("### greedy round 3 ###")
        start = time.time()
        self.D, self.c, self.K, self.extend_D, self.extend_c = self.get_D()
        end = time.time()
        cost_maxtrix_time = (end-start)/self.M
        print('cost matrix computation time:', cost_maxtrix_time)

        start = time.time()
        self.greedy_allocate()
        end = time.time()
        greedy_time = end-start
        print('greedy computation time:', greedy_time)

        print('total time:', cost_maxtrix_time + greedy_time)
        val = self.cal_val(self.x_np,self.y_np,self.z_np)
        print("score: ", val)
    
    def step(self):
        self.t += 0.025
        self.count += 1
        start = time.time()
        self.D, self.c, self.K, self.extend_D, self.extend_c = self.get_D()
        end = time.time()
        # print('cost matrix computation time:', end-start)

        prev_val = self.val
        prev_x = self.x_np
        prev_y = self.y_np
        prev_z = self.z_np

        # self.greedy_allocate()
        # self.allocate()
        self.ADMM()

        self.val = self.cal_val(self.x_np,self.y_np,self.z_np)
        if np.abs(self.val-prev_val)<20 and not self.update:
            self.x_np = prev_x
            self.y_np = prev_y
            self.z_np = prev_z

        self.get_xy_matches()

        # simple motion step
        for i in range(self.M):
            theta_P1 = self.get_strategy(i)
            if theta_P1:
                self.pursuers[i].step(0.5, theta_P1)
                self.pursuers_vis[i].step(0.5, theta_P1)
        for j in range(self.N):
            thetaE = self.evaders[j].compute_action(self)
            self.evaders[j].step(0.5, thetaE)
            self.evaders_vis[int(self.evaders[j].name)].step(0.5, thetaE)
        ##
        
        # #double integrator step
        # dt = 0.03
        # for i in range(self.M):
        #     thetaP = np.nan
        #     for j in range(self.N):
        #         if self.y_np[i,j] > 0.5:
        #             pursuer_target = j
        #             thetaP, _, _ = simple_solve(self.pursuers[i].pos,self.pursuers[i].vel,
        #                                     self.evaders[pursuer_target].pos,self.evaders[pursuer_target].vel,
        #                                     self.mu,self.alpha)
        #         for k in range(self.N):
        #             if self.x_np[i,j,k] > 0.5:
        #                 pursuer_target = j
        #                 thetaP = maximize_t_theta(self.alpha, self.pursuers[i].pos+self.pursuers[i].vel/self.mu,
        #                                         self.evaders[j].pos+self.evaders[j].vel/self.mu, self.evaders[k].pos)
        #     if not np.isnan(thetaP):
        #         newx, newy, newvx, newvy = double_integrate_model_step(self.pursuers[i].pos,self.pursuers[i].vel,
        #                                                                     1,thetaP,dt,self.mu)
        #         self.pursuers[i].state_update(newx, newy, newvx, newvy)
        #         self.pursuers_vis[i].state_update(newx, newy, newvx, newvy)
            
        # for j in range(self.N):
        #     p_idx = self.get_closest_p_idx(self.evaders[j].pos)
        #     _, thetaE, _ = simple_solve(self.pursuers[p_idx].pos,self.pursuers[p_idx].vel,
        #                                 self.evaders[j].pos,self.evaders[j].vel,
        #                                 self.mu,self.alpha)
        #     newx, newy, newvx, newvy = double_integrate_model_step(self.evaders[j].pos,self.evaders[j].vel,
        #                                                            self.alpha,thetaE,dt,self.mu)
        #     self.evaders[j].state_update(newx, newy, newvx, newvy)
        #     self.evaders_vis[int(self.evaders[j].name)].state_update(newx, newy, newvx, newvy)
        ##


        self.check_capture()
        
        Alive = False
        for e in self.evaders:
            Alive = Alive or e.alive
        return Alive

    def get_D(self):
        array_D = np.zeros((self.M, self.N, self.N), dtype=float)
        array_extend_D = np.zeros((self.extend_M, self.N, self.N), dtype=float)
        array_c = np.zeros((self.M, self.N), dtype=float)
        array_extend_c = np.zeros((self.extend_M, self.N), dtype=float)
        K = 100
        self.theta_matrix = np.zeros((self.M, self.N, self.N), dtype=float)
        for i, p in enumerate(self.pursuers):
            xP = p.pos
            for j in range(self.N):
                e1 = self.evaders[j]
                if e1.alive == False:
                    array_c[i,j] = 0
                    array_D[i,j] = 0
                    array_extend_c[i,j] = 0
                    array_extend_D[i,j] = 0
                    continue
                xE = e1.pos
                array_c[i,j] = 2*K - get_single_t(xP,xE,self.alpha)
                array_extend_c[i,j] = 2*K - get_single_t(xP,xE,self.alpha)
                for k in range(self.N):
                    if k == j:
                        continue
                    e2 = self.evaders[k]
                    if e2.alive == False:
                        array_D[i,j,k] = 0
                        array_extend_D[i,j,k] = 0
                        continue
                    xE2 = e2.pos
                    dEP = np.linalg.norm(xE - xP)
                    dEP2 = np.linalg.norm(xE2 - xP)
                    if dEP2 < dEP:
                        continue
                    theta_star, t_star = maximize_t(self.alpha, xP, xE, xE2)
                    array_D[i,j,k] = 3*K - t_star
                    array_extend_D[i,j,k] = 3*K - t_star
                    self.theta_matrix[i,j,k] = theta_star
        for i in range(self.M,self.extend_M):
            for j, e1 in enumerate(self.evaders):
                if e1.alive == False:
                    array_extend_c[i,j] = 0
                    continue
                array_extend_c[i,j] = K
        # np.savez("data.npz",
        #  D=array_D,
        #  c=array_c)
        return array_D, array_c, K, array_extend_D, array_extend_c
    
    def get_closest_p(self,posE):
        dis = np.zeros(self.M)
        for i, p in enumerate(self.pursuers):
            posP = p.pos
            dis[i] = np.linalg.norm(posP - posE)
        closest_p = np.argmin(dis)
        return self.pursuers[closest_p].pos

    def get_closest_p_idx(self,posE):
        dis = np.zeros(self.M)
        for i, p in enumerate(self.pursuers):
            posP = p.pos
            dis[i] = np.linalg.norm(posP - posE)
        closest_p = np.argmin(dis)
        return closest_p

    def get_strategy(self,i):
        j_list = [j for (ii, j) in self.x_matches if ii == i]

        # 找 y[i, k] = 1 的 k
        k_list = [k for (ii, k) in self.y_matches if ii == i]

        # 可能出现不存在的情况，安全处理
        j = j_list[0] if j_list else None
        k = k_list[0] if k_list else None

        theta_P1 = None

        xP = self.pursuers[i].pos

        if j is None:
            pass
        elif self.evaders[j].alive == False:
            pass
        elif k is None:
            xE1 = self.evaders[j].pos
            theta_P1 = np.arctan2(xE1[1]-xP[1],xE1[0]-xP[0])
        elif self.evaders[k].alive == False:
            xE1 = self.evaders[j].pos
            theta_P1 = np.arctan2(xE1[1]-xP[1],xE1[0]-xP[0])
        else:
            xE1 = self.evaders[j].pos
            xE2 = self.evaders[k].pos
            theta = self.theta_matrix[i,j,k]
            theta_P1 = get_strategy_wsingular(xP,xE1,xE2,self.alpha,theta)
            # theta_P1, theta_E1, theta_E2 = get_strategy_from_mid_point(self.alpha, xP, xE1, xE2, theta)
        return theta_P1

    def allocate(self):
        extend_M = self.extend_M  # 抓捕者数量
        N = self.N
        start = time.time()
        mdl = gurobipy.Model('A')
        mdl.setParam('OutputFlag', 0)
        x = mdl.addVars(extend_M,N,N, vtype=GRB.BINARY, name="x")
        y = mdl.addVars(extend_M,N, vtype=GRB.BINARY, name="y")
        z = mdl.addVars(extend_M, vtype=GRB.BINARY, name="z")

        for i in range(self.M):
            z[i].start = self.z_np[i]
            for j in range(N):
                y[i,j].start = self.y_np[i][j]
                for k in range(N):
                    x[i,j,k].start = self.x_np[i][j][k]

        lin_expr1 = gurobipy.quicksum(x[i,j,k]*self.extend_D[i][j][k] for i in range(extend_M) for j in range(N) for k in range(N))
        lin_expr2 = gurobipy.quicksum(y[i,j]*self.extend_c[i][j] for i in range(extend_M) for j in range(N))
        lin_expr3 = gurobipy.quicksum(z[i]*self.K for i in range(extend_M))

        mdl.setObjective(lin_expr1+lin_expr2+lin_expr3, GRB.MAXIMIZE)
        for i in range(extend_M):
            mdl.addConstr((gurobipy.quicksum(x[i,j,k] for j in range(N) for k in range(N))
                            + gurobipy.quicksum(y[i,j] for j in range(N))
                            + z[i])==1)
        for j in range(N):
            if self.evaders[j].alive:
                mdl.addConstr((gurobipy.quicksum(x[i,j,k] for i in range(extend_M) for k in range(N))
                            + gurobipy.quicksum(x[i,k,j] for i in range(extend_M) for k in range(N))
                            + gurobipy.quicksum(y[i,j] for i in range(extend_M)))
                            ==1)    
        mdl.optimize()
        end = time.time()
        # print('optimal assignment time:', end-start)

        for i in range(self.M):
            self.z_np[i] = z[i].X
            for j in range(N):
                self.y_np[i, j] = y[i, j].X
                for k in range(N):
                    self.x_np[i, j, k] = x[i, j, k].X
        return
    
    def get_xy_matches(self):

        self.x_matches = []
        self.y_matches = []

        self.x_matches_vis = []
        self.y_matches_vis = []

        M = self.M
        N = self.N

        for i in range(M):
            for j in range(N):
                if self.y_np[i,j] > 0.5:
                    self.x_matches.append((i,j))
                    self.x_matches_vis.append((i,int(self.evaders[j].name)))
                for k in range(N):
                    if self.x_np[i,j,k] > 0.5:
                        self.x_matches.append((i,j))
                        self.y_matches.append((i,k))

                        self.x_matches_vis.append((i,int(self.evaders[j].name)))
                        self.y_matches_vis.append((i,int(self.evaders[k].name)))

        # print(self.x_matches, self.y_matches)
        return self.x_matches, self.y_matches
    
    def cal_val(self,x_np,y_np,z_np):
        val = np.sum(self.D*x_np)+np.sum(self.c*y_np)+self.K*np.sum(z_np)
        return val
    
    def ADMM(self,rho = 150, epsilon_abs = 1e-4, epsilon_rel = 1e-3, max_iter = 30):
        P = self.extend_M
        E = self.N
        K = self.K
        D = self.extend_D
        c = self.extend_c

        sigma = P*rho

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
                                    for j in range(E) if self.evaders[j].alive)

                mdl.setObjective(-lin_expr1-lin_expr2-K*z+quad_expr, GRB.MINIMIZE)

                mdl.addConstr((quicksum(x[j,k] for j in range(E) for k in range(E))
                            +quicksum(y[j] for j in range(E))
                            +z)==1)
                for j in range(E):
                    if self.evaders[j].alive:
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
            total_time += (end-start)/float(self.M)

            start = time.time()

            # consense part
            # zeta
            alive_indices = [j for j, ev in enumerate(self.evaders) if ev.alive]
            SUMx_k = np.sum(self.x_relax[:, :, alive_indices], axis=2)
            SUMx_j = np.sum(self.x_relax[:, alive_indices, :], axis=1)
            SUMj = SUMx_k+SUMx_j+self.y_relax
            tmp = SUMj+self.lambdaij/rho+sigma/rho-self.w/rho
            SUMz_i = np.sum(tmp,0)/(rho+P*sigma)
            zeta = tmp-sigma*SUMz_i

            # lambda w
            alpha = rho
            self.lambdaij = self.lambdaij + alpha*(SUMj-zeta)
            self.w = self.w + alpha*(np.sum(zeta,0)-1)

            r_norm1 = np.linalg.norm(np.sum(zeta,0)-1)
            r_norm2 = np.linalg.norm(SUMj-zeta)
            r_norm = np.sqrt(r_norm1**2+r_norm2**2)
            s_norm = rho*np.linalg.norm(prev_zeta - zeta)
            epsilon_s = np.sqrt(P*E)*epsilon_abs + epsilon_rel*np.sqrt(np.linalg.norm(self.lambdaij)**2+np.linalg.norm(self.w)**2)
            epsilon_r = np.sqrt(P*E+E)*epsilon_abs + epsilon_rel*np.maximum(np.linalg.norm(SUMj),np.linalg.norm(zeta))
            
            end = time.time()
            total_time += (end-start)

            if s_norm < epsilon_s and r_norm < epsilon_r:
                break
            prev_zeta = zeta.copy()
        # print("############# <ADMM FINAL> ###############")
        self.zeta = zeta
        if iter == max_iter - 1:
            print("reached MAX_ITER")
        # print("ADMM iter:", iter)

        start = time.time()
        iteration_n = 5
        available_j_lst = list(range(0, E))
        x_np, y_np, z_np = greedy_round(P, E, -D, -c, -K, self.x_relax, self.y_relax, self.z_relax, available_j_lst, beta = 0)
        x_np, y_np, z_np, available_j_lst = repair_conflicts_by_j(x_np, y_np, z_np, -D, -c)
        val = self.cal_val(x_np[0:self.M,:,:],y_np[0:self.M,:],z_np[0:self.M])
        prev_optiv = val
        while True:
            if len(available_j_lst) == 0:
                break
            if np.all(z_np == 0):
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
            val = self.cal_val(x_np[0:self.M,:,:],y_np[0:self.M,:],z_np[0:self.M])
            # if np.abs(prev_optiv - val)<1e-2:
            #     break
            prev_optiv = val
        self.x_np = x_np[0:self.M,:,:]
        self.y_np = y_np[0:self.M,:]
        self.z_np = z_np[0:self.M]
        end = time.time()
        total_time += (end-start)

        return total_time

    def greedy_allocate(self):
        P = self.M
        E = self.N
        K = self.K
        D = self.D
        c = self.c

        available_j_lst = list(range(0, E))
        x_np, y_np, z_np = greedy_round(P, E, -D, -c, -K, np.zeros_like(self.x_relax), np.zeros_like(self.y_relax), np.zeros_like(self.z_relax), available_j_lst, beta = 1)
        x_np, y_np, z_np, available_j_lst = repair_conflicts_by_j(x_np, y_np, z_np, -D, -c)
        val = self.cal_val(x_np,y_np,z_np)
        prev_optiv = val
        while True:
            if len(available_j_lst) == 0:
                break
            for i in range(P):
                if z_np[i] == 1:
                    z_np[i] = 0
                    best_choice = single_i_select(i,-D, -c, -K, np.zeros_like(self.x_relax), np.zeros_like(self.y_relax), np.zeros_like(self.z_relax), available_j_lst, beta = 1)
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

        return
