import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from Nv2NEnvironment import Environment

# ================================================================
# 实时可视化
# ================================================================
class Visualizer:
    def __init__(self, env):
        self.env = env
        self.fig, self.ax = plt.subplots()
        self.ax.set_xlim(-1, 1.5)
        self.ax.set_ylim(-1, 1)
        self.ax.set_aspect('equal')

        self.ani = None

        # 动态元素
        self.p_scatter = self.ax.scatter([], [], c='blue', s=50, label='Pursuer')
        self.e_scatter = self.ax.scatter([], [], c='red', s=60, marker='^', label='Evader')
        self.e_captured_scatter = self.ax.scatter([], [], s=60, marker='^', facecolor='none', edgecolors='red', label='Captured Evader')
        self.crosses = []  # 被捕逃者 X 标记

        # 轨迹
        self.traj_lines_p = [self.ax.plot([], [], 'b-', linewidth=1)[0] for _ in env.pursuers_vis]
        self.traj_lines_e = [self.ax.plot([], [], 'r-', linewidth=1)[0] for _ in env.evaders_vis]

        # 匹配连线
        self.red_lines = []   # x[i,j] 红色实线
        self.blue_lines = []  # y[i,k] 蓝色虚线

        self.ax.legend()

        # 默认匹配为空
        self.x_matches = []
        self.y_matches = []

        self.frames = []

        self.initial = False

    def set_matches(self, x_matches, y_matches):
        """
        在更新函数中使用的匹配组合
        x_matches: list of (p_idx, e_idx) 红色连线
        y_matches: list of (p_idx, e_idx) 蓝色连线
        """
        self.x_matches = x_matches
        self.y_matches = y_matches

    def update(self, frame):
        env = self.env
        alive = env.step()  # 环境更新一步

        if not alive:
            self.ani.event_source.stop()
            return

        # 捕者和逃者的位置
        P = np.array([p.pos for p in env.pursuers_vis])
        E = np.array([e.pos for e in env.evaders_vis if e.alive])
        E_captured = np.array([e.pos for e in env.evaders_vis if not e.alive])

        self.p_scatter.set_offsets(P)
        self.e_scatter.set_offsets(E)
        if len(E_captured) != 0:
            self.e_captured_scatter.set_offsets(E_captured)

        # 更新轨迹
        for i, p in enumerate(env.pursuers_vis):
            H = np.array(p.history)
            self.traj_lines_p[i].set_data(H[:, 0], H[:, 1])

        for i, e in enumerate(env.evaders_vis):
            H = np.array(e.history)
            self.traj_lines_e[i].set_data(H[:, 0], H[:, 1])

        # # 更新被捕逃者的叉叉
        # for c in self.crosses:
        #     c.remove()
        # self.crosses = []

        # for e in env.evaders_vis:
        #     if not e.alive:
        #         x, y = e.pos
        #         c = self.ax.text(x, y, "X", color="black", fontsize=16,
        #                          ha='center', va='center', fontweight='bold')
        #         self.crosses.append(c)

        # 更新红色/蓝色连线
        for line in self.red_lines + self.blue_lines:
            line.remove()
        self.red_lines = []
        self.blue_lines = []

        self.set_matches(env.x_matches_vis, env.y_matches_vis)

        # 实线
        for i, j in self.x_matches:
            if j >= len(env.evaders_vis):
                continue
            p = env.pursuers_vis[i].pos
            e = env.evaders_vis[j].pos
            line, = self.ax.plot([p[0], e[0]], [p[1], e[1]], c='green', linestyle='-', linewidth=2)
            self.red_lines.append(line)

        # 虚线
        for i in range(env.M):
            x_evs = [j for p, j in self.x_matches if p == i]
            y_evs = [k for p, k in self.y_matches if p == i]

            # 假设每个抓捕者 i 对应一个 x 和一个 y
            if x_evs and y_evs:
                j = x_evs[0]
                k = y_evs[0]
                if j >= len(env.evaders_vis):
                    continue
                if k >= len(env.evaders_vis):
                    continue
                e1 = env.evaders_vis[j].pos
                e2 = env.evaders_vis[k].pos
                line, = self.ax.plot([e1[0], e2[0]], [e1[1], e2[1]], c='green', linestyle='--', linewidth=2)
                self.blue_lines.append(line)
        if self.initial == False:
            self.initial = True
            plt.savefig("./fig/mid/t=0.png",dpi=300,bbox_inches='tight')
        
        self.fig.canvas.draw()
        buf = self.fig.canvas.buffer_rgba()
        w, h = self.fig.canvas.get_width_height()

        frame_image = np.asarray(buf, dtype=np.uint8).reshape(h, w, 4)[:, :, :3].copy()
        self.frames.append(frame_image)
        
        return []


def run_simulation(M=3, N=6):
    env = Environment(M=M, N=N)
    vis = Visualizer(env)
    ani = FuncAnimation(vis.fig, vis.update, interval=50)
    vis.ani = ani
    plt.show()
    
    import imageio.v2 as imageio
    imageio.mimsave("./fig/mid/capture_simulation_simple.gif", vis.frames, fps=15, loop=0)

    # writer = FFMpegWriter(fps=20)


if __name__ == "__main__":
    run_simulation(M=3, N=7)
