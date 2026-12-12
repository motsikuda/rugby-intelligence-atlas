import numpy as np

class RugbyPitchControlEngine:
    def __init__(self, length: float = 100.0, width: float = 70.0, grid_res: float = 2.0):
        self.xs = np.arange(0, length + grid_res, grid_res)
        self.ys = np.arange(0, width + grid_res, grid_res)
        self.grid_x, self.grid_y = np.meshgrid(self.xs, self.ys)

    def simulate_15v15_with_ghosting(self, defense_style: str = "blitz", ruck_x: float = 42.0, ruck_y: float = 35.0):
        # Full 15-player Attacking Shape (1-3-3-1 pods + backline + back-three)
        att_coords = np.array([
            [ruck_x - 0.5, ruck_y],        # 2 Hooker (acting ruck guard)
            [ruck_x - 1.5, ruck_y + 1.0],  # 9 Scrum-half
            [ruck_x - 6.0, ruck_y + 8.0],  # 10 Fly-half
            [ruck_x - 3.0, ruck_y + 4.0],  # 1 Loosehead (Pod 1)
            [ruck_x - 3.5, ruck_y + 6.5],  # 4 Lock (Pod 1)
            [ruck_x - 4.0, ruck_y + 2.5],  # 3 Tighthead (Pod 1)
            [ruck_x - 5.0, ruck_y + 13.0], # 5 Lock (Pod 2)
            [ruck_x - 5.5, ruck_y + 16.0], # 8 No. 8 (Pod 2)
            [ruck_x - 6.0, ruck_y + 19.0], # 6 Blindside (Pod 2)
            [ruck_x - 2.0, ruck_y - 6.0],  # 7 Openside (Blindside link)
            [ruck_x - 8.5, ruck_y + 15.0], # 12 Inside Center
            [ruck_x - 10.5, ruck_y + 22.0],# 13 Outside Center
            [ruck_x - 12.0, ruck_y + 30.0],# 14 Right Wing
            [ruck_x - 7.0, ruck_y - 16.0], # 11 Left Wing
            [ruck_x - 18.0, ruck_y + 6.0], # 15 Fullback
        ])

        # Full 15-player Defensive Line + Backfield Pendulum
        if defense_style == "blitz":
            dl = ruck_x + 1.2
            def_coords = np.array([
                [dl, ruck_y - 18.0], [dl, ruck_y - 11.0], [dl, ruck_y - 4.0],
                [dl + 0.5, ruck_y + 1.5], [dl + 1.0, ruck_y + 5.5], [dl + 1.8, ruck_y + 9.5],
                [dl + 3.2, ruck_y + 14.5], # Shooting 13 creates dog-leg gap!
                [dl + 0.8, ruck_y + 21.0], [dl + 0.5, ruck_y + 26.0], [dl + 0.2, ruck_y + 31.0],
                [ruck_x + 14.0, ruck_y + 5.0],  # Sweeper 7/8
                [ruck_x + 24.0, ruck_y - 14.0], # Blindside Wing 11
                [ruck_x + 20.0, ruck_y + 26.0], # Openside Wing 14 pushed high
                [ruck_x + 32.0, ruck_y + 2.0],  # Fullback 15 shifted left (exposes right 50:22)
                [ruck_x + 28.0, ruck_y + 12.0], # Covering 10
            ])
        else:
            dl = ruck_x + 2.5
            def_coords = np.array([
                [dl, ruck_y - 18.0], [dl, ruck_y - 11.0], [dl, ruck_y - 4.0],
                [dl, ruck_y + 2.0], [dl, ruck_y + 7.0], [dl, ruck_y + 12.0],
                [dl, ruck_y + 17.0], [dl, ruck_y + 22.0], [dl, ruck_y + 27.0], [dl + 1.0, ruck_y + 32.0],
                [ruck_x + 16.0, ruck_y + 8.0], [ruck_x + 25.0, ruck_y - 12.0],
                [ruck_x + 25.0, ruck_y + 24.0], [ruck_x + 33.0, ruck_y + 6.0], [ruck_x + 29.0, ruck_y + 14.0]
            ])

        att_inf = np.zeros_like(self.grid_x)
        for ax, ay in att_coords:
            dx = self.grid_x - ax
            dy = self.grid_y - ay
            fwd_pen = np.where(dx > 2.0, 0.30, 1.0)
            att_inf += fwd_pen * np.exp(-(dx**2 + dy**2) / (2 * 6.2**2))

        def_inf = np.zeros_like(self.grid_x)
        for dx_p, dy_p in def_coords:
            def_inf += np.exp(-((self.grid_x - dx_p)**2 + (self.grid_y - dy_p)**2) / (2 * 6.5**2))

        pc = att_inf / (att_inf + def_inf + 1e-6)

        # AI Defensive Ghosting: Find peak attacking gap ahead of ruck & snap nearest defender to ghost spot
        ahead_mask = (self.grid_x >= ruck_x) & (self.grid_x <= ruck_x + 15.0)
        masked_pc = np.where(ahead_mask, pc, -1.0)
        max_idx = np.unravel_index(np.argmax(masked_pc), masked_pc.shape)
        gap_x, gap_y = float(self.grid_x[max_idx]), float(self.grid_y[max_idx])

        dists = np.linalg.norm(def_coords - np.array([gap_x, gap_y]), axis=1)
        culprit_idx = int(np.argmin(dists))
        culprit_xy = def_coords[culprit_idx].copy()
        ghost_xy = np.array([ruck_x + 1.5, gap_y])  # Optimal flat-line closing position

        z_5022 = (self.grid_x >= 78.0) & ((self.grid_y <= 12.0) | (self.grid_y >= 58.0))
        open_5022 = float(np.mean(1.0 - def_inf[z_5022]))

        return {
            "grid_x": self.grid_x, "grid_y": self.grid_y, "pitch_control": pc,
            "att_coords": att_coords, "def_coords": def_coords,
            "culprit_xy": culprit_xy, "ghost_xy": ghost_xy,
            "open_5022_score": round(open_5022, 3)
        }
