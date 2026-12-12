import numpy as np

class RugbyPitchControlEngine:
    def __init__(self, length: float = 100.0, width: float = 70.0, grid_res: float = 2.0):
        self.xs = np.arange(0, length + grid_res, grid_res)
        self.ys = np.arange(0, width + grid_res, grid_res)
        self.grid_x, self.grid_y = np.meshgrid(self.xs, self.ys)

    def simulate_phase_scenario(self, defense_style: str = "blitz", ruck_x: float = 42.0, ruck_y: float = 35.0):
        att_coords = np.array([
            [ruck_x - 1.5, ruck_y],
            [ruck_x - 6.0, ruck_y + 8.0],
            [ruck_x - 3.0, ruck_y + 4.0],
            [ruck_x - 3.5, ruck_y + 6.0],
            [ruck_x - 4.0, ruck_y + 2.0],
            [ruck_x - 8.5, ruck_y + 15.0],
            [ruck_x - 10.5, ruck_y + 22.0],
            [ruck_x - 12.0, ruck_y + 30.0],
            [ruck_x - 7.0, ruck_y - 14.0],
            [ruck_x - 18.0, ruck_y + 5.0],
        ])

        if defense_style == "blitz":
            dl = ruck_x + 1.2
            def_coords = np.array([
                [dl, ruck_y - 12.0], [dl, ruck_y - 4.0], [dl + 0.5, ruck_y + 2.0],
                [dl + 1.5, ruck_y + 7.0], [dl + 2.5, ruck_y + 13.0], [dl + 1.0, ruck_y + 20.0],
                [dl + 0.5, ruck_y + 27.0], [ruck_x + 28.0, ruck_y - 8.0], [ruck_x + 34.0, ruck_y + 10.0],
            ])
        else:
            dl = ruck_x + 2.5
            def_coords = np.array([
                [dl, ruck_y - 14.0], [dl, ruck_y - 5.0], [dl, ruck_y + 3.0],
                [dl, ruck_y + 10.0], [dl, ruck_y + 17.0], [dl, ruck_y + 24.0],
                [dl + 2.0, ruck_y + 31.0], [ruck_x + 22.0, ruck_y + 18.0], [ruck_x + 30.0, ruck_y - 2.0],
            ])

        att_inf = np.zeros_like(self.grid_x)
        for ax, ay in att_coords:
            dx = self.grid_x - ax
            dy = self.grid_y - ay
            fwd_pen = np.where(dx > 2.0, 0.35, 1.0)
            att_inf += fwd_pen * np.exp(-(dx**2 + dy**2) / (2 * 6.5**2))

        def_inf = np.zeros_like(self.grid_x)
        for dx_p, dy_p in def_coords:
            def_inf += np.exp(-((self.grid_x - dx_p)**2 + (self.grid_y - dy_p)**2) / (2 * 6.8**2))

        pc = att_inf / (att_inf + def_inf + 1e-6)
        z_5022 = (self.grid_x >= 78.0) & ((self.grid_y <= 12.0) | (self.grid_y >= 58.0))
        open_5022 = float(np.mean(1.0 - def_inf[z_5022]))

        return {
            "grid_x": self.grid_x, "grid_y": self.grid_y, "pitch_control": pc,
            "att_coords": att_coords, "def_coords": def_coords,
            "open_5022_score": round(open_5022, 3)
        }
