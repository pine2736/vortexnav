"""Unsteady wakes on an adaptive mesh, sampled on the GPU at many points at once.

    wake = Wake(frames, frame_rate=200, period=4.457).to("cuda")
    u, v = wake.velocity(x, y, t)           # float64 tensors of the same length

`frames` lists the patches of every frame, finest first and the full-domain patch last, each as
(u, v, xmin, xmax, ymin, ymax) with the cell-centred values u[iy, ix], v[iy, ix] and the outermost cell centres.
"""

import numpy as np

CELL, SLOTS = 0.25, 6           # size of a grid cell and number of candidate patches it can hold


class Wake:
    def __init__(self, frames, frame_rate, period):
        self.frame_rate, self.period = float(frame_rate), float(period)
        self.n_frames, self.n_patch = len(frames), max(len(patches) for patches in frames)
        self.box = np.zeros((self.n_frames, self.n_patch, 8))      # an unused patch keeps an empty box
        self.shape = np.zeros((self.n_frames, self.n_patch, 2), np.int32)
        self.offset = np.zeros((self.n_frames, self.n_patch), np.int64)
        us, vs, total = [], [], 0
        for n, patches in enumerate(frames):
            for p, (u, v, xmin, xmax, ymin, ymax) in enumerate(patches):
                ny, nx = u.shape
                dx, dy = (xmax - xmin) / (nx - 1), (ymax - ymin) / (ny - 1)
                self.box[n, p] = (xmin - dx / 2, xmax + dx / 2, ymin - dy / 2, ymax + dy / 2, xmin, ymin, xmax, ymax)
                self.shape[n, p], self.offset[n, p] = (ny, nx), total
                us.append(np.ravel(u))
                vs.append(np.ravel(v))
                total += u.size
        self.U, self.V = (np.concatenate(a).astype(np.float32) for a in (us, vs))
        self.origin, self.grid = self._candidate_grid(self.box[0, len(frames[0]) - 1, :4])

    def _candidate_grid(self, domain):
        """Candidate patches of every cell of a coarse grid, finest first.

        -1 ends a list; -2 marks a cell with more than SLOTS candidates, where the kernel searches all patches."""
        x0, x1, y0, y1 = domain
        nx, ny = int(np.ceil((x1 - x0) / CELL)), int(np.ceil((y1 - y0) / CELL))
        left, low = x0 + CELL * np.arange(nx) - 1e-6, y0 + CELL * np.arange(ny) - 1e-6
        right, high = left + CELL + 2e-6, low + CELL + 2e-6
        grid = np.full((self.n_frames, ny, nx, SLOTS), -1, np.int8)
        count = np.zeros((self.n_frames, ny, nx), np.int64)
        for p in range(self.n_patch):
            xlo, xhi, ylo, yhi = self.box[:, p, :4].T[..., None]
            hit = ((ylo <= high) & (yhi > low))[:, :, None] & ((xlo <= right) & (xhi > left))[:, None, :]
            hit &= (self.shape[:, p, 0] > 0)[:, None, None]
            f, j, i = np.nonzero(hit & (count < SLOTS))
            grid[f, j, i, count[f, j, i]] = p
            count += hit
        grid[count > SLOTS, 0] = -2
        return (float(x0), float(y0)), grid

    def arguments(self):
        """Arguments of the kernel that describe the wake, in order."""
        _, ny, nx, slots = self.grid.shape
        return (self.U, self.V, self.box, self.shape, self.offset, self.n_frames, self.n_patch, self.period,
                self.frame_rate, self.grid, *self.origin, 1 / CELL, nx, ny, slots)

    def to(self, device):
        import torch
        from .cuda import Module
        self._args = [torch.as_tensor(a, device=device) if isinstance(a, np.ndarray) else a for a in self.arguments()]
        self._kernels = Module("wake.cu")
        return self

    def velocity(self, x, y, t):
        import torch
        from .cuda import blocks
        u, v = torch.empty_like(x), torch.empty_like(x)
        self._kernels.wake_velocity(blocks(len(x)), 128, len(x), x, y, t, u, v, *self._args)
        return u, v
