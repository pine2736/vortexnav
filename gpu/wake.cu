// Flow velocity at many points of an unsteady wake stored on an adaptive mesh, one thread per point.
//
// Every frame of the wake is a set of rectangular patches of different resolution. A point takes its value from the
// finest patch that contains it, by bilinear interpolation, and the two neighbouring frames are blended in time. The
// interpolation rule is that of the CPU environment of Jiao et al. (2025), so both give the same numbers. A coarse
// grid of candidate patches (wake.py) replaces the search through all patches.

struct Wake {
    const float* U; const float* V;   // all patches of all frames, one after the other
    const double* box;                // (frame, patch, 8): outer box xlo xhi ylo yhi, cell centres xmin ymin xmax ymax
    const int* shape;                 // (frame, patch, 2): ny nx
    const long long* offset;          // (frame, patch): first value of the patch in U and V
    int n_frames, n_patch;
    double period, frame_rate;
    const signed char* grid;          // (frame, gny, gnx, slots): candidate patches, finest first
    double gx0, gy0, ginv;
    int gnx, gny, slots;
};

__device__ bool inside(const double* b, double x, double y) {
    return x >= b[0] && x < b[1] && y >= b[2] && y < b[3];
}

// Finest patch of a frame that contains the point, -1 if there is none.
__device__ int find_patch(const Wake& w, int frame, double x, double y) {
    const double* box = w.box + 8 * (size_t)frame * w.n_patch;
    double gx = floor((x - w.gx0) * w.ginv), gy = floor((y - w.gy0) * w.ginv);
    if (gx >= 0 && gx < w.gnx && gy >= 0 && gy < w.gny) {
        const signed char* c = w.grid + (((size_t)frame * w.gny + (int)gy) * w.gnx + (int)gx) * w.slots;
        if (c[0] != -2) {
            for (int k = 0; k < w.slots && c[k] >= 0; k++)
                if (inside(box + 8 * c[k], x, y)) return c[k];
        }
    }
    for (int k = 0; k < w.n_patch; k++)     // outside the grid or a crowded cell; unused patches have an empty box
        if (inside(box + 8 * k, x, y)) return k;
    return -1;
}

// Cell index along one axis and the distance from its lower node; linear extrapolation at the patch edge.
__device__ void locate(double pos, double lo, double hi, double d, int n, long long* index, double* r) {
    double k = ceil((pos - lo) / d);
    if (k < 1) { *r = pos - lo; k = 1; }
    else if (k > n - 1) { *r = pos - hi + d; k = n - 1; }
    else { *r = fmod(pos - lo, d); }
    *index = (long long)k;
}

__device__ bool sample_frame(const Wake& w, int frame, double x, double y, double* u, double* v) {
    int p = find_patch(w, frame, x, y);
    if (p < 0) return false;
    size_t q = (size_t)frame * w.n_patch + p;
    const double* b = w.box + 8 * q;
    int ny = w.shape[2 * q], nx = w.shape[2 * q + 1];
    double dx = (b[6] - b[4]) / (nx - 1), dy = (b[7] - b[5]) / (ny - 1);
    long long ix, iy; double rx, ry;
    locate(x, b[4], b[6], dx, nx, &ix, &rx);
    locate(y, b[5], b[7], dy, ny, &iy, &ry);
    double x0 = 1 - rx / dx, x1 = rx / dx, y0 = 1 - ry / dy, y1 = ry / dy;
    long long lower = w.offset[q] + (iy - 1) * nx + ix - 1, upper = lower + nx;
    *u = (x0 * w.U[lower] + x1 * w.U[lower + 1]) * y0 + (x0 * w.U[upper] + x1 * w.U[upper + 1]) * y1;
    *v = (x0 * w.V[lower] + x1 * w.V[lower + 1]) * y0 + (x0 * w.V[upper] + x1 * w.V[upper + 1]) * y1;
    return true;
}

__device__ bool sample(const Wake& w, double x, double y, double t, double* u, double* v) {
    double frame = fmod(t, w.period) * w.frame_rate, top = w.n_frames - 1;
    double down = fmin(floor(frame), top), up = fmin(ceil(frame), top);
    double u0, v0, u1, v1;
    if (!sample_frame(w, (int)down, x, y, &u0, &v0)) return false;
    if (up == down) { *u = u0; *v = v0; return true; }
    if (!sample_frame(w, (int)up, x, y, &u1, &v1)) return false;
    *u = u1 * (frame - down) + u0 * (up - frame);
    *v = v1 * (frame - down) + v0 * (up - frame);
    return true;
}

// Velocity at n points (x, y) and times t >= 0; NaN outside the wake.
extern "C" __global__ void wake_velocity(int n, const double* x, const double* y, const double* t, double* u, double* v,
        const float* U, const float* V, const double* box, const int* shape, const long long* offset,
        int n_frames, int n_patch, double period, double frame_rate,
        const signed char* grid, double gx0, double gy0, double ginv, int gnx, int gny, int slots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Wake w = {U, V, box, shape, offset, n_frames, n_patch, period, frame_rate,
              grid, gx0, gy0, ginv, gnx, gny, slots};
    if (!sample(w, x[i], y[i], t[i], u + i, v + i)) u[i] = v[i] = NAN;
}
