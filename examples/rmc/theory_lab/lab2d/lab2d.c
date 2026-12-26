/* lab2d: residual laboratory on the 2D square pincell (unfolded periodic lattice), production geometry.

   Fields are stored emissions q[f][s][e][k]: per field f, radial shell s (circles about the pin
   centre, the last one reaching the cell corners), energy bin e (bin-integrated in lethargy) and
   real spherical harmonic k of the local frame (er, et, ez) that is even in et and ez (the
   cylindrically symmetric set, CYL: (l,m) = (0,0),(1,1),(2,0),(2,2),(3,1),(3,3),(4,0),(4,2),(4,4)).

   psi(x, Om, e) = int_0^inf exp(-tau_e(s)) q(x - s Om, Om, e) ds   (backward characteristic, exact
   exponential attenuation per segment, source at the segment midpoint; segments are cut at shell
   circles, cell edges and every SEGMAX cm in the plane).

   Residual estimator at a state z = (x, Om, e): (K psi)(z) by sampling the stationary-target elastic
   kernel (isotropic in the centre of mass) of kernel group n: u uniform in bin e, lethargy gain du with
   density exp(-du)/(1 - alpha) on [0, ln 1/alpha], incoming direction on the cone mu0(du) about Om with
   uniform azimuth; score Sig_s,n(shell, e') (du_e / du_e') psi(x, Om', e') / p_n. With a control field
   psi_s (a table of flux moments per shell, bin, harmonic) the score of psi - psi_s is also returned. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NKMAX 9
#define NFMAX 8
static double P = 3.0, HALF = 1.5;
static int NS = 0, NE = 0, NK = 1, NF = 1;
static const double *RS = NULL;     /* shell outer radii [NS] */
static const int *MAT = NULL;       /* material of shell [NS] */
static const double *SIGT = NULL;   /* [2][NE] */
static const double *Q = NULL;      /* [NF][NS][NE][NK] */
static double TAUMAX = 18.0, SEGMAX = 0.25, DMAX = 400.0;
/* kernel groups */
static int NG = 0;
static const double *GA = NULL;     /* A per group [NG] */
static const double *GSIGS = NULL;  /* Sig_s per group per shell per bin [NG][NS][NE] */
static const double *DU = NULL;     /* bin widths in lethargy [NE] */
static const double *UE = NULL;     /* lethargy edges [NE+1] */
static const double *PSIS = NULL;   /* control flux moments [NS][NE][NK] */
static int NKC = 1;
static int STRAT = 0;
void set_strat(int v) { STRAT = v; }

static const double YC[NKMAX] = {0.28209479177387814, 0.4886025119029199, 0.31539156525252005,
                                 0.5462742152960396, 0.4570457994644658, 0.5900435899266435,
                                 0.10578554691520431, 0.47308734787878004, 0.6258357354491761};

static inline void harm(double a, double b, double c, int nk, double *y) {
    y[0] = YC[0];
    if (nk > 1) y[1] = YC[1] * a;
    if (nk > 2) y[2] = YC[2] * (3 * c * c - 1);
    if (nk > 3) y[3] = YC[3] * (a * a - b * b);
    if (nk > 4) y[4] = YC[4] * a * (5 * c * c - 1);
    if (nk > 5) y[5] = YC[5] * a * (a * a - 3 * b * b);
    if (nk > 6) y[6] = YC[6] * (35 * c * c * c * c - 30 * c * c + 3);
    if (nk > 7) y[7] = YC[7] * (a * a - b * b) * (7 * c * c - 1);
    if (nk > 8) y[8] = YC[8] * (a * a * a * a - 6 * a * a * b * b + b * b * b * b);
}

void setup(double pitch, int ns, const double *rs, const int *mat, int ne, const double *sigt,
           int nf, int nk, const double *q, double taumax, double segmax) {
    P = pitch; HALF = 0.5 * pitch; NS = ns; RS = rs; MAT = mat; NE = ne; SIGT = sigt;
    NF = nf; NK = nk; Q = q; TAUMAX = taumax; SEGMAX = segmax;
}

void setup_kernel(int ng, const double *ga, const double *gsigs, const double *du, const double *ue,
                  const double *psis, int nkc) {
    NG = ng; GA = ga; GSIGS = gsigs; DU = du; UE = ue; PSIS = psis; NKC = nkc;
}

static inline int shell_of(double r) {
    int lo = 0, hi = NS - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (r <= RS[mid]) hi = mid; else lo = mid + 1;
    }
    return lo;
}

static inline double fold(double v) {
    v -= P * floor(v / P + 0.5);
    return v;
}

/* psi of every field at (x, y), flux direction (ox, oy, oz), bin e -> out[NF] */
static void trace_one(double x, double y, double ox, double oy, double oz, int e, double *out) {
    double y_k[NKMAX];
    for (int f = 0; f < NF; f++) out[f] = 0.0;
    double st = sqrt(ox * ox + oy * oy);
    double px = fold(x), py = fold(y);
    if (st < 1e-9) {
        double r = sqrt(px * px + py * py);
        int s = shell_of(r);
        double erx = r > 1e-12 ? px / r : 1.0, ery = r > 1e-12 ? py / r : 0.0;
        double a = ox * erx + oy * ery, b = -ox * ery + oy * erx;
        harm(a, b, oz, NK, y_k);
        double sg = SIGT[MAT[s] * NE + e];
        for (int f = 0; f < NF; f++) {
            const double *qq = Q + (((size_t)f * NS + s) * NE + e) * NK;
            double v = 0; for (int k = 0; k < NK; k++) v += qq[k] * y_k[k];
            out[f] = v / sg;
        }
        return;
    }
    double dx = -ox / st, dy = -oy / st, inv = 1.0 / st;
    double tau = 0.0, dist = 0.0;
    while (tau < TAUMAX && dist < DMAX) {
        /* distance to the cell edge */
        double tx = dx > 0 ? (HALF - px) / dx : (dx < 0 ? (-HALF - px) / dx : 1e30);
        double ty = dy > 0 ? (HALF - py) / dy : (dy < 0 ? (-HALF - py) / dy : 1e30);
        double tsq = tx < ty ? tx : ty;
        int wrapx = tx <= ty;
        if (tsq < 0) tsq = 0;
        /* distance to the next shell circle */
        double r2 = px * px + py * py, bb = px * dx + py * dy;
        double tc = 1e30;
        double ahx = px + 1e-7 * dx, ahy = py + 1e-7 * dy;
        int s0 = shell_of(sqrt(ahx * ahx + ahy * ahy));
        /* outer circle of the current shell (if inside the cell) and inner circle */
        for (int j = s0 - 1; j <= s0; j++) {
            if (j < 0 || j >= NS - 1) continue;
            double R = RS[j];
            double c = r2 - R * R, disc = bb * bb - c;
            if (disc <= 0) continue;
            double sq = sqrt(disc);
            double t1 = -bb - sq, t2 = -bb + sq;
            if (t1 > 1e-10 && t1 < tc) tc = t1;
            else if (t2 > 1e-10 && t2 < tc) tc = t2;
        }
        double t = tsq, kind = 0;
        if (tc < t) { t = tc; kind = 1; }
        if (SEGMAX < t) { t = SEGMAX; kind = 2; }
        if (t < 1e-12) t = 1e-12;
        double mx = px + 0.5 * t * dx, my = py + 0.5 * t * dy;
        double rm = sqrt(mx * mx + my * my);
        int s = shell_of(rm);
        double erx = rm > 1e-12 ? mx / rm : 1.0, ery = rm > 1e-12 ? my / rm : 0.0;
        double a = ox * erx + oy * ery, b = -ox * ery + oy * erx;
        harm(a, b, oz, NK, y_k);
        double sg = SIGT[MAT[s] * NE + e];
        double L3 = t * inv, ts = sg * L3;
        double fac = exp(-tau) * (ts > 1e-10 ? -expm1(-ts) / sg : L3 * (1 - 0.5 * ts));
        for (int f = 0; f < NF; f++) {
            const double *qq = Q + (((size_t)f * NS + s) * NE + e) * NK;
            double v = 0; for (int k = 0; k < NK; k++) v += qq[k] * y_k[k];
            out[f] += v * fac;
        }
        tau += ts;
        dist += t;
        px += t * dx; py += t * dy;
        if (kind == 0) {
            if (wrapx) px = dx > 0 ? -HALF : HALF; else py = dy > 0 ? -HALF : HALF;
        }
    }
}

void trace_batch(int n, const double *xs, const double *ys, const double *om, const int *es, double *out) {
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n; i++)
        trace_one(xs[i], ys[i], om[3 * i], om[3 * i + 1], om[3 * i + 2], es[i], out + (size_t)i * NF);
}

/* ---- RNG */
static uint64_t rs_state;
static inline uint64_t next64(void) {
    uint64_t z = (rs_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double rnd(void) { return (next64() >> 11) * (1.0 / 9007199254740992.0); }

static inline int bin_of_u(double u) {
    int lo = 0, hi = NE - 1;
    if (u < UE[0] || u >= UE[NE]) return -1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (UE[mid] <= u) lo = mid; else hi = mid - 1;
    }
    return lo;
}

static double psis_eval(double px, double py, double ox, double oy, double oz, int e) {
    double y_k[NKMAX];
    double r = sqrt(px * px + py * py);
    int s = shell_of(r);
    double erx = r > 1e-12 ? px / r : 1.0, ery = r > 1e-12 ? py / r : 0.0;
    double a = ox * erx + oy * ery, b = -ox * ery + oy * erx;
    harm(a, b, oz, NKC, y_k);
    const double *pp = PSIS + ((size_t)s * NE + e) * NKC;
    double v = 0; for (int k = 0; k < NKC; k++) v += pp[k] * y_k[k];
    return v;
}

/* For each state: M kernel samples. out_plain[i][f] = mean score of psi_f; out_ctrl[i][f] = mean score of
   (psi_f - psi_s); out_sq[i][f] = mean of the squared controlled score, out_sqp the squared plain score. */
void eval_states(int n, const double *xs, const double *ys, const double *om, const int *es, int M,
                 uint64_t seed, double *out_plain, double *out_ctrl, double *out_sqp, double *out_sq) {
    double buf[NFMAX];
    for (int i = 0; i < n; i++) {
        rs_state = seed * 0x100000001B3ULL + (uint64_t)i * 0x9E3779B97F4A7C15ULL + 12345;
        double x = xs[i], y = ys[i], ox = om[3 * i], oy = om[3 * i + 1], oz = om[3 * i + 2];
        int e = es[i];
        double px = fold(x), py = fold(y);
        int s = shell_of(sqrt(px * px + py * py));
        /* group probabilities from Sig_s at the state's own bin */
        double pg[8], tot = 0;
        for (int g = 0; g < NG; g++) { pg[g] = GSIGS[((size_t)g * NS + s) * NE + e]; tot += pg[g]; }
        double *pl = out_plain + (size_t)i * NF, *pc = out_ctrl + (size_t)i * NF;
        double *qp = out_sqp + (size_t)i * NF, *qc = out_sq + (size_t)i * NF;
        for (int f = 0; f < NF; f++) pl[f] = pc[f] = qp[f] = qc[f] = 0;
        if (tot <= 0) continue;
        /* frame about Om */
        double ax, ay, az;
        if (fabs(oz) < 0.9) { ax = -oy; ay = ox; az = 0; } else { ax = 0; ay = -oz; az = oy; }
        double an = sqrt(ax * ax + ay * ay + az * az); ax /= an; ay /= an; az /= an;
        double bx = oy * az - oz * ay, by = oz * ax - ox * az, bz = ox * ay - oy * ax;
        int perm1[4096], perm2[4096];
        if (STRAT) {
            for (int m = 0; m < M && m < 4096; m++) { perm1[m] = m; perm2[m] = m; }
            for (int m = M - 1; m > 0; m--) { int j = (int)(rnd() * (m + 1)); int t = perm1[m]; perm1[m] = perm1[j]; perm1[j] = t;
                                              j = (int)(rnd() * (m + 1)); t = perm2[m]; perm2[m] = perm2[j]; perm2[j] = t; }
        }
        for (int m = 0; m < M; m++) {
            double xi = rnd() * tot; int g = 0;
            while (g < NG - 1 && xi > pg[g]) { xi -= pg[g]; g++; }
            double A = GA[g], al = ((A - 1) / (A + 1)) * ((A - 1) / (A + 1));
            double u = UE[e] + rnd() * DU[e];
            double xd = STRAT ? (m + rnd()) / M : rnd();
            double dU = -log(1.0 - (1.0 - al) * xd);
            int ep = bin_of_u(u - dU);
            if (ep < 0) continue;
            double ratio = exp(-dU);
            double muc = (2 * ratio - 1 - al) / (1 - al);
            if (muc > 1) muc = 1; if (muc < -1) muc = -1;
            double mu0 = (1 + A * muc) / sqrt(A * A + 2 * A * muc + 1);
            double ph = 2 * M_PI * (STRAT ? (perm1[m] + rnd()) / M : rnd()), sn = sqrt(fmax(0.0, 1 - mu0 * mu0));
            double cp = cos(ph) * sn, sp = sin(ph) * sn;
            double ix = mu0 * ox + cp * ax + sp * bx, iy = mu0 * oy + cp * ay + sp * by, iz = mu0 * oz + cp * az + sp * bz;
            double w = GSIGS[((size_t)g * NS + s) * NE + ep] * (DU[e] / DU[ep]) * tot / pg[g];
            trace_one(x, y, ix, iy, iz, ep, buf);
            double cs = PSIS ? psis_eval(px, py, ix, iy, iz, ep) : 0.0;
            for (int f = 0; f < NF; f++) {
                double v = w * buf[f], vc = w * (buf[f] - cs);
                pl[f] += v; pc[f] += vc; qp[f] += v * v; qc[f] += vc * vc;
            }
        }
        for (int f = 0; f < NF; f++) { pl[f] /= M; pc[f] /= M; qp[f] /= M; qc[f] /= M; }
    }
}
