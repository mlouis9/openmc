/* labmc: analog and correction-history Monte Carlo on lab2d's 2D g30 pincell physics.

   Energy model (identical to the fields' and the residual estimator's): lethargy bins with bin-mean
   cross sections; a particle's lethargy inside its bin is uniform at every collision ("bin reset"), the
   stationary-target elastic kinematics are exact (E'/E uniform on [alpha, 1], lab cosine mu0(E'/E)).
   Fixed fission source (flat in the fuel, Watt spectrum by bin), no multiplication: an absorption ends a
   history. Tallies: U-238 capture by track length in NT fuel rings (expected value along every flight).

   analog_run:      n histories from the fission source; per-ring sums and sums of squares of the per-history
                    score.
   correction_run:  one history per given emission state (x, y, Om, bin), weight 1; returns each history's
                    per-ring score (the caller multiplies by the state's signed weight). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NTMAX 64
static double P = 3.0, HALF = 1.5, RF = 0.4096;
static int NT = 0, NE = 0, NG = 0;
static const double *RT = NULL;      /* ring outer radii [NT], RT[NT-1] = RF */
static const double *UE = NULL, *DU = NULL;
static const double *SIGT = NULL;    /* [2][NE] */
static const double *SIGA = NULL;    /* [2][NE] */
static const double *SIGC8 = NULL;   /* [NE] fuel tally cross section */
static const double *GSIG = NULL;    /* [NG][2][NE] scattering per kernel group and material */
static const double *GA = NULL;      /* [NG] */
static const double *CHICDF = NULL;  /* [NE] */

void mc_setup(double pitch, double rf, int nt, const double *rt, int ne, const double *ue, const double *du,
              const double *sigt, const double *siga, const double *sigc8, int ng, const double *gsig,
              const double *ga, const double *chicdf) {
    P = pitch; HALF = 0.5 * pitch; RF = rf; NT = nt; RT = rt; NE = ne; UE = ue; DU = du; SIGT = sigt;
    SIGA = siga; SIGC8 = sigc8; NG = ng; GSIG = gsig; GA = ga; CHICDF = chicdf;
}

typedef struct { uint64_t s; } rng_t;
static inline uint64_t nx(rng_t *r) {
    uint64_t z = (r->s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double rn(rng_t *r) { return (nx(r) >> 11) * (1.0 / 9007199254740992.0); }

static inline int bin_of_u(double u) {
    if (u < UE[0] || u >= UE[NE]) return -1;
    int lo = 0, hi = NE - 1;
    while (lo < hi) { int m = (lo + hi + 1) >> 1; if (UE[m] <= u) lo = m; else hi = m - 1; }
    return lo;
}

/* ring index of radius r inside the fuel (0..NT-1), or -1 in the moderator */
static inline int ring_of(double r) {
    if (r >= RF) return -1;
    for (int t = 0; t < NT; t++) if (r < RT[t]) return t;
    return NT - 1;
}

static inline void rotate(double *ux, double *uy, double *uz, double mu, double ph) {
    double sn = sqrt(fmax(0.0, 1 - mu * mu)), cp = cos(ph), sp = sin(ph);
    double a = *ux, b = *uy, c = *uz;
    if (fabs(c) < 0.99999) {
        double d = sqrt(1 - c * c);
        *ux = mu * a + sn * (a * c * cp - b * sp) / d;
        *uy = mu * b + sn * (b * c * cp + a * sp) / d;
        *uz = mu * c - sn * d * cp;
    } else {
        *ux = sn * cp; *uy = sn * sp; *uz = mu * (c > 0 ? 1 : -1);
    }
    double n = sqrt((*ux) * (*ux) + (*uy) * (*uy) + (*uz) * (*uz));
    *ux /= n; *uy /= n; *uz /= n;
}

/* one history; adds w * Sigma_c8 * track length per ring to tal[NT] */
static void history(double x, double y, double ux, double uy, double uz, int e, double w, double *tal, rng_t *R) {
    double px = x - P * floor(x / P + 0.5), py = y - P * floor(y / P + 0.5);
    for (int guard = 0; guard < 100000; guard++) {
        double rr = sqrt(px * px + py * py);
        int ring = ring_of(rr + 0.0);
        int mat = ring >= 0 ? 0 : 1;
        double sg = SIGT[mat * NE + e];
        double d3 = -log(1.0 - rn(R)) / sg;             /* 3D distance to collision */
        double st = sqrt(ux * ux + uy * uy);
        if (st < 1e-10) {                                /* no planar motion */
            if (ring >= 0) tal[ring] += w * SIGC8[e] * d3;
        } else {
            double dx = ux / st, dy = uy / st, dp = d3 * st;
            int collided = 0;
            while (!collided) {
                double tx = dx > 0 ? (HALF - px) / dx : (dx < 0 ? (-HALF - px) / dx : 1e30);
                double ty = dy > 0 ? (HALF - py) / dy : (dy < 0 ? (-HALF - py) / dy : 1e30);
                double tsq = tx < ty ? tx : ty; int wrapx = tx <= ty; if (tsq < 0) tsq = 0;
                double r2 = px * px + py * py, bb = px * dx + py * dy, tc = 1e30;
                double ahx = px + 1e-9 * dx, ahy = py + 1e-9 * dy;
                int rg = ring_of(sqrt(ahx * ahx + ahy * ahy));
                /* circles bounding the current ring: inner RT[rg-1] (or none), outer RT[rg]; moderator: RF */
                double cand[2]; int nc = 0;
                if (rg >= 0) { cand[nc++] = RT[rg]; if (rg > 0) cand[nc++] = RT[rg - 1]; }
                else cand[nc++] = RF;
                for (int j = 0; j < nc; j++) {
                    double c = r2 - cand[j] * cand[j], disc = bb * bb - c;
                    if (disc <= 0) continue;
                    double sq = sqrt(disc), t1 = -bb - sq, t2 = -bb + sq;
                    if (t1 > 1e-10 && t1 < tc) tc = t1; else if (t2 > 1e-10 && t2 < tc) tc = t2;
                }
                int newmat = rg >= 0 ? 0 : 1;
                if (newmat != mat) {                     /* re-sample at a material change */
                    mat = newmat; sg = SIGT[mat * NE + e];
                    dp = -log(1.0 - rn(R)) / sg * st;
                }
                double tb = tsq < tc ? tsq : tc; int edge = tsq <= tc;
                if (dp <= tb) {
                    if (rg >= 0) tal[rg] += w * SIGC8[e] * dp / st;
                    px += dp * dx; py += dp * dy; collided = 1;
                } else {
                    if (rg >= 0) tal[rg] += w * SIGC8[e] * tb / st;
                    px += tb * dx; py += tb * dy; dp -= tb;
                    if (edge) { if (wrapx) px = dx > 0 ? -HALF : HALF; else py = dy > 0 ? -HALF : HALF; }
                    else { px += 1e-9 * dx; py += 1e-9 * dy; }
                }
            }
        }
        /* collision */
        double rr2 = sqrt(px * px + py * py);
        int m2 = rr2 < RF ? 0 : 1;
        double sgt = SIGT[m2 * NE + e];
        double xi = rn(R) * sgt;
        if (xi < SIGA[m2 * NE + e]) return;               /* absorbed */
        xi -= SIGA[m2 * NE + e];
        int g = 0;
        while (g < NG - 1 && xi > GSIG[((size_t)g * 2 + m2) * NE + e]) { xi -= GSIG[((size_t)g * 2 + m2) * NE + e]; g++; }
        double A = GA[g], al = ((A - 1) / (A + 1)) * ((A - 1) / (A + 1));
        double t = al + (1 - al) * rn(R);
        double dU = -log(t);
        double muc = (2 * t - 1 - al) / (1 - al);
        if (muc > 1) muc = 1; if (muc < -1) muc = -1;
        double mu0 = (1 + A * muc) / sqrt(A * A + 2 * A * muc + 1);
        double u = UE[e] + rn(R) * DU[e];
        int ep = bin_of_u(u + dU);
        if (ep < 0) return;                               /* below the cutoff */
        e = ep;
        rotate(&ux, &uy, &uz, mu0, 2 * M_PI * rn(R));
    }
}

static inline int sample_bin(rng_t *R) {
    double xi = rn(R);
    int lo = 0, hi = NE - 1;
    while (lo < hi) { int m = (lo + hi) >> 1; if (CHICDF[m] >= xi) hi = m; else lo = m + 1; }
    return lo;
}

void analog_run(long n, uint64_t seed, double *sum, double *sumsq) {
    for (int t = 0; t <= NT; t++) { sum[t] = 0; sumsq[t] = 0; }
    for (long i = 0; i < n; i++) {
        rng_t R = { seed * 0x100000001B3ULL + (uint64_t)i * 0xD1B54A32D192ED03ULL + 7 };
        double tal[NTMAX] = {0};
        double r = RF * sqrt(rn(&R)), ph = 2 * M_PI * rn(&R);
        double mu = 2 * rn(&R) - 1, az = 2 * M_PI * rn(&R), s = sqrt(1 - mu * mu);
        int e = sample_bin(&R);
        history(r * cos(ph), r * sin(ph), s * cos(az), s * sin(az), mu, e, 1.0, tal, &R);
        double tot = 0;
        for (int t = 0; t < NT; t++) { sum[t] += tal[t]; sumsq[t] += tal[t] * tal[t]; tot += tal[t]; }
        sum[NT] += tot; sumsq[NT] += tot * tot;
    }
}

void correction_run(long n, const double *xs, const double *ys, const double *om, const int *es, uint64_t seed,
                    double *out /* [n][NT] */) {
    for (long i = 0; i < n; i++) {
        rng_t R = { seed * 0x100000001B3ULL + (uint64_t)i * 0xA0761D6478BD642FULL + 11 };
        double tal[NTMAX] = {0};
        history(xs[i], ys[i], om[3 * i], om[3 * i + 1], om[3 * i + 2], es[i], 1.0, tal, &R);
        memcpy(out + (size_t)i * NT, tal, sizeof(double) * NT);
    }
}

/* expected-value first flight: the uncollided capture along the ray from (x, y) in direction Om at bin e,
   sum over fuel segments of Sigma_c8 (1 - e^{-Sigma_t L}) / Sigma_t e^{-tau before}, per ring */
static void first_flight(double x, double y, double ux, double uy, double uz, int e, double *tal) {
    double px = x - P * floor(x / P + 0.5), py = y - P * floor(y / P + 0.5);
    double st = sqrt(ux * ux + uy * uy);
    double r0 = sqrt(px * px + py * py);
    if (st < 1e-10) {
        int rg = ring_of(r0);
        if (rg >= 0) tal[rg] += SIGC8[e] / SIGT[e];
        return;
    }
    double dx = ux / st, dy = uy / st, tau = 0.0, dist = 0.0;
    while (tau < 30.0 && dist < 2000.0) {
        double tx = dx > 0 ? (HALF - px) / dx : (dx < 0 ? (-HALF - px) / dx : 1e30);
        double ty = dy > 0 ? (HALF - py) / dy : (dy < 0 ? (-HALF - py) / dy : 1e30);
        double tsq = tx < ty ? tx : ty; int wrapx = tx <= ty; if (tsq < 0) tsq = 0;
        double r2 = px * px + py * py, bb = px * dx + py * dy, tc = 1e30;
        double ahx = px + 1e-9 * dx, ahy = py + 1e-9 * dy;
        int rg = ring_of(sqrt(ahx * ahx + ahy * ahy));
        double cand[2]; int nc = 0;
        if (rg >= 0) { cand[nc++] = RT[rg]; if (rg > 0) cand[nc++] = RT[rg - 1]; } else cand[nc++] = RF;
        for (int j = 0; j < nc; j++) {
            double c = r2 - cand[j] * cand[j], disc = bb * bb - c;
            if (disc <= 0) continue;
            double sq = sqrt(disc), t1 = -bb - sq, t2 = -bb + sq;
            if (t1 > 1e-10 && t1 < tc) tc = t1; else if (t2 > 1e-10 && t2 < tc) tc = t2;
        }
        double tb = tsq < tc ? tsq : tc; int edge = tsq <= tc;
        int mat = rg >= 0 ? 0 : 1;
        double sg = SIGT[mat * NE + e], L3 = tb / st, ts = sg * L3;
        if (rg >= 0) tal[rg] += SIGC8[e] * exp(-tau) * (ts > 1e-12 ? -expm1(-ts) / sg : L3);
        tau += ts; dist += tb;
        px += tb * dx; py += tb * dy;
        if (edge) { if (wrapx) px = dx > 0 ? -HALF : HALF; else py = dy > 0 ? -HALF : HALF; }
        else { px += 1e-9 * dx; py += 1e-9 * dy; }
    }
}

void firstflight_run(long n, const double *xs, const double *ys, const double *om, const int *es, double *out) {
    for (long i = 0; i < n; i++) {
        double tal[NTMAX] = {0};
        first_flight(xs[i], ys[i], om[3 * i], om[3 * i + 1], om[3 * i + 2], es[i], tal);
        memcpy(out + (size_t)i * NT, tal, sizeof(double) * NT);
    }
}

/* analog with the same first-flight bookkeeping: each history's capture split into its first flight
   (expected value along the source ray) and the rest (track length after the first collision) */
