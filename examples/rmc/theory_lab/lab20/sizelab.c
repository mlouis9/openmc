/* sizelab: analog power iteration against a production-like residual Monte Carlo iteration on a
   rod-model (two directions) three-group lattice of N pin cells with reflective ends
   (reports/RMC_Twenty_Report.tex, Sections 4-6).

   The RMC iteration mirrors production:
     - a frozen low-order field Q^F: the exact flat-source collision-probability eigen-solution on three
       regions per pin (moderator, fuel, moderator), isotropic, so every region-group mean of its residual
       vanishes at the field's eigenvalue;
     - one collision per generation; the emission is a Q^F + delta_n, the bank delta_n signed;
       r_n = a_n (B(k_n) Q^F - Q^F) is evaluated exactly pointwise and sampled from an |r| table;
     - bank flights with expected-value tallies, exact mixture reweighting of collision sites in groups of
       gc parents along the unfolded line, a systematic comb to N_B, a_{n+1} = a_n / f_n, the eigenvalue
       from the cumulative balance;
     - per pin: capture per neutron produced.
   Analog: fission-generation power iteration with track-length tallies.

   usage: sizelab MODE N SEED npp nact ninact nbpp nrpp gc nf_th pfwd [bal]
     MODE  analog | rmc | field (field writes the low-order pin fission matrix fm_N.bin)
     bal   0 none; 1 the residual injection's net per (region, group) set to its exact integral by a
           zero-mean pair; 2 also the fission births per pin set to their expected value; 3 every birth
           net per (region, group) set to its expected value (all exact)
   environment:
     SL_TILT=eps       the field's emission tilted by 1 + eps cos(pi x / H), collisions recomputed (a valid
                       frozen field with a slow-mode error)
     SL_CMFD=1|2       coarse rebalance from windowed first-flight tallies (field part exact, bank part
                       expected value along flights) and a pin-cell, three-group coarse eigenproblem with
                       D-hat currents; 1: the total emission rescaled pin by pin (field amplitude and bank
                       weights; with SL_CMFD_PIN=1 one factor per pin, else per pin and group, which is
                       unstable); 2: the fission source moved to the coarse shape by fission-shaped
                       particles, the field unchanged. analog: standard CMFD reweighting of fission sites.
     SL_CMFD_WIN (32), SL_CMFD_BEGIN (4), SL_CMFD_EVERY (1), SL_CMFD_RELAX (1), SL_CMFD_CLIP (0.2),
     SL_CMFD_ACTIVE (1: feedback in active generations), SL_CMFD_LOG
     SL_SERIES, SL_FSRC, SL_VERB  diagnostics on stderr
   Output (stdout, one JSON line): per-pin estimates, k, time per generation. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define G 3
#define TAUMAX 40.0
typedef struct { double t[G], s[G][G], c[G], nf[G], f[G], a[G], chi[G]; } Mat;
static Mat MAT[2];
static int N, NREG;
static double P_PITCH = 4.0, WF = 0.5, H, NU = 2.43, PFWD = 0.5;
static int BAL = 0;   /* 1: balance the residual injection's net per (region, group) to its exact integral */
static double *EDGE;     /* NREG+1 */
static int *RMAT, *RPIN; /* region material (0 mod,1 fuel), pin of a fuel region (-1 otherwise) */
static double *TC[G];    /* cumulative optical depth at region left edges, NREG+1 */

/* ------------------------------------------------------------------ rng (xoshiro256**) */
static unsigned long long S4[4];
static inline unsigned long long rotl(unsigned long long x, int k) { return (x << k) | (x >> (64 - k)); }
static inline unsigned long long nx(void) {
  unsigned long long r = rotl(S4[1] * 5, 7) * 9, t = S4[1] << 17;
  S4[2] ^= S4[0]; S4[3] ^= S4[1]; S4[1] ^= S4[2]; S4[0] ^= S4[3]; S4[2] ^= t; S4[3] = rotl(S4[3], 45);
  return r;
}
static inline double U(void) { return ((nx() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static void seed(unsigned long long s) {
  for (int i = 0; i < 4; i++) { s += 0x9E3779B97F4A7C15ULL; unsigned long long z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; S4[i] = z ^ (z >> 31); }
}
static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

/* ------------------------------------------------------------------ materials and geometry */
static void materials(double nf_th) {
  memset(MAT, 0, sizeof MAT);
  Mat *m = &MAT[0];                      /* graphite-like moderator */
  m->s[0][0] = 0.27; m->s[0][1] = 0.03; m->s[1][1] = 0.37; m->s[1][2] = 0.03; m->s[2][2] = 0.4195;
  m->c[2] = 0.0005;
  Mat *f = &MAT[1];                      /* fuel: a strong 'resonance' group and thermal fission */
  f->s[0][0] = 0.20; f->s[0][1] = 0.01; f->s[1][1] = 0.30; f->s[1][2] = 0.005; f->s[2][2] = 0.25;
  f->c[0] = 0.01; f->c[1] = 0.15; f->c[2] = 0.25;
  f->nf[0] = 0.02; f->nf[2] = nf_th;
  for (int k = 0; k < 2; k++) {
    Mat *q = &MAT[k];
    for (int g = 0; g < G; g++) {
      q->f[g] = q->nf[g] / NU; q->a[g] = q->c[g] + q->f[g];
      double ss = 0; for (int h = 0; h < G; h++) ss += q->s[g][h];
      q->t[g] = ss + q->a[g];
    }
    q->chi[0] = 1.0;
  }
}
static void geometry(void) {
  NREG = 3 * N; H = N * P_PITCH;
  EDGE = malloc((NREG + 1) * sizeof(double)); RMAT = malloc(NREG * sizeof(int)); RPIN = malloc(NREG * sizeof(int));
  double a = 0.5 * (P_PITCH - WF);
  for (int p = 0; p < N; p++) {
    double x0 = p * P_PITCH;
    EDGE[3 * p] = x0; EDGE[3 * p + 1] = x0 + a; EDGE[3 * p + 2] = x0 + a + WF;
    RMAT[3 * p] = 0; RMAT[3 * p + 1] = 1; RMAT[3 * p + 2] = 0;
    RPIN[3 * p] = -1; RPIN[3 * p + 1] = p; RPIN[3 * p + 2] = -1;
  }
  EDGE[NREG] = H;
  for (int g = 0; g < G; g++) {
    TC[g] = malloc((NREG + 1) * sizeof(double)); TC[g][0] = 0;
    for (int i = 0; i < NREG; i++) TC[g][i + 1] = TC[g][i] + MAT[RMAT[i]].t[g] * (EDGE[i + 1] - EDGE[i]);
  }
}
/* region containing x, moving in direction d (at an edge, the region ahead) */
static inline int region_of(double x, int d) {
  int lo = 0, hi = NREG;
  while (hi - lo > 1) { int m = (lo + hi) >> 1; if (EDGE[m] <= x) lo = m; else hi = m; }
  if (d < 0 && lo > 0 && x <= EDGE[lo]) lo--;
  if (lo >= NREG) lo = NREG - 1;
  return lo;
}

/* walk from (x,d) in group g: segments through regions with reflection, until optical depth
   tau_stop (absolute along the walk); calls cb(region, tau_at_segment_start, length, ctx).
   Returns the final (x,d) when the walk stops at tau_stop (flight sampling). */
typedef void (*SegCB)(int reg, double tau0, double len, void *ctx);
/* crossing hook: called at every interior region boundary crossed (not at reflections) with the
   boundary index b (between regions b-1 and b), the optical depth at the crossing and the direction */
typedef void (*XCB_t)(int b, double tau, int d, void *ctx);
static XCB_t XCB = NULL; static void *XCTX = NULL;
static void walk(double *px, int *pd, int g, double tau_stop, SegCB cb, void *ctx) {
  double x = *px, tau = 0; int d = *pd;
  int reg = region_of(x, d);
  for (int it = 0; it < 10000000; it++) {
    double st = MAT[RMAT[reg]].t[g];
    double len = d > 0 ? EDGE[reg + 1] - x : x - EDGE[reg];
    double dt = st * len;
    if (tau + dt >= tau_stop) {
      double l = (tau_stop - tau) / st;
      if (cb) cb(reg, tau, l, ctx);
      x += d * l; *px = x; *pd = d; return;
    }
    if (cb && len > 0) cb(reg, tau, len, ctx);
    tau += dt;
    if (d > 0) {
      if (reg == NREG - 1) { x = H; d = -1; } else { if (XCB) XCB(reg + 1, tau, 1, XCTX); reg++; x = EDGE[reg]; }
    } else {
      if (reg == 0) { x = 0; d = 1; } else { if (XCB) XCB(reg, tau, -1, XCTX); reg--; x = EDGE[reg + 1]; }
    }
  }
  fprintf(stderr, "walk: too many segments\n"); exit(1);
}

/* ------------------------------------------------------------------ low-order field */
static double *QF[G];        /* field emission per region (integrated over the region), isotropic */
static double KF;            /* field eigenvalue */
static double *CF[G];        /* field collisions per region per unit amplitude */
static double XF, AF;        /* field production and absorption per unit amplitude */
static double *CAPF;         /* field capture per pin per unit amplitude */
/* coarse amplitudes (CMFD feedback): the field's emission in region r, group g is AMP[pin(r)][g] QF[g][r] */
static double *AMP = NULL;
static inline double ampw(int reg, int g) { return AMP ? AMP[(reg / 3) * G + g] : 1.0; }
static double *CFA[G], XFA = 1.0, AFA = 0.0, *CAPFA = NULL, *XFAP = NULL;   /* the amplitude-weighted field's collisions etc. */
static double *TJ[G];        /* net first-flight current through boundary b per unit flat isotropic emission in region i */
/* collision probabilities: P[g][i*NREG+j] (flat isotropic unit source in i -> first collision in j) */
static double *PCP[G];
typedef struct { double tr; int g; double *row; } CPctx;
static void cp_cb(int reg, double tau0, double len, void *c_) {
  CPctx *c = c_; double st = MAT[RMAT[reg]].t[c->g];
  c->row[reg] += c->tr * exp(-tau0) * (1.0 - exp(-st * len));
}
static void build_cp(void) {
  for (int g = 0; g < G; g++) {
    PCP[g] = calloc((size_t)NREG * NREG, sizeof(double));
    for (int i = 0; i < NREG; i++) {
      double st = MAT[RMAT[i]].t[g], l = EDGE[i + 1] - EDGE[i];
      double esc = (1.0 - exp(-st * l)) / (st * l);
      double *row = PCP[g] + (size_t)i * NREG;
      row[i] += 1.0 - esc;                  /* collide in the source region on the first pass */
      for (int d = -1; d <= 1; d += 2) {    /* the escaped half in each direction walks on */
        CPctx c = {0.5 * esc, g, row};
        double x = d > 0 ? EDGE[i + 1] : EDGE[i]; int dd = d;
        /* step out of the region: start at its edge heading away */
        if (d > 0) { if (i == NREG - 1) { dd = -1; } }
        else { if (i == 0) { dd = 1; } }
        walk(&x, &dd, g, TAUMAX, cp_cb, &c);
      }
    }
  }
}
/* dense LU with partial pivoting (n <= a few thousand) */
static void lu_factor(double *A, int *piv, int n) {
  for (int k = 0; k < n; k++) {
    int p = k; double mx = fabs(A[(size_t)k * n + k]);
    for (int i = k + 1; i < n; i++) { double v = fabs(A[(size_t)i * n + k]); if (v > mx) { mx = v; p = i; } }
    piv[k] = p;
    if (p != k) for (int j = 0; j < n; j++) { double t = A[(size_t)k * n + j]; A[(size_t)k * n + j] = A[(size_t)p * n + j]; A[(size_t)p * n + j] = t; }
    double d = A[(size_t)k * n + k];
    for (int i = k + 1; i < n; i++) {
      double f = A[(size_t)i * n + k] / d; A[(size_t)i * n + k] = f;
      if (f != 0) { double *ri = A + (size_t)i * n, *rk = A + (size_t)k * n; for (int j = k + 1; j < n; j++) ri[j] -= f * rk[j]; }
    }
  }
}
static void lu_solve(const double *A, const int *piv, int n, double *b) {
  for (int k = 0; k < n; k++) { int p = piv[k]; if (p != k) { double t = b[k]; b[k] = b[p]; b[p] = t; } }
  for (int i = 0; i < n; i++) { double s = b[i]; const double *ri = A + (size_t)i * n; for (int j = 0; j < i; j++) s -= ri[j] * b[j]; b[i] = s; }
  for (int i = n - 1; i >= 0; i--) { double s = b[i]; const double *ri = A + (size_t)i * n; for (int j = i + 1; j < n; j++) s -= ri[j] * b[j]; b[i] = s / ri[i]; }
}
static double *LU[G]; static int *PIV[G];
/* emission of every group from a fission emission F (per region, chi into group 0): fills Q[g], C[g] */
static void scatter_solve(const double *F, double **Q, double **C) {
  for (int g = 0; g < G; g++) {
    for (int i = 0; i < NREG; i++) {
      double src = MAT[RMAT[i]].chi[g] * F[i];
      for (int h = 0; h < g; h++) src += MAT[RMAT[i]].s[h][g] / MAT[RMAT[i]].t[h] * C[h][i];
      Q[g][i] = src;
    }
    lu_solve(LU[g], PIV[g], NREG, Q[g]);
    for (int j = 0; j < NREG; j++) C[g][j] = 0;
    for (int i = 0; i < NREG; i++) { double qi = Q[g][i]; const double *row = PCP[g] + (size_t)i * NREG;
      for (int j = 0; j < NREG; j++) C[g][j] += qi * row[j]; }
  }
}
static void field_solve(const char *fm_path) {
  for (int g = 0; g < G; g++) {
    QF[g] = calloc(NREG, sizeof(double)); CF[g] = calloc(NREG, sizeof(double));
    LU[g] = malloc((size_t)NREG * NREG * sizeof(double)); PIV[g] = malloc(NREG * sizeof(int));
    /* A = I - diag(c) P^T, (P^T Q)_j = sum_i P_ij Q_i */
    for (int j = 0; j < NREG; j++) for (int i = 0; i < NREG; i++)
      LU[g][(size_t)j * NREG + i] = (i == j) - MAT[RMAT[j]].s[g][g] / MAT[RMAT[j]].t[g] * PCP[g][(size_t)i * NREG + j];
    lu_factor(LU[g], PIV[g], NREG);
  }
  double *F = calloc(NREG, sizeof(double)), *P = calloc(NREG, sizeof(double));
  for (int i = 0; i < NREG; i++) F[i] = RMAT[i] ? 1.0 : 0.0;
  double k = 1.0;
  for (int outer = 0; outer < 200000; outer++) {
    double fs = 0; for (int i = 0; i < NREG; i++) fs += F[i];
    for (int i = 0; i < NREG; i++) F[i] /= fs;
    scatter_solve(F, QF, CF);
    double prod = 0;
    for (int i = 0; i < NREG; i++) { P[i] = 0; for (int g = 0; g < G; g++) P[i] += MAT[RMAT[i]].nf[g] / MAT[RMAT[i]].t[g] * CF[g][i]; prod += P[i]; }
    double dmax = 0; for (int i = 0; i < NREG; i++) { double fn = P[i] / prod; dmax = fmax(dmax, fabs(fn - F[i])); F[i] = fn; }
    int done = fabs(prod - k) < 1e-14 * prod && dmax < 1e-13;
    k = prod;
    if (done && outer > 3) break;
  }
  KF = k;
  scatter_solve(F, QF, CF);           /* emission with fission part = production / k */
  double prod = 0, absr = 0;
  for (int i = 0; i < NREG; i++) for (int g = 0; g < G; g++) {
    prod += MAT[RMAT[i]].nf[g] / MAT[RMAT[i]].t[g] * CF[g][i];
    absr += MAT[RMAT[i]].a[g] / MAT[RMAT[i]].t[g] * CF[g][i];
  }
  if (getenv("SL_TILT")) {
    /* a field with a slow-mode error: the emission tilted along the first harmonic cos(pi x/H) of the
       reflective rod, the collisions recomputed from it exactly (P^T Q), so the field stays a valid
       frozen field whose residual carries the error */
    double eps = atof(getenv("SL_TILT"));
    for (int g = 0; g < G; g++) {
      for (int i = 0; i < NREG; i++) QF[g][i] *= 1.0 + eps * cos(M_PI * 0.5 * (EDGE[i] + EDGE[i + 1]) / H);
      for (int j = 0; j < NREG; j++) CF[g][j] = 0;
      for (int i = 0; i < NREG; i++) { const double *row = PCP[g] + (size_t)i * NREG; for (int j = 0; j < NREG; j++) CF[g][j] += QF[g][i] * row[j]; }
    }
    prod = 0; absr = 0;
    for (int i = 0; i < NREG; i++) for (int g = 0; g < G; g++) {
      prod += MAT[RMAT[i]].nf[g] / MAT[RMAT[i]].t[g] * CF[g][i];
      absr += MAT[RMAT[i]].a[g] / MAT[RMAT[i]].t[g] * CF[g][i];
    }
  }
  double sc = 1.0 / prod;
  for (int g = 0; g < G; g++) for (int i = 0; i < NREG; i++) { QF[g][i] *= sc; CF[g][i] *= sc; }
  { double L = 0; for (int g = 0; g < G; g++) for (int i = 0; i < NREG; i++) L += CF[g][i] * sc / sc;
    if (getenv("SL_VERB")) fprintf(stderr, "field: k %.6f collisions per unit production L %.3f\n", KF, L); }
  XF = 1.0; AF = absr * sc;
  CAPF = calloc(N, sizeof(double));
  for (int i = 0; i < NREG; i++) if (RPIN[i] >= 0) for (int g = 0; g < G; g++) CAPF[RPIN[i]] += MAT[1].c[g] / MAT[1].t[g] * CF[g][i];
  if (fm_path) {
    /* low-order fission matrix between pins (production in pin j per unit fission emission in pin i) */
    FILE *fp = fopen(fm_path, "wb"); double *Qt[G], *Ct[G];
    for (int g = 0; g < G; g++) { Qt[g] = calloc(NREG, sizeof(double)); Ct[g] = calloc(NREG, sizeof(double)); }
    for (int p = 0; p < N; p++) {
      for (int i = 0; i < NREG; i++) F[i] = (RPIN[i] == p) ? 1.0 : 0.0;
      scatter_solve(F, Qt, Ct);
      for (int q = 0; q < N; q++) { double s = 0; int i = 3 * q + 1; for (int g = 0; g < G; g++) s += MAT[1].nf[g] / MAT[1].t[g] * Ct[g][i]; fwrite(&s, sizeof(double), 1, fp); }
    }
    fclose(fp);
  }
  free(F); free(P);
}
/* the field's angular flux at x in direction d, group g: walk back (direction -d) collecting the
   flat sources (emission density per unit length per direction = Q/(2 len)) */
typedef struct { int g; double psi; } FXctx;
static void fx_cb(int reg, double tau0, double len, void *c_) {
  FXctx *c = c_; double st = MAT[RMAT[reg]].t[c->g];
  double e = ampw(reg, c->g) * QF[c->g][reg] / (2.0 * (EDGE[reg + 1] - EDGE[reg]));
  c->psi += e / st * exp(-tau0) * (1.0 - exp(-st * len));
}
static double field_psi(double x, int g, int d) {
  FXctx c = {g, 0}; double xx = x; int dd = -d; walk(&xx, &dd, g, TAUMAX, fx_cb, &c); return c.psi;
}
/* residual emission density at x into group h and direction d (per unit length): exact.
   Scattering keeps the direction with probability PFWD; fission is isotropic. */
static double residual(double x, int h, int d, double k, int reg) {
  const Mat *m = &MAT[RMAT[reg]];
  double em = 0, fs = 0;
  for (int g = 0; g < G; g++) {
    double pp = field_psi(x, g, d), pm = field_psi(x, g, -d);
    em += m->s[g][h] * (PFWD * pp + (1.0 - PFWD) * pm); fs += m->nf[g] * (pp + pm);
  }
  em += 0.5 * m->chi[h] * fs / k;
  double qf = 0.5 * ampw(reg, h) * QF[h][reg] / (EDGE[reg + 1] - EDGE[reg]);
  return em - qf;
}

/* ------------------------------------------------------------------ coarse (CMFD) machinery */
typedef struct { double wsc; double *row; } TJctx;
static void tj_x(int b, double tau, int d, void *c_) { TJctx *c = c_; c->row[b] += c->wsc * exp(-tau) * d; }
static void build_tj(void) {
  for (int g = 0; g < G; g++) {
    TJ[g] = calloc((size_t)NREG * (NREG + 1), sizeof(double));
    for (int i = 0; i < NREG; i++) {
      double st = MAT[RMAT[i]].t[g], l = EDGE[i + 1] - EDGE[i];
      double esc = (1.0 - exp(-st * l)) / (st * l);
      double *row = TJ[g] + (size_t)i * (NREG + 1);
      for (int d = -1; d <= 1; d += 2) {
        double x = d > 0 ? EDGE[i + 1] : EDGE[i]; int dd = d;
        if (d > 0) { if (i == NREG - 1) dd = -1; else row[i + 1] += 0.5 * esc; }
        else { if (i == 0) dd = 1; else row[i] -= 0.5 * esc; }
        TJctx c = {0.5 * esc, row}; XCB = tj_x; XCTX = &c;
        walk(&x, &dd, g, TAUMAX, NULL, NULL);
        XCB = NULL; XCTX = NULL;
      }
    }
  }
}
static void field_update(void) {
  for (int g = 0; g < G; g++) {
    if (!CFA[g]) CFA[g] = calloc(NREG, sizeof(double));
    for (int j = 0; j < NREG; j++) CFA[g][j] = 0;
    for (int i = 0; i < NREG; i++) { double q = ampw(i, g) * QF[g][i]; const double *row = PCP[g] + (size_t)i * NREG;
      for (int j = 0; j < NREG; j++) CFA[g][j] += q * row[j]; }
  }
  if (!CAPFA) CAPFA = calloc(N, sizeof(double));
  if (!XFAP) XFAP = calloc(N, sizeof(double));
  XFA = AFA = 0; for (int j = 0; j < N; j++) { CAPFA[j] = 0; XFAP[j] = 0; }
  for (int i = 0; i < NREG; i++) for (int g = 0; g < G; g++) {
    const Mat *m = &MAT[RMAT[i]];
    XFA += m->nf[g] / m->t[g] * CFA[g][i]; AFA += m->a[g] / m->t[g] * CFA[g][i]; XFAP[i / 3] += m->nf[g] / m->t[g] * CFA[g][i];
    if (RPIN[i] >= 0) CAPFA[RPIN[i]] += m->c[g] / m->t[g] * CFA[g][i];
  }
}
/* the coarse eigenproblem from windowed first-flight tallies (cell-integrated flux per region and group,
   net currents per boundary and group): pin cells, 3 groups, currents closed by D-tilde and D-hat.
   Returns the rebalance factors rho[j*G+g] = phi_CMFD / phi_tally (normalized to equal production), 0 on failure. */
static int cmfd_solve(const double *phr, const double *Jb, double kguess, double *SC, double *PC, double *kc_out) {
  int n = N * G;
  double *phi = calloc(n, sizeof(double)), *T = calloc(n, sizeof(double)), *P = calloc(n, sizeof(double));
  double *S = calloc((size_t)N * G * G, sizeof(double));
  for (int j = 0; j < N; j++) for (int r = 3 * j; r < 3 * j + 3; r++) {
    const Mat *m = &MAT[RMAT[r]];
    for (int g = 0; g < G; g++) {
      double f = phr[r * G + g];
      phi[j * G + g] += f; T[j * G + g] += m->t[g] * f; P[j * G + g] += m->nf[g] * f;
      for (int h = 0; h < G; h++) S[((size_t)j * G + g) * G + h] += m->s[g][h] * f;
    }
  }
  for (int i = 0; i < n; i++) if (!(phi[i] > 0)) { free(phi); free(T); free(P); free(S); return 0; }
  double *M = calloc((size_t)n * n, sizeof(double)), *F = calloc((size_t)n * n, sizeof(double));
  double P2 = P_PITCH * P_PITCH;
  for (int j = 0; j < N; j++) for (int g = 0; g < G; g++) {
    int r_ = j * G + g;
    M[(size_t)r_ * n + r_] += (T[r_] - S[((size_t)j * G + g) * G + g]) / phi[r_];
    for (int h = 0; h < G; h++) if (h != g) M[(size_t)r_ * n + j * G + h] -= S[((size_t)j * G + h) * G + g] / phi[j * G + h];
    for (int h = 0; h < G; h++) F[(size_t)r_ * n + j * G + h] = MAT[1].chi[g] * P[j * G + h] / phi[j * G + h];
  }
  for (int e = 1; e < N; e++) for (int g = 0; g < G; g++) {      /* edge e between cells e-1 and e */
    int L_ = (e - 1) * G + g, R_ = e * G + g;
    double DL = phi[L_] / T[L_], DR = phi[R_] / T[R_];
    double Dt = 2 * DL * DR / (DL + DR) / P2;
    double J = Jb[(3 * e) * G + g];
    double Dh = -(J + Dt * (phi[R_] - phi[L_])) / (phi[R_] + phi[L_]);
    /* J_e = -Dt (phi_R - phi_L) - Dh (phi_R + phi_L): + J_e in the left cell's balance, - J_e in the right's */
    M[(size_t)L_ * n + L_] += Dt - Dh; M[(size_t)L_ * n + R_] += -Dt - Dh;
    M[(size_t)R_ * n + R_] += Dt + Dh; M[(size_t)R_ * n + L_] += -Dt + Dh;
  }
  /* Wielandt-shifted inverse iteration */
  double ks = kguess + 0.002;
  double *A = malloc(sizeof(double) * (size_t)n * n); int *piv = malloc(sizeof(int) * n);
  for (size_t q = 0; q < (size_t)n * n; q++) A[q] = M[q] - F[q] / ks;
  lu_factor(A, piv, n);
  double *x = malloc(sizeof(double) * n), *y = malloc(sizeof(double) * n);
  for (int i = 0; i < n; i++) x[i] = phi[i];
  for (int it = 0; it < 60; it++) {
    for (int i = 0; i < n; i++) { double s_ = 0; const double *Fr = F + (size_t)i * n; for (int q = 0; q < n; q++) s_ += Fr[q] * x[q]; y[i] = s_; }
    lu_solve(A, piv, n, y);
    double nrm = 0; for (int i = 0; i < n; i++) nrm += y[i];
    for (int i = 0; i < n; i++) x[i] = y[i] / nrm;
  }
  double fx = 0, mx = 0;
  for (int i = 0; i < n; i++) { double a_ = 0, b_ = 0; for (int q = 0; q < n; q++) { a_ += F[(size_t)i * n + q] * x[q]; b_ += M[(size_t)i * n + q] * x[q]; } fx += a_; mx += b_; }
  double kc = fx / mx;
  int ok = kc > 0;
  /* the coarse solution's emission per (pin, group): scattering into g (self-scatter included) and fission,
     and its fission production per pin; shapes only (the caller normalizes) */
  for (int j = 0; j < N; j++) {
    double pj = 0; for (int h = 0; h < G; h++) pj += P[j * G + h] / phi[j * G + h] * x[j * G + h];
    PC[j] = pj; if (!(pj > 0)) ok = 0;
    for (int g = 0; g < G; g++) {
      double e = MAT[1].chi[g] * pj / kc;
      for (int h = 0; h < G; h++) e += S[((size_t)j * G + h) * G + g] / phi[j * G + h] * x[j * G + h];
      SC[j * G + g] = e; if (!(e >= 0)) ok = 0;
    }
  }
  *kc_out = kc;
  free(A); free(piv); free(x); free(y); free(M); free(F); free(phi); free(T); free(P); free(S);
  return ok;
}

/* ------------------------------------------------------------------ tallies along a walk */
typedef struct { int g; double w; double *cap; double prod, absr, tl; int mode; double *pprod; double *rem; double kc; double *phib; } TLctx;
/* rem: EV emission per (region, group) of the bank flights' next collisions (BAL 3) */
/* mode 0: track length (analog); mode 1: expected value of the next collision (bank flights) */
static void tl_cb(int reg, double tau0, double len, void *c_) {
  TLctx *c = c_; const Mat *m = &MAT[RMAT[reg]]; int g = c->g;
  double f = c->mode == 0 ? len : exp(-tau0) * (1.0 - exp(-m->t[g] * len)) / m->t[g];
  f *= c->w;
  if (RPIN[reg] >= 0) { c->cap[RPIN[reg]] += m->c[g] * f; if (c->pprod) c->pprod[RPIN[reg]] += m->nf[g] * f; }
  if (c->phib) c->phib[reg * G + g] += f;
  if (c->rem) for (int h = 0; h < G; h++) c->rem[reg * G + h] += (m->s[g][h] + m->chi[h] * m->nf[g] / c->kc) * f;
  c->prod += m->nf[g] * f; c->absr += m->a[g] * f;
}

/* ------------------------------------------------------------------ analog power iteration */
typedef struct { int g; double *Jb; } AXctx;
static void an_x(int b, double tau, int d, void *c_) { AXctx *c = c_; (void)tau; c->Jb[b * G + c->g] += d; }
static void run_analog(int npp, int ninact, int nact, double *Rout, double *kout, double *tgen, double *captot, double *prodtot) {
  int NA = npp * N;
  int cmfd = getenv("SL_CMFD") ? atoi(getenv("SL_CMFD")) : 0;
  int cwin = getenv("SL_CMFD_WIN") ? atoi(getenv("SL_CMFD_WIN")) : 32;
  int cbeg = getenv("SL_CMFD_BEGIN") ? atoi(getenv("SL_CMFD_BEGIN")) : 4;
  int cact = getenv("SL_CMFD_ACTIVE") ? atoi(getenv("SL_CMFD_ACTIVE")) : 1;
  int nph = NREG * G, nj = (NREG + 1) * G, wfill = 0, wpos = 0;
  double *phib = NULL, *Jb = NULL, *wbuf = NULL, *wsum_ = NULL, *rho = NULL, *sw = NULL;
  if (cmfd) {
    phib = calloc(nph, sizeof(double)); Jb = calloc(nj, sizeof(double));
    wbuf = calloc((size_t)cwin * (nph + nj), sizeof(double)); wsum_ = calloc(nph + nj, sizeof(double));
    rho = malloc(sizeof(double) * N * G); sw = malloc(sizeof(double) * (4 * (size_t)NA + 64));
  }
  AXctx ax = {0, Jb};
  double *sx = malloc(sizeof(double) * NA), *nx_ = malloc(sizeof(double) * 4 * NA + 64);
  int nsites;
  /* start from the field's fission emission: pin by its fission share, uniform in the fuel */
  double *cdf = malloc(sizeof(double) * N); double cs = 0;
  for (int p = 0; p < N; p++) { double s = 0; int i = 3 * p + 1; for (int g = 0; g < G; g++) s += MAT[1].nf[g] / MAT[1].t[g] * CF[g][i]; cs += s; cdf[p] = cs; }
  for (int a = 0; a < NA; a++) { double u = U() * cs; int p = 0; while (cdf[p] < u) p++; sx[a] = EDGE[3 * p + 1] + WF * U(); }
  double *cap = calloc(N, sizeof(double)); double ksum = 0; int kn = 0;
  for (int j = 0; j < N; j++) captot[j] = 0; *prodtot = 0;
  double t0 = now();
  for (int gen = 0; gen < ninact + nact; gen++) {
    if (gen == ninact) t0 = now();
    for (int j = 0; j < N; j++) cap[j] = 0;
    TLctx tc = {0, 1.0, cap, 0, 0, 0, 0, NULL, NULL, 1.0, phib};
    if (cmfd) { for (int i = 0; i < nph; i++) phib[i] = 0; for (int i = 0; i < nj; i++) Jb[i] = 0; XCB = an_x; XCTX = &ax; }
    nsites = 0;
    for (int a = 0; a < NA; a++) {
      double x = sx[a]; int d = U() < 0.5 ? 1 : -1, g = 0;
      for (;;) {
        tc.g = g; ax.g = g;
        walk(&x, &d, g, -log(U()), tl_cb, &tc);
        int reg = region_of(x, d); const Mat *m = &MAT[RMAT[reg]];
        double xi = U() * m->t[g], ss = 0; int h;
        for (h = 0; h < G; h++) { ss += m->s[g][h]; if (xi < ss) break; }
        if (h < G) { g = h; if (U() >= PFWD) d = -d; continue; }
        if (U() * m->a[g] < m->f[g]) { int n = (int)(NU + U()); for (int q = 0; q < n; q++) nx_[nsites++] = x; }
        break;
      }
    }
    XCB = NULL; XCTX = NULL;
    double prod = tc.prod / NA;
    double fw_tot = nsites;
    if (cmfd) {
      double *row = wbuf + (size_t)wpos * (nph + nj);
      for (int i = 0; i < nph + nj; i++) wsum_[i] -= row[i];
      for (int i = 0; i < nph; i++) row[i] = phib[i] / NA;
      for (int i = 0; i < nj; i++) row[nph + i] = Jb[i] / NA;
      for (int i = 0; i < nph + nj; i++) wsum_[i] += row[i];
      wpos = (wpos + 1) % cwin; if (wfill < cwin) wfill++;
      for (int i = 0; i < nsites; i++) sw[i] = 1.0;
      double kc = 0;
      double *SCt = malloc(sizeof(double) * N * G), *PCt = malloc(sizeof(double) * N);
      if (gen >= cbeg && (gen < ninact || cact) && wfill >= (cwin < 4 ? cwin : 4) && cmfd_solve(wsum_, wsum_ + nph, prod, SCt, PCt, &kc)) {
        /* fission-source rebalance per pin: the CMFD fission source over the current sites (standard CMFD) */
        double *ns = calloc(N, sizeof(double)), pt = 0;
        for (int i = 0; i < nsites; i++) ns[region_of(nx_[i], 1) / 3] += 1;
        for (int j = 0; j < N; j++) pt += PCt[j];
        double rcl = getenv("SL_CMFD_CLIP") ? atof(getenv("SL_CMFD_CLIP")) : 0.2;
        fw_tot = 0;
        for (int i = 0; i < nsites; i++) { int pin = region_of(nx_[i], 1) / 3;
          double r_ = PCt[pin] * (nsites / pt) / ns[pin]; sw[i] = fmin(fmax(r_, 1 - rcl), 1 + rcl); fw_tot += sw[i]; }
        free(ns);
        if (getenv("SL_CMFD_LOG")) fprintf(stderr, "CA %d kc %.6f prod %.6f\n", gen, kc, prod);
      }
      free(SCt); free(PCt);
    }
    if (getenv("SL_SERIES") && gen >= ninact) fprintf(stderr, "S %d %.10g %.10g\n", gen, prod, cap[0] / NA);
    if (gen >= ninact) { for (int j = 0; j < N; j++) captot[j] += cap[j] / NA; *prodtot += prod; ksum += prod * 1.0; kn++; }
    /* systematic resampling of the fission sites to NA */
    if (!cmfd) {
      double step = (double)nsites / NA, u0 = U() * step;
      for (int a = 0; a < NA; a++) { int i = (int)(u0 + a * step); if (i >= nsites) i = nsites - 1; sx[a] = nx_[i]; }
    } else {
      /* weighted systematic resampling (the CMFD weights) */
      double step = fw_tot / NA, u0 = U() * step, c = 0; int i = 0;
      for (int a = 0; a < NA; a++) { double t = u0 + a * step; while (i < nsites - 1 && c + sw[i] <= t) { c += sw[i]; i++; } sx[a] = nx_[i]; }
    }
    /* shuffle so that pins are not processed in blocks (no effect on the law) */
  }
  *tgen = (now() - t0) / nact;
  for (int j = 0; j < N; j++) Rout[j] = captot[j] / *prodtot;
  *kout = ksum / kn;
  free(sx); free(nx_); free(cdf); free(cap);
}

/* ------------------------------------------------------------------ RMC */
typedef struct { double x; int d, g; double w; } Pt;
static double TTOT[G];
static inline double Tx(int g, double x) {
  int r = region_of(x, 1); if (x >= H) r = NREG - 1;
  return TC[g][r] + MAT[RMAT[r]].t[g] * (x - EDGE[r]);
}
static inline double tau_u(int g, double u) {
  double P2 = 2 * H; double q = floor(u / P2), r = u - q * P2;
  if (r < H) return 2 * q * TTOT[g] + Tx(g, r);
  return 2 * q * TTOT[g] + TTOT[g] + (TTOT[g] - Tx(g, 2 * H - r));
}
static inline double u_of(double x, int d) { return d > 0 ? x : 2 * H - x; }
/* sum over unfolded images of the kernel exp(-(tau(u)-tau(up))) of a child at (x,d) from a parent at up */
static double kern(int g, double up, double tup, double x, int d) {
  double base = u_of(x, d), P2 = 2 * H;
  double m = ceil((up - base) / P2); double u = base + m * P2; if (u <= up) u += P2;
  double s = 0;
  for (int it = 0; it < 1000; it++) {
    double dt = tau_u(g, u) - tup; if (dt > TAUMAX) break;
    s += exp(-dt); u += P2;
  }
  return s;
}
static int cmp_pt(const void *a, const void *b) {
  const double *A = a, *B = b; return (A[0] > B[0]) - (A[0] < B[0]);
}
typedef struct { double key; int idx; } KI;
static int cmp_ki(const void *a, const void *b) { const KI *A = a, *B = b; return (A->key > B->key) - (A->key < B->key); }

static int NSUB = 16;
static double *RTAB, *RCDF; static int NTAB;
static void build_rtab(double k) {
  NTAB = NREG * NSUB * G * 2; RTAB = malloc(sizeof(double) * NTAB); RCDF = malloc(sizeof(double) * NTAB);
  double tot = 0;
  for (int i = 0; i < NREG; i++) {
    double l = (EDGE[i + 1] - EDGE[i]) / NSUB;
    for (int s = 0; s < NSUB; s++) { double x = EDGE[i] + (s + 0.5) * l;
      for (int h = 0; h < G; h++) for (int dd = 0; dd < 2; dd++) { double r = fabs(residual(x, h, dd ? 1 : -1, k, i)); RTAB[((i * NSUB + s) * G + h) * 2 + dd] = r * l; tot += r * l; } }
  }
  double fl = 0.02 * tot / NTAB, c = 0;
  for (int t = 0; t < NTAB; t++) { RTAB[t] = fmax(RTAB[t], fl); c += RTAB[t]; RCDF[t] = c; }
  for (int t = 0; t < NTAB; t++) { RTAB[t] /= c; RCDF[t] /= c; }
}

typedef struct { double w; int g; double *Jb; } BXctx;
static void bank_x(int b, double tau, int d, void *c_) { BXctx *c = c_; c->Jb[b * G + c->g] += c->w * exp(-tau) * d; }
static void run_rmc(int nbpp, int nrpp, int gc, int ninact, int nact, double *Rout, double *kout, double *tgen,
                    double *wabs_out, double *captot, double *prodtot, int ctl) {
  int NB = nbpp * N, NR = nrpp * N;
  for (int g = 0; g < G; g++) TTOT[g] = TC[g][NREG];
  build_rtab(KF);
  Pt *bank = malloc(sizeof(Pt) * (NB + 2 * N + 8)), *nb = malloc(sizeof(Pt) * (NB + 2 * N + 8 + NR + 4 * NREG * G + 2 * N + 16));
  double *ch_x = malloc(sizeof(double) * (NB + 2 * N + 8)), *ch_up = malloc(sizeof(double) * (NB + 2 * N + 8)), *ch_tup = malloc(sizeof(double) * (NB + 2 * N + 8));
  int *ch_d = malloc(sizeof(int) * (NB + 2 * N + 8));
  KI *ord = malloc(sizeof(KI) * (NB + 2 * N + 8));
  int nbank = 0;
  double a = 1.0, k = KF, sf = 0, sl = 0, wsum = 0; int wn = 0;
  double *cap = calloc(N, sizeof(double));
  for (int j = 0; j < N; j++) captot[j] = 0; *prodtot = 0;
  double ksum = 0; int kn = 0;
  /* CMFD feedback (SL_CMFD=1): coarse amplitudes per pin and group, windowed first-flight tallies */
  int cmfd = getenv("SL_CMFD") ? atoi(getenv("SL_CMFD")) : 0;
  int cwin = getenv("SL_CMFD_WIN") ? atoi(getenv("SL_CMFD_WIN")) : 32;
  int cbeg = getenv("SL_CMFD_BEGIN") ? atoi(getenv("SL_CMFD_BEGIN")) : 4;
  int cact = getenv("SL_CMFD_ACTIVE") ? atoi(getenv("SL_CMFD_ACTIVE")) : 1;
  int clog = getenv("SL_CMFD_LOG") != NULL;
  int nph = NREG * G, nj = (NREG + 1) * G;
  double *phib = NULL, *Jb = NULL, *wbuf = NULL, *wsum_ = NULL, *rho = NULL; int wfill = 0, wpos = 0;
  double tcm = 0;
  if (cmfd) {
    AMP = malloc(sizeof(double) * N * G); for (int i = 0; i < N * G; i++) AMP[i] = 1.0;
    build_tj();
    phib = calloc(nph, sizeof(double)); Jb = calloc(nj, sizeof(double));
    wbuf = calloc((size_t)cwin * (nph + nj), sizeof(double)); wsum_ = calloc(nph + nj, sizeof(double));
    rho = malloc(sizeof(double) * N * G);
  }
  double *SCt = cmfd ? malloc(sizeof(double) * N * G) : NULL, *PCt = cmfd ? malloc(sizeof(double) * N) : NULL;
  double *Scur = cmfd ? malloc(sizeof(double) * N * G) : NULL;
  double rclip = getenv("SL_CMFD_CLIP") ? atof(getenv("SL_CMFD_CLIP")) : 0.2;
  int cevery = getenv("SL_CMFD_EVERY") ? atoi(getenv("SL_CMFD_EVERY")) : 1;
  double crelax = getenv("SL_CMFD_RELAX") ? atof(getenv("SL_CMFD_RELAX")) : 1.0;
  int cpin = getenv("SL_CMFD_PIN") ? atoi(getenv("SL_CMFD_PIN")) : 0;   /* 1: one factor per pin (all groups) */
  field_update();
  double t0 = now();
  for (int gen = 0; gen < ninact + nact; gen++) {
    if (gen == ninact) { t0 = now(); sf = sl = 0; tcm = 0; }
    if (cmfd) { for (int i = 0; i < nph; i++) phib[i] = 0; for (int i = 0; i < nj; i++) Jb[i] = 0; }
    for (int j = 0; j < N; j++) cap[j] = 0;
    static double *pprod = NULL, *pbirth = NULL; if (!pprod) { pprod = calloc(N, sizeof(double)); pbirth = calloc(N, sizeof(double)); }
    for (int j = 0; j < N; j++) { pprod[j] = 0; pbirth[j] = 0; }
    static double *rem = NULL, *rbirth = NULL; if (!rem) { rem = calloc((size_t)NREG * G, sizeof(double)); rbirth = calloc((size_t)NREG * G, sizeof(double)); }
    for (int i = 0; i < NREG * G; i++) { rem[i] = 0; rbirth[i] = 0; }
    TLctx tc = {0, 1.0, cap, 0, 0, 0, 1, pprod, BAL >= 3 ? rem : NULL, k, phib};
    BXctx bx = {1.0, 0, Jb};
    /* 1. bank flights: expected-value tallies and one sampled collision each */
    for (int b = 0; b < nbank; b++) {
      Pt *p = &bank[b]; tc.g = p->g; tc.w = p->w;
      double x = p->x; int d = p->d;
      if (cmfd) { bx.w = p->w; bx.g = p->g; XCB = bank_x; XCTX = &bx; }
      walk(&x, &d, p->g, TAUMAX, tl_cb, &tc);
      XCB = NULL; XCTX = NULL;
      x = p->x; d = p->d;
      walk(&x, &d, p->g, -log(U()), NULL, NULL);
      ch_x[b] = x; ch_d[b] = d;
      ch_up[b] = u_of(p->x, p->d); ch_tup[b] = tau_u(p->g, ch_up[b]);
    }
    double PB = tc.prod, AB = tc.absr;
    double f = a * XFA + PB, loss = a * AFA + AB;
    if (getenv("SL_SERIES") && gen >= ninact) fprintf(stderr, "S %d %.10g %.10g %.10g %.10g\n", gen, f, PB, a, a * CAPFA[0] + cap[0]);
    if (cmfd) {
      /* this generation's first-flight tallies per unit production: field part exact, bank part EV */
      double tq = now();
      double *row = wbuf + (size_t)wpos * (nph + nj);
      for (int i = 0; i < nph + nj; i++) wsum_[i] -= row[i];
      for (int r = 0; r < NREG; r++) for (int g = 0; g < G; g++) row[r * G + g] = (a * CFA[g][r] / MAT[RMAT[r]].t[g] + phib[r * G + g]) / f;
      for (int b = 0; b <= NREG; b++) for (int g = 0; g < G; g++) {
        double jf = 0;
        if (b % 3 == 0 && b > 0 && b < NREG) for (int i = 0; i < NREG; i++) jf += ampw(i, g) * QF[g][i] * TJ[g][(size_t)i * (NREG + 1) + b];
        row[nph + b * G + g] = (a * jf + Jb[b * G + g]) / f;
      }
      for (int i = 0; i < nph + nj; i++) wsum_[i] += row[i];
      wpos = (wpos + 1) % cwin; if (wfill < cwin) wfill++;
      tcm += now() - tq;
    }
    double fsrc_net = 0;   /* this generation's fission emission of the correction: bank births + residual, group 0 in fuel */
    if (gen >= ninact) { for (int j = 0; j < N; j++) captot[j] += a * CAPFA[j] + cap[j]; *prodtot += f; }
    sf += f; sl += loss;
    /* 2. mixture reweighting of the collision sites in groups of gc parents of one group, ordered
       along the unfolded line */
    for (int b = 0; b < nbank; b++) { ord[b].key = bank[b].g * 1e9 + ch_up[b]; ord[b].idx = b; }
    qsort(ord, nbank, sizeof(KI), cmp_ki);
    int nn = 0; double wab_before = 0, wab_after = 0;
    for (int s0 = 0; s0 < nbank; s0 += gc) {
      int s1 = s0 + gc; if (s1 > nbank) s1 = nbank;
      /* a group never mixes energy groups */
      for (int s = s0; s < s1; s++) {
        int bi = ord[s].idx; int g = bank[bi].g;
        double mnum = 0, mabs = 0;
        for (int t = s0; t < s1; t++) {
          int bj = ord[t].idx; if (bank[bj].g != g) continue;
          double kk = kern(g, ch_up[bj], ch_tup[bj], ch_x[bi], ch_d[bi]);
          mnum += bank[bj].w * kk; mabs += fabs(bank[bj].w) * kk;
        }
        double w = mabs > 0 ? fabs(bank[bi].w) * mnum / mabs : bank[bi].w;
        wab_before += fabs(bank[bi].w); wab_after += fabs(w);
        if (w == 0) continue;
        /* the collision emits (implicit capture): weight (s + nf/k)/t, group from the emission law */
        int reg = region_of(ch_x[bi], ch_d[bi]); const Mat *m = &MAT[RMAT[reg]];
        double ss = 0; for (int q2 = 0; q2 < G; q2++) ss += m->s[g][q2];
        double ef = m->nf[g] / k, et = ss + ef;
        int h, dn;
        if (U() * et < ef) {           /* fission birth: chi into group 0, isotropic */
          h = 0; dn = U() < 0.5 ? 1 : -1;
          if (RPIN[reg] >= 0) pbirth[RPIN[reg]] += w * et / m->t[g];
        } else {
          double xi = U() * ss, cs = 0; for (h = 0; h < G - 1; h++) { cs += m->s[g][h]; if (xi < cs) break; }
          dn = U() < PFWD ? ch_d[bi] : -ch_d[bi];
        }
        nb[nn].x = ch_x[bi]; nb[nn].d = dn; nb[nn].g = h; nb[nn].w = w * et / m->t[g]; nn++;
        rbirth[reg * G + h] += w * et / m->t[g];
      }
    }
    /* 3. the residual a (B(k) Q^F - Q^F), sampled from the table proposal, exact weights */
    for (int s = 0; s < NR; s++) {
      double u = U(); int lo = 0, hi = NTAB - 1;
      while (lo < hi) { int mm = (lo + hi) >> 1; if (RCDF[mm] < u) lo = mm + 1; else hi = mm; }
      int t = lo, dd = t % 2, h = (t / 2) % G, cell = t / (2 * G), reg = cell / NSUB, sub = cell % NSUB;
      int dir = dd ? 1 : -1;
      double l = (EDGE[reg + 1] - EDGE[reg]) / NSUB, x = EDGE[reg] + (sub + U()) * l;
      double r = a * residual(x, h, dir, k, reg);
      double q = RTAB[t] / l;                       /* density per unit length (this direction) */
      nb[nn].x = x; nb[nn].d = dir; nb[nn].g = h; nb[nn].w = r / (q * NR); nn++;
    }
    /* 3b. net-balanced injection: the sampled residual's net per (region, group) is replaced by its exact
       integral by a zero-mean balancing particle pair at a position independent of the samples (exact) */
    if (BAL) {
      static double *Snet = NULL; if (!Snet) Snet = calloc((size_t)NREG * G, sizeof(double));
      for (int i = 0; i < NREG * G; i++) Snet[i] = 0;
      for (int i = nn - NR; i < nn; i++) { int reg = region_of(nb[i].x, nb[i].d); Snet[reg * G + nb[i].g] += nb[i].w; }
      for (int reg = 0; reg < NREG; reg++) {
        const Mat *m = &MAT[RMAT[reg]];
        for (int h = 0; h < G; h++) {
          double I = -ampw(reg, h) * QF[h][reg];
          for (int g = 0; g < G; g++) I += (m->s[g][h] + m->chi[h] * m->nf[g] / k) / m->t[g] * CFA[g][reg];
          I *= a;
          double dw = I - Snet[reg * G + h];
          if (dw == 0) continue;
          double x = EDGE[reg] + (EDGE[reg + 1] - EDGE[reg]) * U();
          nb[nn].x = x; nb[nn].d = 1; nb[nn].g = h; nb[nn].w = 0.5 * dw; nn++;
          nb[nn].x = x; nb[nn].d = -1; nb[nn].g = h; nb[nn].w = 0.5 * dw; nn++;
        }
      }
    }
    if (BAL >= 3) {          /* every (region, group) birth net set to its expected value given the bank */
      for (int reg = 0; reg < NREG; reg++) for (int h = 0; h < G; h++) {
        double dw = rem[reg * G + h] - rbirth[reg * G + h];
        if (dw == 0) continue;
        double x = EDGE[reg] + (EDGE[reg + 1] - EDGE[reg]) * U();
        nb[nn].x = x; nb[nn].d = 1; nb[nn].g = h; nb[nn].w = 0.5 * dw; nn++;
        nb[nn].x = x; nb[nn].d = -1; nb[nn].g = h; nb[nn].w = 0.5 * dw; nn++;
      }
    } else if (BAL >= 2) {
      for (int j = 0; j < N; j++) {
        double dw = pprod[j] / k - pbirth[j];
        if (dw == 0) continue;
        int reg = 3 * j + 1; double x = EDGE[reg] + WF * U();
        nb[nn].x = x; nb[nn].d = 1; nb[nn].g = 0; nb[nn].w = 0.5 * dw; nn++;
        nb[nn].x = x; nb[nn].d = -1; nb[nn].g = 0; nb[nn].w = 0.5 * dw; nn++;
      }
    }
    if (getenv("SL_FSRC") && gen >= ninact) {
      /* the correction's fission emission net this generation: realized births + group-0 fuel injection */
      double fb = 0, fe = 0; for (int j = 0; j < N; j++) { fb += pbirth[j]; fe += pprod[j] / k; }
      fprintf(stderr, "F %d %.10g %.10g\n", gen, fb, fe);
    }
    /* 4. normalization */
    double a_old = a, k_old = k, f_old = f; (void)a_old; (void)k_old; (void)f_old;
    double an = a / f;
    for (int i = 0; i < nn; i++) nb[i].w /= f;
    a = an;
    if (gen >= ninact) { ksum += k; kn++; }
    k = sf / sl;                                   /* cumulative balance (reset at the active start) */
    /* 5. systematic comb to NB */
    double A = 0; for (int i = 0; i < nn; i++) A += fabs(nb[i].w);
    if (gen >= ninact) { wsum += A; wn++; }
    double step = A / NB, u0 = U() * step, c = 0; int out = 0, i = 0;
    for (int o = 0; o < NB && nn > 0; o++) {
      double target = u0 + o * step;
      while (i < nn - 1 && c + fabs(nb[i].w) <= target) { c += fabs(nb[i].w); i++; }
      bank[out].x = nb[i].x; bank[out].d = nb[i].d; bank[out].g = nb[i].g; bank[out].w = (nb[i].w >= 0 ? step : -step); out++;
    }
    nbank = out;
    if (cmfd == 2 && gen >= cbeg && (gen - cbeg) % cevery == 0 && (gen < ninact || cact) && wfill >= (cwin < 4 ? cwin : 4)) {
      /* fission-source rebalance as particles: this generation's fission emission per pin, field part
         a_old X_j / k plus the bank's expected-value production, is moved to the coarse solution's
         fission-source shape by a zero-net set of fission-shaped particles (uniform in the fuel, group 0,
         both directions); the field is not changed */
      double tq = now(), kc = 0;
      if (cmfd_solve(wsum_, wsum_ + nph, k, SCt, PCt, &kc)) {
        double c1 = 0, c2 = 0, *cur = Scur;
        for (int j = 0; j < N; j++) { cur[j] = (a_old * XFAP[j] + pprod[j]) / (k_old * f_old); c1 += cur[j]; c2 += PCt[j]; }
        double dm = 0;
        for (int j = 0; j < N; j++) {
          double dw = PCt[j] * (c1 / c2) - cur[j];
          if (cur[j] > 0) dw = fmin(fmax(dw, -rclip * cur[j]), rclip * cur[j]);
          dw *= crelax;
          dm = fmax(dm, fabs(dw) / (cur[j] > 0 ? cur[j] : 1));
          if (dw == 0) continue;
          double x = EDGE[3 * j + 1] + WF * U();
          bank[nbank].x = x; bank[nbank].d = 1; bank[nbank].g = 0; bank[nbank].w = 0.5 * dw; nbank++;
          bank[nbank].x = x; bank[nbank].d = -1; bank[nbank].g = 0; bank[nbank].w = 0.5 * dw; nbank++;
        }
        if (clog) fprintf(stderr, "C %d kc %.6f k %.6f max|d|/src %.3e\n", gen, kc, k, dm);
      }
      tcm += now() - tq;
    }
    if (cmfd == 1 && gen >= cbeg && (gen - cbeg) % cevery == 0 && (gen < ninact || cact) && wfill >= (cwin < 4 ? cwin : 4)) {
      double tq = now(), kc = 0;
      if (cmfd_solve(wsum_, wsum_ + nph, k, SCt, PCt, &kc)) {
        /* the current emission per (pin, group): the field part and the bank's net weight */
        for (int j = 0; j < N; j++) for (int g = 0; g < G; g++) {
          double q = 0; for (int r = 3 * j; r < 3 * j + 3; r++) q += QF[g][r];
          Scur[j * G + g] = a * AMP[j * G + g] * q;
        }
        for (int b = 0; b < nbank; b++) { int pin = region_of(bank[b].x, bank[b].d) / 3; Scur[pin * G + bank[b].g] += bank[b].w; }
        double s1 = 0, s2 = 0; for (int i = 0; i < N * G; i++) { s1 += Scur[i]; s2 += SCt[i]; }
        if (cpin) for (int j = 0; j < N; j++) { double a1 = 0, a2 = 0; for (int g = 0; g < G; g++) { a1 += Scur[j * G + g]; a2 += SCt[j * G + g]; }
          for (int g = 0; g < G; g++) { Scur[j * G + g] = a1; SCt[j * G + g] = a2; } }
        double dm = 0;
        for (int i = 0; i < N * G; i++) {
          double r_ = Scur[i] > 0 ? SCt[i] * (s1 / s2) / Scur[i] : 1.0;
          if (cpin) { /* totals per pin were copied to every group: s1, s2 count each pin G times, the ratio is unchanged */ }
          r_ = pow(r_, crelax);
          r_ = fmin(fmax(r_, 1.0 - rclip), 1.0 + rclip);
          rho[i] = r_; AMP[i] *= r_; dm = fmax(dm, fabs(r_ - 1));
        }
        for (int b = 0; b < nbank; b++) { int pin = region_of(bank[b].x, bank[b].d) / 3; bank[b].w *= rho[pin * G + bank[b].g]; }
        field_update();
        if (clog) fprintf(stderr, "C %d kc %.6f k %.6f max|rho-1| %.3e A0 %.5f\n", gen, kc, k, dm, AMP[0]);
      } else if (clog) fprintf(stderr, "C %d solve failed\n", gen);
      tcm += now() - tq;
    }
    (void)wab_before; (void)wab_after; (void)ctl;
  }
  *tgen = (now() - t0) / nact;
  for (int j = 0; j < N; j++) Rout[j] = captot[j] / *prodtot;
  *kout = ksum / kn; *wabs_out = wsum / wn;
  free(bank); free(nb); free(ch_x); free(ch_up); free(ch_tup); free(ch_d); free(ord); free(cap);
}

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: sizelab analog|rmc|field N SEED [npp nact ninact nbpp nrpp gc nf_th]\n"); return 1; }
  const char *mode = argv[1]; N = atoi(argv[2]); unsigned long long sd = strtoull(argv[3], 0, 10);
  int npp = argc > 4 ? atoi(argv[4]) : 500, nact = argc > 5 ? atoi(argv[5]) : 200, ninact = argc > 6 ? atoi(argv[6]) : 20;
  int nbpp = argc > 7 ? atoi(argv[7]) : 1000, nrpp = argc > 8 ? atoi(argv[8]) : 200, gc = argc > 9 ? atoi(argv[9]) : 16;
  double nf_th = argc > 10 ? atof(argv[10]) : 1.4;
  PFWD = argc > 11 ? atof(argv[11]) : 0.5;
  BAL = argc > 12 ? atoi(argv[12]) : 0;
  seed(sd);
  materials(nf_th); geometry();
  double tb = now(); build_cp();
  char fm[256]; snprintf(fm, 256, "fm_%d.bin", N);
  field_solve(strcmp(mode, "field") == 0 ? fm : NULL);
  double tf = now() - tb;
  double *R = calloc(N, sizeof(double)), *ct = calloc(N, sizeof(double)), k = 0, t = 0, w = 0, pt = 0;
  if (!strcmp(mode, "analog")) run_analog(npp, ninact, nact, R, &k, &t, ct, &pt);
  else if (!strcmp(mode, "rmc")) run_rmc(nbpp, nrpp, gc, ninact, nact, R, &k, &t, &w, ct, &pt, 0);
  printf("{\"mode\":\"%s\",\"N\":%d,\"seed\":%llu,\"kF\":%.10f,\"k\":%.10f,\"t_gen\":%.6g,\"t_field\":%.4g,\"W_abs\":%.6g,\"nact\":%d,\"R\":[",
         mode, N, sd, KF, k, t, tf, w, nact);
  for (int j = 0; j < N; j++) printf("%s%.10g", j ? "," : "", R[j]);
  printf("],\"capF\":[");
  for (int j = 0; j < N; j++) printf("%s%.10g", j ? "," : "", CAPF[j]);
  printf("]}\n");
  return 0;
}
