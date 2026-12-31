// Characteristic sweeps for the snapshot low order (snap_field.py): straight rays through the unfolded periodic lattice
// of a square cell with a centred fuel cylinder, regions = square mesh x (moderator | fuel rings).
//   gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC sweep.c -o sweep.so -lm
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double P; int n; int nr; const double* rr; const int32_t* mod; const int32_t* fuel; } Geo;
// mod[cell]: region of the cell's moderator part; fuel[cell * nr + ring]: region of the cell's part in a ring (or -1)

typedef struct { int32_t* reg; float* len; int64_t n, cap; } Seg;
static void push(Seg* s, int32_t r, double l)
{
  if (l <= 1e-12) return;
  if (s->n && s->reg[s->n - 1] == r) { s->len[s->n - 1] += (float)l; return; }
  if (s->n == s->cap) {
    s->cap = s->cap ? 2 * s->cap : 4096;
    s->reg = realloc(s->reg, s->cap * sizeof(int32_t)); s->len = realloc(s->len, s->cap * sizeof(float));
  }
  s->reg[s->n] = r; s->len[s->n++] = (float)l;
}

// segments (projected lengths / sin theta) of one ray of total length T
static void trace(const Geo* g, double x, double y, double ph, double mu, double T, Seg* s)
{
  const double st = sqrt(1 - mu * mu), c = cos(ph), d = sin(ph), h = g->P / g->n, half = 0.5 * g->P;
  s->n = 0;
  double T2 = T * st, t = 0;                 // projected
  // position in the lattice cell; the mesh indices are carried, never recomputed from a position on a face
  int ix = (int)floor((x + half) / h), iy = (int)floor((y + half) / h);
  if (ix < 0) ix = 0; if (ix >= g->n) ix = g->n - 1; if (iy < 0) iy = 0; if (iy >= g->n) iy = g->n - 1;
  while (t < T2) {
    double tx = c > 0 ? ((ix + 1) * h - half - x) / c : c < 0 ? (ix * h - half - x) / c : 1e30;
    double ty = d > 0 ? ((iy + 1) * h - half - y) / d : d < 0 ? (iy * h - half - y) / d : 1e30;
    if (tx < 0) tx = 0; if (ty < 0) ty = 0;
    double dt = tx < ty ? tx : ty;
    const int last = t + dt >= T2;
    if (last) dt = T2 - t;
    const int cell = iy * g->n + ix;
    double cut[2 * 64 + 2]; int nc = 0;
    const double b = x * c + y * d, r2 = x * x + y * y;
    for (int k = 0; k < g->nr; ++k) {
      double D = b * b - (r2 - g->rr[k] * g->rr[k]);
      if (D <= 0) continue;
      D = sqrt(D);
      const double t1 = -b - D, t2 = -b + D;
      if (t1 > 0 && t1 < dt) cut[nc++] = t1;
      if (t2 > 0 && t2 < dt) cut[nc++] = t2;
    }
    for (int i = 1; i < nc; ++i) { double v = cut[i]; int j = i - 1; while (j >= 0 && cut[j] > v) { cut[j + 1] = cut[j]; --j; } cut[j + 1] = v; }
    double a = 0;
    for (int i = 0; i <= nc; ++i) {
      const double e = i < nc ? cut[i] : dt, m = 0.5 * (a + e), rm = sqrt(fmax(0., r2 + 2 * m * b + m * m));
      int r = g->mod[cell];
      if (rm < g->rr[g->nr - 1]) { int k = 0; while (rm >= g->rr[k]) ++k; r = g->fuel[cell * g->nr + k]; }
      if (r < 0) r = g->mod[cell] >= 0 ? g->mod[cell] : g->fuel[cell * g->nr + g->nr - 1];   // a sliver of round-off at the rim
      push(s, r, (e - a) / st);
      a = e;
    }
    if (last) break;
    t += dt;
    if (tx <= dt) {
      x = c > 0 ? (ix + 1) * h - half : ix * h - half; ix += c > 0 ? 1 : -1;
      if (ix == g->n) { ix = 0; x = -half; } else if (ix < 0) { ix = g->n - 1; x = half; }
    } else x += dt * c;
    if (ty <= dt) {
      y = d > 0 ? (iy + 1) * h - half : iy * h - half; iy += d > 0 ? 1 : -1;
      if (iy == g->n) { iy = 0; y = -half; } else if (iy < 0) { iy = g->n - 1; y = half; }
    } else y += dt * d;
  }
}

#define NM 6
static void ylm(double ph, double mu, double* Y)
{
  const double s = sqrt(1 - mu * mu), ux = s * cos(ph), uy = s * sin(ph);
  Y[0] = 1; Y[1] = ux; Y[2] = uy; Y[3] = ux * ux - 1. / 3; Y[4] = uy * uy - 1. / 3; Y[5] = ux * uy;
}

// moments of the angular flux (times 4 pi) per region: I [R][NM][E], len [R], A [R][NM] = sum of Y len
// source of psi-hat: q0 + 3 (q1x ux + q1y uy) + 7.5 (a xx' + b yy' + 2 c xy + (-a-b) zz'), q [R][NM][E]
void sweep(double P, int n, int nr, const double* rr, const int32_t* mod, const int32_t* fuel, int R, const int32_t* mat, int nE,
  const double* st, const double* q, int64_t nray, const double* ray, double dead, double act, double* I, double* len, double* A)
{
  const Geo g = {P, n, nr, rr, mod, fuel};
#pragma omp parallel
  {
    Seg s = {0};
    double* psi = malloc(nE * sizeof(double)), *T = malloc(nE * sizeof(double)), *S = malloc(nE * sizeof(double));
    double* Il = calloc((size_t)R * NM * nE, sizeof(double)), *ll = calloc(R, sizeof(double)), *Al = calloc((size_t)R * NM, sizeof(double));
#pragma omp for schedule(dynamic, 8)
    for (int64_t i = 0; i < nray; ++i) {
      const double* w = ray + 4 * i;
      trace(&g, w[0], w[1], w[2], w[3], dead + act, &s);
      double Y[NM]; ylm(w[2], w[3], Y);
      const double c1 = 3 * Y[1], c2 = 3 * Y[2], zz = w[3] * w[3] - 1. / 3;
      const double ca = 7.5 * (Y[3] - zz), cb = 7.5 * (Y[4] - zz), cc = 15 * Y[5];
      memset(psi, 0, nE * sizeof(double));
      double d = 0;
      for (int64_t k = 0; k < s.n; ++k) {
        const int r = s.reg[k]; const double l = s.len[k];
        const double* sg = st + (size_t)mat[r] * nE; const double* qr = q + (size_t)r * NM * nE;
        for (int e = 0; e < nE; ++e)
          S[e] = (qr[e] + c1 * qr[nE + e] + c2 * qr[2 * nE + e] + ca * qr[3 * nE + e] + cb * qr[4 * nE + e] + cc * qr[5 * nE + e]) / sg[e];
        if (d < dead) {
          for (int e = 0; e < nE; ++e) psi[e] = S[e] + (psi[e] - S[e]) * exp(-sg[e] * l);
        } else {
          for (int e = 0; e < nE; ++e) {
            const double x = exp(-sg[e] * l), dp = psi[e] - S[e];
            T[e] = S[e] * l + dp * (1 - x) / sg[e];
            psi[e] = S[e] + dp * x;
          }
          double* o = Il + (size_t)r * NM * nE;
          for (int m = 0; m < NM; ++m) { const double y = Y[m]; double* om = o + (size_t)m * nE; for (int e = 0; e < nE; ++e) om[e] += y * T[e]; Al[r * NM + m] += y * l; }
          ll[r] += l;
        }
        d += l;
      }
    }
#pragma omp critical
    {
      for (size_t j = 0; j < (size_t)R * NM * nE; ++j) I[j] += Il[j];
      for (int j = 0; j < R; ++j) len[j] += ll[j];
      for (int j = 0; j < R * NM; ++j) A[j] += Al[j];
    }
    free(psi); free(T); free(S); free(Il); free(ll); free(Al); free(s.reg); free(s.len);
  }
}

// training integrals: per ray, the track integrals summed over random groups of regions grp[ray * R + r] in [0, ng): T [nray * ng][nE]
void train(double P, int n, int nr, const double* rr, const int32_t* mod, const int32_t* fuel, int R, const int32_t* mat, int nE,
  const double* st, const double* q, int64_t nray, const double* ray, double dead, double act, int ng, const int32_t* grp, double* T)
{
  const Geo g = {P, n, nr, rr, mod, fuel};
#pragma omp parallel
  {
    Seg s = {0};
    double* psi = malloc(nE * sizeof(double));
#pragma omp for schedule(dynamic, 1)
    for (int64_t i = 0; i < nray; ++i) {
      const double* w = ray + 4 * i;
      trace(&g, w[0], w[1], w[2], w[3], dead + act, &s);
      double Y[NM]; ylm(w[2], w[3], Y);
      const double c1 = 3 * Y[1], c2 = 3 * Y[2], zz = w[3] * w[3] - 1. / 3;
      const double ca = 7.5 * (Y[3] - zz), cb = 7.5 * (Y[4] - zz), cc = 15 * Y[5];
      memset(psi, 0, nE * sizeof(double));
      double d = 0;
      for (int64_t k = 0; k < s.n; ++k) {
        const int r = s.reg[k]; const double l = s.len[k];
        const double* sg = st + (size_t)mat[r] * nE; const double* qr = q + (size_t)r * NM * nE;
        double* o = T + ((size_t)i * ng + grp[i * R + r]) * nE;
        const double on = d < dead ? 0 : 1;
        for (int e = 0; e < nE; ++e) {
          const double Q = (qr[e] + c1 * qr[nE + e] + c2 * qr[2 * nE + e] + ca * qr[3 * nE + e] + cb * qr[4 * nE + e] + cc * qr[5 * nE + e]) / sg[e];
          const double x = exp(-sg[e] * l), dp = psi[e] - Q;
          o[e] += on * (Q * l + dp * (1 - x) / sg[e]);
          psi[e] = Q + dp * x;
        }
        d += l;
      }
    }
    free(psi); free(s.reg); free(s.len);
  }
}

// the same training integrals for several sources at once: source s = q * mask_s[region] * f_s[E], T [ns][nray * ng][nE]
void train_multi(double P, int n, int nr, const double* rr, const int32_t* mod, const int32_t* fuel, int R, const int32_t* mat, int nE,
  const double* st, const double* q, int64_t nray, const double* ray, double dead, double act, int ng, const int32_t* grp,
  int ns, const int32_t* mask, const double* f, double* T)
{
  const Geo g = {P, n, nr, rr, mod, fuel};
#pragma omp parallel
  {
    Seg s = {0};
    double* psi = malloc((size_t)ns * nE * sizeof(double)), *x = malloc(nE * sizeof(double)), *Q = malloc(nE * sizeof(double)), *W = malloc(nE * sizeof(double));
#pragma omp for schedule(dynamic, 1)
    for (int64_t i = 0; i < nray; ++i) {
      const double* w = ray + 4 * i;
      trace(&g, w[0], w[1], w[2], w[3], dead + act, &s);
      double Y[NM]; ylm(w[2], w[3], Y);
      const double c1 = 3 * Y[1], c2 = 3 * Y[2], zz = w[3] * w[3] - 1. / 3;
      const double ca = 7.5 * (Y[3] - zz), cb = 7.5 * (Y[4] - zz), cc = 15 * Y[5];
      memset(psi, 0, (size_t)ns * nE * sizeof(double));
      double d = 0;
      for (int64_t k = 0; k < s.n; ++k) {
        const int r = s.reg[k]; const double l = s.len[k];
        const double* sg = st + (size_t)mat[r] * nE; const double* qr = q + (size_t)r * NM * nE;
        const double on = d < dead ? 0 : 1;
        for (int e = 0; e < nE; ++e) {
          x[e] = exp(-sg[e] * l);
          W[e] = (1 - x[e]) / sg[e];
          Q[e] = (qr[e] + c1 * qr[nE + e] + c2 * qr[2 * nE + e] + ca * qr[3 * nE + e] + cb * qr[4 * nE + e] + cc * qr[5 * nE + e]) / sg[e];
        }
        for (int j = 0; j < ns; ++j) {
          double* p = psi + (size_t)j * nE; double* o = T + ((size_t)j * nray * ng + i * ng + grp[i * R + r]) * nE; const double* fj = f + (size_t)j * nE;
          if (mask[j * R + r])
            for (int e = 0; e < nE; ++e) { const double S = Q[e] * fj[e], dp = p[e] - S; o[e] += on * (S * l + dp * W[e]); p[e] = S + dp * x[e]; }
          else
            for (int e = 0; e < nE; ++e) { o[e] += on * p[e] * W[e]; p[e] *= x[e]; }
        }
        d += l;
      }
    }
    free(psi); free(x); free(Q); free(W); free(s.reg); free(s.len);
  }
}

// ---- the energy march (march.py): the rays are traced once and swept for one block of energies after another
typedef struct { int64_t nray; int64_t* off; int32_t* reg; float* len; double* Y; } Tracks;

Tracks* tracks_new(double P, int n, int nr, const double* rr, const int32_t* mod, const int32_t* fuel, int64_t nray, const double* ray, double T)
{
  const Geo g = {P, n, nr, rr, mod, fuel};
  Tracks* t = malloc(sizeof(Tracks));
  t->nray = nray; t->off = calloc(nray + 1, sizeof(int64_t)); t->Y = malloc(nray * 7 * sizeof(double));
  Seg* s = calloc(nray, sizeof(Seg));
#pragma omp parallel for schedule(dynamic, 8)
  for (int64_t i = 0; i < nray; ++i) {
    const double* w = ray + 4 * i;
    trace(&g, w[0], w[1], w[2], w[3], T, s + i);
    ylm(w[2], w[3], t->Y + 7 * i); t->Y[7 * i + 6] = w[3] * w[3] - 1. / 3;
  }
  for (int64_t i = 0; i < nray; ++i) t->off[i + 1] = t->off[i] + s[i].n;
  t->reg = malloc(t->off[nray] * sizeof(int32_t)); t->len = malloc(t->off[nray] * sizeof(float));
  for (int64_t i = 0; i < nray; ++i) {
    memcpy(t->reg + t->off[i], s[i].reg, s[i].n * sizeof(int32_t)); memcpy(t->len + t->off[i], s[i].len, s[i].n * sizeof(float));
    free(s[i].reg); free(s[i].len);
  }
  free(s);
  return t;
}

void tracks_free(Tracks* t) { free(t->off); free(t->reg); free(t->len); free(t->Y); free(t); }

// as sweep(), on stored tracks that begin with the flux psi0[nE]
void tracks_sweep(const Tracks* t, int R, const int32_t* mat, int nE, const double* st, const double* q, const double* psi0, double dead, double* I, double* len, double* A)
{
#pragma omp parallel
  {
    double* psi = malloc(nE * sizeof(double)), *S = malloc(nE * sizeof(double)), *D = malloc(nE * sizeof(double));
    double* Il = calloc((size_t)R * NM * nE, sizeof(double)), *ll = calloc(R, sizeof(double)), *Al = calloc((size_t)R * NM, sizeof(double));
#pragma omp for schedule(dynamic, 8)
    for (int64_t i = 0; i < t->nray; ++i) {
      const double* Y = t->Y + 7 * i; const double zz = Y[6];
      const double c1 = 3 * Y[1], c2 = 3 * Y[2], ca = 7.5 * (Y[3] - zz), cb = 7.5 * (Y[4] - zz), cc = 15 * Y[5];
      memcpy(psi, psi0, nE * sizeof(double));
      double d = 0;
      for (int64_t k = t->off[i]; k < t->off[i + 1]; ++k) {
        const int r = t->reg[k]; const double l = t->len[k];
        const double* sg = st + (size_t)mat[r] * nE; const double* qr = q + (size_t)r * NM * nE;
        if (d < dead) {
          for (int e = 0; e < nE; ++e) {
            const double Q = (qr[e] + c1 * qr[nE + e] + c2 * qr[2 * nE + e] + ca * qr[3 * nE + e] + cb * qr[4 * nE + e] + cc * qr[5 * nE + e]) / sg[e];
            psi[e] = Q + (psi[e] - Q) * exp(-sg[e] * l);
          }
        } else {
          for (int e = 0; e < nE; ++e) {
            const double Q = (qr[e] + c1 * qr[nE + e] + c2 * qr[2 * nE + e] + ca * qr[3 * nE + e] + cb * qr[4 * nE + e] + cc * qr[5 * nE + e]) / sg[e];
            const double x = exp(-sg[e] * l), dp = psi[e] - Q;
            D[e] = Q * l + dp * (1 - x) / sg[e];
            psi[e] = Q + dp * x;
          }
          double* o = Il + (size_t)r * NM * nE;
          for (int m = 0; m < NM; ++m) { const double y = Y[m]; double* om = o + (size_t)m * nE; for (int e = 0; e < nE; ++e) om[e] += y * D[e]; Al[r * NM + m] += y * l; }
          ll[r] += l;
        }
        d += l;
      }
    }
#pragma omp critical
    {
      for (size_t j = 0; j < (size_t)R * NM * nE; ++j) I[j] += Il[j];
      for (int j = 0; j < R; ++j) len[j] += ll[j];
      for (int j = 0; j < R * NM; ++j) A[j] += Al[j];
    }
    free(psi); free(S); free(D); free(Il); free(ll); free(Al);
  }
}

// first-flight track integrals per ray in the regions with grp = 1 (F) and elsewhere (M), [nray][nE], over a path act that
// starts at the ray's point; the flux there comes from a path of length dead upstream, begun with the flux psi0[nE]. With the
// point on the scored path the integrals are smooth functions of the ray's coordinates, which quasi-random points need.
void first_flight(double P, int n, int nr, const double* rr, const int32_t* mod, const int32_t* fuel, int R, const int32_t* mat, int nE,
  const double* st, const double* q, const double* psi0, int64_t nray, const double* ray, double dead, double act, double* M, double* F)
{
  const Geo g = {P, n, nr, rr, mod, fuel};
#pragma omp parallel
  {
    Seg s = {0};
    double* psi = malloc(nE * sizeof(double));
#pragma omp for schedule(dynamic, 16)
    for (int64_t i = 0; i < nray; ++i) {
      const double* w = ray + 4 * i;
      const double sq = sqrt(1 - w[3] * w[3]), half = 0.5 * P;
      double x = w[0] - dead * sq * cos(w[2]) + half, y = w[1] - dead * sq * sin(w[2]) + half;
      x -= P * floor(x / P); y -= P * floor(y / P);
      trace(&g, x - half, y - half, w[2], w[3], dead + act, &s);
      double Y[NM]; ylm(w[2], w[3], Y);
      const double c1 = 3 * Y[1], c2 = 3 * Y[2], zz = w[3] * w[3] - 1. / 3;
      const double ca = 7.5 * (Y[3] - zz), cb = 7.5 * (Y[4] - zz), cc = 15 * Y[5];
      memcpy(psi, psi0, nE * sizeof(double));
      double d = 0;
      for (int64_t k = 0; k < s.n; ++k) {
        const int r = s.reg[k];
        double l = s.len[k];
        const double* sg = st + (size_t)mat[r] * nE; const double* qr = q + (size_t)r * NM * nE;
        double* o = (mat[r] == 1 ? F : M) + (size_t)i * nE;
        for (int part = 0; part < 2; ++part) {            // upstream part, scored part
          const double a = part ? (d >= dead ? l : 0) : (d < dead ? (d + l <= dead ? l : dead - d) : 0);
          if (!(a > 0)) continue;
          for (int e = 0; e < nE; ++e) {
            const double Q = (qr[e] + c1 * qr[nE + e] + c2 * qr[2 * nE + e] + ca * qr[3 * nE + e] + cb * qr[4 * nE + e] + cc * qr[5 * nE + e]) / sg[e];
            const double z = exp(-sg[e] * a), dp = psi[e] - Q;
            o[e] += part * (Q * a + dp * (1 - z) / sg[e]);
            psi[e] = Q + dp * z;
          }
          d = part ? d + a : (d + a >= dead * (1 - 1e-13) ? dead : d + a);
          l -= a;
        }
      }
    }
    free(psi); free(s.reg); free(s.len);
  }
}

// as first_flight, summed over the rays by region: I[ng][nE] and the lengths len[ng], for the regions with g[r] >= 0
void first_flight_regions(double P, int n, int nr, const double* rr, const int32_t* mod, const int32_t* fuel, int R, const int32_t* mat, int nE,
  const double* st, const double* q, const double* psi0, int64_t nray, const double* ray, double dead, double act, const int32_t* grp, int ng, double* I, double* len)
{
  const Geo g = {P, n, nr, rr, mod, fuel};
#pragma omp parallel
  {
    Seg s = {0};
    double* psi = malloc(nE * sizeof(double)); double* o = calloc((size_t)ng * nE, sizeof(double)); double* ln = calloc(ng, sizeof(double));
#pragma omp for schedule(dynamic, 16)
    for (int64_t i = 0; i < nray; ++i) {
      const double* w = ray + 4 * i;
      const double sq = sqrt(1 - w[3] * w[3]), half = 0.5 * P;
      double x = w[0] - dead * sq * cos(w[2]) + half, y = w[1] - dead * sq * sin(w[2]) + half;
      x -= P * floor(x / P); y -= P * floor(y / P);
      trace(&g, x - half, y - half, w[2], w[3], dead + act, &s);
      double Y[NM]; ylm(w[2], w[3], Y);
      const double c1 = 3 * Y[1], c2 = 3 * Y[2], zz = w[3] * w[3] - 1. / 3;
      const double ca = 7.5 * (Y[3] - zz), cb = 7.5 * (Y[4] - zz), cc = 15 * Y[5];
      memcpy(psi, psi0, nE * sizeof(double));
      double d = 0;
      for (int64_t k = 0; k < s.n; ++k) {
        const int r = s.reg[k], u = grp[r];
        double l = s.len[k];
        const double* sg = st + (size_t)mat[r] * nE; const double* qr = q + (size_t)r * NM * nE;
        for (int part = 0; part < 2; ++part) {
          const double a = part ? (d >= dead ? l : 0) : (d < dead ? (d + l <= dead ? l : dead - d) : 0);
          if (!(a > 0)) continue;
          double* oe = o + (size_t)(u < 0 ? 0 : u) * nE; const double on = part && u >= 0;
          for (int e = 0; e < nE; ++e) {
            const double Q = (qr[e] + c1 * qr[nE + e] + c2 * qr[2 * nE + e] + ca * qr[3 * nE + e] + cb * qr[4 * nE + e] + cc * qr[5 * nE + e]) / sg[e];
            const double z = exp(-sg[e] * a), dp = psi[e] - Q;
            oe[e] += on * (Q * a + dp * (1 - z) / sg[e]);
            psi[e] = Q + dp * z;
          }
          if (on) ln[u] += a;
          d = part ? d + a : (d + a >= dead * (1 - 1e-13) ? dead : d + a);
          l -= a;
        }
      }
    }
#pragma omp critical
    {
      for (size_t j = 0; j < (size_t)ng * nE; ++j) I[j] += o[j];
      for (int j = 0; j < ng; ++j) len[j] += ln[j];
    }
    free(psi); free(o); free(ln); free(s.reg); free(s.len);
  }
}
