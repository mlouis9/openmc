// The full scattering residual r = K T Q - Q of a frozen field at given states, by continuous-energy backward lines.
//   gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC fastres.c -o fastres.so -lm
// Geometry: a periodic box of pins on a square pitch, regions = square mesh x (moderator | fuel rings), as in snapfield/sweep.c.
// Material 0 is outside the cylinders, every cylinder has its own. The emission Q (flat in every energy bin and region, with its first and second angular moments) and the
// approximate flux that closes the lines are tables over the regions' representatives under the cell's eight symmetries.
// Units: 4 pi times the angular flux or emission per unit energy and solid angle.
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  double L[2], p; int32_t N[2], nl, nr; const double* rr; const int32_t *mod, *fuel; int32_t R; const int32_t *mat, *rep, *op;   // geometry: sides,
                                                                                           // pitch, mesh cells of the box and across a pin
  int32_t ncls; const int32_t* cls;                                                        // classes of the regions: what lines() tells apart as sources
  int32_t np[2], nmat, alike; const int32_t* ptype;                                        // pins of the box, materials, whether all pins are, the material of each
  const double* ug; int32_t un; double u0, du; const int32_t* uh; int32_t hn; const float *st, *ss;       // cross sections: st [nmat][un], ss [nn][un]
  int32_t nn; const double* A; const int32_t *nm, *br;                                     // nuclides: mass ratio, material, branch (-1: the second
                                                                                           // incident energy of a nuclide lighter than the neutron)
  const double *aE, *amu, *ap; const int32_t *aoff, *arow; const double* aiso;             // angular laws (below aiso[k] isotropic)
  const double* be; int32_t nb; const int32_t* bh; int32_t nrep; const double* bc;         // bins of the emission and their hash; inside a bin Q_s and the flux go as bc / E
  const float *qs, *qf, *fl;                                                               // [nb][6][nrep], [nb][nrep], [nb][6][nrep]: Q_s, Q_f, flux
  double tau, prest;                                                                       // optical depth of a line, probability of its rest
  const float *ct, *cs, *cl; int32_t cn; double cu0, cdu; int32_t ln; double ldu;          // control: [cn][nmat][2] totals and Q / total by material, combined for this
                                                                                           // call; [nn][cn] scattering; [nn][ln][AN] twice the angular density on a coarse grid
} Ctx;

static inline double rnd(uint64_t* s) { uint64_t z = (*s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return ((z ^ (z >> 31)) >> 11) * 0x1.0p-53; }
static inline int locate(const double* g, int n, const int32_t* h, double u0, double du, int hn, double E)
{
  int k = (int)((log(E) - u0) / du); if (k < 0) k = 0; if (k > hn - 2) k = hn - 2;
  int a = h[k], b = h[k + 1] + 1; if (b > n - 1) b = n - 1;
  while (b - a > 1) { const int m = (a + b) >> 1; if (g[m] <= E) a = m; else b = m; }
  return a;
}

// exp(x) for x <= 0: ex with a relative error of 4e-6 (for the control, where any function will do), ex5 with 7e-8
static inline float ex5(float x)
{
  x *= 1.44269504f; x = x > -120.f ? x : -120.f;
  const float f0 = floorf(x), f = x - f0; union { int32_t i; float f; } u; u.i = ((int32_t)f0 + 127) << 23;
  return u.f * (0.99999994f + f * (0.69315308f + f * (0.24015361f + f * (0.055826318f + f * (0.0089893397f + f * 0.0018775767f)))));
}
static inline float ex(float x)
{
  x *= 1.44269504f; x = x > -120.f ? x : -120.f;
  const float f0 = floorf(x), f = x - f0; union { int32_t i; float f; } u; u.i = ((int32_t)f0 + 127) << 23;
  return u.f * (1.0000026f + f * (0.69300383f + f * (0.24144276f + f * (0.052011464f + f * 0.013534167f))));
}

#define AN 65
#define SMAX 6000
typedef struct { int n; float len[SMAX]; int32_t reg[SMAX]; double x, y; int ix, iy; } Line;
// segments from (x, y) along the direction (c, d) (projected, unit), over the projected length T; resumes from L
static void walk(const Ctx* g, Line* L, double c, double d, double st, double T)
{
  const double h = g->p / g->nl, half = 0.5 * g->L[0], haly = 0.5 * g->L[1], ist = 1 / st, rf = g->rr[g->nr - 1]; const int nx = g->N[0], ny = g->N[1];
  double x = L->x, y = L->y, t = 0; int ix = L->ix, iy = L->iy, n = 0;
  const double ic = fabs(c) > 1e-14 ? 1 / c : 1e30, id = fabs(d) > 1e-14 ? 1 / d : 1e30;
  while (n < SMAX - 70) {
    double tx = c > 0 ? ((ix + 1) * h - half - x) * ic : c < 0 ? (ix * h - half - x) * ic : 1e30;
    double ty = d > 0 ? ((iy + 1) * h - haly - y) * id : d < 0 ? (iy * h - haly - y) * id : 1e30;
    tx = tx < 0 ? 0 : tx; ty = ty < 0 ? 0 : ty;
    double dt = tx < ty ? tx : ty;
    const int last = t + dt >= T;
    if (last) dt = T - t;
    const int cell = iy * nx + ix, md = g->mod[cell];
    int touches = 0;
    for (int k = 0; k < g->nr; ++k) touches |= g->fuel[cell * g->nr + k] >= 0;
    if (!touches) { L->len[n] = (float)(dt * ist); L->reg[n] = md; n += dt > 1e-12; }
    else {
      double cut[2 * 16 + 2]; int nc = 0;
      const double xl = x + half - (ix / g->nl + 0.5) * g->p, yl = y + haly - (iy / g->nl + 0.5) * g->p;          // from the pin's axis
      const double b = xl * c + yl * d, r2 = xl * xl + yl * yl;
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
        int r = md;
        if (rm < rf) { int k = 0; while (rm >= g->rr[k]) ++k; r = g->fuel[cell * g->nr + k]; }
        if (r < 0) r = md >= 0 ? md : g->fuel[cell * g->nr + g->nr - 1];
        if (e - a > 1e-12) { L->len[n] = (float)((e - a) * ist); L->reg[n++] = r; }
        a = e;
      }
    }
    if (last) { x += dt * c; y += dt * d; break; }
    t += dt;
    if (tx <= dt) {
      x = c > 0 ? (ix + 1) * h - half : ix * h - half; ix += c > 0 ? 1 : -1;
      if (ix == nx) { ix = 0; x = -half; } else if (ix < 0) { ix = nx - 1; x = half; }
    } else x += dt * c;
    if (ty <= dt) {
      y = d > 0 ? (iy + 1) * h - haly : iy * h - haly; iy += d > 0 ? 1 : -1;
      if (iy == ny) { iy = 0; y = -haly; } else if (iy < 0) { iy = ny - 1; y = haly; }
    } else y += dt * d;
  }
  L->x = x; L->y = y; L->ix = ix; L->iy = iy; L->n = n;
}
static inline void at(const Ctx* g, Line* L, double x, double y)
{
  const double h = g->p / g->nl; const int nx = g->N[0], ny = g->N[1];
  int ix = (int)floor((x + 0.5 * g->L[0]) / h), iy = (int)floor((y + 0.5 * g->L[1]) / h);
  L->ix = ix < 0 ? 0 : ix >= nx ? nx - 1 : ix; L->iy = iy < 0 ? 0 : iy >= ny ? ny - 1 : iy; L->x = x; L->y = y;
}

// weights of the six stored moments for a direction, for each of the eight symmetries (snap_field.Cell.maps' order: swap, fx, fy)
static void weights(const double* W, float C[8][6])
{
  const double zz = W[2] * W[2] - 1. / 3;
  for (int o = 0; o < 8; ++o) {
    const int sw = o >> 2; const double fx = o & 2 ? -1 : 1, fy = o & 1 ? -1 : 1;
    const double xx = W[0] * W[0] - 1. / 3 - zz, yy = W[1] * W[1] - 1. / 3 - zz;
    // region = op(rep): m1 = sx Y_a, m2 = sy Y_b, m3 = Y_c, m4 = Y_d, m5 = fx fy Y_5 with (a, b, c, d) swapped if sw
    const double m1 = 3 * W[0] * (sw ? fy : fx), m2 = 3 * W[1] * (sw ? fx : fy), m3 = 7.5 * xx, m4 = 7.5 * yy;
    C[o][0] = 1; C[o][sw ? 2 : 1] = m1; C[o][sw ? 1 : 2] = m2; C[o][sw ? 4 : 3] = m3; C[o][sw ? 3 : 4] = m4; C[o][5] = 15 * W[0] * W[1] * fx * fy;
  }
}
static inline float dir_value(const float* t, int nrep, int r, const float* c) { float v = 0; for (int m = 0; m < 6; ++m) v += c[m] * t[m * nrep + r]; return v; }

#define LN 16
#define NMAX 512                                       // nuclides of all materials
#define MMAX 32                                        // materials
typedef struct { int32_t p[SMAX]; float c[6][SMAX], tau[SMAX + 1], ex[SMAX + 1], sg[SMAX], em[SMAX], sel[SMAX]; int32_t m[SMAX]; } Buf;
// what a line needs at every energy: representatives, moment weights, material
static void prepare(const Ctx* g, const Line* L, const float C[8][6], Buf* B)
{
  const int n = L->n, nrep = g->nrep;
  for (int k = 0; k < n; ++k) {
    const int r = L->reg[k]; const float* c = C[g->op[r]];
    B->p[k] = g->rep[r]; B->m[k] = g->mat[r]; B->sel[k] = g->mat[r];
    for (int m = 0; m < 6; ++m) B->c[m][k] = c[m];
  }
}
// flux at the start of the line from its emission and attenuation; *att is the transmission to its end
static double line_flux(const Ctx* g, const Line* L, int b, double as, double af, const float* sv, Buf* restrict B, double* att)
{
  const int nrep = g->nrep, n = L->n;
  const float *q0 = g->qs + (size_t)b * 6 * nrep, *q1 = q0 + nrep, *q2 = q1 + nrep, *q3 = q2 + nrep, *q4 = q3 + nrep, *q5 = q4 + nrep, *qf = g->qf + (size_t)b * nrep;
  const float sm = sv[0], sf = sv[1], ism = 1 / sm, isf = 1 / sf, fas = as, faf = af;
  if (g->nmat == 2) {
#pragma omp simd
  for (int k = 0; k < n; ++k) {
    const int p = B->p[k]; const float f = B->sel[k];
    B->sg[k] = (sm + f * (sf - sm)) * L->len[k];
    B->em[k] = (fas * (q0[p] + B->c[1][k] * q1[p] + B->c[2][k] * q2[p] + B->c[3][k] * q3[p] + B->c[4][k] * q4[p] + B->c[5][k] * q5[p]) + faf * qf[p]) * (ism + f * (isf - ism));
  }
  } else {
  float iv[MMAX]; for (int m = 0; m < g->nmat; ++m) iv[m] = 1 / sv[m];
#pragma omp simd
  for (int k = 0; k < n; ++k) {
    const int p = B->p[k], m = B->m[k];
    B->sg[k] = sv[m] * L->len[k];
    B->em[k] = (fas * (q0[p] + B->c[1][k] * q1[p] + B->c[2][k] * q2[p] + B->c[3][k] * q3[p] + B->c[4][k] * q4[p] + B->c[5][k] * q5[p]) + faf * qf[p]) * iv[m];
  }
  }
  float t = 0; for (int k = 0; k < n; ++k) { B->tau[k] = t; t += B->sg[k]; }
  B->tau[n] = t;
#pragma omp simd
  for (int k = 0; k <= n; ++k) B->ex[k] = ex5(-B->tau[k]);
  float s = 0;
#pragma omp simd reduction(+ : s)
  for (int k = 0; k < n; ++k) s += B->em[k] * (B->ex[k] - B->ex[k + 1]);
  *att = B->ex[n];
  return s;
}

// The control: LN directions at once through the lattice of cylinders with one flat emission per material, times an approximate
// kernel, for the nuclides ks[0..nk); all from tables on an equal-lethargy grid, a fixed function of position and direction.
// (x0, y0) is the point from the axis of its pin (jx0, jy0).
static void model8(const Ctx* g, double x0, double y0, int jx0, int jy0, double E, const double* o, const double* W, int nk, const int* ks, float G[][LN])
{
  float x[LN], y[LN], c[LN], d[LN], ist[LN], mu[LN], a[8][LN], s[8][LN], sm[8][LN], sf[8][LN], fm[8][LN], ff[8][LN], wt[8][LN];
  float sv[8][MMAX][LN], fv[8][MMAX][LN]; int32_t jx[LN], jy[LN]; const int nm = g->nmat, alike = g->alike, npx = g->np[0], npy = g->np[1], own = g->ptype[jy0 * npx + jx0];
  const float half = 0.5 * g->p, R2 = g->rr[g->nr - 1] * g->rr[g->nr - 1];
#pragma omp simd
  for (int i = 0; i < LN; ++i) {
    const float wx = W[3 * i], wy = W[3 * i + 1], st = sqrtf(wx * wx + wy * wy) + 1e-12f;
    ist[i] = 1 / st; c[i] = -wx * ist[i]; d[i] = -wy * ist[i]; x[i] = x0; y[i] = y0; jx[i] = jx0; jy[i] = jy0;
    mu[i] = wx * (float)o[0] + wy * (float)o[1] + (float)W[3 * i + 2] * (float)o[2];
  }
  const float lE = (log(E) - g->cu0) / g->cdu, icd = 1 / g->cdu, rl = g->cdu / g->ldu;
  for (int q = 0; q < nk; ++q) {
    const int k = ks[q]; const float A = g->A[k], al = (A - 1) * (A - 1) / ((A + 1) * (A + 1)), A2 = g->A[k] * g->A[k] - 1, br = g->br[k], lo = A < 1 ? 0 : -2;
    const float *ct = g->ct, *cs = g->cs + (size_t)k * g->cn, *cl = g->cl + AN * (size_t)k * g->ln; const int cn = g->cn; int32_t jj[LN];
#pragma omp simd
    for (int i = 0; i < LN; ++i) {
      const float d2 = mu[i] * mu[i] + A2; const int in = d2 > 1e-9f && mu[i] > lo; const float rt = sqrtf(in ? d2 : 1), S = (A + 1) / (in ? mu[i] + br * rt : 1), e2 = S * S;
      const float v = lE + 2 * logf(S) * icd; int j = (int)v; j = j < cn - 1 ? j : cn - 1;
      const float mc = ((2 / e2 - 1 - al) / (1 - al) + 1) * (0.5f * (AN - 1)); int m = (int)mc; m = m < AN - 2 ? m : AN - 2; const int h = (int)(j * rl) * AN + m;
      const int j2 = 2 * nm * j; sm[q][i] = ct[j2]; fm[q][i] = ct[j2 + 1]; sf[q][i] = ct[j2 + 2 * own]; ff[q][i] = ct[j2 + 2 * own + 1]; jj[i] = j2;
      wt[q][i] = in && v < cn ? cs[j] * (cl[h] + (mc - m) * (cl[h + 1] - cl[h])) * 4 / (rt * (1 - al)) : 0;
      a[q][i] = 1; s[q][i] = 0;
    }
    if (!alike) for (int m = 0; m < nm; ++m)
#pragma omp simd
      for (int i = 0; i < LN; ++i) { sv[q][m][i] = ct[jj[i] + 2 * m]; fv[q][m][i] = ct[jj[i] + 2 * m + 1]; }
  }
  for (int it = 0; it < 40; ++it) {
    float l1[LN], l2[LN], l3[LN], left = 0; int32_t ty[LN], sd[LN];
    if (!alike) for (int i = 0; i < LN; ++i) ty[i] = g->ptype[jy[i] * npx + jx[i]] * LN + i;
#pragma omp simd
    for (int i = 0; i < LN; ++i) {
      const float tx = ((c[i] > 0 ? half : -half) - x[i]) / c[i], ty = ((d[i] > 0 ? half : -half) - y[i]) / d[i];
      float t = tx < ty ? tx : ty; t = t > 0 ? t : 0;
      const float b = x[i] * c[i] + y[i] * d[i], D = b * b - (x[i] * x[i] + y[i] * y[i] - R2), q = sqrtf(D > 0 ? D : 0);
      float t1 = -b - q, t2 = -b + q; t1 = t1 < 0 ? 0 : t1; t2 = t2 < 0 ? 0 : t2; t1 = t1 < t ? t1 : t; t2 = t2 < t ? t2 : t;
      l1[i] = t1 * ist[i]; l2[i] = (t2 - t1) * ist[i]; l3[i] = (t - t2) * ist[i];
      const float xn = x[i] + t * c[i], yn = y[i] + t * d[i]; const int sx = tx <= ty;
      x[i] = sx ? (c[i] > 0 ? -half : half) : xn; y[i] = sx ? yn : (d[i] > 0 ? -half : half);
      sd[i] = sx;
    }
    if (!alike)
#pragma omp simd
      for (int i = 0; i < LN; ++i) {
        const int nx = jx[i] + (sd[i] ? (c[i] > 0 ? 1 : -1) : 0), ny = jy[i] + (sd[i] ? 0 : (d[i] > 0 ? 1 : -1));
        jx[i] = nx < 0 ? npx - 1 : nx >= npx ? 0 : nx; jy[i] = ny < 0 ? npy - 1 : ny >= npy ? 0 : ny;
      }
    for (int q = 0; q < nk; ++q) {
      if (!alike) {
        const float *S = sv[q][0], *F = fv[q][0];
#pragma omp simd
        for (int i = 0; i < LN; ++i) { sf[q][i] = S[ty[i]]; ff[q][i] = F[ty[i]]; }
      }
#pragma omp simd reduction(max : left)
      for (int i = 0; i < LN; ++i) {
        const float a0 = a[q][i], a1 = a0 * ex(-sm[q][i] * l1[i]), a2 = a1 * ex(-sf[q][i] * l2[i]), a3 = a2 * ex(-sm[q][i] * l3[i]);
        s[q][i] += fm[q][i] * (a0 - a1 + a2 - a3) + ff[q][i] * (a1 - a2); a[q][i] = a3; left = left > a3 ? left : a3;
      }
    }
    if (left < 1e-3f) break;
  }
  for (int q = 0; q < nk; ++q)
#pragma omp simd
    for (int i = 0; i < LN; ++i) G[q][i] = wt[q][i] * (s[q][i] + a[q][i] * fm[q][i]);
}

static void model(const Ctx* g, double x, double y, int jx, int jy, double E, const double* o, const double* W, int nk, const int* ks, float G[][LN])
{
  for (int q = 0; q < nk; q += 8) model8(g, x, y, jx, jy, E, o, W, nk - q < 8 ? nk - q : 8, ks + q, G + q);
}

// twice the centre-of-mass angular density at E (linear between the tabulated energies, as sampled)
static double law(const Ctx* g, int k, double E, double m)
{
  if (E < g->aiso[k]) return 1;
  int a = g->arow[k], b = g->arow[k + 1] - 1; const int b0 = b;
  if (E >= g->aE[b0]) { a = b0; }
  else while (b - a > 1) { const int q = (a + b) >> 1; if (g->aE[q] <= E) a = q; else b = q; }
  double v = 0; const double f = a == b0 ? 0 : (E - g->aE[a]) / (g->aE[a + 1] - g->aE[a]);
  for (int j = 0; j < (a == b0 ? 1 : 2); ++j) {
    int lo = g->aoff[a + j], hi = g->aoff[a + j + 1] - 1; const int h0 = hi;
    while (hi - lo > 1) { const int q = (lo + hi) >> 1; if (g->amu[q] <= m) lo = q; else hi = q; }
    if (lo >= h0) lo = h0 - 1;
    const double dx = g->amu[lo + 1] - g->amu[lo], w = dx > 0 ? (m - g->amu[lo]) / dx : 0;
    v += (j ? f : 1 - f) * (g->ap[lo] + w * (g->ap[lo + 1] - g->ap[lo]));
  }
  return 2 * v;
}

// J directions at equal steps of the cosine to the axis o (the incident energy of an elastic image depends on it alone), golden
// angles about it, with a random offset of both: every direction is uniform on the sphere
static void aligned(int J, uint64_t* s, const double* o, double* W)
{
  const double g = M_PI * (3 - sqrt(5.)), u = rnd(s), p0 = 2 * M_PI * rnd(s);
  const double n = sqrt(o[0] * o[0] + o[1] * o[1]);
  const double e1[3] = {n > 1e-9 ? -o[1] / n : 1, n > 1e-9 ? o[0] / n : 0, 0}, e2[3] = {o[1] * e1[2] - o[2] * e1[1], o[2] * e1[0] - o[0] * e1[2], o[0] * e1[1] - o[1] * e1[0]};
  for (int j = 0; j < J; ++j) {
    const double m = 1 - 2 * (j + u) / J, r = sqrt(fmax(0, 1 - m * m)), a = r * cos(p0 + g * j), b = r * sin(p0 + g * j);
    for (int i = 0; i < 3; ++i) W[3 * j + i] = m * o[i] + a * e1[i] + b * e2[i];
  }
}

// out [n][2]: the residual, and its field term -Q (for diagnostics); X [n][2], E [n], O [n][3]
void residual(const Ctx* g, int64_t n, const double* X, const double* E, const double* O, double as, double af, double bs, int M, int M2, uint64_t seed, double* out, double* secs)
{
  const double t0 = omp_get_wtime();
  M2 = (M2 + LN - 1) / LN * LN;
#pragma omp parallel
  {
    Line* L = malloc(sizeof(Line)); Line* L2 = malloc(sizeof(Line)); Buf* B = aligned_alloc(64, (sizeof(Buf) + 63) / 64 * 64);
    double* W = malloc(3 * ((M > M2 ? M : M2) + LN) * sizeof(double));
#pragma omp for schedule(dynamic, 16)
    for (int64_t i = 0; i < n; ++i) {
      uint64_t s = seed * 0x9E3779B97F4A7C15ull ^ (uint64_t)(i + 1) * 0xD1B54A32D192ED03ull; rnd(&s);
      const double x = X[2 * i], y = X[2 * i + 1], e = E[i], *o = O + 3 * i;
      at(g, L, x, y);
      const int cell = L->iy * g->N[0] + L->ix, jx = L->ix / g->nl, jy = L->iy / g->nl;
      const double xl = x + 0.5 * g->L[0] - (jx + 0.5) * g->p, yl = y + 0.5 * g->L[1] - (jy + 0.5) * g->p, r = hypot(xl, yl);
      int r0 = g->mod[cell];
      if (r < g->rr[g->nr - 1]) { int k = 0; while (r >= g->rr[k]) ++k; r0 = g->fuel[cell * g->nr + k]; }
      if (r0 < 0) r0 = g->mod[cell] >= 0 ? g->mod[cell] : g->fuel[cell * g->nr + g->nr - 1];
      const int m0 = g->mat[r0]; float C[8][6];
      // nuclides: those with more than 2% of the scattering on every line, the others on one line in eight
      int big[NMAX], nb = 0, small[NMAX], ns = 0; double tot = 0, sg0[NMAX];
      { const int u = locate(g->ug, g->un, g->uh, g->u0, g->du, g->hn, e);
        for (int k = 0; k < g->nn; ++k) if (g->nm[k] == m0) { sg0[k] = g->ss[(size_t)k * g->un + u]; tot += g->br[k] > 0 ? sg0[k] : 0; }
        for (int k = 0; k < g->nn; ++k) if (g->nm[k] == m0) { if (sg0[k] > 0.02 * tot && g->br[k] > 0) big[nb++] = k; else small[ns++] = k; } }
      float G[NMAX][LN]; double mean = 0, acc = 0;
      if (M2 > 0) {
        for (int c = 0; c < 2; ++c) {
          const int J = c ? (M2 / 8 + LN - 1) / LN * LN : M2, N = c ? ns : nb; double v = 0;
          if (!N) continue;
          aligned(J, &s, o, W);
          for (int j = 0; j < J; j += LN) { model(g, xl, yl, jx, jy, e, o, W + 3 * j, N, c ? small : big, G); for (int q = 0; q < N; ++q) for (int l = 0; l < LN; ++l) v += G[q][l]; }
          mean += v / J;
        }
      }
      aligned(M, &s, o, W);
      for (int j = M; j % LN; ++j) for (int l = 0; l < 3; ++l) W[3 * j + l] = W[l];      // unused lanes
      for (int j = 0; j < M; ++j) {
        const int l = j % LN;
        if (M2 > 0 && !l) { model(g, xl, yl, jx, jy, e, o, W + 3 * j, nb, big, G); if (ns) model(g, xl, yl, jx, jy, e, o, W + 3 * j, ns, small, G + nb); }
        const double* w = W + 3 * j; const double mu = w[0] * o[0] + w[1] * o[1] + w[2] * o[2];
        const double st = sqrt(w[0] * w[0] + w[1] * w[1]) + 1e-12, c = -w[0] / st, d = -w[1] / st;
        double depth = 0; int traced = 0;
        for (int q = 0; q < nb + ns; ++q) {
          const int k = q < nb ? big[q] : small[q - nb]; double wt = 1;
          if (q >= nb) { if (rnd(&s) >= 0.125) continue; wt = 8; }
          if (M2 > 0) acc -= wt * G[q][l];
          const double a = g->A[k], d2 = mu * mu + a * a - 1;
          if (d2 <= 1e-9 || (a < 1 && mu <= 0)) continue;
          const double rt = sqrt(d2), S = (a + 1) / (mu + g->br[k] * rt), ee = e * S * S;
          if (ee >= g->be[g->nb]) continue;
          const int u = locate(g->ug, g->un, g->uh, g->u0, g->du, g->hn, ee); const double f = (ee - g->ug[u]) / (g->ug[u + 1] - g->ug[u]);
          const float* p = g->ss + (size_t)k * g->un + u; const double sg = p[0] + f * (p[1] - p[0]); float sv[MMAX], lo = 1e30f;
          for (int m = 0; m < g->nmat; ++m) { const float* t = g->st + (size_t)m * g->un + u; sv[m] = t[0] + f * (t[1] - t[0]); lo = lo < sv[m] ? lo : sv[m]; }
          // K psi = N sigma_s(E') 2 f(mu_cm) / (1 - alpha) (dE' / dmu) / E' psi, averaged over directions
          const double al = (a - 1) * (a - 1) / ((a + 1) * (a + 1)), mc = (2 * e / ee - 1 - al) / (1 - al);
          wt *= sg * law(g, k, ee, mc) * 4 / (rt * (1 - al));
          const int b = locate(g->be, g->nb + 1, g->bh, g->u0, g->du, g->hn, ee); const double asE = as * g->bc[b] / ee;
          if (!traced) { depth = g->tau / lo; at(g, L, x, y); walk(g, L, c, d, st, depth * st); weights(w, C); prepare(g, L, C, B); traced = 1; }
          double att, psi = line_flux(g, L, b, asE, af, sv, B, &att);
          // the rest: the stored flux at the line's end, corrected with probability prest by a second stretch
          const int re = L->reg[L->n - 1]; const float* fb = g->fl + (size_t)b * 6 * g->nrep;
          const double fe = asE * dir_value(fb, g->nrep, g->rep[re], C[g->op[re]]);
          psi += att * fe;
          if (rnd(&s) < g->prest) {
            double at2; *L2 = *L; walk(g, L2, c, d, st, 10 / lo * st); prepare(g, L2, C, B);
            double p2 = line_flux(g, L2, b, asE, af, sv, B, &at2);
            const int r2 = L2->reg[L2->n - 1]; p2 += at2 * asE * dir_value(fb, g->nrep, g->rep[r2], C[g->op[r2]]);
            psi += att * (p2 - fe) / g->prest; traced = 0;
          }
          acc += wt * psi;
        }
      }
      const int b = locate(g->be, g->nb + 1, g->bh, g->u0, g->du, g->hn, e);
      weights(o, C);
      const double q0 = bs * g->bc[b] / e * dir_value(g->qs + (size_t)b * 6 * g->nrep, g->nrep, g->rep[r0], C[g->op[r0]]);
      out[2 * i] = acc / M + mean - q0; out[2 * i + 1] = -q0;
    }
    free(L); free(L2); free(B); free(W);
  }
  secs[0] = omp_get_wtime() - t0;
}

// Backward lines at many energies at once: out[ncls][ng][nE] += the angular flux at every point and direction of the emission
// a_s Q_s + a_f Q_f in every class of regions, summed by the group of the line; X [n][2], O [n][3], the depth in optical
// units at the lowest total of the energies, closed by the stored flux (times a_c, counted with the class of the line's end)
void lines(const Ctx* g, int64_t n, const double* X, const double* O, const int32_t* grp, int ng, int nE, const double* E, double as, double af, double ac, double tau, double* out)
{
  const int nrep = g->nrep, nm = g->nmat, nc = g->ncls; const size_t ne = (nE + 15) / 16 * 16;
  float* q = aligned_alloc(64, (size_t)nrep * 6 * ne * 4); float* s = aligned_alloc(64, nm * ne * 4); float* fl = aligned_alloc(64, (size_t)nrep * 6 * ne * 4); double lo = 1e30;
  memset(q, 0, (size_t)nrep * 6 * ne * 4); memset(fl, 0, (size_t)nrep * 6 * ne * 4); for (size_t e = 0; e < nm * ne; ++e) s[e] = 1;
  for (int e = 0; e < nE; ++e) {
    const int u = locate(g->ug, g->un, g->uh, g->u0, g->du, g->hn, E[e]), b = locate(g->be, g->nb + 1, g->bh, g->u0, g->du, g->hn, E[e]);
    const double f = (E[e] - g->ug[u]) / (g->ug[u + 1] - g->ug[u]), c = g->bc[b] / E[e];
    for (int m = 0; m < nm; ++m) { const float* t = g->st + (size_t)m * g->un + u; s[m * ne + e] = t[0] + f * (t[1] - t[0]); lo = fmin(lo, s[m * ne + e]); }
    for (int p = 0; p < nrep; ++p) {
      for (int m = 0; m < 6; ++m) { q[((size_t)p * 6 + m) * ne + e] = c * as * g->qs[((size_t)b * 6 + m) * nrep + p]; fl[((size_t)p * 6 + m) * ne + e] = c * ac * g->fl[((size_t)b * 6 + m) * nrep + p]; }
      q[(size_t)p * 6 * ne + e] += af * g->qf[(size_t)b * nrep + p];
    }
  }
  float* is = aligned_alloc(64, nm * ne * 4); for (size_t e = 0; e < nm * ne; ++e) is[e] = 1 / s[e];
#pragma omp parallel
  {
    Line* L = malloc(sizeof(Line)); float* a = aligned_alloc(64, ne * 4); float* v = aligned_alloc(64, nc * ne * 4);
    double* o = calloc((size_t)nc * ng * nE, sizeof(double)); float C[8][6];
#pragma omp for schedule(dynamic, 32)
    for (int64_t i = 0; i < n; ++i) {
      const double* w = O + 3 * i; const double st = sqrt(w[0] * w[0] + w[1] * w[1]) + 1e-12;
      at(g, L, X[2 * i], X[2 * i + 1]); walk(g, L, -w[0] / st, -w[1] / st, st, tau / lo * st); weights(w, C);
      for (size_t e = 0; e < ne; ++e) a[e] = 1;
      memset(v, 0, nc * ne * 4);
      int last = L->n - 1;
      for (int k = 0; k < L->n; ++k) {
        if ((k & 3) == 3) { float m = 0; for (int e = 0; e < nE; ++e) m = m > a[e] ? m : a[e]; if (m < 1e-6f) { last = k - 1; break; } }
        const int r = L->reg[k], mt = g->mat[r]; const float* c = C[g->op[r]]; const float l = L->len[k];
        const float *z = q + (size_t)g->rep[r] * 6 * ne, *t = s + mt * ne, *it = is + mt * ne; float* vm = v + g->cls[r] * ne; const float c1 = c[1], c2 = c[2], c3 = c[3], c4 = c[4], c5 = c[5];
#pragma omp simd aligned(z, t, it, vm, a : 64)
        for (size_t e = 0; e < ne; ++e) {
          const float Q = z[e] + c1 * z[ne + e] + c2 * z[2 * ne + e] + c3 * z[3 * ne + e] + c4 * z[4 * ne + e] + c5 * z[5 * ne + e], b = a[e] * ex5(-t[e] * l);
          vm[e] += Q * it[e] * (a[e] - b); a[e] = b;
        }
      }
      const int re = L->reg[last]; const float* c = C[g->op[re]]; const float* z = fl + (size_t)g->rep[re] * 6 * ne; double* oe = o + ((size_t)g->cls[re] * ng + grp[i]) * nE;
      for (int e = 0; e < nE; ++e) {
        oe[e] += a[e] * (z[e] + c[1] * z[ne + e] + c[2] * z[2 * ne + e] + c[3] * z[3 * ne + e] + c[4] * z[4 * ne + e] + c[5] * z[5 * ne + e]);
      }
      for (int m = 0; m < nc; ++m) { double* of = o + ((size_t)m * ng + grp[i]) * nE; for (int e = 0; e < nE; ++e) of[e] += v[m * ne + e]; }
    }
#pragma omp critical
    for (size_t j = 0; j < (size_t)nc * ng * nE; ++j) out[j] += o[j];
    free(L); free(a); free(v); free(o);
  }
  free(q); free(s); free(is); free(fl);
}
