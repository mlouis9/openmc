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
// segments from (x, y) along the direction (c, d) (projected, unit), over the projected length T; resumes from L. In every pin the
// crossings of its rings are found once and merged with those of the mesh, which are equally spaced.
static void walk(const Ctx* g, Line* L, double c, double d, double st, double T)
{
  const int nx = g->N[0], ny = g->N[1], nl = g->nl, nr = g->nr; const double p = g->p, h = p / nl, hp = 0.5 * p, ist = 1 / st, half = 0.5 * g->L[0], haly = 0.5 * g->L[1];
  const double ac = fabs(c), ad = fabs(d), dx = ac > 1e-14 ? h / ac : 1e30, dy = ad > 1e-14 ? h / ad : 1e30; const int ux = c > 0 ? 1 : -1, uy = d > 0 ? 1 : -1;
  int jx = L->ix / nl, jy = L->iy / nl, kx = L->ix - jx * nl, ky = L->iy - jy * nl, n = 0;         // the pin, and the mesh cell in it
  double X = L->x + half - (jx + 0.5) * p, Y = L->y + haly - (jy + 0.5) * p, left = T; const int npx = nx / nl, npy = ny / nl;
  while (1) {
    // from (X, Y), measured from the pin's axis, to the pin's side or the end
    double tx = ac > 1e-14 ? fmax(0., ((c > 0 ? kx + 1 : kx) * h - hp - X) * ux / ac) : 1e30, ty = ad > 1e-14 ? fmax(0., ((d > 0 ? ky + 1 : ky) * h - hp - Y) * uy / ad) : 1e30;
    const double b = X * c + Y * d, q2 = X * X + Y * Y - b * b;                                  // q2: the line's distance from the axis, squared
    double cut[2 * 16 + 1]; int nc = 0, ring[2 * 16 + 1], now = nr;                               // what ring begins at every crossing ahead
    for (int k = nr - 1; k >= 0; --k) {
      const double D = g->rr[k] * g->rr[k] - q2; if (D <= 0) break;
      const double t = -b - sqrt(D); if (t > 0) { cut[nc] = t; ring[nc++] = k; } else if (-b + sqrt(D) > 0) now = k;
    }
    for (int k = 0; k < nr; ++k) {
      const double D = g->rr[k] * g->rr[k] - q2; if (D <= 0) continue;
      const double t = -b + sqrt(D); if (t > 0) { cut[nc] = t; ring[nc++] = k + 1; }
    }
    cut[nc] = 1e30;
    double t = 0; int ic = 0, out = 0; const int cx0 = jx * nl, cy0 = jy * nl;
    while (1) {
      const double tr = cut[ic]; double e = tx < ty ? tx : ty; const int isr = tr < e; e = isr ? tr : e; const int last = e >= left; e = last ? left : e;
      if (e - t > 1e-12) {
        const int cell = (cy0 + ky) * nx + cx0 + kx; int r = now < nr ? g->fuel[cell * nr + now] : g->mod[cell];
        if (r < 0) r = g->mod[cell] >= 0 ? g->mod[cell] : g->fuel[cell * nr + nr - 1];
        L->len[n] = (float)((e - t) * ist); L->reg[n++] = r;
      }
      t = e;
      if (last || n >= SMAX - 2) { X += t * c; Y += t * d; out = 2; break; }
      if (isr) { now = ring[ic++]; continue; }
      if (tx <= ty) { kx += ux; tx += dx; if (kx < 0 || kx >= nl) { out = 1; break; } }
      else { ky += uy; ty += dy; if (ky < 0 || ky >= nl) { out = 1; break; } }
    }
    if (out == 2) { L->x = X - half + (jx + 0.5) * p; L->y = Y - haly + (jy + 0.5) * p; break; }
    left -= t; X += t * c; Y += t * d;
    if (kx < 0) { kx = nl - 1; X = hp; jx = jx ? jx - 1 : npx - 1; } else if (kx >= nl) { kx = 0; X = -hp; jx = jx + 1 < npx ? jx + 1 : 0; }
    if (ky < 0) { ky = nl - 1; Y = hp; jy = jy ? jy - 1 : npy - 1; } else if (ky >= nl) { ky = 0; Y = -hp; jy = jy + 1 < npy ? jy + 1 : 0; }
  }
  L->ix = jx * nl + kx; L->iy = jy * nl + ky; L->n = n;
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

// out [n][2]: the residual, and its field term -Q (for diagnostics); X [n][2], E [n], O [n][3]; lines_, dirs_ [n]: lines of every state, and
// directions of its control's mean
void residual(const Ctx* g, int64_t n, const double* X, const double* E, const double* O, double as, double af, double bs, const int32_t* lines_, const int32_t* dirs_, uint64_t seed, double* out, double* secs)
{
  const double t0 = omp_get_wtime(); int most = 0;
  for (int64_t i = 0; i < n; ++i) { most = most > lines_[i] ? most : lines_[i]; most = most > dirs_[i] ? most : dirs_[i]; }
#pragma omp parallel
  {
    Line* L = malloc(sizeof(Line)); Line* L2 = malloc(sizeof(Line)); Buf* B = aligned_alloc(64, (sizeof(Buf) + 63) / 64 * 64);
    double* W = malloc(3 * (most + 2 * LN) * sizeof(double));
#pragma omp for schedule(dynamic, 16)
    for (int64_t i = 0; i < n; ++i) {
      uint64_t s = seed * 0x9E3779B97F4A7C15ull ^ (uint64_t)(i + 1) * 0xD1B54A32D192ED03ull; rnd(&s);
      const double x = X[2 * i], y = X[2 * i + 1], e = E[i], *o = O + 3 * i; const int M = lines_[i], M2 = (dirs_[i] + LN - 1) / LN * LN;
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
// a_s Q_s + a_f Q_f in every class of regions, summed by the group of the line; X [n][2], O [n][3]. At every energy a line ends after tau optical
// depths in the thinnest material or `reach` cm, or where its attenuation is exp(-tau), closed by the stored flux (times a_c, counted
// with the class of the line's end). Where it ends depends on nothing but the line and the energy: the snapshots of constants.py combine fluxes
// of different calls with large coefficients, which would amplify any difference
void lines(const Ctx* g, int64_t n, const double* X, const double* O, const int32_t* grp, int ng, int nE, const double* E, double as, double af, double ac, double tau, double reach, double* out)
{
  const int nrep = g->nrep, nm = g->nmat, nc = g->ncls; const size_t ne = (nE + 15) / 16 * 16;
  float* q = aligned_alloc(64, (size_t)nrep * 6 * ne * 4); float* s = aligned_alloc(64, nm * ne * 4); float* fl = aligned_alloc(64, (size_t)nrep * 6 * ne * 4); float* T = aligned_alloc(64, ne * 4); double Tm = 0;
  memset(q, 0, (size_t)nrep * 6 * ne * 4); memset(fl, 0, (size_t)nrep * 6 * ne * 4); for (size_t e = 0; e < nm * ne; ++e) s[e] = 1; memset(T, 0, ne * 4);
  float *cf = malloc(ne * 4); const float **bin = malloc(ne * sizeof(float*)), **birth = malloc(ne * sizeof(float*)), **flux = malloc(ne * sizeof(float*));
  for (int e = 0; e < nE; ++e) {
    const int u = locate(g->ug, g->un, g->uh, g->u0, g->du, g->hn, E[e]), b = locate(g->be, g->nb + 1, g->bh, g->u0, g->du, g->hn, E[e]);
    const double f = (E[e] - g->ug[u]) / (g->ug[u + 1] - g->ug[u]); double lo = 1e30;
    cf[e] = g->bc[b] / E[e]; bin[e] = g->qs + (size_t)b * 6 * nrep; flux[e] = g->fl + (size_t)b * 6 * nrep; birth[e] = g->qf + (size_t)b * nrep;
    for (int m = 0; m < nm; ++m) { const float* t = g->st + (size_t)m * g->un + u; s[m * ne + e] = t[0] + f * (t[1] - t[0]); lo = fmin(lo, s[m * ne + e]); }
    T[e] = fmin(tau / lo, reach); Tm = fmax(Tm, T[e]);
  }
  // the emission and the flux by region, then energy: 16 energies and 16 regions at a time
#pragma omp parallel for schedule(static)
  for (int e0 = 0; e0 < nE; e0 += 16) {
    const int n1 = e0 + 16 < nE ? 16 : nE - e0; float x[2][16][16] __attribute__((aligned(64)));
    for (int m = 0; m < 6; ++m) for (int p0 = 0; p0 < nrep; p0 += 16) {
      const int n2 = p0 + 16 < nrep ? 16 : nrep - p0;
      for (int e = 0; e < n1; ++e) {
        const float *y = bin[e0 + e] + (size_t)m * nrep + p0, *h = flux[e0 + e] + (size_t)m * nrep + p0, *b = birth[e0 + e] + p0; const float c = cf[e0 + e] * as, d = cf[e0 + e] * ac, f = m == 0 ? af : 0;
        for (int p = 0; p < n2; ++p) { x[0][e][p] = c * y[p] + f * b[p]; x[1][e][p] = d * h[p]; }
      }
      for (int p = 0; p < n2; ++p) {
        float *y = q + ((size_t)(p0 + p) * 6 + m) * ne + e0, *h = fl + ((size_t)(p0 + p) * 6 + m) * ne + e0;
        for (int e = 0; e < n1; ++e) { y[e] = x[0][e][p]; h[e] = x[1][e][p]; }
      }
    }
  }
  free(cf); free(bin); free(birth); free(flux);
  float* is = aligned_alloc(64, nm * ne * 4); for (size_t e = 0; e < nm * ne; ++e) is[e] = 1 / s[e];
  const float end = exp(-tau); const double more = 6 * g->p / g->nl;                         // the ends are looked for at every fourth segment
#pragma omp parallel
  {
    Line* L = malloc(sizeof(Line)); float *a = aligned_alloc(64, ne * 4), *v = aligned_alloc(64, nc * ne * 4);
    double* o = calloc((size_t)nc * ng * nE, sizeof(double)); float C[8][6];
#pragma omp for schedule(dynamic, 32)
    for (int64_t i = 0; i < n; ++i) {
      const double* w = O + 3 * i; const double st = sqrt(w[0] * w[0] + w[1] * w[1]) + 1e-12;
      at(g, L, X[2 * i], X[2 * i + 1]); walk(g, L, -w[0] / st, -w[1] / st, st, Tm * st + more); weights(w, C);
      for (size_t e = 0; e < ne; ++e) a[e] = e < nE;
      memset(v, 0, nc * ne * 4);
      float d = 0;
      for (int k = 0; k < L->n; ++k) {
        const int r = L->reg[k], mt = g->mat[r]; const float* c = C[g->op[r]]; const float l = L->len[k];
        const float *z = q + (size_t)g->rep[r] * 6 * ne, *t = s + mt * ne, *it = is + mt * ne; float* vm = v + g->cls[r] * ne; const float c1 = c[1], c2 = c[2], c3 = c[3], c4 = c[4], c5 = c[5];
#pragma omp simd aligned(z, t, it, vm, a : 64)
        for (size_t e = 0; e < ne; ++e) {
          const float Q = z[e] + c1 * z[ne + e] + c2 * z[2 * ne + e] + c3 * z[3 * ne + e] + c4 * z[4 * ne + e] + c5 * z[5 * ne + e], b = a[e] * ex5(-t[e] * l);
          vm[e] += Q * it[e] * (a[e] - b); a[e] = b;
        }
        d += l;
        if ((k & 3) != 3 && k < L->n - 1) continue;
        const float all = k == L->n - 1 ? 1e30f : d; float some = 0, left = 0;
#pragma omp simd aligned(a, T : 64) reduction(max : some, left)
        for (size_t e = 0; e < ne; ++e) { const int x = a[e] < end || all >= T[e]; const float y = x ? a[e] : 0.f, h = x ? 0.f : a[e]; some = some > y ? some : y; left = left > h ? left : h; }
        if (some > 0) {
          const float* y = fl + (size_t)g->rep[r] * 6 * ne;
#pragma omp simd aligned(y, vm, a, T : 64)
          for (size_t e = 0; e < ne; ++e) {
            const int x = a[e] < end || all >= T[e]; const float h = x ? a[e] : 0.f;
            vm[e] += h * (y[e] + c1 * y[ne + e] + c2 * y[2 * ne + e] + c3 * y[3 * ne + e] + c4 * y[4 * ne + e] + c5 * y[5 * ne + e]); a[e] -= h;
          }
        }
        if (left == 0) break;
      }
      for (int m = 0; m < nc; ++m) { double* of = o + ((size_t)m * ng + grp[i]) * nE; for (int e = 0; e < nE; ++e) of[e] += v[m * ne + e]; }
    }
#pragma omp critical
    for (size_t j = 0; j < (size_t)nc * ng * nE; ++j) out[j] += o[j];
    free(L); free(a); free(v); free(o);
  }
  free(q); free(s); free(is); free(fl); free(T);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Exact cancellation: with which density could every record of a group have made a given particle by two elastic collisions?
// A particle is (position in the plane, direction, energy) and the axial length of its last flight: nothing depends on the height, so the first
// flight's is forgotten (kappa = 0; kappa = 1 keeps it: the records then start at height 0). A record flies from r along u; its first collision at
// the path length s sends it along D(s), the vector to the particle's image, and the second one at the image into (u2, E2). With q the
// coordinate of D along the path (or its projection) and rho^2 = q^2 + H^2, both cosines are (b0 + b1 q) / rho and the energies agree where
//   P(q) = (mu1 + s1) (mu2 + s2) = T,   s = sqrt(A^2 - 1 + mu^2),   T = (A1 + 1) (A2 + 1) sqrt(E2 / E).
// The density is the sum over the roots of S1 exp(-tau1) p1 / 2 pi x exp(-tau2) S2 / rho^2 x p2 / 2 pi / |dE2 / ds|.
// ---------------------------------------------------------------------------------------------------------------------------------------------
#define RMAX 4096                                      // runs (pieces of the records' paths between reflections) of a group
#define CMAX 64                                        // pieces of a path in cylinders
typedef struct { int nc, u; double f, t0; double a[CMAX], b[CMAX], st[MMAX]; int m[CMAX]; double E, w; } Rec;

static inline void totals(const Ctx* g, double E, int* u, double* f, double* st)
{
  *u = locate(g->ug, g->un, g->uh, g->u0, g->du, g->hn, E); *f = (E - g->ug[*u]) / (g->ug[*u + 1] - g->ug[*u]);
  for (int m = 0; m < g->nmat; ++m) { const float* t = g->st + (size_t)m * g->un + *u; st[m] = t[0] + *f * (t[1] - t[0]); }
}
static inline double elastic(const Ctx* g, int k, int u, double f) { const float* p = g->ss + (size_t)k * g->un + u; return p[0] + f * (p[1] - p[0]); }

// whether a particle at (x, y) flying along (c, d) is in its pin's cylinder or on the way into it
static inline int heading(const Ctx* g, double x, double y, double c, double d)
{
  const double p = g->p, hx = 0.5 * g->L[0], hy = 0.5 * g->L[1], R2 = g->rr[g->nr - 1] * g->rr[g->nr - 1];
  const double X = x + hx - (floor((x + hx) / p) + 0.5) * p, Y = y + hy - (floor((y + hy) / p) + 0.5) * p, a = X * X + Y * Y - R2, b = X * c + Y * d;
  return a < 0 || (b < 0 && b * b > a * (c * c + d * d));
}
// [n]: where imp of pairs() holds a particle's importance: material, heading, interval of the energy
void places(const Ctx* g, int64_t n, const double* r, const double* u, const double* E, int64_t* at)
{
  const double R = g->rr[g->nr - 1];
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const double x = r[2 * i] + 0.5 * g->L[0], y = r[2 * i + 1] + 0.5 * g->L[1]; const int nx = g->np[0], ny = g->np[1], jx = (int)floor(x / g->p), jy = (int)floor(y / g->p);
    const int in = hypot(x - (jx + 0.5) * g->p, y - (jy + 0.5) * g->p) < R, m = in ? g->ptype[(((jy % ny) + ny) % ny) * nx + ((jx % nx) + nx) % nx] : 0;
    at[i] = (2 * (int64_t)m + heading(g, r[2 * i], r[2 * i + 1], u[3 * i], u[3 * i + 1])) * g->un + locate(g->ug, g->un, g->uh, g->u0, g->du, g->hn, E[i]);
  }
}

// pieces inside cylinders of the line from (x, y) along (c, d) (a unit vector) up to the length T: [*n] from, to and material
static inline void pieces(const Ctx* g, double x, double y, double c, double d, double T, int* n, double* from, double* to, int* mat)
{
  const double p = g->p, hx = 0.5 * g->L[0], hy = 0.5 * g->L[1], R2 = g->rr[g->nr - 1] * g->rr[g->nr - 1]; const int nx = g->np[0], ny = g->np[1]; int k = 0;
  int jx = (int)floor((x + hx) / p), jy = (int)floor((y + hy) / p); double X = x + hx - (jx + 0.5) * p, Y = y + hy - (jy + 0.5) * p, t = 0;
  const double ic = fabs(c) > 1e-14 ? 1 / c : 0, id = fabs(d) > 1e-14 ? 1 / d : 0;
  while (1) {
    const double tx = ic ? ((ic > 0 ? 0.5 : -0.5) * p - X) * ic : 1e30, ty = id ? ((id > 0 ? 0.5 : -0.5) * p - Y) * id : 1e30;
    double dt = tx < ty ? tx : ty; dt = dt > 0 ? dt : 0; const int last = t + dt >= T; if (last) dt = T - t;
    const double b = X * c + Y * d, D = b * b - (X * X + Y * Y - R2);
    if (D > 0) {
      const double q = sqrt(D); double t1 = -b - q, t2 = -b + q; t1 = t1 > 0 ? t1 : 0; t2 = t2 < dt ? t2 : dt;
      if (t2 > t1 && k < CMAX) { from[k] = t + t1; to[k] = t + t2; mat[k++] = g->ptype[(((jy % ny) + ny) % ny) * nx + ((jx % nx) + nx) % nx]; }
    }
    if (last) break;
    t += dt; X += dt * c; Y += dt * d;
    if (tx <= ty) { X = ic > 0 ? -0.5 * p : 0.5 * p; jx += ic > 0 ? 1 : -1; } else { Y = id > 0 ? -0.5 * p : 0.5 * p; jy += id > 0 ? 1 : -1; }
  }
  *n = k;
}

static inline double Pq(double q, double H2, double b0, double b1, double c0, double c1, double a1, double a2, double* dl)
{
  const double ir = 1 / sqrt(q * q + H2), m1 = (b0 + b1 * q) * ir, m2 = (c0 + c1 * q) * ir, s1 = sqrt(a1 + m1 * m1), s2 = sqrt(a2 + m2 * m2), e = q * ir;
  *dl = ((b1 - m1 * e) / s1 + (c1 - m2 * e) / s2) * ir;                                   // the logarithmic derivative
  return (m1 + s1) * (m2 + s2);
}

// [n] candidates y (image of the end of the second flight in the plane, and its axial length), E2, u2; n1, n2 nuclides (own numbers, < nz) and my
// the material at the end; kn [nmat][nz]: the entry of a nuclide in a material, -1 if none. Groups: go [ng + 1] into the candidates, mo [ng + 1] into the
// members; box the reflecting box. num = sum w K, den = sum |w| g K with the importance g = imp [nmat][2][un] of the particle as it left its first
// collision, by material, heading (towards its pin's cylinder) and the interval of its energy on the grid of the totals: it was chosen for its next
// flight with a probability |w| g. st [4]: runs, pieces, roots, halved
void pairs(const Ctx* g, int64_t ng, const int64_t* go, const int64_t* mo, const int64_t* mem, const double* y, const double* E2, const double* u2,
           const int32_t* n1, const int32_t* n2, const int32_t* my, int nz, const double* Az, const int32_t* kn, const double* rr, const double* ru, const double* rE,
           const double* rw, double smax, double dmax, double Emin, double kappa, const double* box, const double* imp, double* num, double* den, int64_t* stat)
{
  const double bw[2] = {box[1] - box[0], box[3] - box[2]}; int64_t s0 = 0, s1_ = 0, s2_ = 0, s3 = 0;
#pragma omp parallel reduction(+ : s0, s1_, s2_, s3)
  {
    Rec* rec = malloc(1024 * sizeof(Rec));
    double* R = aligned_alloc(64, 24 * RMAX * sizeof(double)); int* ri = malloc(RMAX * sizeof(int));
    double *px = R, *py = R + RMAX, *pz = R + 2 * RMAX, *ux = R + 3 * RMAX, *uy = R + 4 * RMAX, *uz = R + 5 * RMAX, *ln = R + 6 * RMAX, *sb = R + 7 * RMAX, *iw = R + 8 * RMAX, *re = R + 9 * RMAX;
    double *q0 = R + 10 * RMAX, *qa = R + 11 * RMAX, *qb = R + 12 * RMAX, *H2 = R + 13 * RMAX, *b0 = R + 14 * RMAX, *b1 = R + 15 * RMAX, *c0 = R + 16 * RMAX, *c1 = R + 17 * RMAX, *ok = R + 18 * RMAX;
    double* Q = aligned_alloc(64, 12 * 2 * RMAX * sizeof(double)); int* qi = malloc(2 * RMAX * sizeof(int));
    const int QM = 2 * RMAX; double *lo = Q, *hi = Q + QM, *up = Q + 2 * QM, *x = Q + 3 * QM, *h2 = Q + 4 * QM, *d0 = Q + 5 * QM, *d1 = Q + 6 * QM, *e0 = Q + 7 * QM, *e1 = Q + 8 * QM, *tt = Q + 9 * QM, *dl = Q + 10 * QM, *go_ = Q + 11 * QM;
#pragma omp for schedule(dynamic, 8)
    for (int64_t G = 0; G < ng; ++G) {
      const int nm = (int)(mo[G + 1] - mo[G]); int nr = 0;
      if (go[G + 1] == go[G]) continue;
      for (int j = 0; j < nm && j < 1024; ++j) {
        const int64_t r = mem[mo[G] + j]; Rec* c = rec + j; double X = rr[2 * r], Y = rr[2 * r + 1], a = ru[3 * r], b = ru[3 * r + 1], z = ru[3 * r + 2];
        c->E = rE[r]; c->w = rw[r]; c->nc = 0;
        if (!(c->E > Emin)) { c->w = 0; continue; }
        totals(g, c->E, &c->u, &c->f, c->st);
        const double st = sqrt(a * a + b * b), ist = 1 / fmax(st, 1e-9), cx = a * ist, cy = b * ist;
        pieces(g, X, Y, cx, cy, smax * st, &c->nc, c->a, c->b, c->m);
        for (int k = 0; k < c->nc; ++k) { c->a[k] *= ist; c->b[k] *= ist; }
        const double W = sqrt(st * st + kappa * kappa * z * z);
        for (double s = 0; s < smax && nr < RMAX;) {
          const double tx = a > 1e-12 ? (box[1] - X) / a : a < -1e-12 ? (box[0] - X) / a : 1e30, ty = b > 1e-12 ? (box[3] - Y) / b : b < -1e-12 ? (box[2] - Y) / b : 1e30;
          double l = tx < ty ? tx : ty; l = l > 0 ? l : 0; const int last = s + l >= smax; if (last) l = smax - s;
          px[nr] = X; py[nr] = Y; pz[nr] = kappa * s * z; ux[nr] = a; uy[nr] = b; uz[nr] = z; ln[nr] = l; sb[nr] = s; iw[nr] = 1 / fmax(W, 1e-9); re[nr] = 1 / sqrt(c->E); ri[nr++] = j;
          if (last) break;
          s += l; X += l * a; Y += l * b;
          if (tx <= ty) { X = a > 0 ? box[1] : box[0]; a = -a; } else { Y = b > 0 ? box[3] : box[2]; b = -b; }
        }
      }
      s0 += nr;
      for (int64_t C = go[G]; C < go[G + 1]; ++C) {
        num[C] = den[C] = 0;
        const int k2 = kn[my[C] * nz + n2[C]]; if (k2 < 0 || !(E2[C] > Emin)) continue;
        const double A1 = Az[n1[C]], A2 = Az[n2[C]], a1 = A1 * A1 - 1, a2 = A2 * A2 - 1, T0 = (A1 + 1) * (A2 + 1) * sqrt(E2[C]), yx = y[3 * C], yy = y[3 * C + 1], yz = y[3 * C + 2];
        const int fx = (int)floor((yx - box[0]) / bw[0]) & 1, fy = (int)floor((yy - box[2]) / bw[1]) & 1;
        const double vx = fx ? -u2[3 * C] : u2[3 * C], vy = fy ? -u2[3 * C + 1] : u2[3 * C + 1], vz = u2[3 * C + 2], dm2 = dmax * dmax;
#pragma omp simd
        for (int i = 0; i < nr; ++i) {
          const double wx = ux[i] * iw[i], wy = uy[i] * iw[i], wz = kappa * uz[i] * iw[i], Dx = yx - px[i], Dy = yy - py[i], Dz = yz - pz[i];
          const double q = Dx * wx + Dy * wy + Dz * wz, h = fmax(Dx * Dx + Dy * Dy + Dz * Dz - q * q, 1e-24), B1 = ux[i] * wx + uy[i] * wy + uz[i] * wz, B0 = ux[i] * Dx + uy[i] * Dy + uz[i] * Dz - B1 * q;
          const double C1 = vx * wx + vy * wy + vz * wz, C0 = vx * Dx + vy * Dy + vz * Dz - C1 * q, dq = sqrt(fmax(dm2 - h, 0.));
          const double a = fmax(q - ln[i] / iw[i], -dq), b = fmin(q, dq), ra = 1 / sqrt(a * a + h), rb = 1 / sqrt(b * b + h);
          const double m1a = (B0 + B1 * a) * ra, m1b = (B0 + B1 * b) * rb, m2a = (C0 + C1 * a) * ra, m2b = (C0 + C1 * b) * rb;
          // a cosine's only extremum, +- its amplitude, at q B0 = B1 h
          const double x1 = sqrt(B1 * B1 + B0 * B0 / h), x2 = sqrt(C1 * C1 + C0 * C0 / h); const double i1 = (a * B0 - B1 * h) * (b * B0 - B1 * h), i2 = (a * C0 - C1 * h) * (b * C0 - C1 * h);
          const double M1 = i1 < 0 && B0 > 0 ? x1 : fmax(m1a, m1b), L1 = i1 < 0 && B0 < 0 ? -x1 : fmin(m1a, m1b), M2 = i2 < 0 && C0 > 0 ? x2 : fmax(m2a, m2b), L2 = i2 < 0 && C0 < 0 ? -x2 : fmin(m2a, m2b);
          const double T = T0 * re[i], Ph = (M1 + sqrt(a1 + M1 * M1)) * (M2 + sqrt(a2 + M2 * M2)), Pl = (L1 + sqrt(a1 + L1 * L1)) * (L2 + sqrt(a2 + L2 * L2));
          ok[i] = b > a && Ph >= T * (1 - 1e-9) && Pl <= T * (1 + 1e-9); q0[i] = q; qa[i] = a; qb[i] = b; H2[i] = h; b0[i] = B0; b1[i] = B1; c0[i] = C0; c1[i] = C1;
        }
        int n = 0;                                     // pieces with one root each
        for (int i = 0; i < nr; ++i) {
          if (ok[i] == 0) continue;
          if (rec[ri[i]].w == 0) continue;
          const double T = T0 * re[i], B0 = b0[i], B1 = b1[i], C0 = c0[i], C1 = c1[i], h = H2[i];
          // cut at the extrema and zeros of the cosines: between the cuts each has one sign and one direction
          double cut[6]; int nc = 0; cut[nc++] = qa[i];
          const double z[4] = {B0 != 0 ? B1 * h / B0 : 1e30, C0 != 0 ? C1 * h / C0 : 1e30, B1 != 0 ? -B0 / B1 : 1e30, C1 != 0 ? -C0 / C1 : 1e30};
          for (int j = 0; j < 4; ++j) if (z[j] > qa[i] && z[j] < qb[i]) { int k = nc++; while (k > 1 && cut[k - 1] > z[j]) { cut[k] = cut[k - 1]; --k; } cut[k] = z[j]; }
          cut[nc] = qb[i];
          double da, db, fa = Pq(cut[0], h, B0, B1, C0, C1, a1, a2, &da) - T;
          for (int j = 0; j < nc && n < QM - 8; ++j, fa = db, da = dl[QM - 1]) {
            const double l = cut[j], r = cut[j + 1], m = 0.5 * (l + r); double dr, fb = Pq(r, h, B0, B1, C0, C1, a1, a2, &dr) - T;
            db = fb; dl[QM - 1] = dr; ++s1_;
#define ADD(l_, r_, u_) { lo[n] = l_; hi[n] = r_; up[n] = u_; h2[n] = h; d0[n] = B0; d1[n] = B1; e0[n] = C0; e1[n] = C1; tt[n] = T; qi[n++] = i; }
            const int i1 = B1 * h - B0 * m > 0, i2 = C1 * h - C0 * m > 0;
            if (i1 == i2) { if ((fa < 0) != (fb < 0)) ADD(l, r, fb > fa ? 1 : -1) continue; }
            const int p1 = B0 + B1 * m > 0, p2 = C0 + C1 * m > 0;
            if (p1 == p2) {
              // log P is concave (both cosines positive) or convex in the angle atan(q / H): one interior extremum if its slope changes sign
              const double sg = p1 ? 1 : -1;
              if (!(sg * da > 0 && sg * dr < 0)) { if ((fa < 0) != (fb < 0)) ADD(l, r, fb > fa ? 1 : -1) continue; }
              if (sg * fa >= 0 && sg * fb >= 0) continue;              // a maximum above T has none below: the ends already decide
              double u = l, v = r, du = da, dv = dr, c = 0.5 * (l + r), dc, fc = 0;
              for (int it = 0; it < 60; ++it) {
                fc = Pq(c, h, B0, B1, C0, C1, a1, a2, &dc) - T;
                if (sg * fc > 0 || v - u < 1e-12 * (1 + fabs(c))) break;          // any point beyond T separates the two roots
                if (sg * dc > 0) { u = c; du = dc; } else { v = c; dv = dc; }
                c = it % 3 == 2 ? 0.5 * (u + v) : u + (v - u) * du / (du - dv); if (!(c > u && c < v)) c = 0.5 * (u + v);
              }
              if (sg * fc > 0) { if (sg * fa < 0) ADD(l, c, sg) if (sg * fb < 0) ADD(c, r, -sg) }
              else if ((fa < 0) != (fb < 0)) ADD(l, r, fb > fa ? 1 : -1)
              continue;
            }
            // one cosine negative: halve until the range of P on the piece excludes T or the piece is short; mu + s grows with mu
            struct { double l, r, f, g, a, b, c, d; } stk[64]; int ns = 0;
#define FAC(q_, x_, y_) { const double i_ = 1 / sqrt((q_) * (q_) + h), m_ = (B0 + B1 * (q_)) * i_, n_ = (C0 + C1 * (q_)) * i_; x_ = m_ + sqrt(a1 + m_ * m_); y_ = n_ + sqrt(a2 + n_ * n_); }
            double xa, ya, xb, yb; FAC(l, xa, ya) FAC(r, xb, yb)
            stk[ns].l = l; stk[ns].r = r; stk[ns].a = xa; stk[ns].b = ya; stk[ns].c = xb; stk[ns++].d = yb;
            while (ns > 0 && n < QM - 8) {
              const double u = stk[--ns].l, v = stk[ns].r, X0 = stk[ns].a, Y0 = stk[ns].b, X1 = stk[ns].c, Y1 = stk[ns].d; ++s3;
              if (fmin(X0, X1) * fmin(Y0, Y1) > T || fmax(X0, X1) * fmax(Y0, Y1) < T) continue;
              const double f0 = X0 * Y0 - T, f1 = X1 * Y1 - T; const int flip = (f0 < 0) != (f1 < 0);
              if ((flip && v - u < (r - l) / 128) || v - u < 1e-5 * (r - l) || ns > 60) { if (flip) ADD(u, v, f1 > f0 ? 1 : -1) continue; }
              const double c = 0.5 * (u + v); double Xc, Yc; FAC(c, Xc, Yc)
              stk[ns].l = u; stk[ns].r = c; stk[ns].a = X0; stk[ns].b = Y0; stk[ns].c = Xc; stk[ns++].d = Yc;
              stk[ns].l = c; stk[ns].r = v; stk[ns].a = Xc; stk[ns].b = Yc; stk[ns].c = X1; stk[ns++].d = Y1;
            }
          }
        }
        s2_ += n;
        // Newton's method inside a shrinking bracket, all roots together
#pragma omp simd
        for (int i = 0; i < n; ++i) { x[i] = 0.5 * (lo[i] + hi[i]); go_[i] = 1; }
        for (int it = 0; it < 80; ++it) {
          double left = 0;
#pragma omp simd reduction(+ : left)
          for (int i = 0; i < n; ++i) {
            double d; const double c = x[i], f = Pq(c, h2[i], d0[i], d1[i], e0[i], e1[i], a1, a2, &d), F = (f - tt[i]) * up[i];
            const double l = F < 0 ? c : lo[i], r = F < 0 ? hi[i] : c, nx = c - (f - tt[i]) / (f * d), md = 0.5 * (l + r), nn = nx > l && nx < r ? nx : md;
            const double mv = fabs(nn - c); const int on = go_[i] > 0 && mv > 1e-7 * (1 + fabs(c));       // quadratic: the step after this one would be 1e-14
            lo[i] = l; hi[i] = r; x[i] = go_[i] > 0 ? nn : c; go_[i] = on; left += on;
          }
          if (left == 0) break;
        }
        const double c1_ = (A1 - 1) * (A1 - 1) / ((A1 + 1) * (A1 + 1)), c2_ = (A2 - 1) * (A2 - 1) / ((A2 + 1) * (A2 + 1));
        double sn = 0, sd = 0;
        for (int i = 0; i < n; ++i) {
          const int r = qi[i]; const Rec* c = rec + ri[r]; const double q = x[i], rho2 = q * q + h2[i]; if (rho2 >= dm2) continue;
          const double ir = 1 / sqrt(rho2), m1 = (d0[i] + d1[i] * q) * ir, m2 = (e0[i] + e1[i] * q) * ir, s1 = sqrt(a1 + m1 * m1), s2 = sqrt(a2 + m2 * m2);
          const double w1 = (m1 + s1) / (A1 + 1), w2 = (m2 + s2) / (A2 + 1), g1 = w1 * w1, g2 = w2 * w2, Ep = c->E * g1; if (!(Ep > Emin)) continue;
          const double l = (q0[r] - q) * iw[r], s = sb[r] + l; int mt = 0; double t1 = c->st[0] * s;       // the first flight
          for (int j = 0; j < c->nc && c->a[j] < s; ++j) { const double e = c->b[j] < s ? c->b[j] : s; t1 += (c->st[c->m[j]] - c->st[0]) * (e - c->a[j]); if (c->b[j] > s) mt = c->m[j]; }
          const int k1 = kn[mt * nz + n1[C]]; if (k1 < 0) continue;
          const double S1 = elastic(g, k1, c->u, c->f); double sv[MMAX], f; int u; totals(g, Ep, &u, &f, sv);
          const double X = px[r] + l * ux[r], Y = py[r] + l * uy[r], Dx = yx - X, Dy = yy - Y, T = sqrt(Dx * Dx + Dy * Dy), iT = 1 / fmax(T, 1e-12), cx = Dx * iT, cy = Dy * iT; double t2 = sv[0] * T, fr[CMAX], to[CMAX]; int nc, mc[CMAX];
          pieces(g, X, Y, cx, cy, T, &nc, fr, to, mc);
          for (int j = 0; j < nc; ++j) t2 += (sv[mc[j]] - sv[0]) * (to[j] - fr[j]);
          t2 *= iT / ir;
          const double S2 = elastic(g, k2, u, f), L1 = law(g, k1, c->E, (2 * g1 - 1 - c1_) / (1 - c1_)), L2 = law(g, k2, Ep, (2 * g2 - 1 - c2_) / (1 - c2_));
          const double e = q * ir, dlog = ((d1[i] - m1 * e) / s1 + (e1[i] - m2 * e) / s2) * ir, dE = 2 * E2[C] * fabs(dlog) / iw[r];
          // p = 2 law g / (s (1 - alpha)) per unit cosine
          const double K = S1 * S2 * exp(-t1 - t2) * (2 * L1 * g1 / (s1 * (1 - c1_))) * (2 * L2 * g2 / (s2 * (1 - c2_))) / (4 * M_PI * M_PI) * ir * ir / dE;
          const double I = imp ? imp[(2 * (size_t)mt + heading(g, X, Y, cx, cy)) * g->un + u] : 1;
          sn += c->w * K; sd += fabs(c->w) * I * K;
        }
        num[C] = sn; den[C] = sd;
      }
    }
    free(rec); free(R); free(ri); free(Q); free(qi);
  }
  stat[0] = s0; stat[1] = s1_; stat[2] = s2_; stat[3] = s3;
}

// twice the integral of the centre-of-mass angular density from -1 to m at E; ac the cumulative integrals at the tabulated cosines
static double lawcdf(const Ctx* g, const double* ac, int k, double E, double m)
{
  if (E < g->aiso[k]) return m + 1;
  int a = g->arow[k], b = g->arow[k + 1] - 1; const int b0 = b;
  if (E >= g->aE[b0]) a = b0; else while (b - a > 1) { const int q = (a + b) >> 1; if (g->aE[q] <= E) a = q; else b = q; }
  double v = 0; const double f = a == b0 ? 0 : (E - g->aE[a]) / (g->aE[a + 1] - g->aE[a]);
  for (int j = 0; j < (a == b0 ? 1 : 2); ++j) {
    int lo = g->aoff[a + j], hi = g->aoff[a + j + 1] - 1; const int h0 = hi;
    while (hi - lo > 1) { const int q = (lo + hi) >> 1; if (g->amu[q] <= m) lo = q; else hi = q; }
    if (lo >= h0) lo = h0 - 1;
    const double dx = g->amu[lo + 1] - g->amu[lo], d = m - g->amu[lo], s = dx > 0 ? (g->ap[lo + 1] - g->ap[lo]) / dx : 0;
    v += (j ? f : 1 - f) * (ac[lo] + d * (g->ap[lo] + 0.5 * s * d));
  }
  return 2 * v;
}

// The bank's flights in expectation, given every particle's direction: rates [R0][nx] in the regions of the fuel (rx [nmat][un][nx]: cross sections on the
// grid of the totals, the first nu-fission), the children's net by class of the collision's site and energy band [ncell][nb + 1] (the last: nu-fission, to be
// divided by k), and the net loss (absorption and scattering below the lowest edge). Beyond every stage of `stage` optical depths a path goes on with
// probability `go`. par, cell [R]: the field's region and the class of a region. With sq: for every
// particle, sq [n][nx] = sum over the regions of (score x scale [R0][nx])^2 / w^2
void tally(const Ctx* g, int64_t n, const double* r, const double* u, const double* E, const double* w, const float* rx, int nx, const int32_t* par, int R0, const int32_t* cell,
           int ncell, int nb, const double* ob, const double* ac, double stage, double go, uint64_t seed, const double* scale, double* sq, double* rate,
           double* child, double* loss)
{
  double lost = 0;
#pragma omp parallel reduction(+ : lost)
  {
    Line* L = malloc(sizeof(Line)); float* t = aligned_alloc(64, 4 * (SMAX + 16) * sizeof(float)); float *ex = t + SMAX + 16, *sg = ex + SMAX + 16;
    double* T = calloc((size_t)R0 * nx, sizeof(double)); double* K = calloc((size_t)ncell * (nb + 1), sizeof(double)); double* P = calloc(ncell, sizeof(double)); int* seen = malloc(ncell * sizeof(int)); int* sm = malloc(ncell * sizeof(int));
    double* A = calloc(R0, sizeof(double)); int *hit = malloc(R0 * sizeof(int)), *hm = malloc(R0 * sizeof(int));
#pragma omp for schedule(static, 256)
    for (int64_t i = 0; i < n; ++i) {
      const double e = E[i], *o = u + 3 * i; if (!(e > ob[0]) || w[i] == 0) continue;
      uint64_t s = seed * 0x9E3779B97F4A7C15ull ^ (uint64_t)(i + 1) * 0xD1B54A32D192ED03ull; rnd(&s);
      int m = 1; while (m < 30 && rnd(&s) < go) ++m;                     // the stages of this path
      const double st = sqrt(o[0] * o[0] + o[1] * o[1]) + 1e-12, depth = m * stage; double sv[MMAX], f, lo = 1e30; int q;
      totals(g, e, &q, &f, sv); for (int j = 0; j < g->nmat; ++j) lo = lo < sv[j] ? lo : sv[j];
      at(g, L, r[2 * i], r[2 * i + 1]); walk(g, L, o[0] / st, o[1] / st, st, depth / lo * st);
      const int ns = L->n; float a = 0; int k = 0;
      for (; k < ns && a < depth; ++k) { t[k] = a; sg[k] = sv[g->mat[L->reg[k]]] * L->len[k]; a += sg[k]; }
      const int nk = k; t[nk] = a;
#pragma omp simd
      for (int j = 0; j <= nk; ++j) ex[j] = ex5(-t[j]);
      int nc = 0, nh = 0; const float ig = 1 / go; float wt = 1, next = stage;
      for (int j = 0; j < nk; ++j) {
        while (t[j] >= next) { wt *= ig; next += stage; }
        const int reg = L->reg[j], mt = g->mat[reg], c = cell[reg]; const double x = w[i] * wt * (sg[j] > 1e-3f ? ex[j] - ex[j + 1] : ex[j] * sg[j] * (1 - 0.5f * sg[j]));       // collisions here
        if (P[c] == 0) { seen[nc] = c; sm[nc++] = mt; } P[c] += x; if (P[c] == 0) P[c] = 1e-300;
        if (mt) { const int p = par[reg]; if (A[p] == 0) { hit[nh] = p; hm[nh++] = mt; A[p] = 1e-300; } A[p] += x / sv[mt]; }
      }
      double* z2 = sq ? sq + (size_t)i * nx : 0;
      for (int h = 0; h < nh; ++h) {
        const int p = hit[h]; const float* y = rx + ((size_t)hm[h] * g->un + q) * nx; double* z = T + (size_t)p * nx; const double v = A[p]; A[p] = 0;
        for (int l = 0; l < nx; ++l) { const double c = v * (y[l] + f * (y[nx + l] - y[l])); z[l] += c; if (z2) { const double c2 = c * scale[(size_t)p * nx + l]; z2[l] += c2 * c2 / (w[i] * w[i]); } }
      }
      int top = 0, hi = nb; while (hi - top > 1) { const int b = (top + hi) >> 1; if (ob[b] <= e) top = b; else hi = b; }
      for (int j = 0; j < nc; ++j) {
        const int c = seen[j], mt = sm[j]; const double x = P[c] / sv[mt]; double* y = K + (size_t)c * (nb + 1); double kept = 0; P[c] = 0;
        if (mt) { const float* v = rx + ((size_t)mt * g->un + q) * nx; y[nb] += x * (v[0] + f * (v[nx] - v[0])); }
        for (int l = 0; l < g->nn; ++l) {
          if (g->nm[l] != mt) continue;
          const double S = x * elastic(g, l, q, f), A = g->A[l], al = (A - 1) * (A - 1) / ((A + 1) * (A + 1)); double up = 1;
          if (S == 0) continue;
          for (int b = top; b >= 0; --b) {
            const double mc = (2 * ob[b] / e - 1 - al) / (1 - al), d = mc <= -1 ? 0 : 0.5 * lawcdf(g, ac, l, e, mc < 1 ? mc : 1);
            y[b] += S * (up - d); up = d; if (d <= 0) break;
          }
          kept += S * (1 - up);
        }
        lost += x * sv[mt] - kept;
      }
    }
#pragma omp critical
    { for (size_t j = 0; j < (size_t)R0 * nx; ++j) rate[j] += T[j]; for (size_t j = 0; j < (size_t)ncell * (nb + 1); ++j) child[j] += K[j]; }
    free(L); free(t); free(T); free(K); free(P); free(seen); free(sm); free(A); free(hit); free(hm);
  }
  *loss = lost;
}
