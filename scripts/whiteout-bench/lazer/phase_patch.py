#!/usr/bin/env python3
"""Insert cumulative phase timers into LaZer's LNP-Lite prover (src/labrados/lnp.c)
and dump them from pack.c. Usage: lazer_phase_patch.py <lazer-root>"""
import sys, pathlib

root = pathlib.Path(sys.argv[1])
lnp = root / "src/labrados/lnp.c"
pack = root / "src/labrados/pack.c"
s = lnp.read_text()
if "LNPPH(" in s:
    sys.exit("already patched")

HEADER = r'''
/* ---- phase profiler (local measurement patch) ---- */
#include <time.h>
#define LNPPH_N 20
static double lnp_ph_t[LNPPH_N];
static unsigned lnp_ph_n[LNPPH_N];
static int lnp_ph_cur = -1;
static struct timespec lnp_ph_last;
static const char *lnp_ph_name[LNPPH_N] = {
  "init (witness/statement/comkey, s->polx)",
  "loop1: sample y (Gaussian), g, umask, rs",
  "commit ts=A1s*s~+A2s*rs, bindec, U1",
  "JL sample + project s_i + carry reject",
  "rv, commit tv=A1v*v~+A2v*rv, U2",
  "JL project v~, z=y+Pv, reject",
  "Zq aggregation (lnp_aggregate_zq)",
  "h = agg(s)+g, bindec, vanishing cnst, U4",
  "Rq aggregation (lnp_aggregate_rq)",
  "outer: sample y1 (Gaussian)",
  "outer: w1 = A1*y1",
  "outer: garbage g0,g1,u",
  "inner: sample y2 (Gaussian)",
  "inner: w = w1+A2*y2, bindec, v, U5, challenge",
  "inner: z2 = y2+c*r, reject",
  "z1 = y1+c*(s~,v~), reject",
  "decompose z1,z2",
  "addchecks (output statement)",
  "", ""};
static void LNPPH(int k) {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  if (lnp_ph_cur >= 0)
    lnp_ph_t[lnp_ph_cur] += (now.tv_sec - lnp_ph_last.tv_sec) * 1e3
                          + (now.tv_nsec - lnp_ph_last.tv_nsec) * 1e-6;
  lnp_ph_cur = k;
  lnp_ph_last = now;
  if (k >= 0) lnp_ph_n[k]++;
}
void lnp_ph_dump(const char *tag);
void lnp_ph_dump(const char *tag) {
  double tot = 0;
  for (int i = 0; i < LNPPH_N; i++) tot += lnp_ph_t[i];
  for (int i = 0; i < LNPPH_N; i++) {
    if (lnp_ph_n[i] == 0) continue;
    printf("LNPPH %s %2d %9.2f ms x%-3u %s\n", tag, i, lnp_ph_t[i], lnp_ph_n[i], lnp_ph_name[i]);
  }
  printf("LNPPH %s total %9.2f ms\n", tag, tot);
  for (int i = 0; i < LNPPH_N; i++) { lnp_ph_t[i] = 0; lnp_ph_n[i] = 0; }
  lnp_ph_cur = -1;
}
/* ---- end phase profiler ---- */
'''

def once(hay, needle):
    c = hay.count(needle)
    if c != 1:
        sys.exit(f"anchor count {c} != 1: {needle!r}")

def before(hay, needle, ins):
    once(hay, needle)
    return hay.replace(needle, ins + needle)

def after(hay, needle, ins):
    once(hay, needle)
    return hay.replace(needle, needle + ins)

# header after the last #include at top of file
fn = "void lnp_prove(lnp_proof pi, statement ost, witness owt, const statement ist, const witness iwt, const lnp_params pp) {"
s = before(s, fn, HEADER + "\n")
body_start = s.index(fn)
head, body = s[:body_start], s[body_start:]
end = body.index("\n}\n") + 3
fbody, rest = body[:end], body[end:]

fbody = before(fbody, "    lnp_witness_init(owt, pp);", "    LNPPH(0);\n")
fbody = after(fbody, "rej_loop1:\n", "    LNPPH(1);\n")
fbody = before(fbody, "    // commit ts = A1s*stilde + A2s*rs\n", "    LNPPH(2);\n")
fbody = before(fbody, "    // 1.projection Pi*s[i] + umask[i]", "    LNPPH(3);\n")
fbody = before(fbody, "    // rv: uniform binary mlwe secret", "    LNPPH(4);\n")
fbody = before(fbody, "    // project v and mask the projection", "    LNPPH(5);\n")
fbody = before(fbody, "    lnp_aggregate_zq (zqagg, pp, ist, jlmat1", "    LNPPH(6);\n")
fbody = before(fbody, "    // scatter svtildex (natural", "    LNPPH(7);\n")
fbody = before(fbody, "    // aggregate rq eqs\n", "    LNPPH(8);\n")
fbody = after(fbody, "rej_loop2_outer:\n", "    LNPPH(9);\n")
fbody = before(fbody, "    // wsy1 = A1s_split * y1s", "    LNPPH(10);\n")
fbody = before(fbody, "    // garbage polynomials g0, g1, u", "    LNPPH(11);\n")
fbody = after(fbody, "rej_loop2_inner:\n", "    LNPPH(12);\n")
fbody = before(fbody, "    // ws = wsy1 + A2s * y2s", "    LNPPH(13);\n")
fbody = before(fbody, "    // z2 = y2 + c*(rs,rv)", "    LNPPH(14);\n")
fbody = before(fbody, "    // sample z1 = y1 + c*(stilde,vtilde)", "    LNPPH(15);\n")
fbody = before(fbody, "    // copy decomposed z1 and z2 to sout", "    LNPPH(16);\n")
fbody = before(fbody, "    lnp_addchecks (ost, pp, pi, cx, finalcnst);", "    LNPPH(17);\n")
fbody = before(fbody, "    for (i = 0; i < LIFTS; i++)\n        sparsecnst_free (zqagg[i]);\n    sparsecnst_free (finalcnst);\n\n    polxvec_free(tmp1x);",
               "    LNPPH(-1);\n")
lnp.write_text(head + fbody + rest)

p = pack.read_text()
if "lnp_ph_dump" not in p:
    anchor = '    timing_start(&time,"LNP Prover");\n    lnp_prove (pi->zkp[0], tst[j^1], twt[j^1], tst[j], twt[j], pp->zkp[0]);\n    timing_end(&time);\n    timing_print(&time, 2);\n'
    once(p, anchor)
    p = p.replace(anchor, anchor + '    lnp_ph_dump("prove");\n')
    p = p.replace('void pack_prove(', 'void lnp_ph_dump(const char *tag);\n\nvoid pack_prove(', 1)
    pack.write_text(p)
print("patched")
