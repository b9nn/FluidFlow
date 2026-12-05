# Draft reply to Jesús — Results restructure (2026-09-09)

**To:** Jesús Parra
**Cc:** Callum Camazzola, Sean Peterson, Emiro Ibarra, Matías Zañartu
**Subject:** Re: Results section — restructured, plus two things to flag

---

Hi Jesús,

Thanks — the two-analysis structure is clearly right, and it's now implemented.
Results is exactly those two subsections; both carry TBCM and BM side by side,
Table 1 has all eight rows at N=50, CPP is dropped, and the richer-outputs
material is a closing paragraph. The manuscript compiles; figures are ready for
Overleaf.

Three things worth your time before we meet.

**1. The TBCM rich-output data already existed, under another name.**
`dataset_JASA.csv` *is* the TBCM model with ACFL/PC/CPP — we verified that all
43,102 rows of our TBCM file match its `a_LCA = 0.6` slice, with F0 agreeing to
1e-8 and SPL offset by exactly 30 dB. So you were right that we had everything;
it was just filed as a separate dataset. We've standardised on the JASA export,
since its SPL convention matches the BCM source.

**2. I think the map request had a mix-up.** Fig. 2 in the draft is already
TBCM, and already has a_TA on x and a_CT on y — it follows JASA Figs. 3 and 6.
The figure with a_CT on x is an older heatmap that isn't in the paper. What was
genuinely missing was a **BM** map, which now exists. Since BM is randomly
sampled with no grid, its reference column is a dense fit to all 4,647 rows
rather than an ODE solution — labelled as such.

**3. Following your earlier note to lead with the multi-output head changed
the headline result, and I'd like your read on it.** With the joint head as the
primary setting, transfer looks considerably better at very low N than our
previous draft claimed:

- **TBCM (aligned source):** transfer beats TabPFN on *all four* outputs at
  N=10, and holds f_o through N=50.
- **BM (misaligned):** transfer wins once — f_o at N=10 — and loses the other
  19 of 20 comparisons.

I think this is a better paper than the version where TabPFN simply won
everywhere. It gives transfer a real, characterised regime, and the contrast
between the two targets becomes the actual finding: what alignment buys you is
not accuracy so much as *how long* the prior stays useful — through N=50 on
TBCM, only N=10 on BM. It also makes the practical point sharper, since you
can't tell which regime you're in without running the simulations the surrogate
exists to avoid.

Two smaller notes:

- **Runtime is out.** Your June note had asked to keep it in the main text, but
  that sits badly with a two-analysis Results, so we dropped the subsection.
  The one point it carried — that transfer pays its pretraining cost before
  knowing whether the prior will help — is now a clause in the Discussion.
- **Structured missing modalities.** Not implemented — we dropped the
  placeholder. Happy to leave it out or pick it up, your call.

Callum and I are free tomorrow whenever suits.

Best,
Ben

---

## Notes for Ben (delete before sending)

- Numbers are from the final committed runs: `tbcm_ext_tabpfn.json`,
  `bm_ext_tabpfn.json` (both 4-output multi-head), `*_ext_transfer.json`.
- BM's multi-head was re-run with four outputs so the two targets' joint heads
  stack the same blocks — the earlier BM run stacked five (with CPP) and was
  not comparable to TBCM's.
- Not mentioned deliberately: the abstract had claimed TabPFN beat transfer at
  every N, which was false. Fixed; no need to advertise it.
- Attach if useful: `tbcm_ext_metrics_vs_n.png`, `bm_ext_metrics_vs_n.png`,
  `bm_motor_map_F0.png`.
