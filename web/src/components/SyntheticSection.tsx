import React, { useState } from "react";
import { Sparkles, Layers, Sliders, CheckCircle2, Clock, ShieldCheck, ArrowRight, Plus, Equal } from "lucide-react";

export const SyntheticSection: React.FC = () => {
  const [activeTab, setActiveTab] = useState<"sie" | "sersic" | "shear" | "psf" | "noise">("sie");

  const components = [
    {
      id: "sie",
      title: "Singular Isothermal Ellipsoid (SIE)",
      tag: "lenstronomy.LensModel",
      status: "Phase 1 Implemented & Validated",
      formula: `θ_E = 4π (σ_v / c)² (D_ls / D_s)`,
      summary:
        "The standard cosmological mass model for early-type deflector galaxies. Characterized by velocity dispersion $\\sigma_v$ (150–350 km/s), axis ratio $q = b/a$ (0.6–0.95), and position angle $\\phi$. Produces singular density profile $\\rho(r) \\propto r^{-2}$ with flat circular velocity curves.",
    },
    {
      id: "sersic",
      title: "Clumpy Sérsic Source Profile",
      tag: "Source Light Model",
      status: "Phase 2 Target",
      formula: `I(R) = I_e \\exp( -b_n [(R / R_e)^{1/n} - 1] )`,
      summary:
        "High-redshift star-forming background galaxies ($z_s \\sim 1.5 - 3.5$) are modeled as an exponential disk ($n \\approx 1$) or spheroid with embedded sub-kiloparsec star-forming knots to realistically reproduce clumpy, discontinuous arc substructures.",
    },
    {
      id: "shear",
      title: "External Gravitational Shear",
      tag: "Environmental Tidal Field",
      status: "Phase 1 Implemented & Validated",
      formula: `ψ_ext = 0.5 γ_1 (x² - y²) + γ_2 x y`,
      summary:
        "Tidal gravitational perturbations from nearby line-of-sight galaxies and cluster filaments parameterized by shear strength $\\gamma \\sim 0.01 - 0.15$ and orientation angle $\\phi_\\gamma$, breaking elliptical symmetry and producing fold and cusp caustics.",
    },
    {
      id: "psf",
      title: "Empirical Subaru HSC PSF Convolution",
      tag: "Atmospheric Seeing Kernel",
      status: "Phase 2 Target",
      formula: `I_obs(x, y) = [I_lens(x, y) ⊗ PSF_band(x, y)]`,
      summary:
        "Instead of simplistic Gaussian approximations, empirical spatially varying PSF kernels are queried directly from HSC-SSP PDR3 survey calibration databases via downloadPsf tools, matching exact $0.6'' - 0.8''$ band-dependent seeing.",
    },
    {
      id: "noise",
      title: "Physical Photon Poisson Noise Injection",
      tag: "Astrophysical Unit Consistency",
      status: "Phase 2 Target",
      formula: `Var(F) = F / g_eff + σ_sky² | g_eff = t_exp / GAIN`,
      summary:
        "Injected lensed source flux contributes Poisson shot noise based on effective survey exposure time ($t_{\\text{exp}}$) and detector gain. We inject physically calibrated source flux directly into real HSC unlensed sky cutouts without adding artificial Gaussian blur.",
    },
  ];

  const current = components.find((c) => c.id === activeTab)!;

  return (
    <section id="synthetic" className="py-20 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/60 bg-[#040711]">
      <div className="max-w-7xl mx-auto space-y-12">
        {/* Header */}
        <div className="space-y-3 max-w-3xl">
          <div className="inline-flex items-center gap-2 text-xs font-mono text-[#38bdf8] tracking-wider uppercase">
            <span className="w-1.5 h-1.5 rounded-full bg-[#38bdf8] animate-pulse" />
            Section 07 — Planned Research Phase
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
              Synthetic Gravitational Lens Injection
            </h2>
            <span className="px-2.5 py-1 rounded bg-amber-500/10 text-amber-400 border border-amber-500/30 font-mono text-xs">
              Phase 2 Proposal (Phase 1 Physics Engine Complete)
            </span>
          </div>
          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            Our benchmarks conclusively demonstrated that training pool scarcity {"(N_pos = 7)"} represents the definitive bottleneck. To discover strong lenses across the full 1,400 deg² Subaru survey, we must synthesize thousands of physically authentic lenses injected into empirical survey backgrounds.
          </p>
        </div>

        {/* 1. The Physical Composition Equation Flowchart */}
        <div className="p-6 lg:p-8 bg-[#080d1a] border border-[#1e2b47] rounded-lg space-y-6">
          <div className="flex items-center justify-between pb-3 border-b border-[#1e2b47]">
            <span className="font-mono text-xs uppercase tracking-wider text-[#d4af37]">Physical Synthesis Equation</span>
            <span className="font-mono text-xs text-slate-400">Reports/synthetic_lens_injection_design.md</span>
          </div>

          {/* Visual Equation Blocks */}
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3 items-center text-center font-mono text-xs">
            {/* Block 1 */}
            <div className="p-4 bg-[#0d1424] border border-[#1e2b47] rounded-lg space-y-2">
              <div className="w-8 h-8 mx-auto rounded bg-[#1e2b47] flex items-center justify-center text-slate-300 font-bold">
                BG
              </div>
              <div className="font-bold text-white text-sm">Real HSC Galaxy</div>
              <div className="text-[11px] text-slate-400">Target early-type deflector from survey cutout</div>
            </div>

            {/* Block 2 */}
            <div className="p-4 bg-[#0d1424] border border-[#1e2b47] rounded-lg space-y-2">
              <div className="w-8 h-8 mx-auto rounded bg-[#1e2b47] flex items-center justify-center text-[#38bdf8] font-bold">
                SRC
              </div>
              <div className="font-bold text-white text-sm">Sérsic Source</div>
              <div className="text-[11px] text-slate-400">Distant star-former with clumpy starburst knots</div>
            </div>

            {/* Block 3 */}
            <div className="p-4 bg-[#0d1424] border border-[#d4af37]/40 rounded-lg space-y-2 bg-[#d4af37]/5">
              <div className="w-8 h-8 mx-auto rounded bg-[#d4af37]/20 flex items-center justify-center text-[#e2ba54] font-bold">
                SIE
              </div>
              <div className="font-bold text-[#e2ba54] text-sm">SIE + Shear Physics</div>
              <div className="text-[11px] text-slate-400">Ray-tracing lens equation via lenstronomy</div>
            </div>

            {/* Block 4 */}
            <div className="p-4 bg-[#0d1424] border border-[#1e2b47] rounded-lg space-y-2">
              <div className="w-8 h-8 mx-auto rounded bg-[#1e2b47] flex items-center justify-center text-emerald-400 font-bold">
                PSF
              </div>
              <div className="font-bold text-white text-sm">Empirical HSC PSF</div>
              <div className="text-[11px] text-slate-400">Band-dependent seeing convolution (0.6" - 0.8")</div>
            </div>

            {/* Block 5: Result */}
            <div className="col-span-2 md:col-span-1 p-4 bg-[#0d1424] border-2 border-emerald-500/50 rounded-lg space-y-2 shadow-lg shadow-emerald-500/5">
              <div className="w-8 h-8 mx-auto rounded bg-emerald-500/20 flex items-center justify-center text-emerald-400 font-bold">
                OUT
              </div>
              <div className="font-bold text-emerald-400 text-sm">Synthetic Injection</div>
              <div className="text-[11px] text-slate-300">5-band calibrated cutout with Poisson noise</div>
            </div>
          </div>
        </div>

        {/* 2. Interactive Component Inspector */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Navigation Pill Buttons */}
          <div className="lg:col-span-4 space-y-2 font-mono text-xs">
            {components.map((c) => {
              const isSelected = c.id === activeTab;
              return (
                <button
                  key={c.id}
                  onClick={() => setActiveTab(c.id as any)}
                  className={`w-full p-3.5 rounded-lg border text-left transition-all ${
                    isSelected
                      ? "bg-[#0d1424] border-[#d4af37] text-white shadow-lg"
                      : "bg-[#080d1a] border-[#1e2b47] text-slate-400 hover:text-white"
                  }`}
                >
                  <div className="flex items-center justify-between text-[10px] text-slate-500">
                    <span>{c.tag}</span>
                    <span
                      className={`px-1.5 py-0.2 rounded text-[9px] ${
                        c.status.includes("Phase 1")
                          ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/30"
                          : "bg-blue-500/10 text-blue-400 border border-blue-500/30"
                      }`}
                    >
                      {c.status.includes("Phase 1") ? "Validated" : "Phase 2"}
                    </span>
                  </div>
                  <div className="font-serif text-sm font-semibold text-white mt-1">{c.title}</div>
                </button>
              );
            })}
          </div>

          {/* Detailed Component View Card */}
          <div className="lg:col-span-8 bg-[#080d1a] border border-[#1e2b47] rounded-lg p-6 lg:p-8 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-mono text-[#d4af37] uppercase tracking-wider">{current.tag}</span>
              <span
                className={`px-2 py-0.5 rounded text-xs font-mono ${
                  current.status.includes("Phase 1")
                    ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/30"
                    : "bg-blue-500/10 text-blue-400 border border-blue-500/30"
                }`}
              >
                {current.status}
              </span>
            </div>

            <h3 className="font-serif text-2xl text-white font-medium">{current.title}</h3>

            <div className="p-3.5 bg-[#040711] border border-[#1e2b47] rounded font-mono text-sm text-[#e2ba54]">
              {current.formula}
            </div>

            <p className="text-sm text-slate-300 leading-relaxed font-sans">{current.summary}</p>

            {/* Phase 1 Verification Notice */}
            <div className="pt-4 border-t border-[#1e2b47] flex items-center justify-between text-xs font-mono text-slate-400">
              <span className="flex items-center gap-1.5 text-emerald-400">
                <CheckCircle2 className="w-4 h-4" />
                <span>Phase 1 Module Tested: src/simulation/lens_physics.py (20 unit tests)</span>
              </span>
              <span className="text-slate-500">lenstronomy 1.14.3</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
