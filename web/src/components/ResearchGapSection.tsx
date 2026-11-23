import React from "react";
import { Sparkles, Layers, Compass, ShieldAlert, Cpu, Eye, Target } from "lucide-react";

export const ResearchGapSection: React.FC = () => {
  return (
    <section id="research-gap" className="py-24 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/70 bg-[#040711] relative">
      <div className="max-w-7xl mx-auto space-y-16">
        {/* Section Header */}
        <div className="space-y-4 max-w-4xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-mono uppercase tracking-wider bg-purple-500/10 text-purple-400 border border-purple-500/30">
            <Sparkles className="w-3.5 h-3.5 text-purple-400" />
            <span>Section 05 — Research Gap & Methodological Motivation</span>
          </div>

          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            Research Gap & Academic Motivation
          </h2>

          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            While deep learning in astronomical surveys has advanced considerably, prior literature leaves a distinct convergence of methodological questions unaddressed in data-constrained regimes.
          </p>
        </div>

        {/* 5 Core Research Gap Dimensions */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Left Column: Conceptual Nuances */}
          <div className="lg:col-span-6 space-y-6 text-xs text-slate-300 leading-relaxed font-sans">
            <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-xl space-y-3">
              <div className="flex items-center gap-2 text-[#38bdf8] font-mono text-xs font-semibold">
                <Target className="w-4 h-4" />
                <span>1. Extreme Scarcity Real-Data Benchmarking (N_pos ≤ 10)</span>
              </div>
              <p className="text-slate-400">
                Most published studies evaluate neural networks trained on 10<sup>4</sup> to 10<sup>5</sup> synthetic lenses <a href="#ref-5" className="text-[#38bdf8] hover:underline">[5]</a>, <a href="#ref-7" className="text-[#38bdf8] hover:underline">[7]</a>. There is a notable absence of controlled, transparent benchmarks exploring how custom lightweight CNNs (<code className="text-white">CompactResNet</code>) and deep networks (<code className="text-white">ResNet-18</code>) perform when trained strictly on very small pools of authentic survey lenses (<em>N</em><sub>pos</sub> = 7 in train) under severe class imbalance (25:1).
              </p>
            </div>

            <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-xl space-y-3">
              <div className="flex items-center gap-2 text-amber-400 font-mono text-xs font-semibold">
                <ShieldAlert className="w-4 h-4" />
                <span>2. Honest Candidate-Level Test Set Granularity</span>
              </div>
              <p className="text-slate-400">
                When independent real test sets contain only a single confirmed lens (<em>N</em><sub>pos</sub> = 1), test ROC-AUC is mathematically equal to the fraction of negative candidates scored lower than that single object. Reporting high test accuracy or isolated ROC-AUC without qualifying this extreme sample size is scientifically misleading. We explicitly report positive probability and full candidate ordinal rank alongside metrics.
              </p>
            </div>

            <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-xl space-y-3">
              <div className="flex items-center gap-2 text-emerald-400 font-mono text-xs font-semibold">
                <Compass className="w-4 h-4" />
                <span>3. Dihedral $D_4$ Augmentation vs. Equivariance Under Scarcity</span>
              </div>
              <p className="text-slate-400">
                While continuous group-equivariant networks have been demonstrated for radio galaxy morphology <a href="#ref-18" className="text-[#38bdf8] hover:underline">[18]</a>, the explicit comparative benefit of discrete dihedral group ($D_4$) spatial augmentation on multi-band optical coadds with extreme class imbalance has not been systematically documented alongside loss landscape convergence.
              </p>
            </div>
          </div>

          {/* Right Column: Multi-Band & Synthetic Injection */}
          <div className="lg:col-span-6 space-y-6 text-xs text-slate-300 leading-relaxed font-sans">
            <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-xl space-y-3">
              <div className="flex items-center gap-2 text-[#e2ba54] font-mono text-xs font-semibold">
                <Layers className="w-4 h-4" />
                <span>4. Simultaneous Five-Band Optical Coadds ($g, r, i, z, y$)</span>
              </div>
              <p className="text-slate-400">
                Existing surveys frequently compress astronomical images into 3-band RGB composites <a href="#ref-9" className="text-[#38bdf8] hover:underline">[9]</a> or train on single detection bands <a href="#ref-6" className="text-[#38bdf8] hover:underline">[6]</a>. Evaluating five synchronized optical filters simultaneously in native FITS floating-point arrays—preserving the near-infrared $z$ and $y$ bands where massive elliptical deflectors are brightest—provides a richer multi-spectral representation.
              </p>
            </div>

            <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-xl space-y-3">
              <div className="flex items-center gap-2 text-purple-400 font-mono text-xs font-semibold">
                <Cpu className="w-4 h-4" />
                <span>5. Realistic Empirical PSF Injection Bridge (Phase 1 to Phase 2)</span>
              </div>
              <p className="text-slate-400">
                Rather than treating synthetic injection as a detached exercise, we build a modular, test-validated lens physics engine (`src/simulation/lens_physics.py` passing 163 tests) that convolved ray-traced lensed sources with authentic Subaru HSC PSFs and injects them directly into real survey background cutouts, establishing a controlled ablation: Real-Only $\rightarrow$ Synthetic-Only $\rightarrow$ Real-Plus-Synthetic.
              </p>
            </div>

            <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-xl space-y-3">
              <div className="flex items-center gap-2 text-[#38bdf8] font-mono text-xs font-semibold">
                <Eye className="w-4 h-4" />
                <span>6. Vision Transformers for Annular Symmetry</span>
              </div>
              <p className="text-slate-400">
                Recent findings by Parlange et al. (2026) <a href="#ref-17" className="text-[#38bdf8] hover:underline">[17]</a> demonstrate that Vision Transformers can model long-range spatial correlations more effectively than localized convolutions. We incorporate ViT exploration into our planned roadmap to test whether self-attention resolves faint counter-images obscured by deflector glare.
              </p>
            </div>
          </div>
        </div>

        {/* Framing & Integrity Note */}
        <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-xl text-xs text-slate-300 leading-relaxed font-sans">
          <span className="text-[#d4af37] font-mono uppercase tracking-wider font-semibold block mb-1">
            Academic Scope & Positioning:
          </span>
          <p className="text-slate-400">
            We do not claim that these challenges are entirely unstudied in the literature. Rather, the primary contribution of this research lies in the <strong>specific combination of questions investigated</strong>: evaluating compact vs. deep residual architectures under extreme positive scarcity in real five-band HSC imaging, quantifying dihedral group augmentation benefits, and developing a physically validated, survey-PSF convolved synthetic injection pipeline under strict candidate-level splitting and transparent statistical reporting.
          </p>
        </div>
      </div>
    </section>
  );
};
