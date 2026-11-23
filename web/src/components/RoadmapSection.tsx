import React from "react";
import { RESEARCH_MILESTONES } from "../data/experimentsData";
import { CheckCircle2, Clock, ArrowRight, ShieldCheck, Milestone, Compass } from "lucide-react";

export const RoadmapSection: React.FC = () => {
  return (
    <section id="roadmap" className="py-20 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/60 bg-[#080d1a]">
      <div className="max-w-7xl mx-auto space-y-12">
        {/* Header */}
        <div className="space-y-3 max-w-3xl">
          <div className="inline-flex items-center gap-2 text-xs font-mono text-[#d4af37] tracking-wider uppercase">
            <span className="w-1.5 h-1.5 rounded-full bg-[#d4af37]" />
            Section 08 — Research Trajectory
          </div>
          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            Research Roadmap & Next Milestones
          </h2>
          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            From pilot controlled baselines to full-survey automated strong lens discovery across the 1,400 deg² Subaru Hyper Suprime-Cam footprint.
          </p>
        </div>

        {/* Milestone Timeline List */}
        <div className="space-y-4">
          {RESEARCH_MILESTONES.map((m, idx) => {
            const isCompleted = m.status.includes("Completed");
            return (
              <div
                key={m.phase}
                className={`p-6 rounded-lg border transition-all ${
                  isCompleted
                    ? "bg-[#040711] border-[#1e2b47]/80 hover:border-[#1e2b47]"
                    : "bg-[#0d1424] border-[#d4af37]/40 shadow-lg shadow-[#d4af37]/5"
                }`}
              >
                <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-3 mb-3 border-b border-[#1e2b47]/60">
                  <div className="flex items-center gap-3">
                    <div
                      className={`w-7 h-7 rounded-full flex items-center justify-center font-mono text-xs font-bold ${
                        isCompleted
                          ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/30"
                          : "bg-[#d4af37]/20 text-[#e2ba54] border border-[#d4af37]/40"
                      }`}
                    >
                      {isCompleted ? <CheckCircle2 className="w-4 h-4" /> : <Clock className="w-4 h-4" />}
                    </div>
                    <div>
                      <span className="text-xs font-mono text-[#d4af37] uppercase tracking-wider">{m.phase}</span>
                      <h3 className="font-serif text-lg font-bold text-white">{m.title}</h3>
                    </div>
                  </div>

                  <div className="flex items-center gap-2 font-mono text-xs">
                    <span className="text-slate-500">{m.date}</span>
                    <span
                      className={`px-2 py-0.5 rounded text-[11px] ${
                        isCompleted
                          ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/30"
                          : "bg-amber-500/10 text-amber-400 border border-amber-500/30"
                      }`}
                    >
                      {m.status}
                    </span>
                  </div>
                </div>

                <p className="text-xs sm:text-sm text-slate-300 leading-relaxed font-sans">{m.summary}</p>
              </div>
            );
          })}
        </div>

        {/* Six Concrete Next Research Objectives */}
        <div className="p-6 lg:p-8 bg-[#040711] border border-[#1e2b47] rounded-lg space-y-6">
          <div className="flex items-center gap-2 text-xs font-mono text-[#38bdf8] uppercase tracking-wider">
            <Milestone className="w-4 h-4" />
            <span>Immediate Concrete Objectives for Phase 2 & 3</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5 text-xs text-slate-300">
            <div className="p-4 bg-[#080d1a] border border-[#1e2b47] rounded space-y-1.5">
              <span className="font-mono text-[#d4af37] font-bold">Objective 01</span>
              <h4 className="font-semibold text-white text-sm">Source Modeling & Clumpy Starbursts</h4>
              <p className="text-slate-400 leading-relaxed">
                Implement multi-component Sérsic disk source profiles with random star-forming clumps and knots using <code className="text-[#38bdf8]">lenstronomy</code>.
              </p>
            </div>

            <div className="p-4 bg-[#080d1a] border border-[#1e2b47] rounded space-y-1.5">
              <span className="font-mono text-[#d4af37] font-bold">Objective 02</span>
              <h4 className="font-semibold text-white text-sm">Empirical HSC PSF Ingestion</h4>
              <p className="text-slate-400 leading-relaxed">
                Query spatial seeing kernels for each cutout via <code className="text-[#38bdf8]">downloadPsf.py</code> to match true survey atmospheric blur across all 5 bands.
              </p>
            </div>

            <div className="p-4 bg-[#080d1a] border border-[#1e2b47] rounded space-y-1.5">
              <span className="font-mono text-[#d4af37] font-bold">Objective 03</span>
              <h4 className="font-semibold text-white text-sm">Expand Positive Training Pool</h4>
              <p className="text-slate-400 leading-relaxed">
                Generate 5,000+ synthetic lens cutouts spanning broad cosmological distributions of Einstein radius, mass, velocity dispersion, and source redshifts.
              </p>
            </div>

            <div className="p-4 bg-[#080d1a] border border-[#1e2b47] rounded space-y-1.5">
              <span className="font-mono text-[#38bdf8] font-bold">Objective 04</span>
              <h4 className="font-semibold text-white text-sm">Real vs. Real+Synthetic Benchmark</h4>
              <p className="text-slate-400 leading-relaxed">
                Conduct a rigorous ablation study testing whether synthetic pre-training followed by real-lens fine-tuning resolves the {"N_pos = 1"} test ranking volatility.
              </p>
            </div>

            <div className="p-4 bg-[#080d1a] border border-[#1e2b47] rounded space-y-1.5">
              <span className="font-mono text-[#38bdf8] font-bold">Objective 05</span>
              <h4 className="font-semibold text-white text-sm">Equivariant & ViT Architectures</h4>
              <p className="text-slate-400 leading-relaxed">
                Evaluate rotation-equivariant steerable CNNs (e2cnn) and Vision Transformers (ViT) to assess whether global self-attention improves tangential arc detection.
              </p>
            </div>

            <div className="p-4 bg-[#080d1a] border border-[#1e2b47] rounded space-y-1.5">
              <span className="font-mono text-[#38bdf8] font-bold">Objective 06</span>
              <h4 className="font-semibold text-white text-sm">Full 1,400 deg² Survey Inference</h4>
              <p className="text-slate-400 leading-relaxed">
                Deploy the optimized pipeline across wide-field HSC coadds, performing automated candidate screening and automated candidate cataloging for telescope follow-up.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
