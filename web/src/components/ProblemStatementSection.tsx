import React from "react";
import { AlertTriangle, Database, RefreshCw, Compass, Binary, Target, ShieldCheck, HelpCircle } from "lucide-react";

export const ProblemStatementSection: React.FC = () => {
  return (
    <section id="problem-statement" className="py-24 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/70 bg-[#080d1a] relative">
      <div className="max-w-7xl mx-auto space-y-16">
        {/* Section Header */}
        <div className="space-y-4 max-w-4xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-mono uppercase tracking-wider bg-amber-500/10 text-amber-400 border border-amber-500/30">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
            <span>Section 02 — Formal Research Formulation</span>
          </div>

          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            Problem Statement & Experimental Bottlenecks
          </h2>

          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            Characterizing the fundamental barriers preventing off-the-shelf computer vision models from delivering reliable, unbiased strong gravitational lens discovery in real wide-field optical survey data.
          </p>
        </div>

        {/* 6 Problem Dimensions Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {/* Card 1: Rarity */}
          <div className="p-6 bg-[#040711] border border-[#1e2b47] rounded-xl space-y-3 relative group hover:border-[#38bdf8]/50 transition-all">
            <div className="flex items-center justify-between text-xs font-mono text-[#38bdf8]">
              <span className="font-bold">DIMENSION 01</span>
              <Database className="w-4 h-4 text-[#38bdf8]" />
            </div>
            <h3 className="font-serif text-lg font-medium text-white group-hover:text-[#38bdf8] transition-colors">
              Extreme Observational Rarity
            </h3>
            <p className="text-xs text-slate-400 leading-relaxed font-sans">
              Galaxy-scale strong gravitational lenses occur in only $\sim 1$ out of every $10^3$ to $10^4$ massive early-type galaxies. In a survey imaging hundreds of millions of objects, true positives represent an extreme minority, making discovery an extreme rare-event classification problem.
            </p>
          </div>

          {/* Card 2: Manual Bottleneck */}
          <div className="p-6 bg-[#040711] border border-[#1e2b47] rounded-xl space-y-3 relative group hover:border-amber-400/50 transition-all">
            <div className="flex items-center justify-between text-xs font-mono text-amber-400">
              <span className="font-bold">DIMENSION 02</span>
              <AlertTriangle className="w-4 h-4 text-amber-400" />
            </div>
            <h3 className="font-serif text-lg font-medium text-white group-hover:text-amber-400 transition-colors">
              Manual Inspection Scalability Breakdown
            </h3>
            <p className="text-xs text-slate-400 leading-relaxed font-sans">
              Human visual inspection by professional astronomers and crowdsourced citizen science projects cannot scale to petabyte-scale cosmological surveys (HSC-SSP, Rubin LSST, Euclid) generating billions of cutout candidates. Automated filtering is mandatory.
            </p>
          </div>

          {/* Card 3: Data Quality & Diversity */}
          <div className="p-6 bg-[#040711] border border-[#1e2b47] rounded-xl space-y-3 relative group hover:border-purple-400/50 transition-all">
            <div className="flex items-center justify-between text-xs font-mono text-purple-400">
              <span className="font-bold">DIMENSION 03</span>
              <Binary className="w-4 h-4 text-purple-400" />
            </div>
            <h3 className="font-serif text-lg font-medium text-white group-hover:text-purple-400 transition-colors">
              Data Quality & Diversity Bottleneck
            </h3>
            <p className="text-xs text-slate-400 leading-relaxed font-sans">
              Deep neural networks are fundamentally bound by the representativeness of their training distribution. Real lenses exhibit heterogeneous source geometries, variable deflector velocity dispersions, and irregular morphologies that simple catalogs fail to capture.
            </p>
          </div>

          {/* Card 4: Synthetic-to-Real Discrepancy */}
          <div className="p-6 bg-[#040711] border border-[#1e2b47] rounded-xl space-y-3 relative group hover:border-rose-400/50 transition-all">
            <div className="flex items-center justify-between text-xs font-mono text-rose-400">
              <span className="font-bold">DIMENSION 04</span>
              <RefreshCw className="w-4 h-4 text-rose-400" />
            </div>
            <h3 className="font-serif text-lg font-medium text-white group-hover:text-rose-400 transition-colors">
              Synthetic-to-Real Simulation Discrepancy
            </h3>
            <p className="text-xs text-slate-400 leading-relaxed font-sans">
              Synthetic training cutouts generated with analytical profiles fail to emulate authentic survey complexities: seeing-dependent PSF blur, non-Gaussian pixel covariance, isophote twists, dust lanes, and tidal companions that trigger false-positive alerts.
            </p>
          </div>

          {/* Card 5: Class Imbalance & Overfitting */}
          <div className="p-6 bg-[#040711] border border-[#1e2b47] rounded-xl space-y-3 relative group hover:border-emerald-400/50 transition-all">
            <div className="flex items-center justify-between text-xs font-mono text-emerald-400">
              <span className="font-bold">DIMENSION 05</span>
              <Target className="w-4 h-4 text-emerald-400" />
            </div>
            <h3 className="font-serif text-lg font-medium text-white group-hover:text-emerald-400 transition-colors">
              Positive Scarcity & Class Imbalance
            </h3>
            <p className="text-xs text-slate-400 leading-relaxed font-sans">
              In real pilot datasets (<em>N</em><sub>pos</sub> &le; 10), positive candidates are vastly outnumbered by field galaxies (25:1 imbalance). Standard cross-entropy loss rapidly collapses into predicting the majority negative class, while aggressive training risks severe memorization.
            </p>
          </div>

          {/* Card 6: Orientation Sensitivity */}
          <div className="p-6 bg-[#040711] border border-[#1e2b47] rounded-xl space-y-3 relative group hover:border-[#d4af37]/50 transition-all">
            <div className="flex items-center justify-between text-xs font-mono text-[#d4af37]">
              <span className="font-bold">DIMENSION 06</span>
              <Compass className="w-4 h-4 text-[#d4af37]" />
            </div>
            <h3 className="font-serif text-lg font-medium text-white group-hover:text-[#d4af37] transition-colors">
              Rotation Sensitivity & Spurious Biases
            </h3>
            <p className="text-xs text-slate-400 leading-relaxed font-sans">
              Celestial objects possess no canonical orientation on the sky. Standard convolutional kernels lack rotational equivariance, causing models to memorize arbitrary spatial angles rather than intrinsic gravitational curvature unless augmented or constrained.
            </p>
          </div>
        </div>

        {/* The Generalization Failure Callout */}
        <div className="p-6 bg-[#040711] border border-amber-500/30 rounded-xl space-y-3">
          <div className="flex items-center gap-2 text-xs font-mono text-amber-400 uppercase tracking-wider">
            <HelpCircle className="w-4 h-4 text-amber-400" />
            <span>Core Empirical Paradox in Astrophysical Deep Learning</span>
          </div>
          <h3 className="font-serif text-xl sm:text-2xl text-white font-medium">
            High Synthetic Accuracy Does Not Translate to Real Astronomical Discovery
          </h3>
          <p className="text-sm text-slate-300 font-sans leading-relaxed">
            In published literature, models trained on millions of idealized synthetic cutouts frequently boast test ROC-AUC scores exceeding $0.98$. However, when deployed onto real wide-field survey fields, their true positive purity plummets below $1\%$, inundated by false-positive detections on ring galaxies, merger tails, and stellar diffraction spikes. Resolving this disconnect demands benchmarking on authentic survey cutouts under rigorous candidate-level spatial splits.
          </p>
        </div>

        {/* Formal Project Problem Statement Box */}
        <div className="p-8 sm:p-10 bg-gradient-to-br from-[#0d1424] via-[#080d1a] to-[#0d1424] border-2 border-[#d4af37]/50 rounded-2xl shadow-2xl relative overflow-hidden">
          {/* Luminous glow accent */}
          <div className="absolute top-0 right-0 w-64 h-64 bg-[#d4af37]/10 rounded-full blur-3xl pointer-events-none" />

          <div className="space-y-4 relative z-10">
            <div className="flex items-center justify-between">
              <span className="text-xs font-mono uppercase tracking-widest text-[#d4af37] font-semibold flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-[#d4af37]" />
                Formal Research Problem Statement
              </span>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-amber-500/10 text-amber-400 border border-amber-500/30 uppercase tracking-wider">
                Research Objective • Not a Claimed Proof
              </span>
            </div>

            <blockquote className="font-serif text-xl sm:text-2xl lg:text-3xl font-medium text-white leading-relaxed border-l-4 border-[#d4af37] pl-4 sm:pl-6 italic">
              "Develop and evaluate a multi-band deep-learning framework for identifying strong gravitational lens candidates in real HSC-SSP imaging, investigating the effects of model architecture, geometric robustness and physically motivated synthetic augmentation while maintaining candidate-level data separation and scientifically cautious evaluation."
            </blockquote>

            <p className="text-xs sm:text-sm text-slate-400 font-sans leading-relaxed pt-2">
              <strong>Explicit Academic Qualification:</strong> This statement defines the guiding research objective and experimental framework of this ongoing project. It represents a structured scientific inquiry into model inductive biases, data leakage hazards, and domain transfer—not an assertion of solved cosmological discovery.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
};
