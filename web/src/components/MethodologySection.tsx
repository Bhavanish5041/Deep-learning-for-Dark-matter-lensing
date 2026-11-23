import React from "react";
import { DATASET_STATS } from "../data/experimentsData";
import { ShieldCheck, Split, AlertCircle, Scale, Database, Sliders } from "lucide-react";

export const MethodologySection: React.FC = () => {
  const splits = DATASET_STATS.splits;

  return (
    <section id="methodology" className="py-20 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/60 bg-[#080d1a]">
      <div className="max-w-7xl mx-auto space-y-12">
        {/* Header */}
        <div className="space-y-3 max-w-3xl">
          <div className="inline-flex items-center gap-2 text-xs font-mono text-[#d4af37] tracking-wider uppercase">
            <span className="w-1.5 h-1.5 rounded-full bg-[#d4af37]" />
            Section 04 — Scientific Protocol
          </div>
          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            Candidate-Level Splitting & Protocol
          </h2>
          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            Data leakage in multi-band astronomical machine learning is subtle and lethal. We establish strict candidate-level partition boundaries and class-weighting protocols to ensure genuine out-of-sample generalizability.
          </p>
        </div>

        {/* Candidate-Level vs. Cutout-Level Splitting Visual */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center bg-[#040711] border border-[#1e2b47] rounded-lg p-6 lg:p-8">
          <div className="lg:col-span-7 space-y-4">
            <div className="flex items-center gap-2 text-xs font-mono text-[#38bdf8]">
              <Split className="w-4 h-4" />
              <span>Crucial Scientific Requirement</span>
            </div>
            <h3 className="font-serif text-2xl text-white font-medium">
              Why Cutout-Level Splitting Causes Catastrophic Leakage
            </h3>
            <p className="text-sm text-slate-300 leading-relaxed font-sans">
              Each astronomical candidate is observed across 5 synchronized filters ($g, r, i, z, y$). A naive random split of the 1,300 FITS files would inevitably scatter the $g$-band image of a galaxy into the training set and the $r$-band image of the <em>exact same galaxy</em> into the test set.
            </p>
            <p className="text-sm text-slate-300 leading-relaxed font-sans">
              Because spatial geometry, Einstein radius, deflector ellipticity, and neighbor stars are identical across bands, a model would simply memorize the galaxy's celestial fingerprint, achieving artificially inflated ~99% test accuracy while failing completely when deployed on unobserved sky tracts.
            </p>
            <div className="p-3 bg-[#0d1424] border-l-2 border-[#38bdf8] rounded-r text-xs font-mono text-slate-300">
              Guaranteed by <code className="text-white">generate_manifest.py</code>: All 5 band cutouts for candidate <code className="text-[#e2ba54]">C_i</code> reside strictly within either Train, Val, or Test.
            </div>
          </div>

          {/* Right Partition Breakdown Cards */}
          <div className="lg:col-span-5 space-y-3 font-mono text-xs">
            {/* Train Split */}
            <div className="p-4 bg-[#0d1424] border border-[#1e2b47] rounded-lg">
              <div className="flex items-center justify-between">
                <span className="font-bold text-white text-sm">Training Split</span>
                <span className="px-2 py-0.5 rounded bg-blue-500/10 text-blue-400 border border-blue-500/30">
                  70% Split
                </span>
              </div>
              <div className="grid grid-cols-3 gap-2 mt-2 pt-2 border-t border-[#1e2b47] text-slate-300">
                <div>
                  <div className="text-[10px] text-slate-500">Candidates</div>
                  <div className="text-base font-bold text-white">{splits.train.total}</div>
                </div>
                <div>
                  <div className="text-[10px] text-emerald-400">Positives</div>
                  <div className="text-base font-bold text-emerald-400">{splits.train.pos}</div>
                </div>
                <div>
                  <div className="text-[10px] text-slate-500">Negatives</div>
                  <div className="text-base font-bold text-slate-400">{splits.train.neg}</div>
                </div>
              </div>
              <div className="text-[10px] text-slate-500 mt-2">Cutouts: {splits.train.cutouts} FITS files</div>
            </div>

            {/* Val Split */}
            <div className="p-4 bg-[#0d1424] border border-[#1e2b47] rounded-lg">
              <div className="flex items-center justify-between">
                <span className="font-bold text-white text-sm">Validation Split</span>
                <span className="px-2 py-0.5 rounded bg-purple-500/10 text-purple-400 border border-purple-500/30">
                  15% Split
                </span>
              </div>
              <div className="grid grid-cols-3 gap-2 mt-2 pt-2 border-t border-[#1e2b47] text-slate-300">
                <div>
                  <div className="text-[10px] text-slate-500">Candidates</div>
                  <div className="text-base font-bold text-white">{splits.val.total}</div>
                </div>
                <div>
                  <div className="text-[10px] text-emerald-400">Positives</div>
                  <div className="text-base font-bold text-emerald-400">{splits.val.pos}</div>
                </div>
                <div>
                  <div className="text-[10px] text-slate-500">Negatives</div>
                  <div className="text-base font-bold text-slate-400">{splits.val.neg}</div>
                </div>
              </div>
              <div className="text-[10px] text-slate-500 mt-2">Cutouts: {splits.val.cutouts} FITS files</div>
            </div>

            {/* Test Split */}
            <div className="p-4 bg-[#0d1424] border border-[#1e2b47] rounded-lg">
              <div className="flex items-center justify-between">
                <span className="font-bold text-white text-sm">Test Split</span>
                <span className="px-2 py-0.5 rounded bg-amber-500/10 text-amber-400 border border-amber-500/30">
                  15% Holdout
                </span>
              </div>
              <div className="grid grid-cols-3 gap-2 mt-2 pt-2 border-t border-[#1e2b47] text-slate-300">
                <div>
                  <div className="text-[10px] text-slate-500">Candidates</div>
                  <div className="text-base font-bold text-white">{splits.test.total}</div>
                </div>
                <div>
                  <div className="text-[10px] text-amber-400">Positives</div>
                  <div className="text-base font-bold text-amber-400">{splits.test.pos} (000728)</div>
                </div>
                <div>
                  <div className="text-[10px] text-slate-500">Negatives</div>
                  <div className="text-base font-bold text-slate-400">{splits.test.neg}</div>
                </div>
              </div>
              <div className="text-[10px] text-slate-500 mt-2">Cutouts: {splits.test.cutouts} FITS files</div>
            </div>
          </div>
        </div>

        {/* Training Hyperparameters & Imbalance Strategy */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-xs text-slate-300">
          <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-lg space-y-3">
            <div className="flex items-center gap-2 text-[#d4af37] font-mono font-semibold">
              <Scale className="w-4 h-4" />
              <span>Class Imbalance Strategy: Pos_Weight = 25.0</span>
            </div>
            <p className="leading-relaxed text-slate-400">
              With 175 candidate negatives and only 7 positive lenses in training, an unweighted cross-entropy loss quickly collapses to predicting negative for every sample (achieving an uninformative 96.1% training accuracy).
            </p>
            <p className="leading-relaxed text-slate-400">
              We apply dynamic positive-class weighting in PyTorch's <code className="text-white">BCEWithLogitsLoss(pos_weight=25.0)</code>, scaling gradients from the 7 positive candidates by the exact class ratio {"(N_neg / N_pos = 175 / 7 = 25.0)"}. Validation loss remains strictly unweighted to track true log-likelihood.
            </p>
          </div>

          <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-lg space-y-3">
            <div className="flex items-center gap-2 text-[#38bdf8] font-mono font-semibold">
              <Sliders className="w-4 h-4" />
              <span>Strict Experimental Controls</span>
            </div>
            <ul className="space-y-2 text-slate-400 leading-relaxed font-mono text-[11px]">
              <li className="flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-[#38bdf8]" />
                <span>Deterministic Random Seed: 42 across PyTorch, NumPy, and Python.</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-[#38bdf8]" />
                <span>Optimizer: AdamW (learning rate 5e-4, weight decay 1e-4).</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-[#38bdf8]" />
                <span>Gradient Clipping: 1.0 max norm to stabilize early residual gradients.</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-[#38bdf8]" />
                <span>Early Stopping: Patience 3 epochs with delta = 1e-4 on validation loss.</span>
              </li>
            </ul>
          </div>
        </div>
      </div>
    </section>
  );
};
