import React, { useState } from "react";
import { EXPERIMENTS } from "../data/experimentsData";
import { AlertTriangle, Maximize2, TrendingDown, Award, HelpCircle, BarChart3, Activity } from "lucide-react";

interface ResultsSectionProps {
  onOpenLightbox: (src: string, title: string, caption: string) => void;
}

export const ResultsSection: React.FC<ResultsSectionProps> = ({ onOpenLightbox }) => {
  const [activePlotTab, setActivePlotTab] = useState<"resnet18_test" | "resnet18_loss" | "d4_loss" | "cnn_loss">("resnet18_test");

  const plotArtifacts = {
    resnet18_test: {
      src: "/figures/resnet18_baseline_test_evaluation.png",
      title: "ResNet-18 Test Evaluation: Confusion Matrix & Candidate Probability Scatter",
      caption:
        "Test set evaluation for ResNet-18 (N=38 candidates). The single positive lens (000728+012233, green star) receives P=0.0194, ranking 8th of 38 candidates (higher than 30 of 37 candidate negatives).",
    },
    resnet18_loss: {
      src: "/figures/resnet18_baseline_loss_curve.png",
      title: "ResNet-18 Training & Validation Loss Curves",
      caption:
        "Loss progression over 7 epochs for ResNet-18. Validation loss reaches minimum of 0.22301 at Epoch 4 before patience triggers early stopping.",
    },
    d4_loss: {
      src: "/figures/cnn_baseline_d4_loss_curve.png",
      title: "CompactResNet + D4 Augmentation Loss Curves",
      caption:
        "Training and validation loss with D4 dihedral group data augmentation. Minimum validation loss is reached 2 epochs earlier at Epoch 3 (0.23546).",
    },
    cnn_loss: {
      src: "/figures/cnn_baseline_loss_curve.png",
      title: "CompactResNet Baseline Loss Curves (Unaugmented)",
      caption:
        "Standard CNN baseline loss curves. Validation loss steadily declines to 0.23775 at Epoch 5.",
    },
  };

  const currentPlot = plotArtifacts[activePlotTab];

  return (
    <section id="results" className="py-20 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/60 bg-[#080d1a]">
      <div className="max-w-7xl mx-auto space-y-12">
        {/* Header */}
        <div className="space-y-3 max-w-3xl">
          <div className="inline-flex items-center gap-2 text-xs font-mono text-[#d4af37] tracking-wider uppercase">
            <span className="w-1.5 h-1.5 rounded-full bg-[#d4af37]" />
            Section 06 — Empirical Benchmarks
          </div>
          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            Experimental Results & Analysis
          </h2>
          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            Side-by-side empirical performance of the three residual architectures across identical train, validation, and holdout test splits.
          </p>
        </div>

        {/* 1. MANDATORY SCIENTIFIC QUALIFICATION NOTICE */}
        <div className="p-6 bg-[#040711] border-l-4 border-amber-400 border border-[#1e2b47] rounded-r-lg space-y-3">
          <div className="flex items-center gap-2 text-amber-400 font-mono text-xs uppercase tracking-wider font-bold">
            <AlertTriangle className="w-4 h-4" />
            <span>Essential Scientific Qualification & Test Uncertainty Notice</span>
          </div>

          <h3 className="font-serif text-xl text-white font-medium">
            Extreme Metric Granularity Governed by a Single Test Positive Candidate {"(N_pos = 1)"}
          </h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs text-slate-300 pt-1 leading-relaxed">
            <p>
              The pilot test set contains <strong>exactly 1 confirmed positive lens candidate</strong> (<code className="text-[#e2ba54]">000728+012233</code>) and 37 candidate-negative field galaxies. In any binary benchmark where {"N_pos = 1"}, the ROC-AUC is mathematically tied to the rank of that single sample:
              <span className="block my-2 p-2 rounded bg-[#080d1a] border border-[#1e2b47] font-mono text-[#e2ba54]">
                {"ROC-AUC = (Negatives Scored Lower than Lens) / 37"}
              </span>
            </p>
            <p>
              Therefore, the jump in test ROC-AUC from $0.2162$ to $0.8108$ indicates that ResNet-18 placed this specific object above 30 negatives rather than 8 negatives. <strong>This does NOT constitute statistically significant evidence of superior discovery capability across the Subaru survey.</strong> Furthermore, at decision threshold {"τ = 0.5"}, test recall remains $0.0$ for all three models.
            </p>
          </div>
        </div>

        {/* 2. Primary Metrics Benchmark Table */}
        <div className="bg-[#040711] border border-[#1e2b47] rounded-lg overflow-hidden">
          <div className="p-4 sm:p-6 border-b border-[#1e2b47] flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h3 className="font-serif text-xl text-white font-medium">Controlled Benchmark Comparison</h3>
              <p className="text-xs text-slate-400 font-mono mt-0.5">Identical manifests, AdamW optimizer (5e-4), pos_weight=25.0, seed=42</p>
            </div>
            <span className="text-xs font-mono text-[#d4af37] bg-[#d4af37]/10 px-2.5 py-1 rounded border border-[#d4af37]/30">
              100% Reproducible
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs">
              <thead className="bg-[#080d1a] border-b border-[#1e2b47] text-slate-400">
                <tr>
                  <th className="py-3 px-4 font-semibold">Evaluation Metric</th>
                  <th className="py-3 px-4 font-semibold text-right">CompactResNet</th>
                  <th className="py-3 px-4 font-semibold text-right">CNN + D4 Aug</th>
                  <th className="py-3 px-4 font-semibold text-right text-emerald-400">ResNet-18</th>
                  <th className="py-3 px-4 font-semibold hidden md:table-cell">Physical Meaning</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e2b47] text-slate-300">
                <tr className="hover:bg-[#080d1a]/50">
                  <td className="py-3 px-4 text-white font-medium">Total Parameters</td>
                  <td className="py-3 px-4 text-right">702,433</td>
                  <td className="py-3 px-4 text-right">702,433</td>
                  <td className="py-3 px-4 text-right text-emerald-400 font-bold">11,183,297</td>
                  <td className="py-3 px-4 text-slate-500 hidden md:table-cell">15.9× model capacity</td>
                </tr>

                <tr className="hover:bg-[#080d1a]/50">
                  <td className="py-3 px-4 text-white font-medium">Best Validation Loss</td>
                  <td className="py-3 px-4 text-right">0.23775 (Ep 5)</td>
                  <td className="py-3 px-4 text-right">0.23546 (Ep 3)</td>
                  <td className="py-3 px-4 text-right text-emerald-400 font-bold">0.22301 (Ep 4)</td>
                  <td className="py-3 px-4 text-slate-500 hidden md:table-cell">Unweighted BCE on validation split</td>
                </tr>

                <tr className="hover:bg-[#080d1a]/50">
                  <td className="py-3 px-4 text-white font-medium">Training Epochs Run</td>
                  <td className="py-3 px-4 text-right">5 / 5</td>
                  <td className="py-3 px-4 text-right">5 / 5</td>
                  <td className="py-3 px-4 text-right text-emerald-400">7 (Early Stop)</td>
                  <td className="py-3 px-4 text-slate-500 hidden md:table-cell">Patience 3 on validation loss</td>
                </tr>

                <tr className="hover:bg-[#080d1a]/50">
                  <td className="py-3 px-4 text-white font-medium">Training Loss at Termination</td>
                  <td className="py-3 px-4 text-right">1.35554</td>
                  <td className="py-3 px-4 text-right">1.67093</td>
                  <td className="py-3 px-4 text-right text-emerald-400 font-bold">0.00604</td>
                  <td className="py-3 px-4 text-slate-500 hidden md:table-cell">ResNet-18 rapidly fit 182 cutouts</td>
                </tr>

                <tr className="hover:bg-[#080d1a]/50 bg-[#0d1424]/40">
                  <td className="py-3 px-4 text-white font-bold">Test ROC-AUC (N=38)</td>
                  <td className="py-3 px-4 text-right">0.2162</td>
                  <td className="py-3 px-4 text-right">0.0541</td>
                  <td className="py-3 px-4 text-right text-emerald-400 font-bold">0.8108</td>
                  <td className="py-3 px-4 text-slate-500 hidden md:table-cell">Governed strictly by positive rank</td>
                </tr>

                <tr className="hover:bg-[#080d1a]/50">
                  <td className="py-3 px-4 text-white font-medium">Test Average Precision (PR-AUC)</td>
                  <td className="py-3 px-4 text-right">0.0333</td>
                  <td className="py-3 px-4 text-right">0.0278</td>
                  <td className="py-3 px-4 text-right text-emerald-400 font-bold">0.1250</td>
                  <td className="py-3 px-4 text-slate-500 hidden md:table-cell">Precision-Recall curve integration</td>
                </tr>

                <tr className="hover:bg-[#080d1a]/50 bg-[#0d1424]/40">
                  <td className="py-3 px-4 text-white font-bold">Positive Candidate Prob P(lens)</td>
                  <td className="py-3 px-4 text-right text-slate-400">0.00211</td>
                  <td className="py-3 px-4 text-right text-[#38bdf8] font-bold">0.03858</td>
                  <td className="py-3 px-4 text-right text-emerald-400 font-bold">0.01942</td>
                  <td className="py-3 px-4 text-slate-500 hidden md:table-cell">D4 yielded 18.3× baseline activation</td>
                </tr>

                <tr className="hover:bg-[#080d1a]/50">
                  <td className="py-3 px-4 text-white font-medium">Positive Candidate Rank</td>
                  <td className="py-3 px-4 text-right">30 / 38</td>
                  <td className="py-3 px-4 text-right">36 / 38</td>
                  <td className="py-3 px-4 text-right text-emerald-400 font-bold">8 / 38</td>
                  <td className="py-3 px-4 text-slate-500 hidden md:table-cell">ResNet-18 placed lens in top 21%</td>
                </tr>

                <tr className="hover:bg-[#080d1a]/50">
                  <td className="py-3 px-4 text-white font-medium">Negatives Scored Lower</td>
                  <td className="py-3 px-4 text-right">8 / 37</td>
                  <td className="py-3 px-4 text-right">2 / 37</td>
                  <td className="py-3 px-4 text-right text-emerald-400 font-bold">30 / 37</td>
                  <td className="py-3 px-4 text-slate-500 hidden md:table-cell">Higher than 30 field galaxies</td>
                </tr>

                <tr className="hover:bg-[#080d1a]/50">
                  <td className="py-3 px-4 text-white font-medium">Test Accuracy (at τ = 0.5)</td>
                  <td className="py-3 px-4 text-right">0.9737</td>
                  <td className="py-3 px-4 text-right">0.9737</td>
                  <td className="py-3 px-4 text-right">0.9737</td>
                  <td className="py-3 px-4 text-amber-400 hidden md:table-cell">Trivial baseline: 37/38 TNs</td>
                </tr>

                <tr className="hover:bg-[#080d1a]/50">
                  <td className="py-3 px-4 text-white font-medium">Test Recall (at τ = 0.5)</td>
                  <td className="py-3 px-4 text-right">0.0000</td>
                  <td className="py-3 px-4 text-right">0.0000</td>
                  <td className="py-3 px-4 text-right">0.0000</td>
                  <td className="py-3 px-4 text-slate-500 hidden md:table-cell">All predictions remain below τ = 0.5</td>
                </tr>

                <tr className="hover:bg-[#080d1a]/50">
                  <td className="py-3 px-4 text-white font-medium">Runtime (CPU)</td>
                  <td className="py-3 px-4 text-right">~95 s</td>
                  <td className="py-3 px-4 text-right">~101 s</td>
                  <td className="py-3 px-4 text-right">97.1 s</td>
                  <td className="py-3 px-4 text-slate-500 hidden md:table-cell">CPU execution on 182 cutouts</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* 3. Visual Artifact Inspector */}
        <div className="p-6 bg-[#040711] border border-[#1e2b47] rounded-lg space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <span className="text-xs font-mono text-[#d4af37] uppercase tracking-wider">Actual Plot Artifacts</span>
              <h3 className="font-serif text-xl text-white font-medium">Experimental Curves & Evaluations</h3>
            </div>

            {/* Plot tabs */}
            <div className="flex flex-wrap gap-1.5 font-mono text-xs">
              <button
                onClick={() => setActivePlotTab("resnet18_test")}
                className={`px-3 py-1.5 rounded transition-colors ${
                  activePlotTab === "resnet18_test"
                    ? "bg-[#d4af37]/20 text-[#e2ba54] border border-[#d4af37]/40"
                    : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
                }`}
              >
                ResNet18 Test Eval
              </button>
              <button
                onClick={() => setActivePlotTab("resnet18_loss")}
                className={`px-3 py-1.5 rounded transition-colors ${
                  activePlotTab === "resnet18_loss"
                    ? "bg-[#38bdf8]/20 text-[#38bdf8] border border-[#38bdf8]/40"
                    : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
                }`}
              >
                ResNet18 Loss Curve
              </button>
              <button
                onClick={() => setActivePlotTab("d4_loss")}
                className={`px-3 py-1.5 rounded transition-colors ${
                  activePlotTab === "d4_loss"
                    ? "bg-[#e2ba54]/20 text-[#e2ba54] border border-[#e2ba54]/40"
                    : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
                }`}
              >
                CNN + D4 Loss Curve
              </button>
              <button
                onClick={() => setActivePlotTab("cnn_loss")}
                className={`px-3 py-1.5 rounded transition-colors ${
                  activePlotTab === "cnn_loss"
                    ? "bg-[#4ade80]/20 text-[#4ade80] border border-[#4ade80]/40"
                    : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
                }`}
              >
                Baseline Loss Curve
              </button>
            </div>
          </div>

          {/* Active Plot Container */}
          <div className="relative aspect-[16/9] w-full rounded bg-[#080d1a] border border-[#1e2b47] overflow-hidden flex items-center justify-center group">
            <img
              src={currentPlot.src}
              alt={currentPlot.title}
              className="w-full h-full object-contain p-2"
            />

            <button
              onClick={() => onOpenLightbox(currentPlot.src, currentPlot.title, currentPlot.caption)}
              className="absolute top-4 right-4 p-2.5 rounded bg-[#040711]/90 text-slate-300 hover:text-white border border-[#1e2b47] hover:border-[#d4af37] transition-all shadow-xl flex items-center gap-1.5 text-xs font-mono"
            >
              <Maximize2 className="w-4 h-4 text-[#d4af37]" />
              <span className="hidden sm:inline">Inspect Plot</span>
            </button>

            <div className="absolute bottom-4 left-4 right-4 bg-[#040711]/90 border border-[#1e2b47] px-4 py-2.5 rounded text-xs font-mono backdrop-blur-sm">
              <span className="text-[#d4af37] font-semibold">{currentPlot.title}:</span>{" "}
              <span className="text-slate-300">{currentPlot.caption}</span>
            </div>
          </div>
        </div>

        {/* 4. Three Core Takeaways */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-xs text-slate-300">
          <div className="p-5 bg-[#040711] border border-[#1e2b47] rounded-lg space-y-2">
            <div className="text-[#d4af37] font-mono font-bold uppercase tracking-wider">
              Takeaway 01: View Multiplication
            </div>
            <h4 className="font-serif text-base text-white font-medium">D4 Augmentation Boosts Arc Sensitivity</h4>
            <p className="text-slate-400 leading-relaxed">
              Exposing CompactResNet to 8 spatial orientations quadrupled the positive candidate's predicted probability ($0.03858$ vs $0.00211$) and detected 1 of 2 validation lenses at Epoch 2 ($F_1 = 0.1818$).
            </p>
          </div>

          <div className="p-5 bg-[#040711] border border-[#1e2b47] rounded-lg space-y-2">
            <div className="text-[#38bdf8] font-mono font-bold uppercase tracking-wider">
              Takeaway 02: Model Capacity
            </div>
            <h4 className="font-serif text-base text-white font-medium">ResNet-18 Separates but Rapidly Memorizes</h4>
            <p className="text-slate-400 leading-relaxed">
              Scaling to 11.18M parameters successfully placed the lens into rank 8/38, but drove training loss down to $0.006$ within 7 epochs. Without early stopping, deep networks catastrophically overfit tiny real-lens pools.
            </p>
          </div>

          <div className="p-5 bg-[#040711] border border-[#1e2b47] rounded-lg space-y-2">
            <div className="text-emerald-400 font-mono font-bold uppercase tracking-wider">
              Takeaway 03: The Theoretical Ceiling
            </div>
            <h4 className="font-serif text-base text-white font-medium">Physical Diversity Deficit Mandates Phase 2</h4>
            <p className="text-slate-400 leading-relaxed">
              Neither architectural scaling nor geometric rotation can synthesize new deflector mass profiles or source redshifts. Overcoming this requires synthetic lens injection.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
};
