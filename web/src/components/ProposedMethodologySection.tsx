import React, { useState } from "react";
import {
  FileText,
  CheckCircle2,
  Clock,
} from "lucide-react";

interface MethodologySubSection {
  id: string;
  letter: string;
  title: string;
  status: "Completed" | "Planned" | "In Progress";
  summary: string;
  subItems: { title: string; desc: string; done: boolean }[];
  technicalDetails: string;
}

const METHODOLOGY_SECTIONS: MethodologySubSection[] = [
  {
    id: "data-acq",
    letter: "A",
    title: "Data Acquisition & Observational Sourcing",
    status: "Completed",
    summary:
      "Compiling 1,300 calibrated multi-band optical cutouts from the Subaru Hyper Suprime-Cam Subaru Strategic Program (HSC-SSP PDR3) cross-matched with SuGOHI confirmed catalogues.",
    subItems: [
      {
        title: "SuGOHI Positive Candidates",
        desc: "10 Grade B strong lens candidates (Sonnenfeld et al. 2018, 2020) spanning tracts in SXDS/Strip 82.",
        done: true,
      },
      {
        title: "Subaru HSC-SSP Imaging",
        desc: "Five calibrated optical filters (g, r, i, z, y) with 0.168 arcsec/pixel resolution and ~0.6-0.8'' seeing.",
        done: true,
      },
      {
        title: "Candidate-Negative Galaxy Selection",
        desc: "250 field galaxies with matched deflector brightness (17.0 < i_cmodel < 21.5) and 30'' lens buffer exclusion.",
        done: true,
      },
    ],
    technicalDetails:
      "All negative field galaxies were cross-matched against the entire 1,206-object SuGOHI catalog using a 2.0'' radius; one confirmed Grade B lens was purged to eliminate label contamination.",
  },
  {
    id: "preprocessing",
    letter: "B",
    title: "Standardized Data Preprocessing",
    status: "Completed",
    summary:
      "Converting heterogeneous multi-extension FITS astronomical files into clean, calibrated 5-channel floating-point tensors.",
    subItems: [
      {
        title: "Science HDU Extraction",
        desc: "AstroPy-based extraction of primary 2D science flux arrays, stripping mask/variance HDU layers.",
        done: true,
      },
      {
        title: "Five Synchronized Bands",
        desc: "Stacking g, r, i, z, y filter arrays into uniform shape (5, H, W) preserving inter-band chromaticity.",
        done: true,
      },
      {
        title: "Symmetric Center-Padding",
        desc: "Padding cutouts from (120, 120) or (121, 120) into uniform (128, 128) pixel grid to prevent boundary artifacts.",
        done: true,
      },
      {
        title: "Non-Linear Asinh Flux Transformation",
        desc: "Applying Lupton et al. (2004) inverse hyperbolic sine compression to reveal faint arcs without burning deflector cores.",
        done: true,
      },
      {
        title: "Robust Channel-Wise Normalization",
        desc: "Channel-wise min-max scaling mapped strictly into [0.0, 1.0] bounds with NaN/Inf assertion audits.",
        done: true,
      },
    ],
    technicalDetails:
      "Non-linear scaling follows I_scaled = asinh(I / beta) / asinh(I_max / beta) with beta = 0.05, compressing astronomical 16-bit dynamic range smoothly.",
  },
  {
    id: "dataset-mgmt",
    letter: "C",
    title: "Dataset Management & Leakage Prevention",
    status: "Completed",
    summary:
      "Strict candidate-level partitioning ensuring zero spatial overlap and zero multi-band contamination between training and evaluation splits.",
    subItems: [
      {
        title: "Candidate-Level Partitioning",
        desc: "All five filter cutouts for an astronomical object reside strictly within a single partition.",
        done: true,
      },
      {
        title: "Train / Val / Test Partition Bounds",
        desc: "Train: 182 candidates (7 pos, 175 neg); Val: 40 candidates (2 pos, 38 neg); Test: 38 candidates (1 pos, 37 neg).",
        done: true,
      },
      {
        title: "Data Leakage Elimination",
        desc: "Prevents naive cutout-level splits that leak deflector morphology and seeing across partitions.",
        done: true,
      },
    ],
    technicalDetails:
      "Enforced by automated scripts `src/data/build_manifest.py` and validated by 163 backend unit tests verifying split isolation.",
  },
  {
    id: "model-dev",
    letter: "D",
    title: "Model Architecture Suite",
    status: "Completed",
    summary:
      "Developing a benchmark progression from lightweight custom CNNs to deep residual networks, equivariant models, and transformers.",
    subItems: [
      {
        title: "CompactResNet Baseline (Done)",
        desc: "Custom 702,433-parameter CNN with 3 BasicBlock stages (32 base channels) tailored for small datasets.",
        done: true,
      },
      {
        title: "CompactResNet + D4 Augmentation (Done)",
        desc: "Integrating discrete 90-degree rotations and horizontal/vertical reflections strictly on training split.",
        done: true,
      },
      {
        title: "ResNet-18 Deep Residual Network (Done)",
        desc: "11,183,297-parameter standard architecture with 5-channel stem trained from scratch.",
        done: true,
      },
      {
        title: "Planned EfficientNet & ViT Models (Upcoming)",
        desc: "Exploring compound scaling EfficientNet and Vision Transformers (ViT-B/16) with multi-head self-attention.",
        done: false,
      },
      {
        title: "Planned Rotation-Equivariant CNNs (Upcoming)",
        desc: "Steerable E(2) group-equivariant convolutions to enforce exact geometric orientation invariance.",
        done: false,
      },
    ],
    technicalDetails:
      "Loss function: BCEWithLogitsLoss with pos_weight = 25.0 during training; validation loss computed unweighted to maintain unbiased likelihood tracking.",
  },
  {
    id: "synthetic-gen",
    letter: "E",
    title: "Physically Motivated Synthetic Injection",
    status: "In Progress",
    summary:
      "A phase-gated physics module that ray-traces analytical lensed sources and injects them into authentic Subaru HSC survey cutouts.",
    subItems: [
      {
        title: "Singular Isothermal Ellipsoid (SIE) Mass Model (Done)",
        desc: "Analytical deflector mass profile parametrized by Einstein radius theta_E, axis ratio q, and position angle phi.",
        done: true,
      },
      {
        title: "Sérsic Background Source Profiles (Done)",
        desc: "High-redshift clumpy star-forming source galaxy profiles with variable effective radius and Sérsic index n.",
        done: true,
      },
      {
        title: "External Cosmic Shear (Done)",
        desc: "First-order tidal gravitational perturbations parametrized by shear components gamma_1 and gamma_2.",
        done: true,
      },
      {
        title: "Empirical Subaru HSC PSF Convolution (Phase 2)",
        desc: "Convolving ray-traced lensed source light with band-specific survey PSFs (0.6'' in i to 0.8'' in g).",
        done: false,
      },
      {
        title: "Real Astronomical Background Injection (Phase 2)",
        desc: "Injecting convolved synthetic arcs into verified negative field galaxy cutouts to expand positive diversity from N=7 to thousands.",
        done: false,
      },
    ],
    technicalDetails:
      "Physics ray-tracing core implemented in `src/simulation/lens_physics.py` leveraging lenstronomy (Birrer et al. 2021), validated by 163 passing unit tests.",
  },
  {
    id: "evaluation",
    letter: "F",
    title: "Evaluation Protocol & Statistical Integrity",
    status: "Completed",
    summary:
      "Transparent multi-metric evaluation protocol explicitly designed to prevent metric inflation on extreme class-imbalanced test sets.",
    subItems: [
      {
        title: "Discrimination: ROC-AUC & PR-AUC",
        desc: "Measuring ranking separation between positive and negative candidates across classification thresholds.",
        done: true,
      },
      {
        title: "Classification: Precision, Recall & F1",
        desc: "Quantifying positive candidate purity and completeness under decision thresholds in [0.0, 1.0].",
        done: true,
      },
      {
        title: "Mandatory N_pos = 1 Test Granularity Qualification",
        desc: "Explicitly documenting that with 1 positive test lens, ROC-AUC measures ordinal rank and requires sample expansion.",
        done: true,
      },
      {
        title: "Full Candidate Ordinal Ranking",
        desc: "Reporting the exact descending rank (1 to 38) and probability assigned to the test lens by each model.",
        done: true,
      },
      {
        title: "Geometric Robustness & Generalization Analysis",
        desc: "Benchmarking performance consistency across 90-degree rotations, axis reflections, and unlabelled survey tracts.",
        done: true,
      },
    ],
    technicalDetails:
      "All baseline metrics verified against ground-truth JSON files: `cnn_baseline_test_metrics.json`, `cnn_baseline_d4_metrics.json`, `resnet18_baseline_test_metrics.json`.",
  },
];

export const ProposedMethodologySection: React.FC = () => {
  const [activeTab, setActiveTab] = useState<string>("data-acq");

  const currentSection = METHODOLOGY_SECTIONS.find((s) => s.id === activeTab) || METHODOLOGY_SECTIONS[0];

  return (
    <section id="proposed-methodology" className="py-24 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/70 bg-[#040711] relative">
      <div className="max-w-7xl mx-auto space-y-16">
        {/* Section Header */}
        <div className="space-y-4 max-w-4xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-mono uppercase tracking-wider bg-[#38bdf8]/10 text-[#38bdf8] border border-[#38bdf8]/30">
            <FileText className="w-3.5 h-3.5 text-[#38bdf8]" />
            <span>Section 07 — Scientific Methodology</span>
          </div>

          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            Proposed Research Methodology
          </h2>

          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            A six-stage academic workflow detailing data ingestion, preprocessing, candidate-level partitioning, model development, synthetic ray-tracing, and transparent statistical evaluation.
          </p>
        </div>

        {/* Tab Navigation for Methodology Stages */}
        <div className="flex flex-wrap items-center gap-2 border-b border-[#1e2b47] pb-4">
          {METHODOLOGY_SECTIONS.map((sec) => (
            <button
              key={sec.id}
              onClick={() => setActiveTab(sec.id)}
              className={`px-4 py-2 rounded-lg font-mono text-xs transition-all flex items-center gap-2 ${
                activeTab === sec.id
                  ? "bg-[#38bdf8] text-[#040711] font-bold shadow-md"
                  : "bg-[#080d1a] text-slate-400 hover:text-white border border-[#1e2b47]"
              }`}
            >
              <span className="w-4 h-4 rounded-full bg-black/20 flex items-center justify-center text-[10px]">
                {sec.letter}
              </span>
              <span>{sec.title.split("&")[0].trim()}</span>
              {sec.status === "Completed" && <CheckCircle2 className="w-3 h-3 text-emerald-400" />}
              {sec.status === "In Progress" && <Clock className="w-3 h-3 text-amber-400" />}
            </button>
          ))}
        </div>

        {/* Active Stage Detail Panel */}
        <div className="p-8 bg-[#080d1a] border border-[#1e2b47] rounded-2xl space-y-8 shadow-xl">
          {/* Header of Active Stage */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-[#1e2b47] pb-6">
            <div>
              <div className="flex items-center gap-2 text-xs font-mono text-[#d4af37] uppercase tracking-wider mb-1">
                <span>Phase Dimension {currentSection.letter}</span>
                <span>•</span>
                <span className="text-slate-400">Standardized Scientific Protocol</span>
              </div>
              <h3 className="font-serif text-2xl sm:text-3xl font-bold text-white">
                {currentSection.title}
              </h3>
            </div>

            <span
              className={`inline-flex items-center gap-1.5 px-3 py-1 rounded text-xs font-mono uppercase tracking-wider self-start sm:self-auto border ${
                currentSection.status === "Completed"
                  ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/30"
                  : currentSection.status === "In Progress"
                  ? "bg-amber-500/15 text-amber-400 border-amber-500/30"
                  : "bg-purple-500/15 text-purple-400 border-purple-500/30"
              }`}
            >
              {currentSection.status === "Completed" && <CheckCircle2 className="w-3.5 h-3.5" />}
              {currentSection.status === "In Progress" && <Clock className="w-3.5 h-3.5" />}
              <span>{currentSection.status}</span>
            </span>
          </div>

          {/* Summary Paragraph */}
          <p className="text-sm text-slate-300 font-sans leading-relaxed">
            {currentSection.summary}
          </p>

          {/* Sub-items Checklist Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {currentSection.subItems.map((item, idx) => (
              <div
                key={idx}
                className="p-4 bg-[#040711] border border-[#1e2b47] rounded-xl space-y-2 flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="font-serif text-sm font-semibold text-white">{item.title}</span>
                    {item.done ? (
                      <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
                        Done
                      </span>
                    ) : (
                      <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-amber-500/15 text-amber-400 border border-amber-500/30">
                        Planned
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed mt-2">{item.desc}</p>
                </div>
              </div>
            ))}
          </div>

          {/* Technical Implementation Footnote */}
          <div className="p-4 bg-[#040711] border-l-2 border-[#38bdf8] rounded-r text-xs font-mono text-slate-300 space-y-1">
            <span className="text-[#38bdf8] font-bold block uppercase tracking-wider text-[11px]">
              Technical Implementation Note:
            </span>
            <p className="text-slate-400 leading-relaxed">{currentSection.technicalDetails}</p>
          </div>
        </div>
      </div>
    </section>
  );
};
