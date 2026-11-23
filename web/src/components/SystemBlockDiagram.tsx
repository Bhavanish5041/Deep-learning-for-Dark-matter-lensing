import React, { useState } from "react";
import {
  Layers,
  Sparkles,
  Maximize2,
  Minimize2,
  ZoomIn,
  ZoomOut,
  RotateCcw,
  ArrowDown,
  Database,
  Cpu,
  ShieldCheck,
  Split,
  Orbit,
  Sliders,
} from "lucide-react";

interface NodeDetail {
  id: string;
  stage: string;
  title: string;
  status: "Completed" | "Planned" | "Evaluation / Protocol";
  color: "cyan" | "amber" | "violet";
  description: string;
  specifications: string[];
  codeReference?: string;
  mathEquation?: string;
}

const NODE_DETAILS: Record<string, NodeDetail> = {
  sources: {
    id: "sources",
    stage: "Stage 01",
    title: "Observational Data Sources",
    status: "Completed",
    color: "cyan",
    description: "Multi-band astronomical imaging cutouts synchronized across five optical filters from Subaru HSC-SSP PDR3 and SuGOHI catalogues.",
    specifications: [
      "10 Confirmed SuGOHI Grade B lens candidates (SXDS/Strip 82)",
      "250 Candidate-negative field galaxies with matched deflector brightness",
      "5 Optical bands: g (477nm), r (623nm), i (775nm), z (891nm), y (976nm)",
      "1,300 FITS cutouts total (120x120 pixels, 0.168 arcsec/pixel)",
    ],
    codeReference: "data/raw/sugohi_grade_A_B_candidates.csv",
  },
  preprocessing: {
    id: "preprocessing",
    stage: "Stage 02",
    title: "Data Preprocessing Pipeline",
    status: "Completed",
    color: "cyan",
    description: "Standardized ingestion converting raw 2D multi-extension FITS files into calibrated 5-channel PyTorch tensors.",
    specifications: [
      "Primary science HDU extraction via AstroPy",
      "Symmetric center-padding to uniform 128x128 pixels",
      "Non-linear asinh flux compression to preserve faint arc wings",
      "Channel-wise min-max normalization into [0, 1] bounds",
      "Zero-nan / zero-inf validation across all pixels",
    ],
    codeReference: "src/data/validate_fits.py, generate_manifest.py",
    mathEquation: "I_{\\text{asinh}} = \\operatorname{asinh}(I / \\beta) / \\operatorname{asinh}(I_{\\text{max}} / \\beta)",
  },
  splitting: {
    id: "splitting",
    stage: "Stage 03",
    title: "Candidate-Level Spatial Splitting",
    status: "Evaluation / Protocol",
    color: "violet",
    description: "Strict candidate-level partitioning preventing catastrophic multi-band data leakage.",
    specifications: [
      "Training Split (70%): 182 candidates (7 pos, 175 neg, 910 cutouts)",
      "Validation Split (15%): 40 candidates (2 pos, 38 neg, 200 cutouts)",
      "Test Split (15%): 38 candidates (1 pos, 37 neg, 190 cutouts)",
      "Guaranteed zero celestial overlap: all 5 bands stay in same split",
      "Spatial buffer exclusion: negative galaxies within 30'' excluded",
    ],
    codeReference: "src/data/sample_negatives.py",
  },
  pathA: {
    id: "pathA",
    stage: "Stage 04A",
    title: "Path A — Real Survey Data (Implemented)",
    status: "Completed",
    color: "cyan",
    description: "Direct training on authentic HSC-SSP imaging cutouts with class-imbalance reweighting.",
    specifications: [
      "7 Positive SuGOHI Grade B lens cutouts",
      "175 Negative field galaxies with matched deflector magnitude (17 < i < 21.5)",
      "PyTorch BCEWithLogitsLoss with pos_weight = 25.0",
      "Strict unweighted validation loss tracking",
    ],
    codeReference: "src/training/train_cnn_baseline.py",
  },
  pathB: {
    id: "pathB",
    stage: "Stage 04B",
    title: "Path B — Planned Synthetic Augmentation",
    status: "Planned",
    color: "amber",
    description: "Physics-grounded ray-traced lensed sources convolved with empirical HSC PSFs and injected into survey cutouts.",
    specifications: [
      "Singular Isothermal Ellipsoid (SIE) deflector mass model (θ_E, q, φ)",
      "Sérsic source profile with clumpiness and external cosmic shear (γ_1, γ_2)",
      "Empirical Subaru HSC PSF convolution per optical filter",
      "Direct injection into real negative field galaxy backgrounds",
      "Scale positive training diversity from N=7 to thousands",
    ],
    codeReference: "src/simulation/lens_physics.py",
    mathEquation: "\\boldsymbol{\\theta} = \\boldsymbol{\\beta} + \\boldsymbol{\\alpha}_{\\text{SIE}}(\\boldsymbol{\\theta}) + \\boldsymbol{\\alpha}_{\\text{shear}}(\\boldsymbol{\\theta})",
  },
  models: {
    id: "models",
    stage: "Stage 05",
    title: "Model Architecture Suite",
    status: "Completed",
    color: "cyan",
    description: "Progressive benchmark from lightweight CNNs to deep residual networks, equivariant models, and transformers.",
    specifications: [
      "CompactResNet (702k params): 3 BasicBlock stages, 32 base channels (Completed)",
      "CompactResNet + D4: Random 90° rotations & axis reflections (Completed)",
      "ResNet-18 (11.18M params): 5-channel stem, trained from scratch (Completed)",
      "Planned: Group-equivariant steerable CNNs (E(2) symmetry)",
      "Planned: Vision Transformer (ViT-B/16 with multi-head self-attention)",
    ],
    codeReference: "src/models/cnn_baseline.py, src/models/resnet18_baseline.py",
  },
  evaluation: {
    id: "evaluation",
    stage: "Stage 06",
    title: "Evaluation & Scientific Audit",
    status: "Evaluation / Protocol",
    color: "violet",
    description: "Honest statistical evaluation accounting for N_pos = 1 test set granularity and ranking metrics.",
    specifications: [
      "BCE test loss, Accuracy, Precision, Recall, F1-Score",
      "Test ROC-AUC & PR-AUC with explicit rank qualification",
      "Candidate ordinal ranking across all 38 test objects (1-to-38)",
      "D4 orientation robustness & loss landscape convergence analysis",
    ],
    codeReference: "reports/resnet18_baseline_test_metrics.json",
  },
  output: {
    id: "output",
    stage: "Stage 07",
    title: "Candidate Prioritization & Survey Discovery",
    status: "Completed",
    color: "cyan",
    description: "High-throughput candidate scoring to prioritize targets for spectroscopic verification and follow-up.",
    specifications: [
      "Continuous posterior probability scoring p(lens | x) in [0, 1]",
      "Target list generation for spectroscopic follow-up (Subaru FOCAS / Keck)",
      "Filtering 1.4 million galaxies per survey tract down to high-purity pools",
      "Catalogue enrichment for dark matter substructure and cosmography",
    ],
  },
};

export const SystemBlockDiagram: React.FC = () => {
  const [activePath, setActivePath] = useState<"both" | "pathA" | "pathB">("both");
  const [selectedNode, setSelectedNode] = useState<NodeDetail | null>(NODE_DETAILS.sources);
  const [zoomLevel, setZoomLevel] = useState<number>(1);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  const handleZoomIn = () => setZoomLevel((z) => Math.min(z + 0.15, 1.6));
  const handleZoomOut = () => setZoomLevel((z) => Math.max(z - 0.15, 0.7));
  const handleZoomReset = () => setZoomLevel(1);

  return (
    <section id="system-diagram" className="py-24 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/70 bg-[#080d1a] relative">
      <div className="max-w-7xl mx-auto space-y-12">
        {/* Section Header */}
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
          <div className="space-y-4 max-w-3xl">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-mono uppercase tracking-wider bg-[#38bdf8]/10 text-[#38bdf8] border border-[#38bdf8]/30">
              <Layers className="w-3.5 h-3.5 text-[#38bdf8]" />
              <span>Section 06 — System Architecture & Workflow</span>
            </div>

            <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
              End-to-End System Block Diagram
            </h2>

            <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
              An interactive, original scientific architectural schematic tracing multi-band FITS data from observational survey ingestion through candidate-level partitioning, dual-path training, model benchmarking, and candidate prioritization.
            </p>
          </div>

          {/* Color-Coded Architectural Legend */}
          <div className="flex flex-wrap items-center gap-3 p-3 bg-[#040711] border border-[#1e2b47] rounded-xl font-mono text-xs">
            <span className="text-[10px] uppercase tracking-wider text-slate-500 mr-1 font-bold">Legend:</span>

            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-[#38bdf8]/10 text-[#38bdf8] border border-[#38bdf8]/30">
              <span className="w-2 h-2 rounded-full bg-[#38bdf8]" />
              <span>Completed / Implemented</span>
            </div>

            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-amber-500/10 text-amber-400 border border-amber-500/30">
              <span className="w-2 h-2 rounded-full bg-amber-400" />
              <span>Planned (Phase 2 & 3)</span>
            </div>

            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-purple-500/10 text-purple-400 border border-purple-500/30">
              <span className="w-2 h-2 rounded-full bg-purple-400" />
              <span>Evaluation / Protocol</span>
            </div>
          </div>
        </div>

        {/* Interactive Controls Bar */}
        <div className="flex flex-wrap items-center justify-between gap-4 p-3.5 bg-[#040711] border border-[#1e2b47] rounded-xl font-mono text-xs">
          {/* Path Highlighting Toggle */}
          <div className="flex items-center gap-2">
            <span className="text-slate-500 uppercase tracking-wider text-[11px] mr-1">Highlight Path:</span>
            <button
              onClick={() => setActivePath("both")}
              className={`px-3 py-1.5 rounded transition-all ${
                activePath === "both"
                  ? "bg-[#d4af37] text-[#040711] font-bold shadow-md"
                  : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
              }`}
            >
              Both Pathways
            </button>
            <button
              onClick={() => setActivePath("pathA")}
              className={`px-3 py-1.5 rounded transition-all ${
                activePath === "pathA"
                  ? "bg-[#38bdf8] text-[#040711] font-bold shadow-md"
                  : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
              }`}
            >
              Path A: Real Data
            </button>
            <button
              onClick={() => setActivePath("pathB")}
              className={`px-3 py-1.5 rounded transition-all ${
                activePath === "pathB"
                  ? "bg-amber-400 text-[#040711] font-bold shadow-md"
                  : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
              }`}
            >
              Path B: Synthetic
            </button>
          </div>

          {/* Zoom and Fullscreen Controls */}
          <div className="flex items-center gap-2">
            <span className="text-slate-500 text-[11px] hidden sm:inline-block">Zoom: {Math.round(zoomLevel * 100)}%</span>
            <button
              onClick={handleZoomIn}
              className="p-1.5 rounded bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
              title="Zoom In"
            >
              <ZoomIn className="w-4 h-4" />
            </button>
            <button
              onClick={handleZoomOut}
              className="p-1.5 rounded bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
              title="Zoom Out"
            >
              <ZoomOut className="w-4 h-4" />
            </button>
            <button
              onClick={handleZoomReset}
              className="p-1.5 rounded bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
              title="Reset Zoom"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
            <button
              onClick={() => setIsFullscreen(!isFullscreen)}
              className="p-1.5 rounded bg-[#0d1424] text-[#d4af37] hover:text-white border border-[#d4af37]/40 ml-1"
              title={isFullscreen ? "Exit Fullscreen" : "Fullscreen Expanded View"}
            >
              {isFullscreen ? <Minimize2 className="w-4 h-4" /> : <Maximize2 className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Diagram Canvas & Inspection Drawer Container */}
        <div
          className={`grid grid-cols-1 lg:grid-cols-12 gap-8 items-start ${
            isFullscreen ? "fixed inset-0 z-50 p-6 bg-[#040711]/98 backdrop-blur-xl overflow-y-auto" : ""
          }`}
        >
          {isFullscreen && (
            <div className="lg:col-span-12 flex justify-between items-center pb-4 border-b border-[#1e2b47]">
              <span className="font-serif text-xl font-bold text-white">Full-Screen Architectural Schematic</span>
              <button
                onClick={() => setIsFullscreen(false)}
                className="px-3 py-1.5 rounded bg-rose-500/20 text-rose-400 border border-rose-500/40 text-xs font-mono"
              >
                Close Fullscreen
              </button>
            </div>
          )}

          {/* SVG Diagram Canvas */}
          <div className="lg:col-span-8 p-4 sm:p-6 bg-[#040711] border border-[#1e2b47] rounded-2xl shadow-2xl overflow-x-auto relative min-h-[700px] flex items-center justify-center">
            <div
              style={{
                transform: `scale(${zoomLevel})`,
                transformOrigin: "top center",
                transition: "transform 0.2s ease-out",
              }}
              className="w-full max-w-[760px] py-4"
            >
              {/* STAGE 1: DATA SOURCES */}
              <div
                onClick={() => setSelectedNode(NODE_DETAILS.sources)}
                className={`cursor-pointer p-4 rounded-xl border-2 transition-all relative group ${
                  selectedNode?.id === "sources"
                    ? "border-[#38bdf8] bg-[#0d1424] shadow-lg shadow-[#38bdf8]/20"
                    : "border-[#38bdf8]/50 bg-[#080d1a] hover:border-[#38bdf8]"
                }`}
              >
                <div className="flex items-center justify-between text-xs font-mono mb-2">
                  <span className="text-[#38bdf8] font-bold flex items-center gap-1.5">
                    <Database className="w-3.5 h-3.5" />
                    STAGE 01: DATA SOURCES
                  </span>
                  <span className="px-2 py-0.5 rounded text-[10px] bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
                    Completed
                  </span>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-xs font-mono">
                  <div className="p-2.5 bg-[#040711] rounded border border-[#1e2b47]">
                    <div className="text-[10px] text-emerald-400 font-semibold">SuGOHI Positives</div>
                    <div className="text-slate-300">10 Confirmed Lenses</div>
                  </div>
                  <div className="p-2.5 bg-[#040711] rounded border border-[#1e2b47]">
                    <div className="text-[10px] text-slate-400 font-semibold">HSC Negatives</div>
                    <div className="text-slate-300">250 Field Galaxies</div>
                  </div>
                  <div className="p-2.5 bg-[#040711] rounded border border-[#1e2b47]">
                    <div className="text-[10px] text-[#38bdf8] font-semibold">5-Band FITS</div>
                    <div className="text-slate-300">g, r, i, z, y Filters</div>
                  </div>
                </div>
              </div>

              {/* Connecting Flow Arrow */}
              <div className="flex justify-center my-3">
                <div className="flex flex-col items-center text-[#38bdf8]">
                  <div className="w-0.5 h-6 bg-gradient-to-b from-[#38bdf8] to-[#38bdf8]/40" />
                  <ArrowDown className="w-4 h-4 text-[#38bdf8]" />
                </div>
              </div>

              {/* STAGE 2: PREPROCESSING */}
              <div
                onClick={() => setSelectedNode(NODE_DETAILS.preprocessing)}
                className={`cursor-pointer p-4 rounded-xl border-2 transition-all ${
                  selectedNode?.id === "preprocessing"
                    ? "border-[#38bdf8] bg-[#0d1424] shadow-lg shadow-[#38bdf8]/20"
                    : "border-[#38bdf8]/50 bg-[#080d1a] hover:border-[#38bdf8]"
                }`}
              >
                <div className="flex items-center justify-between text-xs font-mono mb-2">
                  <span className="text-[#38bdf8] font-bold flex items-center gap-1.5">
                    <Sliders className="w-3.5 h-3.5" />
                    STAGE 02: DATA PREPROCESSING
                  </span>
                  <span className="px-2 py-0.5 rounded text-[10px] bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
                    Completed
                  </span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center text-xs font-mono">
                  <div className="p-2 bg-[#040711] rounded border border-[#1e2b47]">
                    <span className="text-[10px] text-slate-400 block">Science HDU</span>
                    <span className="text-white font-bold">AstroPy FITS</span>
                  </div>
                  <div className="p-2 bg-[#040711] rounded border border-[#1e2b47]">
                    <span className="text-[10px] text-slate-400 block">Center Padding</span>
                    <span className="text-white font-bold">128 × 128 px</span>
                  </div>
                  <div className="p-2 bg-[#040711] rounded border border-[#1e2b47]">
                    <span className="text-[10px] text-slate-400 block">Non-Linear Flux</span>
                    <span className="text-[#e2ba54] font-bold">Asinh Scaling</span>
                  </div>
                  <div className="p-2 bg-[#040711] rounded border border-[#1e2b47]">
                    <span className="text-[10px] text-slate-400 block">Normalization</span>
                    <span className="text-white font-bold">Min-Max [0, 1]</span>
                  </div>
                </div>
              </div>

              {/* Connecting Flow Arrow */}
              <div className="flex justify-center my-3">
                <div className="flex flex-col items-center text-purple-400">
                  <div className="w-0.5 h-6 bg-gradient-to-b from-[#38bdf8]/40 to-purple-400" />
                  <ArrowDown className="w-4 h-4 text-purple-400" />
                </div>
              </div>

              {/* STAGE 3: CANDIDATE-LEVEL SPLITTING */}
              <div
                onClick={() => setSelectedNode(NODE_DETAILS.splitting)}
                className={`cursor-pointer p-4 rounded-xl border-2 transition-all ${
                  selectedNode?.id === "splitting"
                    ? "border-purple-400 bg-[#0d1424] shadow-lg shadow-purple-500/20"
                    : "border-purple-500/50 bg-[#080d1a] hover:border-purple-400"
                }`}
              >
                <div className="flex items-center justify-between text-xs font-mono mb-2">
                  <span className="text-purple-400 font-bold flex items-center gap-1.5">
                    <Split className="w-3.5 h-3.5" />
                    STAGE 03: CANDIDATE-LEVEL SPATIAL SPLITTING (ZERO LEAKAGE)
                  </span>
                  <span className="px-2 py-0.5 rounded text-[10px] bg-purple-500/15 text-purple-400 border border-purple-500/30">
                    Protocol Verified
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-2 text-xs font-mono text-center">
                  <div className="p-2.5 bg-[#040711] rounded border border-[#1e2b47]">
                    <span className="text-[10px] text-blue-400 block font-semibold">Training Split (70%)</span>
                    <span className="text-white font-bold">182 Candidates</span>
                    <span className="text-[10px] text-slate-500 block">7 pos / 175 neg</span>
                  </div>
                  <div className="p-2.5 bg-[#040711] rounded border border-[#1e2b47]">
                    <span className="text-[10px] text-purple-400 block font-semibold">Validation Split (15%)</span>
                    <span className="text-white font-bold">40 Candidates</span>
                    <span className="text-[10px] text-slate-500 block">2 pos / 38 neg</span>
                  </div>
                  <div className="p-2.5 bg-[#040711] rounded border border-[#1e2b47]">
                    <span className="text-[10px] text-amber-400 block font-semibold">Independent Test (15%)</span>
                    <span className="text-white font-bold">38 Candidates</span>
                    <span className="text-[10px] text-slate-500 block">1 pos / 37 neg</span>
                  </div>
                </div>
              </div>

              {/* Forked Flow Arrows into Dual Paths */}
              <div className="grid grid-cols-2 gap-4 my-3 px-8">
                <div className="flex flex-col items-center text-[#38bdf8]">
                  <div className="w-0.5 h-6 bg-gradient-to-b from-purple-400 to-[#38bdf8]" />
                  <ArrowDown className="w-4 h-4 text-[#38bdf8]" />
                  <span className="text-[10px] font-mono text-[#38bdf8] font-bold">Path A (Real)</span>
                </div>
                <div className="flex flex-col items-center text-amber-400">
                  <div className="w-0.5 h-6 bg-gradient-to-b from-purple-400 to-amber-400" />
                  <ArrowDown className="w-4 h-4 text-amber-400" />
                  <span className="text-[10px] font-mono text-amber-400 font-bold">Path B (Synthetic)</span>
                </div>
              </div>

              {/* STAGE 4: DUAL TRAINING PATHWAYS */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {/* Path A: Real Data */}
                <div
                  onClick={() => setSelectedNode(NODE_DETAILS.pathA)}
                  className={`cursor-pointer p-4 rounded-xl border-2 transition-all ${
                    activePath === "pathB" ? "opacity-35" : "opacity-100"
                  } ${
                    selectedNode?.id === "pathA"
                      ? "border-[#38bdf8] bg-[#0d1424] shadow-lg shadow-[#38bdf8]/20"
                      : "border-[#38bdf8]/50 bg-[#080d1a] hover:border-[#38bdf8]"
                  }`}
                >
                  <div className="flex items-center justify-between text-xs font-mono mb-2">
                    <span className="text-[#38bdf8] font-bold">PATH A: REAL SURVEY DATA</span>
                    <span className="px-1.5 py-0.5 rounded text-[10px] bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
                      Implemented
                    </span>
                  </div>
                  <ul className="text-xs font-mono text-slate-300 space-y-1.5">
                    <li className="flex items-center gap-1.5">
                      <span className="w-1.5 h-1.5 rounded-full bg-[#38bdf8]" />
                      <span>7 Real SuGOHI Positives</span>
                    </li>
                    <li className="flex items-center gap-1.5">
                      <span className="w-1.5 h-1.5 rounded-full bg-[#38bdf8]" />
                      <span>175 Matched Field Negatives</span>
                    </li>
                    <li className="flex items-center gap-1.5">
                      <span className="w-1.5 h-1.5 rounded-full bg-[#38bdf8]" />
                      <span>Class Weight: pos_weight = 25.0</span>
                    </li>
                  </ul>
                </div>

                {/* Path B: Synthetic Injection */}
                <div
                  onClick={() => setSelectedNode(NODE_DETAILS.pathB)}
                  className={`cursor-pointer p-4 rounded-xl border-2 transition-all ${
                    activePath === "pathA" ? "opacity-35" : "opacity-100"
                  } ${
                    selectedNode?.id === "pathB"
                      ? "border-amber-400 bg-[#0d1424] shadow-lg shadow-amber-500/20"
                      : "border-amber-500/50 bg-[#080d1a] hover:border-amber-400"
                  }`}
                >
                  <div className="flex items-center justify-between text-xs font-mono mb-2">
                    <span className="text-amber-400 font-bold flex items-center gap-1.5">
                      <Sparkles className="w-3.5 h-3.5" />
                      PATH B: SYNTHETIC INJECTION
                    </span>
                    <span className="px-1.5 py-0.5 rounded text-[10px] bg-amber-500/15 text-amber-400 border border-amber-500/30">
                      Planned (Phase 2)
                    </span>
                  </div>
                  <ul className="text-xs font-mono text-slate-300 space-y-1.5">
                    <li className="flex items-center gap-1.5">
                      <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
                      <span>SIE Lens Mass Model (lenstronomy)</span>
                    </li>
                    <li className="flex items-center gap-1.5">
                      <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
                      <span>Sérsic Clumpy Source + Cosmic Shear</span>
                    </li>
                    <li className="flex items-center gap-1.5">
                      <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
                      <span>Empirical Subaru HSC PSF Convolution</span>
                    </li>
                    <li className="flex items-center gap-1.5">
                      <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
                      <span>Injection into Real HSC Backgrounds</span>
                    </li>
                  </ul>
                </div>
              </div>

              {/* Connecting Flow Arrow */}
              <div className="flex justify-center my-3">
                <div className="flex flex-col items-center text-[#38bdf8]">
                  <div className="w-0.5 h-6 bg-gradient-to-b from-[#38bdf8] to-[#38bdf8]" />
                  <ArrowDown className="w-4 h-4 text-[#38bdf8]" />
                </div>
              </div>

              {/* STAGE 5: MODEL ARCHITECTURES */}
              <div
                onClick={() => setSelectedNode(NODE_DETAILS.models)}
                className={`cursor-pointer p-4 rounded-xl border-2 transition-all ${
                  selectedNode?.id === "models"
                    ? "border-[#38bdf8] bg-[#0d1424] shadow-lg shadow-[#38bdf8]/20"
                    : "border-[#38bdf8]/50 bg-[#080d1a] hover:border-[#38bdf8]"
                }`}
              >
                <div className="flex items-center justify-between text-xs font-mono mb-2">
                  <span className="text-[#38bdf8] font-bold flex items-center gap-1.5">
                    <Cpu className="w-3.5 h-3.5" />
                    STAGE 05: MODEL ARCHITECTURES
                  </span>
                  <span className="px-2 py-0.5 rounded text-[10px] bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
                    Baselines Trained
                  </span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono">
                  <div className="p-2.5 bg-[#040711] rounded border border-emerald-500/40">
                    <span className="text-[10px] text-emerald-400 block font-semibold">CompactResNet</span>
                    <span className="text-white font-bold">702k params</span>
                    <span className="text-[9px] text-slate-500 block">Baseline (Done)</span>
                  </div>
                  <div className="p-2.5 bg-[#040711] rounded border border-emerald-500/40">
                    <span className="text-[10px] text-emerald-400 block font-semibold">Compact + D4</span>
                    <span className="text-white font-bold">Dihedral Group</span>
                    <span className="text-[9px] text-slate-500 block">Fast Conv. (Done)</span>
                  </div>
                  <div className="p-2.5 bg-[#040711] rounded border border-emerald-500/40">
                    <span className="text-[10px] text-emerald-400 block font-semibold">ResNet-18</span>
                    <span className="text-white font-bold">11.18M params</span>
                    <span className="text-[9px] text-slate-500 block">Deep Residual (Done)</span>
                  </div>
                  <div className="p-2.5 bg-[#040711] rounded border border-amber-500/40">
                    <span className="text-[10px] text-amber-400 block font-semibold">ViT & Equivariant</span>
                    <span className="text-white font-bold">Self-Attention</span>
                    <span className="text-[9px] text-amber-500/80 block">Planned (Phase 3)</span>
                  </div>
                </div>
              </div>

              {/* Connecting Flow Arrow */}
              <div className="flex justify-center my-3">
                <div className="flex flex-col items-center text-purple-400">
                  <div className="w-0.5 h-6 bg-gradient-to-b from-[#38bdf8] to-purple-400" />
                  <ArrowDown className="w-4 h-4 text-purple-400" />
                </div>
              </div>

              {/* STAGE 6: EVALUATION */}
              <div
                onClick={() => setSelectedNode(NODE_DETAILS.evaluation)}
                className={`cursor-pointer p-4 rounded-xl border-2 transition-all ${
                  selectedNode?.id === "evaluation"
                    ? "border-purple-400 bg-[#0d1424] shadow-lg shadow-purple-500/20"
                    : "border-purple-500/50 bg-[#080d1a] hover:border-purple-400"
                }`}
              >
                <div className="flex items-center justify-between text-xs font-mono mb-2">
                  <span className="text-purple-400 font-bold flex items-center gap-1.5">
                    <ShieldCheck className="w-3.5 h-3.5" />
                    STAGE 06: MODEL EVALUATION & SCIENTIFIC AUDIT
                  </span>
                  <span className="px-2 py-0.5 rounded text-[10px] bg-purple-500/15 text-purple-400 border border-purple-500/30">
                    Strict Protocol
                  </span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center text-xs font-mono">
                  <div className="p-2 bg-[#040711] rounded border border-[#1e2b47]">
                    <span className="text-[10px] text-slate-400 block">Discrimination</span>
                    <span className="text-white font-bold">ROC-AUC / PR-AUC</span>
                  </div>
                  <div className="p-2 bg-[#040711] rounded border border-[#1e2b47]">
                    <span className="text-[10px] text-slate-400 block">Classification</span>
                    <span className="text-white font-bold">Precision & Recall</span>
                  </div>
                  <div className="p-2 bg-[#040711] rounded border border-[#1e2b47]">
                    <span className="text-[10px] text-slate-400 block">Test Granularity</span>
                    <span className="text-amber-400 font-bold">N_pos = 1 Rank</span>
                  </div>
                  <div className="p-2 bg-[#040711] rounded border border-[#1e2b47]">
                    <span className="text-[10px] text-slate-400 block">Symmetry Test</span>
                    <span className="text-white font-bold">D4 Invariance</span>
                  </div>
                </div>
              </div>

              {/* Connecting Flow Arrow */}
              <div className="flex justify-center my-3">
                <div className="flex flex-col items-center text-[#38bdf8]">
                  <div className="w-0.5 h-6 bg-gradient-to-b from-purple-400 to-[#38bdf8]" />
                  <ArrowDown className="w-4 h-4 text-[#38bdf8]" />
                </div>
              </div>

              {/* STAGE 7: FINAL OUTPUT */}
              <div
                onClick={() => setSelectedNode(NODE_DETAILS.output)}
                className={`cursor-pointer p-4 rounded-xl border-2 transition-all ${
                  selectedNode?.id === "output"
                    ? "border-[#38bdf8] bg-[#0d1424] shadow-lg shadow-[#38bdf8]/20"
                    : "border-[#38bdf8]/50 bg-[#080d1a] hover:border-[#38bdf8]"
                }`}
              >
                <div className="flex items-center justify-between text-xs font-mono mb-2">
                  <span className="text-[#38bdf8] font-bold flex items-center gap-1.5">
                    <Orbit className="w-3.5 h-3.5" />
                    STAGE 07: FINAL OUTPUT & DISCOVERY PIPELINE
                  </span>
                  <span className="px-2 py-0.5 rounded text-[10px] bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
                    Operational Goal
                  </span>
                </div>
                <div className="p-3 bg-[#040711] rounded border border-[#1e2b47] flex flex-col sm:flex-row items-center justify-between gap-3 text-xs font-mono">
                  <div className="text-left">
                    <div className="font-bold text-white">Ranked Strong Gravitational Lens Candidates</div>
                    <div className="text-slate-400 text-[11px]">Continuous probability scores p(lens | x) across survey footprint</div>
                  </div>
                  <div className="px-3 py-1.5 rounded bg-[#38bdf8]/15 text-[#38bdf8] border border-[#38bdf8]/30 shrink-0 font-bold">
                    Target List for Spectroscopic Follow-Up
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Detailed Node Inspection Drawer (Right Column) */}
          <div className="lg:col-span-4 p-6 bg-[#040711] border border-[#1e2b47] rounded-2xl shadow-xl space-y-6">
            {selectedNode ? (
              <div className="space-y-4">
                <div className="flex items-center justify-between border-b border-[#1e2b47] pb-3">
                  <span className="text-xs font-mono text-[#d4af37] uppercase tracking-wider font-bold">
                    {selectedNode.stage} Specification
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded text-[10px] font-mono uppercase tracking-wider border ${
                      selectedNode.color === "cyan"
                        ? "bg-[#38bdf8]/15 text-[#38bdf8] border-[#38bdf8]/30"
                        : selectedNode.color === "amber"
                        ? "bg-amber-500/15 text-amber-400 border-amber-500/30"
                        : "bg-purple-500/15 text-purple-400 border-purple-500/30"
                    }`}
                  >
                    {selectedNode.status}
                  </span>
                </div>

                <h3 className="font-serif text-2xl font-bold text-white">
                  {selectedNode.title}
                </h3>

                <p className="text-xs text-slate-300 leading-relaxed font-sans">
                  {selectedNode.description}
                </p>

                {selectedNode.mathEquation && (
                  <div className="p-3 bg-[#080d1a] border border-[#1e2b47] rounded font-mono text-xs text-[#e2ba54] overflow-x-auto">
                    {selectedNode.mathEquation}
                  </div>
                )}

                <div className="space-y-2 pt-2">
                  <span className="text-[10px] font-mono text-slate-500 uppercase tracking-widest block">
                    Key Technical Specifications:
                  </span>
                  <ul className="space-y-1.5 text-xs font-mono text-slate-300">
                    {selectedNode.specifications.map((spec, idx) => (
                      <li key={idx} className="flex items-start gap-2">
                        <span className="text-[#38bdf8] mt-0.5">•</span>
                        <span>{spec}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                {selectedNode.codeReference && (
                  <div className="pt-3 border-t border-[#1e2b47]">
                    <span className="text-[10px] font-mono text-slate-500 uppercase tracking-widest block mb-1">
                      Repository Codebase Anchors:
                    </span>
                    <code className="text-[11px] font-mono text-[#38bdf8] block bg-[#080d1a] p-2 rounded border border-[#1e2b47]">
                      {selectedNode.codeReference}
                    </code>
                  </div>
                )}
              </div>
            ) : (
              <div className="text-center py-16 text-slate-500 font-mono text-xs">
                Click any architectural block on the left to inspect detailed specifications and equations.
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
};
