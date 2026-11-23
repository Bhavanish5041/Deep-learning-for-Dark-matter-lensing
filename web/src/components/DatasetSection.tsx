import React, { useState } from "react";
import { DATASET_STATS } from "../data/experimentsData";
import { Maximize2, Database, ShieldAlert, CheckCircle2, Filter, Layers, Eye } from "lucide-react";

interface DatasetSectionProps {
  onOpenLightbox: (src: string, title: string, caption: string) => void;
}

export const DatasetSection: React.FC<DatasetSectionProps> = ({ onOpenLightbox }) => {
  const [activeTab, setActiveTab] = useState<"montage" | "positives" | "negatives" | "pixels">("montage");

  const panelData = {
    montage: {
      src: "/figures/class_montage.png",
      title: "Class Comparison Montage: Positive Lenses vs. Candidate Negatives",
      caption:
        "High-contrast 5-band cutouts comparing SuGOHI confirmed lenses (top rows) against candidate-negative field galaxies (bottom rows). Notice the distinct blue lensed arc features surrounding red elliptical cores in positive systems.",
    },
    positives: {
      src: "/figures/positive_candidates_panels.png",
      title: "Catalogue Positive Strong Lens Candidates (All 10 Systems in Pilot)",
      caption:
        "Complete 5-band panel for all 10 confirmed SuGOHI strong lens systems across HSC-G, HSC-R, HSC-I, HSC-Z, and HSC-Y bands, revealing multi-wavelength chromatic structure and arc morphology.",
    },
    negatives: {
      src: "/figures/negative_candidates_panels.png",
      title: "Representative Candidate Negative Field Galaxies",
      caption:
        "5-band cutout panels for candidate-negative field galaxies selected via spatial cross-matching with SuGOHI exclusion buffers. These unlensed galaxies provide realistic astrophysical background clutter.",
    },
    pixels: {
      src: "/figures/pixel_distributions_comparison.png",
      title: "Multi-Band Pixel Flux Distributions Across Classes",
      caption:
        "Channel-wise pixel intensity distributions comparing positive lens cutouts and negative field galaxies. Notice extreme dynamic range and long-tailed astronomical flux distributions.",
    },
  };

  const currentPanel = panelData[activeTab];

  return (
    <section id="dataset" className="py-20 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/60 bg-[#080d1a]">
      <div className="max-w-7xl mx-auto space-y-12">
        {/* Header */}
        <div className="space-y-3 max-w-3xl">
          <div className="inline-flex items-center gap-2 text-xs font-mono text-[#d4af37] tracking-wider uppercase">
            <span className="w-1.5 h-1.5 rounded-full bg-[#d4af37]" />
            Section 02 — Observational Dataset
          </div>
          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            Subaru HSC-SSP Pilot Survey Dataset
          </h2>
          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            Constructed directly from the Third Public Data Release (PDR3) of the Hyper Suprime-Cam Subaru Strategic Program (HSC-SSP), comprising 1,300 calibrated multi-extension FITS images across 260 distinct celestial candidates.
          </p>
        </div>

        {/* Dataset Metrics Overview Grid */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 font-mono text-xs">
          <div className="p-4 bg-[#0d1424] border border-[#1e2b47] rounded-lg">
            <div className="text-slate-400">Total FITS Cutouts</div>
            <div className="text-2xl font-bold text-white mt-1">1,300</div>
            <div className="text-[11px] text-[#d4af37] mt-1">5 bands × 260 candidates</div>
          </div>

          <div className="p-4 bg-[#0d1424] border border-[#1e2b47] rounded-lg">
            <div className="text-slate-400">Unique Candidates</div>
            <div className="text-2xl font-bold text-white mt-1">260</div>
            <div className="text-[11px] text-[#38bdf8] mt-1">Isolated objects</div>
          </div>

          <div className="p-4 bg-[#0d1424] border border-[#1e2b47] rounded-lg">
            <div className="text-slate-400">Confirmed Lenses</div>
            <div className="text-2xl font-bold text-emerald-400 mt-1">10</div>
            <div className="text-[11px] text-slate-300 mt-1">SuGOHI Grade A & B</div>
          </div>

          <div className="p-4 bg-[#0d1424] border border-[#1e2b47] rounded-lg">
            <div className="text-slate-400">Candidate Negatives</div>
            <div className="text-2xl font-bold text-slate-300 mt-1">250</div>
            <div className="text-[11px] text-amber-400 mt-1">25:1 Imbalance Ratio</div>
          </div>
        </div>

        {/* Five Optical Bands Table */}
        <div className="p-6 bg-[#040711] border border-[#1e2b47] rounded-lg space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Layers className="w-4 h-4 text-[#d4af37]" />
              <h3 className="font-serif text-lg text-white font-medium">Subaru 5-Band Filter Configuration</h3>
            </div>
            <span className="text-xs font-mono text-slate-400">Pixel Scale: 0.168" / px (21.5" FOV)</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-5 gap-3">
            {DATASET_STATS.filters.map((f) => (
              <div
                key={f.code}
                className="p-3 bg-[#0d1424] border border-[#1e2b47] rounded flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-sm font-bold text-white">{f.code}</span>
                    <span
                      className="w-2.5 h-2.5 rounded-full"
                      style={{ backgroundColor: f.color }}
                    />
                  </div>
                  <div className="text-xs font-mono text-[#d4af37] mt-1">{f.centralWl}</div>
                  <div className="text-[11px] text-slate-300 mt-1">{f.band}</div>
                </div>
                <div className="text-[10px] font-mono text-slate-500 mt-3 pt-2 border-t border-[#1e2b47]">
                  Exp: {f.exposure}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Candidate Taxonomy & Spatial Crossmatching Explanation */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 text-xs text-slate-300">
          <div className="p-5 bg-[#0d1424] border border-[#1e2b47] rounded-lg space-y-2.5">
            <div className="flex items-center gap-2 text-emerald-400 font-mono font-semibold">
              <CheckCircle2 className="w-4 h-4" />
              <span>Confirmed Catalogue Lenses (N = 10)</span>
            </div>
            <p className="leading-relaxed text-slate-400">
              Sourced from the verified Survey of Gravitationally-lensed Objects in HSC Imaging (SuGOHI I & VI catalogues; Sonnenfeld et al. 2018, 2020). Each system has been spectroscopically or visually confirmed with unambiguous multiple imaging, prominent tangential arcs, or Einstein rings.
            </p>
            <div className="text-[11px] font-mono text-slate-400 pt-2 border-t border-[#1e2b47]/60">
              Grade Distribution: Grade A (unambiguous lenses) & Grade B (highly probable candidates).
            </div>
          </div>

          <div className="p-5 bg-[#0d1424] border border-[#1e2b47] rounded-lg space-y-2.5">
            <div className="flex items-center gap-2 text-amber-400 font-mono font-semibold">
              <ShieldAlert className="w-4 h-4" />
              <span>Candidate Negatives with Buffer Verification (N = 250)</span>
            </div>
            <p className="leading-relaxed text-slate-400">
              Candidate negatives were selected from HSC-SSP field galaxies with rigorous exclusion criteria: all known SuGOHI positions were cross-matched with a mandatory spatial exclusion buffer (&gt; 30 arcsec) to guarantee zero contamination by undiscovered satellite arcs.
            </p>
            <div className="text-[11px] font-mono text-slate-400 pt-2 border-t border-[#1e2b47]/60">
              Integrity Caveat: Candidate negatives are unconfirmed non-lenses, mirroring real survey deployment.
            </div>
          </div>
        </div>

        {/* Real Empirical Image Gallery Viewer */}
        <div className="p-6 bg-[#040711] border border-[#1e2b47] rounded-lg space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <span className="text-xs font-mono text-[#d4af37] uppercase tracking-wider">Empirical Data Artifacts</span>
              <h3 className="font-serif text-xl text-white font-medium">Actual Image Panels from the Project Pipeline</h3>
            </div>

            {/* Gallery tabs */}
            <div className="flex flex-wrap gap-1.5 font-mono text-xs">
              <button
                onClick={() => setActiveTab("montage")}
                className={`px-3 py-1.5 rounded transition-colors ${
                  activeTab === "montage"
                    ? "bg-[#d4af37]/20 text-[#e2ba54] border border-[#d4af37]/40"
                    : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
                }`}
              >
                Class Montage
              </button>
              <button
                onClick={() => setActiveTab("positives")}
                className={`px-3 py-1.5 rounded transition-colors ${
                  activeTab === "positives"
                    ? "bg-[#38bdf8]/20 text-[#38bdf8] border border-[#38bdf8]/40"
                    : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
                }`}
              >
                All 10 Positive Systems
              </button>
              <button
                onClick={() => setActiveTab("negatives")}
                className={`px-3 py-1.5 rounded transition-colors ${
                  activeTab === "negatives"
                    ? "bg-[#e2ba54]/20 text-[#e2ba54] border border-[#e2ba54]/40"
                    : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
                }`}
              >
                Candidate Negatives
              </button>
              <button
                onClick={() => setActiveTab("pixels")}
                className={`px-3 py-1.5 rounded transition-colors ${
                  activeTab === "pixels"
                    ? "bg-[#4ade80]/20 text-[#4ade80] border border-[#4ade80]/40"
                    : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
                }`}
              >
                Flux Distributions
              </button>
            </div>
          </div>

          {/* Active Image Panel Container */}
          <div className="relative aspect-[16/9] w-full rounded bg-[#080d1a] border border-[#1e2b47] overflow-hidden group flex items-center justify-center">
            <img
              src={currentPanel.src}
              alt={currentPanel.title}
              className="w-full h-full object-contain p-2"
            />

            {/* Enlarge trigger */}
            <button
              onClick={() => onOpenLightbox(currentPanel.src, currentPanel.title, currentPanel.caption)}
              className="absolute top-4 right-4 p-2.5 rounded bg-[#040711]/90 text-slate-300 hover:text-white border border-[#1e2b47] hover:border-[#d4af37] transition-all shadow-xl flex items-center gap-1.5 text-xs font-mono"
            >
              <Maximize2 className="w-4 h-4 text-[#d4af37]" />
              <span className="hidden sm:inline">Inspect High-Resolution</span>
            </button>

            {/* Image title badge */}
            <div className="absolute bottom-4 left-4 right-4 bg-[#040711]/90 border border-[#1e2b47] px-4 py-2.5 rounded text-xs font-mono backdrop-blur-sm">
              <span className="text-[#d4af37] font-semibold">{currentPanel.title}:</span>{" "}
              <span className="text-slate-300">{currentPanel.caption}</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
