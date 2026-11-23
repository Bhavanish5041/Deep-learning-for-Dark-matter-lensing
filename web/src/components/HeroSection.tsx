import React, { useState } from "react";
import { ArrowDown, Sparkles, Orbit, Layers, ChevronRight, Eye, Maximize2 } from "lucide-react";

interface HeroSectionProps {
  onOpenLightbox: (src: string, title: string, caption: string) => void;
}

export const HeroSection: React.FC<HeroSectionProps> = ({ onOpenLightbox }) => {
  const [selectedHeroLens, setSelectedHeroLens] = useState<"000728" | "000328">("000728");

  const lensDetails = {
    "000728": {
      id: "000728+012233",
      src: "/figures/hero_lens_000728.png",
      grade: "SuGOHI Grade B Candidate",
      split: "Test Split Candidate",
      ra: "1.867624°",
      dec: "+1.376035°",
      tract: "9470",
      description: "5-band HSC optical cutout rendered via Lupton (2004) asinh RGB composite (i, r, g channels). Shows a massive deflector galaxy with faint lensed arc morphology.",
    },
    "000328": {
      id: "000328-002157",
      src: "/figures/hero_lens_000328.png",
      grade: "SuGOHI Grade A Confirmed Lens",
      split: "Train Split System",
      ra: "0.086810°",
      dec: "-0.347502°",
      tract: "9226",
      description: "Iconic cosmic alignment from SuGOHI catalogue: a massive central elliptical core surrounded by distinct blue lensed counter-images and curved arcs.",
    },
  };

  const current = lensDetails[selectedHeroLens];

  return (
    <section className="relative min-h-[92vh] flex items-center justify-center pt-24 pb-16 px-4 sm:px-6 lg:px-8 cosmic-grid overflow-hidden">
      {/* Editorial aesthetic lighting */}
      <div className="absolute top-1/4 left-1/2 -translate-x-1/2 w-[700px] h-[400px] bg-gradient-to-b from-[#d4af37]/8 via-[#38bdf8]/5 to-transparent rounded-full blur-3xl pointer-events-none" />

      <div className="max-w-7xl mx-auto w-full relative z-10">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 lg:gap-8 items-center">
          {/* Left Editorial Content (7 cols) */}
          <div className="lg:col-span-7 space-y-6">
            {/* Top Project Label */}
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#141d33] border border-[#1e2b47] text-xs font-mono text-slate-300">
              <span className="w-2 h-2 rounded-full bg-[#d4af37] animate-pulse" />
              <span className="text-[#e2ba54] font-semibold">Scientific Research Benchmark</span>
              <span className="text-slate-500">|</span>
              <span className="text-slate-400">Subaru HSC-SSP Optical Survey</span>
            </div>

            {/* Editorial Title */}
            <div className="space-y-3">
              <h1 className="font-serif text-4xl sm:text-6xl lg:text-7xl font-bold tracking-tight text-white leading-[1.08]">
                Finding the <br />
                <span className="italic font-normal text-[#e2ba54]">Invisible</span>
              </h1>
              <p className="font-serif text-lg sm:text-xl lg:text-2xl text-slate-300 font-light leading-snug max-w-2xl">
                Deep Learning for Strong Gravitational Lens Discovery in HSC-SSP Survey Data
              </p>
            </div>

            {/* Concise Scientific Abstract */}
            <p className="text-sm sm:text-base text-slate-400 leading-relaxed font-sans max-w-2xl">
              Strong gravitational lensing offers an extraordinary natural cosmic telescope: massive galaxies curve spacetime, magnifying and distorting light from background galaxies into luminous arcs and Einstein rings. Across the 1,400 deg² Subaru Hyper Suprime-Cam survey, finding these 1-in-10,000 alignment events requires automated deep learning models that overcome extreme class imbalance, chromatic seeing kernels, and subtle arc morphologies.
            </p>

            {/* Research Key Stats Bar */}
            <div className="grid grid-cols-3 gap-4 pt-4 border-t border-[#1e2b47]/80 max-w-xl font-mono">
              <div className="p-3 bg-[#080d1a] border border-[#1e2b47] rounded">
                <div className="text-xs text-slate-400">Total Cutouts</div>
                <div className="text-lg font-bold text-white mt-0.5">1,300</div>
                <div className="text-[10px] text-[#d4af37]">5 Optical Bands</div>
              </div>

              <div className="p-3 bg-[#080d1a] border border-[#1e2b47] rounded">
                <div className="text-xs text-slate-400">Models Tested</div>
                <div className="text-lg font-bold text-white mt-0.5">3 Archs</div>
                <div className="text-[10px] text-[#38bdf8]">702k – 11.18M params</div>
              </div>

              <div className="p-3 bg-[#080d1a] border border-[#1e2b47] rounded">
                <div className="text-xs text-slate-400">Test Split</div>
                <div className="text-lg font-bold text-white mt-0.5">1 Lens : 37 Neg</div>
                <div className="text-[10px] text-amber-400">Severe Imbalance</div>
              </div>
            </div>

            {/* CTA action buttons */}
            <div className="flex flex-wrap items-center gap-4 pt-2">
              <a
                href="#results"
                className="px-5 py-2.5 rounded bg-[#d4af37] text-[#040711] font-semibold text-xs tracking-wider uppercase font-mono hover:bg-[#e2ba54] transition-all shadow-lg shadow-[#d4af37]/20 flex items-center gap-2"
              >
                <span>Examine Experimental Results</span>
                <ChevronRight className="w-4 h-4" />
              </a>

              <a
                href="#problem"
                className="px-5 py-2.5 rounded bg-[#0d1424] text-slate-300 hover:text-white border border-[#1e2b47] hover:border-slate-500 font-mono text-xs transition-colors flex items-center gap-2"
              >
                <span>Methodology & Physics</span>
              </a>
            </div>
          </div>

          {/* Right Astronomical Focus Card (5 cols) */}
          <div className="lg:col-span-5">
            <div className="relative mx-auto max-w-md lg:max-w-none bg-[#080d1a] border border-[#1e2b47] rounded-lg p-5 shadow-2xl overflow-hidden group">
              {/* Subtle gold accent frame */}
              <div className="absolute top-0 right-0 w-24 h-24 bg-[#d4af37]/10 rounded-full blur-xl pointer-events-none" />

              {/* Top metadata header */}
              <div className="flex items-center justify-between pb-3 mb-3 border-b border-[#1e2b47]/80 text-xs font-mono">
                <div className="flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-emerald-400 animate-ping" />
                  <span className="text-slate-300 font-medium">Empirical HSC Observation</span>
                </div>
                <span className="text-[#d4af37]">{current.grade}</span>
              </div>

              {/* Real astronomical cutout display */}
              <div className="relative aspect-square w-full rounded bg-[#040711] border border-[#1e2b47] overflow-hidden flex items-center justify-center">
                <img
                  src={current.src}
                  alt={`Candidate ${current.id}`}
                  className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-500 pixelated"
                />

                {/* Reticle Overlay */}
                <div className="absolute inset-0 pointer-events-none flex items-center justify-center">
                  <div className="w-16 h-16 border border-[#d4af37]/30 rounded-full" />
                  <div className="w-28 h-28 border border-[#38bdf8]/20 rounded-full border-dashed" />
                  <div className="absolute top-3 left-3 text-[10px] font-mono text-slate-400 bg-[#040711]/80 px-1.5 py-0.5 rounded border border-[#1e2b47]">
                    FOV: 21.5" × 21.5"
                  </div>
                  <div className="absolute bottom-3 right-3 text-[10px] font-mono text-[#d4af37] bg-[#040711]/80 px-1.5 py-0.5 rounded border border-[#1e2b47]">
                    Lupton asinh (i, r, g)
                  </div>
                </div>

                {/* Inspect button */}
                <button
                  onClick={() =>
                    onOpenLightbox(
                      current.src,
                      `Candidate ${current.id} — ${current.grade}`,
                      current.description
                    )
                  }
                  className="absolute top-3 right-3 p-1.5 rounded bg-[#0d1424]/90 text-slate-300 hover:text-white border border-[#1e2b47] hover:border-[#d4af37] transition-colors"
                  title="Enlarge candidate image"
                >
                  <Maximize2 className="w-4 h-4" />
                </button>
              </div>

              {/* Candidate Info Selector */}
              <div className="mt-4 pt-3 border-t border-[#1e2b47]/70 space-y-2">
                <div className="flex items-center justify-between text-xs font-mono">
                  <span className="text-slate-400">Candidate:</span>
                  <span className="text-white font-semibold">{current.id}</span>
                </div>
                <div className="grid grid-cols-2 gap-2 text-[11px] font-mono text-slate-400">
                  <div>RA: <span className="text-slate-200">{current.ra}</span></div>
                  <div>Dec: <span className="text-slate-200">{current.dec}</span></div>
                  <div>Tract: <span className="text-slate-200">{current.tract}</span></div>
                  <div>Split: <span className="text-[#38bdf8]">{current.split}</span></div>
                </div>

                {/* Switch sample toggle */}
                <div className="pt-2 flex gap-2">
                  <button
                    onClick={() => setSelectedHeroLens("000728")}
                    className={`flex-1 py-1 px-2 rounded text-[11px] font-mono transition-colors text-center ${
                      selectedHeroLens === "000728"
                        ? "bg-[#d4af37]/20 text-[#e2ba54] border border-[#d4af37]/40 font-semibold"
                        : "bg-[#0d1424] text-slate-400 border border-[#1e2b47] hover:text-white"
                    }`}
                  >
                    Test Lens (000728)
                  </button>
                  <button
                    onClick={() => setSelectedHeroLens("000328")}
                    className={`flex-1 py-1 px-2 rounded text-[11px] font-mono transition-colors text-center ${
                      selectedHeroLens === "000328"
                        ? "bg-[#d4af37]/20 text-[#e2ba54] border border-[#d4af37]/40 font-semibold"
                        : "bg-[#0d1424] text-slate-400 border border-[#1e2b47] hover:text-white"
                    }`}
                  >
                    Grade A Lens (000328)
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Scroll indicator */}
        <div className="pt-16 pb-4 flex justify-center">
          <a
            href="#problem"
            className="inline-flex flex-col items-center gap-1.5 text-slate-500 hover:text-[#d4af37] transition-colors text-xs font-mono"
          >
            <span>Explore Scientific Problem & Physics</span>
            <ArrowDown className="w-4 h-4 animate-bounce" />
          </a>
        </div>
      </div>
    </section>
  );
};
