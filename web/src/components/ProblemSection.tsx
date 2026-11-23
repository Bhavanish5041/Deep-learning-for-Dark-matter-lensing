import React from "react";
import { GravitationalLensingDiagram } from "./GravitationalLensingDiagram";
import { Sparkles, Eye, Compass, AlertTriangle, Layers, Target, Orbit } from "lucide-react";

export const ProblemSection: React.FC = () => {
  return (
    <section id="problem" className="py-20 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/60 bg-[#040711]">
      <div className="max-w-7xl mx-auto space-y-12">
        {/* Section Header */}
        <div className="space-y-3 max-w-3xl">
          <div className="inline-flex items-center gap-2 text-xs font-mono text-[#d4af37] tracking-wider uppercase">
            <span className="w-1.5 h-1.5 rounded-full bg-[#d4af37]" />
            Section 01 — Astrophysical Context
          </div>
          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            The Scientific Problem
          </h2>
          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            Strong gravitational lensing is one of the most powerful cosmological probes in modern astrophysics, yet discovering new systems within petabyte-scale optical surveys remains one of the hardest needle-in-a-haystack challenges in machine learning.
          </p>
        </div>

        {/* 1. What is Gravitational Lensing & How it Works */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          <div className="lg:col-span-6 space-y-4 text-slate-300 text-sm leading-relaxed">
            <h3 className="font-serif text-2xl text-white font-medium border-l-2 border-[#d4af37] pl-3">
              Curvature of Spacetime & Geodesic Deflection
            </h3>
            <p>
              In Einstein’s General Theory of Relativity, mass curves the fabric of spacetime. When a massive foreground galaxy (or galaxy cluster) aligns precisely along our line of sight to a distant background galaxy, light rays traversing the gravitational potential well are deflected according to:
            </p>
            <div className="p-3.5 bg-[#080d1a] border border-[#1e2b47] rounded font-mono text-xs text-[#e2ba54]">
              {"\\hat{\\boldsymbol{\\alpha}} = \\frac{4 G M(\\xi)}{c^2 \\xi}"}
            </div>
            <p>
              This bending produces multiple images, highly magnified arcs, or a complete symmetric Einstein ring around the deflector core. Because the deflector is typically an early-type massive elliptical galaxy (red, evolved stellar population) and the source is typically a star-forming galaxy (blue, UV-bright emission), strong lenses exhibit a distinctive chromatic fingerprint: a warm red core encircled by vivid blue distorted arcs.
            </p>
          </div>

          <div className="lg:col-span-6 space-y-4 text-slate-300 text-sm leading-relaxed">
            <h3 className="font-serif text-2xl text-white font-medium border-l-2 border-[#38bdf8] pl-3">
              Why Strong Lenses are Scientifically Priceless
            </h3>
            <div className="space-y-3">
              <div className="p-3 bg-[#080d1a] border border-[#1e2b47] rounded flex items-start gap-3">
                <Orbit className="w-4 h-4 text-[#d4af37] shrink-0 mt-0.5" />
                <div>
                  <h4 className="font-semibold text-white text-xs">Direct Dark Matter Mapping</h4>
                  <p className="text-xs text-slate-400 mt-0.5">
                    {"Gravitational lensing measures total gravitating mass regardless of luminosity, providing an unbiased probe of central dark matter density profiles and substructure clumps down to 10⁷ M_☉."}
                  </p>
                </div>
              </div>

              <div className="p-3 bg-[#080d1a] border border-[#1e2b47] rounded flex items-start gap-3">
                <Compass className="w-4 h-4 text-[#38bdf8] shrink-0 mt-0.5" />
                <div>
                  <h4 className="font-semibold text-white text-xs">{"Independent H₀ Cosmography"}</h4>
                  <p className="text-xs text-slate-400 mt-0.5">
                    {"Time delays between variable counter-images (quasar or supernova lensing) measure the time-delay distance, yielding an independent measurement of the Hubble constant H₀ to adjudicate the cosmological tension."}
                  </p>
                </div>
              </div>

              <div className="p-3 bg-[#080d1a] border border-[#1e2b47] rounded flex items-start gap-3">
                <Eye className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                <div>
                  <h4 className="font-semibold text-white text-xs">Natural Cosmic Microscopes</h4>
                  <p className="text-xs text-slate-400 mt-0.5">
                    {"Flux magnification by factors of 10× to 50× allows astronomers to resolve sub-kiloparsec star-forming complexes in galaxies at z > 2 that would otherwise be completely undetectable."}
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* 2. Interactive Gravitational Lensing Diagram */}
        <div className="pt-2">
          <GravitationalLensingDiagram />
        </div>

        {/* 3. Why Finding Them in Large Surveys is Hard */}
        <div className="p-6 lg:p-8 bg-[#080d1a] border border-[#1e2b47] rounded-lg">
          <div className="flex items-center gap-2 text-amber-400 text-xs font-mono uppercase tracking-wider mb-2">
            <AlertTriangle className="w-4 h-4" />
            <span>The Algorithmic Challenge in Wide-Field Optical Surveys</span>
          </div>
          <h3 className="font-serif text-2xl text-white font-medium mb-4">
            Why Automated Discovery is Painfully Difficult
          </h3>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-xs text-slate-300">
            <div className="space-y-1.5">
              <span className="font-mono text-[#d4af37] font-bold">01. Extreme Sample Scarcity</span>
              <h4 className="text-white font-semibold text-sm">A 1-in-10,000 Needle in a Haystack</h4>
              <p className="text-slate-400 leading-relaxed">
                Only ~1 in every 1,000 to 10,000 massive galaxies exhibits strong lensing. In the 300 million detected sources across Subaru HSC-SSP, real lenses are vastly outnumbered by ordinary field galaxies, mergers, and artifacts.
              </p>
            </div>

            <div className="space-y-1.5">
              <span className="font-mono text-[#38bdf8] font-bold">02. Astrophysical Mimics</span>
              <h4 className="text-white font-semibold text-sm">Morphological Confusers</h4>
              <p className="text-slate-400 leading-relaxed">
                Ring galaxies, star-forming spiral arms, tidal tails, and polar rings frequently mimic the curved geometry of gravitational arcs, causing standard pattern recognition models to trigger false-positive rates of 99%+.
              </p>
            </div>

            <div className="space-y-1.5">
              <span className="font-mono text-emerald-400 font-bold">03. Ground-Based Atmospheric Seeing</span>
              <h4 className="text-white font-semibold text-sm">Wavelength-Dependent PSF Blur</h4>
              <p className="text-slate-400 leading-relaxed">
                Subaru’s ground-based seeing fluctuates across bands ($0.6''$ in $i$-band vs. $0.8''$ in $g$-band). Small Einstein radii ($\theta_E \sim 1''$) blend directly into the glare of the bright deflector lens galaxy.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
