import React from "react";
import { Telescope, Atom, Orbit, Compass, Eye, ShieldAlert, Cpu } from "lucide-react";

export const IntroductionSection: React.FC = () => {
  return (
    <section id="introduction" className="py-24 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/70 bg-[#040711] relative overflow-hidden">
      {/* Background starlight radial accents */}
      <div className="absolute top-1/4 left-1/2 -translate-x-1/2 w-[700px] h-[350px] bg-gradient-to-b from-[#38bdf8]/5 via-[#d4af37]/5 to-transparent blur-3xl pointer-events-none" />

      <div className="max-w-7xl mx-auto space-y-16 relative z-10">
        {/* Academic Masthead Header */}
        <div className="space-y-4 max-w-4xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-mono uppercase tracking-wider bg-[#38bdf8]/10 text-[#38bdf8] border border-[#38bdf8]/30">
            <Atom className="w-3.5 h-3.5 animate-spin" style={{ animationDuration: "12s" }} />
            <span>Section 01 — Theoretical Framework & Academic Introduction</span>
          </div>

          <h2 className="font-serif text-3xl sm:text-5xl lg:text-6xl font-bold text-white tracking-tight leading-tight">
            Deep Learning for Strong Gravitational Lens Finding in HSC-SSP Survey Data
          </h2>

          <p className="font-mono text-xs sm:text-sm text-[#d4af37] tracking-wider uppercase">
            A Real-Data Benchmark of CNN, Equivariant and Transformer Models with Synthetic Augmentation
          </p>

          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed pt-2">
            Automating the discovery of rare, cosmologically transformative gravitational lens systems across the 1,400 deg² Subaru Strategic Program using five-band calibrated optical imaging, rigorous candidate-level partitioning, and physically motivated synthetic ray-tracing.
          </p>
        </div>

        {/* Core Academic Narrative Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Left Column: Physics & Cosmological Significance */}
          <div className="lg:col-span-7 space-y-8 text-sm text-slate-300 leading-relaxed font-sans">
            {/* 1. General Relativity & Geodesic Deflection */}
            <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-xl space-y-4 shadow-lg hover:border-[#38bdf8]/40 transition-colors">
              <div className="flex items-center gap-3">
                <span className="w-7 h-7 rounded-lg bg-[#38bdf8]/15 border border-[#38bdf8]/30 flex items-center justify-center text-[#38bdf8] font-mono text-xs font-bold">
                  01
                </span>
                <h3 className="font-serif text-xl sm:text-2xl text-white font-medium">
                  General Relativity & Geodesic Deflection
                </h3>
              </div>

              <p>
                In Albert Einstein’s General Theory of Relativity{" "}
                <a href="#ref-1" className="text-[#38bdf8] font-mono hover:underline">[1]</a>, the presence of mass-energy curves the Riemannian spacetime metric. Light quanta propagating from a distant source galaxy follow null geodesics through this warped gravitational field. When a massive foreground galaxy (typically a massive early-type elliptical, $M_* \gtrsim 10^{11} M_\odot$) aligns with precision along the line of sight between the terrestrial observer and a background emitter, light rays are deflected by an angle:
              </p>

              <div className="p-4 bg-[#040711] border border-[#1e2b47] rounded-lg font-mono text-xs text-[#e2ba54] flex items-center justify-between overflow-x-auto">
                <span>{"\\hat{\\boldsymbol{\\alpha}}(\\boldsymbol{\\xi}) = \\frac{4 G}{c^2} \\int \\frac{(\\boldsymbol{\\xi} - \\boldsymbol{\\xi}') \\Sigma(\\boldsymbol{\\xi}')}{|\\boldsymbol{\\xi} - \\boldsymbol{\\xi}'|^2} d^2\\xi'"}</span>
                <span className="text-[10px] text-slate-500 uppercase tracking-widest pl-3">Eq. (1)</span>
              </div>

              <p>
                This gravitational deflection produces multiple magnified images, distorted arcs, or a continuous, symmetric Einstein ring centered upon the deflector{" "}
                <a href="#ref-2" className="text-[#38bdf8] font-mono hover:underline">[2]</a>,{" "}
                <a href="#ref-3" className="text-[#38bdf8] font-mono hover:underline">[3]</a>. Because the foreground deflector is populated by an older, red stellar population while the background source is typically a star-forming, UV-bright blue galaxy at $z \gtrsim 1.5$, strong lenses possess a distinctive multi-colour signature: an elliptical crimson deflector core encircled by vivid azure tangential arcs.
              </p>
            </div>

            {/* 2. Scientific Primacy of Strong Gravitational Lenses */}
            <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-xl space-y-4 shadow-lg hover:border-[#d4af37]/40 transition-colors">
              <div className="flex items-center gap-3">
                <span className="w-7 h-7 rounded-lg bg-[#d4af37]/15 border border-[#d4af37]/30 flex items-center justify-center text-[#d4af37] font-mono text-xs font-bold">
                  02
                </span>
                <h3 className="font-serif text-xl sm:text-2xl text-white font-medium">
                  Astrophysical & Cosmological Significance
                </h3>
              </div>

              <p>
                Strong gravitational lenses constitute one of the most versatile natural astrophysical laboratories in modern physical cosmology:
              </p>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 pt-1">
                <div className="p-3.5 bg-[#040711] border border-[#1e2b47] rounded-lg space-y-1.5">
                  <div className="flex items-center gap-2 text-[#38bdf8] font-mono text-xs font-semibold">
                    <Orbit className="w-4 h-4 shrink-0" />
                    <span>Dark Matter Substructure</span>
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    Gravitational lensing is purely gravitational, measuring total gravitating mass without relying on luminous tracers. Faint astrometric and flux-ratio perturbations in lensed arcs constrain dark matter halo substructure clumps down to $10^7 M_\odot$, distinguishing Cold Dark Matter (CDM) from Warm or Fuzzy dark matter candidates{" "}
                    <a href="#ref-2" className="text-[#38bdf8] font-mono hover:underline">[2]</a>.
                  </p>
                </div>

                <div className="p-3.5 bg-[#040711] border border-[#1e2b47] rounded-lg space-y-1.5">
                  <div className="flex items-center gap-2 text-[#e2ba54] font-mono text-xs font-semibold">
                    <Compass className="w-4 h-4 shrink-0" />
                    <span>$H_0$ Time-Delay Cosmography</span>
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    When the background source exhibits variable emission (e.g. lensed quasars or supernovae), path length and potential differences create measurable time delays between counter-images. This provides a direct, geometric measurement of the time-delay distance, constraining the Hubble constant ($H_0$) independently of the cosmic distance ladder.
                  </p>
                </div>

                <div className="p-3.5 bg-[#040711] border border-[#1e2b47] rounded-lg space-y-1.5">
                  <div className="flex items-center gap-2 text-emerald-400 font-mono text-xs font-semibold">
                    <Eye className="w-4 h-4 shrink-0" />
                    <span>Cosmic Super-Microscopes</span>
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    Gravitational magnification factors of 10&times; to 50&times; permit sub-kiloparsec spatial resolution of high-redshift star-forming clumps and interstellar gas dynamics at <em>z</em> &gt; 2 that remain unresolvable by direct imaging alone.
                  </p>
                </div>

                <div className="p-3.5 bg-[#040711] border border-[#1e2b47] rounded-lg space-y-1.5">
                  <div className="flex items-center gap-2 text-purple-400 font-mono text-xs font-semibold">
                    <Telescope className="w-4 h-4 shrink-0" />
                    <span>Deflector Mass Profiles</span>
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    Combining the precise Einstein radius $\theta_E$ with central stellar velocity dispersion measurements ($\sigma_v$) breaks the mass-sheet and mass-anisotropy degeneracies, directly mapping early-type galaxy total mass slopes.
                  </p>
                </div>
              </div>
            </div>
          </div>

          {/* Right Column: Automated Deep Learning & Survey Bottlenecks */}
          <div className="lg:col-span-5 space-y-8 text-sm text-slate-300 leading-relaxed font-sans">
            {/* 3. The Needle-in-a-Haystack & Scalability Bottleneck */}
            <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-xl space-y-4 shadow-lg hover:border-amber-500/40 transition-colors">
              <div className="flex items-center gap-3">
                <span className="w-7 h-7 rounded-lg bg-amber-500/15 border border-amber-500/30 flex items-center justify-center text-amber-400 font-mono text-xs font-bold">
                  03
                </span>
                <h3 className="font-serif text-xl sm:text-2xl text-white font-medium">
                  The Observational Scarcity Bottleneck
                </h3>
              </div>

              <p>
                Despite their immense scientific utility, strong gravitational lenses are exceedingly rare: only approximately 1 in every 1,000 to 10,000 massive early-type galaxies exhibits strong lensing of a background galaxy. In the Subaru Hyper Suprime-Cam survey (HSC-SSP), which encompasses more than 300 million detected astronomical sources over 1,400 deg² of the sky{" "}
                <a href="#ref-19" className="text-[#38bdf8] font-mono hover:underline">[19]</a>, confirmed lenses are vastly outnumbered by ordinary non-lensed field galaxies, merging pairs, spiral arms, and ring galaxies.
              </p>

              <div className="p-3.5 bg-[#040711] border-l-2 border-amber-400 rounded-r text-xs text-slate-400">
                <span className="text-amber-300 font-semibold font-mono block mb-1">Manual Inspection Breakdown:</span>
                Traditional visual screening by professional astronomers or crowdsourced citizen science projects (such as Space Warps{" "}
                <a href="#ref-10" className="text-[#38bdf8] font-mono hover:underline">[10]</a>) requires tens of thousands of volunteer hours and cannot scale to upcoming petabyte-scale facilities (e.g. Vera C. Rubin Observatory/LSST, Euclid, Roman Space Telescope).
              </div>
            </div>

            {/* 4. Automated Machine Learning & CNN Lens Finding */}
            <div className="p-6 bg-[#080d1a] border border-[#1e2b47] rounded-xl space-y-4 shadow-lg hover:border-purple-500/40 transition-colors">
              <div className="flex items-center gap-3">
                <span className="w-7 h-7 rounded-lg bg-purple-500/15 border border-purple-500/30 flex items-center justify-center text-purple-400 font-mono text-xs font-bold">
                  04
                </span>
                <h3 className="font-serif text-xl sm:text-2xl text-white font-medium">
                  Machine Learning & Survey Automation
                </h3>
              </div>

              <p>
                To overcome human inspection limits, machine learning pipelines—principally Convolutional Neural Networks (CNNs)—have emerged as the primary mechanism for automated lens finding{" "}
                <a href="#ref-4" className="text-[#38bdf8] font-mono hover:underline">[4]</a>–<a href="#ref-7" className="text-[#38bdf8] font-mono hover:underline">[7]</a>. Deep neural networks learn hierarchical spatial representations, recognizing tangential curvature and chromatic contrast millions of times faster than traditional maximum-likelihood ray-tracing.
              </p>

              <p>
                Successful survey-scale deployments across DES{" "}
                <a href="#ref-9" className="text-[#38bdf8] font-mono hover:underline">[9]</a>, KiDS{" "}
                <a href="#ref-6" className="text-[#38bdf8] font-mono hover:underline">[6]</a>, and HSC-SSP{" "}
                <a href="#ref-16" className="text-[#38bdf8] font-mono hover:underline">[16]</a> confirm that CNNs can reliably isolate candidate pools. However, existing methodologies encounter critical limitations:
              </p>

              <ul className="space-y-2 text-xs text-slate-400 font-mono">
                <li className="flex items-start gap-2">
                  <ShieldAlert className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                  <span><strong>Synthetic-to-Real Domain Gap:</strong> Models trained on idealized analytical simulations collapse when deployed on real survey coadds with complex seeing, noise, and blended companions <a href="#ref-5" className="text-[#38bdf8] hover:underline">[5]</a>, <a href="#ref-14" className="text-[#38bdf8] hover:underline">[14]</a>.</span>
                </li>
                <li className="flex items-start gap-2">
                  <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                  <span><strong>Extreme Class Imbalance:</strong> Small real positive samples ({"N_pos ≤ 10"}) induce severe model overconfidence toward the majority negative class.</span>
                </li>
                <li className="flex items-start gap-2">
                  <ShieldAlert className="w-4 h-4 text-purple-400 shrink-0 mt-0.5" />
                  <span><strong>Observational Selection Biases:</strong> CNNs preferentially trigger on large Einstein radii ({"θ_E > 1.0''"}) and high lens ellipticity, systematically discarding sub-arcsecond systems <a href="#ref-15" className="text-[#38bdf8] hover:underline">[15]</a>.</span>
                </li>
              </ul>
            </div>
          </div>
        </div>

        {/* Synthesis & Project Scope Callout */}
        <div className="p-6 lg:p-8 bg-gradient-to-r from-[#0d1424] via-[#080d1a] to-[#0d1424] border border-[#38bdf8]/30 rounded-2xl space-y-4">
          <div className="flex items-center gap-2 text-xs font-mono text-[#38bdf8] uppercase tracking-wider">
            <Cpu className="w-4 h-4 text-[#38bdf8]" />
            <span>Research Motivation & Investigation Scope</span>
          </div>

          <h3 className="font-serif text-2xl sm:text-3xl text-white font-medium">
            Bridging the Gap: Five-Band Coadds, Geometric Equivariance, and Realistic Injection
          </h3>

          <p className="text-sm text-slate-300 font-serif leading-relaxed max-w-5xl">
            This project investigates whether retaining all five calibrated HSC optical bands simultaneously ($g, r, i, z, y$), integrating discrete dihedral group ($D_4$) spatial augmentation, exploring exact rotation-equivariant steerable convolutions{" "}
            <a href="#ref-18" className="text-[#38bdf8] font-mono hover:underline">[18]</a>, and benchmarking Vision Transformers (ViT){" "}
            <a href="#ref-17" className="text-[#38bdf8] font-mono hover:underline">[17]</a> can overcome sample scarcity while establishing an empirical real-data baseline. To bridge the domain gap, we deploy a validated lens physics engine (SIE + Sérsic + external shear convolved with empirical Subaru HSC PSFs) to inject realistic synthetic lenses into authentic survey backgrounds.
          </p>
        </div>
      </div>
    </section>
  );
};
