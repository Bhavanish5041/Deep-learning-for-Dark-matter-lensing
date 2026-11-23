import React, { useState } from "react";
import { Info, Sparkles, Orbit, Eye, Compass } from "lucide-react";

export const GravitationalLensingDiagram: React.FC = () => {
  const [activeElement, setActiveElement] = useState<string>("all");

  return (
    <div className="w-full bg-[#080d1a] border border-[#1e2b47] rounded-lg p-6 lg:p-8 shadow-2xl relative overflow-hidden">
      {/* Background ambient gradient */}
      <div className="absolute top-0 right-0 w-96 h-96 bg-[#d4af37]/5 rounded-full blur-3xl pointer-events-none" />
      <div className="absolute bottom-0 left-0 w-96 h-96 bg-[#38bdf8]/5 rounded-full blur-3xl pointer-events-none" />

      {/* Header controls */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-6 pb-4 border-b border-[#1e2b47]/60">
        <div>
          <span className="text-xs uppercase tracking-widest text-[#d4af37] font-mono">Figure 1.0</span>
          <h3 className="font-serif text-xl text-white font-medium">Gravitational Lensing Geometry & Geodesic Deflection</h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Light bending in general relativity: massive foreground deflector creates multiple distorted counter-images
          </p>
        </div>

        {/* Filter buttons */}
        <div className="flex flex-wrap gap-1.5 font-mono text-xs">
          <button
            onClick={() => setActiveElement("all")}
            className={`px-2.5 py-1 rounded transition-colors ${
              activeElement === "all"
                ? "bg-[#d4af37]/20 text-[#e2ba54] border border-[#d4af37]/40"
                : "bg-[#141d33] text-slate-400 hover:text-white border border-[#1e2b47]"
            }`}
          >
            Full Optical Path
          </button>
          <button
            onClick={() => setActiveElement("source")}
            className={`px-2.5 py-1 rounded transition-colors ${
              activeElement === "source"
                ? "bg-[#38bdf8]/20 text-[#38bdf8] border border-[#38bdf8]/40"
                : "bg-[#141d33] text-slate-400 hover:text-white border border-[#1e2b47]"
            }`}
          >
            Source Plane (zs)
          </button>
          <button
            onClick={() => setActiveElement("lens")}
            className={`px-2.5 py-1 rounded transition-colors ${
              activeElement === "lens"
                ? "bg-[#d4af37]/20 text-[#e2ba54] border border-[#d4af37]/40"
                : "bg-[#141d33] text-slate-400 hover:text-white border border-[#1e2b47]"
            }`}
          >
            Deflector (zl)
          </button>
          <button
            onClick={() => setActiveElement("images")}
            className={`px-2.5 py-1 rounded transition-colors ${
              activeElement === "images"
                ? "bg-[#4ade80]/20 text-[#4ade80] border border-[#4ade80]/40"
                : "bg-[#141d33] text-slate-400 hover:text-white border border-[#1e2b47]"
            }`}
          >
            Observer Plane (z=0)
          </button>
        </div>
      </div>

      {/* SVG Diagram */}
      <div className="w-full aspect-[21/9] min-h-[300px] relative flex items-center justify-center">
        <svg
          viewBox="0 0 960 420"
          className="w-full h-full select-none"
          xmlns="http://www.w3.org/2000/svg"
        >
          <defs>
            {/* Gradients */}
            <radialGradient id="sourceGlow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="1" />
              <stop offset="40%" stopColor="#0284c7" stopOpacity="0.8" />
              <stop offset="100%" stopColor="#0284c7" stopOpacity="0" />
            </radialGradient>

            <radialGradient id="lensHalo" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="#f59e0b" stopOpacity="0.9" />
              <stop offset="30%" stopColor="#b45309" stopOpacity="0.5" />
              <stop offset="70%" stopColor="#78350f" stopOpacity="0.2" />
              <stop offset="100%" stopColor="#1e293b" stopOpacity="0" />
            </radialGradient>

            <linearGradient id="rayTop" x1="0%" y1="50%" x2="100%" y2="50%">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.9" />
              <stop offset="50%" stopColor="#60a5fa" stopOpacity="0.7" />
              <stop offset="100%" stopColor="#38bdf8" stopOpacity="0.9" />
            </linearGradient>

            <linearGradient id="rayBottom" x1="0%" y1="50%" x2="100%" y2="50%">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.9" />
              <stop offset="50%" stopColor="#60a5fa" stopOpacity="0.7" />
              <stop offset="100%" stopColor="#38bdf8" stopOpacity="0.9" />
            </linearGradient>

            <filter id="glowEffect" x="-20%" y="-20%" width="140%" height="140%">
              <feGaussianBlur stdDeviation="3" result="blur" />
              <feComposite in="SourceGraphic" in2="blur" operator="over" />
            </filter>
          </defs>

          {/* Coordinate grid lines */}
          <line x1="80" y1="210" x2="880" y2="210" stroke="#1e2b47" strokeDasharray="3 3" strokeWidth="1" />
          <line x1="140" y1="40" x2="140" y2="380" stroke="#1e2b47" strokeDasharray="2 4" strokeWidth="0.8" />
          <line x1="480" y1="40" x2="480" y2="380" stroke="#1e2b47" strokeDasharray="2 4" strokeWidth="0.8" />
          <line x1="820" y1="40" x2="820" y2="380" stroke="#1e2b47" strokeDasharray="2 4" strokeWidth="0.8" />

          {/* Optical Axis Label */}
          <text x="500" y="224" fill="#64748b" fontSize="10" fontFamily="monospace">Optical Axis (Line of Sight)</text>

          {/* --- 1. BACKGROUND SOURCE GALAXY (z_s ~ 1.5 - 3.0) --- */}
          <g opacity={activeElement === "all" || activeElement === "source" ? 1 : 0.25} className="transition-opacity duration-300">
            {/* Plane marker */}
            <text x="140" y="32" fill="#38bdf8" fontSize="11" fontFamily="monospace" textAnchor="middle" fontWeight="bold">
              SOURCE PLANE (z_s)
            </text>
            <text x="140" y="46" fill="#64748b" fontSize="9" fontFamily="monospace" textAnchor="middle">
              True Position β
            </text>

            {/* Glowing source galaxy */}
            <circle cx="140" cy="210" r="32" fill="url(#sourceGlow)" />
            <circle cx="140" cy="210" r="6" fill="#e0f2fe" filter="url(#glowEffect)" />
            <circle cx="140" cy="210" r="2.5" fill="#ffffff" />

            {/* Clumpy star-forming knots */}
            <circle cx="148" cy="204" r="2" fill="#38bdf8" />
            <circle cx="134" cy="215" r="1.5" fill="#93c5fd" />
            <text x="140" y="260" fill="#bae6fd" fontSize="11" fontFamily="sans-serif" textAnchor="middle" fontWeight="600">
              Distant Source Galaxy
            </text>
            <text x="140" y="274" fill="#64748b" fontSize="9" fontFamily="sans-serif" textAnchor="middle">
              Compact blue star-former
            </text>
          </g>

          {/* --- 2. FOREGROUND DEFLECTOR LENS GALAXY (z_l ~ 0.2 - 0.7) --- */}
          <g opacity={activeElement === "all" || activeElement === "lens" ? 1 : 0.25} className="transition-opacity duration-300">
            <text x="480" y="32" fill="#d4af37" fontSize="11" fontFamily="monospace" textAnchor="middle" fontWeight="bold">
              LENS PLANE (z_l)
            </text>
            <text x="480" y="46" fill="#64748b" fontSize="9" fontFamily="monospace" textAnchor="middle">
              Deflector Mass M(θ)
            </text>

            {/* Dark Matter Halo */}
            <circle cx="480" cy="210" r="75" fill="url(#lensHalo)" opacity="0.6" />
            <ellipse cx="480" cy="210" rx="60" ry="42" fill="none" stroke="#d4af37" strokeWidth="1" strokeDasharray="4 4" opacity="0.4" transform="rotate(-15 480 210)" />

            {/* Massive Elliptical Galaxy Core */}
            <ellipse cx="480" cy="210" rx="24" ry="17" fill="#f59e0b" opacity="0.9" transform="rotate(-15 480 210)" filter="url(#glowEffect)" />
            <ellipse cx="480" cy="210" rx="10" ry="7" fill="#fef3c7" transform="rotate(-15 480 210)" />

            {/* Einstein Radius circle indicator */}
            <circle cx="480" cy="210" r="62" fill="none" stroke="#e2ba54" strokeWidth="1.2" strokeDasharray="3 3" opacity="0.75" />
            <line x1="480" y1="210" x2="524" y2="166" stroke="#e2ba54" strokeWidth="1" />
            <text x="515" y="160" fill="#e2ba54" fontSize="10" fontFamily="monospace" fontWeight="600">
              θ_E (Einstein Radius)
            </text>

            <text x="480" y="305" fill="#fde68a" fontSize="11" fontFamily="sans-serif" textAnchor="middle" fontWeight="600">
              Foreground Deflector
            </text>
            <text x="480" y="320" fill="#94a3b8" fontSize="9" fontFamily="sans-serif" textAnchor="middle">
              Early-type massive elliptical & dark matter halo
            </text>
          </g>

          {/* --- 3. BENT LIGHT PATHS (Null Geodesics) --- */}
          <g opacity={activeElement === "all" ? 1 : 0.4} className="transition-opacity duration-300">
            {/* Upper Path: Source -> Lens (bent) -> Observer */}
            <path
              d="M 140 210 Q 320 120, 480 148 T 820 210"
              fill="none"
              stroke="url(#rayTop)"
              strokeWidth="2.2"
              filter="url(#glowEffect)"
            />
            {/* Deflection angle arrow */}
            <path d="M 480 148 L 520 138" stroke="#38bdf8" strokeWidth="1" strokeDasharray="2 2" />
            <text x="495" y="132" fill="#38bdf8" fontSize="9" fontFamily="monospace">Deflection α</text>

            {/* Lower Path: Source -> Lens (bent) -> Observer */}
            <path
              d="M 140 210 Q 320 300, 480 272 T 820 210"
              fill="none"
              stroke="url(#rayBottom)"
              strokeWidth="2.2"
              filter="url(#glowEffect)"
            />

            {/* Virtual Apparent Straight Rays seen by observer */}
            <line x1="820" y1="210" x2="140" y2="115" stroke="#38bdf8" strokeWidth="1" strokeDasharray="3 4" opacity="0.6" />
            <line x1="820" y1="210" x2="140" y2="305" stroke="#38bdf8" strokeWidth="1" strokeDasharray="3 4" opacity="0.6" />

            {/* Apparent Counter Images on Source Plane */}
            <circle cx="140" cy="115" r="7" fill="#38bdf8" opacity="0.8" filter="url(#glowEffect)" />
            <ellipse cx="140" cy="115" rx="14" ry="4" fill="#38bdf8" opacity="0.7" transform="rotate(-18 140 115)" />
            <text x="140" y="98" fill="#38bdf8" fontSize="10" fontFamily="sans-serif" textAnchor="middle" fontWeight="bold">
              Apparent Image A (Arc)
            </text>

            <circle cx="140" cy="305" r="6" fill="#38bdf8" opacity="0.8" filter="url(#glowEffect)" />
            <ellipse cx="140" cy="305" rx="11" ry="3.5" fill="#38bdf8" opacity="0.6" transform="rotate(18 140 305)" />
            <text x="140" y="328" fill="#38bdf8" fontSize="10" fontFamily="sans-serif" textAnchor="middle" fontWeight="bold">
              Apparent Image B (Counter-image)
            </text>
          </g>

          {/* --- 4. OBSERVER & SUBARU TELESCOPE (z = 0) --- */}
          <g opacity={activeElement === "all" || activeElement === "images" ? 1 : 0.25} className="transition-opacity duration-300">
            <text x="820" y="32" fill="#4ade80" fontSize="11" fontFamily="monospace" textAnchor="middle" fontWeight="bold">
              OBSERVER (z = 0)
            </text>
            <text x="820" y="46" fill="#64748b" fontSize="9" fontFamily="monospace" textAnchor="middle">
              Subaru 8.2m HSC
            </text>

            {/* Telescope icon / detector representation */}
            <circle cx="820" cy="210" r="16" fill="#141d33" stroke="#4ade80" strokeWidth="2" />
            <circle cx="820" cy="210" r="5" fill="#4ade80" />
            
            {/* Inset miniature: What the camera actually sees */}
            <rect x="760" y="245" width="120" height="90" rx="4" fill="#040711" stroke="#1e2b47" strokeWidth="1.5" />
            <text x="820" y="260" fill="#94a3b8" fontSize="9" fontFamily="monospace" textAnchor="middle">FOCAL PLANE CCD</text>
            
            {/* Inset content: Lens center + Blue Arc */}
            <circle cx="820" cy="290" r="9" fill="#f59e0b" opacity="0.9" />
            <circle cx="820" cy="290" r="3.5" fill="#fef3c7" />
            {/* Lensed arc */}
            <path d="M 806 276 A 18 18 0 0 1 836 279" fill="none" stroke="#38bdf8" strokeWidth="3" strokeLinecap="round" />
            {/* Counter image */}
            <circle cx="819" cy="308" r="2.5" fill="#38bdf8" />
            
            <text x="820" y="350" fill="#4ade80" fontSize="10" fontFamily="sans-serif" textAnchor="middle" fontWeight="600">
              Subaru Hyper Suprime-Cam
            </text>
            <text x="820" y="364" fill="#64748b" fontSize="9" fontFamily="sans-serif" textAnchor="middle">
              G, R, I, Z, Y 5-band camera
            </text>
          </g>

          {/* Angular relations banner at bottom */}
          <g>
            <rect x="260" y="375" width="440" height="28" rx="4" fill="#0a0f1d" stroke="#1e2b47" />
            <text x="480" y="394" fill="#e2ba54" fontSize="11" fontFamily="monospace" textAnchor="middle">
              Lens Equation: β = θ - α(θ) | Einstein Radius: θ_E = √(4GM D_ls / c² D_l D_s)
            </text>
          </g>
        </svg>
      </div>

      {/* Explanatory notes grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-6 pt-6 border-t border-[#1e2b47]/70 text-xs text-slate-300">
        <div className="p-3.5 bg-[#0d1424] border border-[#1e2b47] rounded">
          <div className="flex items-center gap-2 text-[#38bdf8] font-mono font-semibold mb-1">
            <Sparkles className="w-3.5 h-3.5" />
            1. Source Plane (z_s)
          </div>
          <p className="text-slate-400 leading-relaxed">
            A background star-forming galaxy emits light billions of years ago. In an unlensed universe, it appears as a faint, unresolved blue point source.
          </p>
        </div>

        <div className="p-3.5 bg-[#0d1424] border border-[#1e2b47] rounded">
          <div className="flex items-center gap-2 text-[#d4af37] font-mono font-semibold mb-1">
            <Orbit className="w-3.5 h-3.5" />
            2. Lens Plane & Deflection (z_l)
          </div>
          <p className="text-slate-400 leading-relaxed">
            A massive foreground early-type elliptical galaxy bends spacetime, deflecting light rays according to General Relativity by angle $\alpha = 4GM/c^2\xi$.
          </p>
        </div>

        <div className="p-3.5 bg-[#0d1424] border border-[#1e2b47] rounded">
          <div className="flex items-center gap-2 text-[#4ade80] font-mono font-semibold mb-1">
            <Eye className="w-3.5 h-3.5" />
            3. Observer Plane (z = 0)
          </div>
          <p className="text-slate-400 leading-relaxed">
            The observer views multiple distorted images or an Einstein ring surrounding the central deflector core, with distinctive blue arc / red core chromatic contrast.
          </p>
        </div>
      </div>
    </div>
  );
};
