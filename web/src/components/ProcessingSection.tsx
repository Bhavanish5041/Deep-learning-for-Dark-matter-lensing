import React, { useState } from "react";
import { ArrowRight, Code2, Layers, Cpu, Check, Activity, Sparkles, Filter } from "lucide-react";

export const ProcessingSection: React.FC = () => {
  const [activeStep, setActiveStep] = useState<number>(3); // Default to asinh step

  const steps = [
    {
      step: 1,
      name: "FITS Ingestion",
      tag: "astropy.io.fits",
      summary: "Multi-extension FITS file access",
      details:
        "Subaru HSC cutouts are stored as multi-extension FITS. The pipeline opens the primary container and indexes the three essential HDUs: Primary Header [0], Science Image HDU [1], Variance Array [2], and Bitmask [3].",
      codeSnippet: `with fits.open(fits_path) as hdul:
    science_data = hdul[1].data.astype(np.float32)
    header = hdul[0].header`,
    },
    {
      step: 2,
      name: "Science HDU & Masking",
      tag: "NaN / Inf Scrubbing",
      summary: "Cleaning invalid sensor pixels",
      details:
        "Astronomical detectors produce cosmic ray hits, masked saturation cores, and edge NaNs. Pixels marked invalid or non-finite are cleanly interpolated or replaced with local median sky values to prevent gradient corruption.",
      codeSnippet: `clean_flux = np.nan_to_num(
    science_data, nan=0.0, posinf=0.0, neginf=0.0
)`,
    },
    {
      step: 3,
      name: "Center Padding (128×128)",
      tag: "Zero-Resampling",
      summary: "Symmetric spatial standardization",
      details:
        "Raw HSC cutouts vary slightly in size (e.g., 120×120 or 121×121 pixels). To avoid destructive bilinear or bicubic interpolation that blurs astronomical seeing kernels, images are symmetrically zero-padded to exactly 128×128 pixels.",
      codeSnippet: `pad_h = max(0, 128 - h)
pad_w = max(0, 128 - w)
padded = np.pad(clean_flux, ((pad_h//2, pad_h - pad_h//2), 
                             (pad_w//2, pad_w - pad_w//2)))`,
    },
    {
      step: 4,
      name: "Asinh Flux Scaling",
      tag: "Lupton et al. (2004)",
      summary: "Dynamic range compression without singularity",
      details:
        "Astronomical scenes span 5+ orders of magnitude in surface brightness between bright deflector cores and faint lensed arcs. Standard log scaling diverges at zero and negative sky flux values (log(x <= 0) = -inf). Asinh behaves linearly near zero (preserving Gaussian sky noise) and transitions smoothly to logarithmic compression at high flux.",
      codeSnippet: `# asinh non-linear flux transformation
def asinh_stretch(image, beta=0.02):
    return np.arcsinh(image / (2.0 * beta)) / np.arcsinh(1.0 / (2.0 * beta))`,
    },
    {
      step: 5,
      name: "Channel-wise Min-Max Normalization",
      tag: "Zero Leakage Fit",
      summary: "Fitted exclusively on training split",
      details:
        "The AstronomicalNormalizer computes robust 1st and 99th percentiles per channel strictly across the 182 training candidates. Validation and test sets are transformed using frozen training parameters, eliminating subtle test-set information leakage.",
      codeSnippet: `normalizer = AstronomicalNormalizer(mode="minmax")
normalizer.fit("data/manifests/splits/train_manifest.csv")
# Frozen normalizer transforms val & test tensors
norm_tensor = normalizer.transform(sample_tensor)`,
    },
    {
      step: 6,
      name: "5-Band Tensor (B, 5, 128, 128)",
      tag: "PyTorch Tensor",
      summary: "Canonical chromatic stack [G, R, I, Z, Y]",
      details:
        "The 5 standardized arrays are stacked into a PyTorch FloatTensor with documented channel ordering: [0: HSC-G, 1: HSC-R, 2: HSC-I, 3: HSC-Z, 4: HSC-Y], preserving chromatic contrasts such as blue lensed arcs around red elliptical galaxies.",
      codeSnippet: `tensor = torch.stack(band_tensors, dim=0) # Shape: (5, 128, 128)
assert tensor.shape == (5, 128, 128)`,
    },
  ];

  const current = steps[activeStep - 1];

  return (
    <section id="pipeline" className="py-20 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/60 bg-[#040711]">
      <div className="max-w-7xl mx-auto space-y-12">
        {/* Header */}
        <div className="space-y-3 max-w-3xl">
          <div className="inline-flex items-center gap-2 text-xs font-mono text-[#d4af37] tracking-wider uppercase">
            <span className="w-1.5 h-1.5 rounded-full bg-[#d4af37]" />
            Section 03 — Data Preprocessing Pipeline
          </div>
          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            From FITS Photons to 5-Band PyTorch Tensors
          </h2>
          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            Astronomical CCD imaging requires rigorous, physically consistent preprocessing: preserving point-spread functions, avoiding flux interpolation, and scaling dynamic range without destroying background noise statistics.
          </p>
        </div>

        {/* Step-by-Step Flowchart Bar */}
        <div className="grid grid-cols-2 md:grid-cols-6 gap-2">
          {steps.map((s) => {
            const isSelected = s.step === activeStep;
            return (
              <button
                key={s.step}
                onClick={() => setActiveStep(s.step)}
                className={`p-3 rounded-lg border text-left transition-all relative overflow-hidden ${
                  isSelected
                    ? "bg-[#0d1424] border-[#d4af37] shadow-lg shadow-[#d4af37]/10"
                    : "bg-[#080d1a] border-[#1e2b47] hover:border-slate-500 text-slate-400"
                }`}
              >
                <div className="flex items-center justify-between text-xs font-mono">
                  <span className={`font-bold ${isSelected ? "text-[#d4af37]" : "text-slate-500"}`}>
                    0{s.step}
                  </span>
                  {isSelected && <span className="w-1.5 h-1.5 rounded-full bg-[#d4af37]" />}
                </div>
                <div className={`font-serif text-sm font-medium mt-1 truncate ${isSelected ? "text-white" : "text-slate-300"}`}>
                  {s.name}
                </div>
                <div className="text-[10px] font-mono text-slate-500 truncate mt-0.5">{s.tag}</div>
              </button>
            );
          })}
        </div>

        {/* Selected Step Deep Dive Card */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start bg-[#080d1a] border border-[#1e2b47] rounded-lg p-6 lg:p-8">
          {/* Left Details */}
          <div className="lg:col-span-7 space-y-4">
            <div className="flex items-center gap-2">
              <span className="px-2 py-0.5 rounded text-xs font-mono bg-[#d4af37]/15 text-[#e2ba54] border border-[#d4af37]/30">
                Stage 0{current.step} / 06
              </span>
              <span className="text-xs font-mono text-slate-400">{current.tag}</span>
            </div>

            <h3 className="font-serif text-2xl text-white font-medium">{current.name}</h3>
            <p className="text-sm text-slate-300 leading-relaxed font-sans">{current.details}</p>

            {/* Scientific Callout if Step 4 (Asinh) */}
            {current.step === 4 && (
              <div className="p-4 bg-[#0d1424] border-l-2 border-[#d4af37] rounded-r space-y-2 text-xs">
                <span className="font-mono text-[#d4af37] font-bold uppercase tracking-wider">
                  Mathematical Principle: Why Not Standard Log10?
                </span>
                <p className="text-slate-300 leading-relaxed">
                  In astronomical images, sky background subtraction leaves approximately half of the empty sky pixels with negative values due to Poisson and read noise fluctuations. Evaluating {"log₁₀(x)"} on negative or zero pixels yields undefined {"-∞"}, forcing ad-hoc floor clipping that distorts Gaussian background variance.
                </p>
                <p className="text-slate-300 leading-relaxed">
                  By contrast, {"asinh(x) = ln(x + √(x² + 1))"} is smooth, odd, and defined for all real numbers. For {"|x| ≪ 1"}, {"asinh(x) ≈ x"} (linear, preserving noise statistics); for {"x ≫ 1"}, {"asinh(x) ≈ ln(2x)"} (logarithmic, compressing bright galactic cores).
                </p>
              </div>
            )}

            {/* Scientific Callout if Step 5 (Zero Leakage) */}
            {current.step === 5 && (
              <div className="p-4 bg-[#0d1424] border-l-2 border-emerald-400 rounded-r space-y-2 text-xs">
                <span className="font-mono text-emerald-400 font-bold uppercase tracking-wider">
                  Strict Data Hygiene: Zero Validation / Test Leakage
                </span>
                <p className="text-slate-300 leading-relaxed">
                  The <code className="text-[#38bdf8]">AstronomicalNormalizer</code> is instantiated and fitted strictly via <code className="text-white">normalizer.fit(train_manifest)</code>. The min/max percentile vectors are frozen and saved directly inside the model checkpoint dictionary (<code className="text-white">models/cnn_baseline_best.pt</code>).
                </p>
              </div>
            )}
          </div>

          {/* Right Code Implementation Snippet */}
          <div className="lg:col-span-5 bg-[#040711] border border-[#1e2b47] rounded-lg p-4 font-mono text-xs overflow-hidden">
            <div className="flex items-center justify-between pb-2 mb-3 border-b border-[#1e2b47] text-slate-400 text-[11px]">
              <span className="flex items-center gap-1.5 text-slate-300">
                <Code2 className="w-3.5 h-3.5 text-[#d4af37]" />
                <span>Python Implementation</span>
              </span>
              <span>src/data/preprocessing.py</span>
            </div>

            <pre className="text-slate-300 overflow-x-auto leading-relaxed py-2">
              <code>{current.codeSnippet}</code>
            </pre>
          </div>
        </div>
      </div>
    </section>
  );
};
