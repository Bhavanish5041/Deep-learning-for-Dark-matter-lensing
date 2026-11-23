import React, { useState } from "react";
import { LITERATURE_REVIEW_TABLE, type LiteratureReviewItem } from "../data/experimentsData";
import { BookOpen, ExternalLink, Filter, Search, ArrowRight, Layers, ShieldCheck, AlertCircle, Compass } from "lucide-react";

export const LiteratureReviewSection: React.FC = () => {
  const [activeFilter, setActiveFilter] = useState<string>("All");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [viewMode, setViewMode] = useState<"table" | "cards">("table");

  const filterOptions = ["All", "CNN Baseline", "Survey Search", "Selection Bias / Benchmark", "Equivariance / Transformer"];

  const filteredItems = LITERATURE_REVIEW_TABLE.filter((item) => {
    const matchesFilter = activeFilter === "All" || item.focusArea === activeFilter;
    const matchesSearch =
      searchQuery === "" ||
      item.citationShort.toLowerCase().includes(searchQuery.toLowerCase()) ||
      item.objective.toLowerCase().includes(searchQuery.toLowerCase()) ||
      item.dataset.toLowerCase().includes(searchQuery.toLowerCase()) ||
      item.method.toLowerCase().includes(searchQuery.toLowerCase()) ||
      item.keyFindings.toLowerCase().includes(searchQuery.toLowerCase());
    return matchesFilter && matchesSearch;
  });

  return (
    <section id="literature-review" className="py-24 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/70 bg-[#080d1a] relative">
      <div className="max-w-7xl mx-auto space-y-16">
        {/* Section Header */}
        <div className="space-y-4 max-w-4xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-mono uppercase tracking-wider bg-[#d4af37]/10 text-[#d4af37] border border-[#d4af37]/30">
            <BookOpen className="w-3.5 h-3.5 text-[#d4af37]" />
            <span>Section 04 — Peer-Reviewed Scientific Foundations</span>
          </div>

          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            Systematic Literature Review
          </h2>

          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            A comprehensive, verified synthesis of 15 pivotal peer-reviewed studies (2017–2026) in automated strong gravitational lens finding, neural network selection functions, and geometric equivariance.
          </p>
        </div>

        {/* Filter and Search Bar Controls */}
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 p-4 bg-[#040711] border border-[#1e2b47] rounded-xl font-mono text-xs">
          {/* Filter Pills */}
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-slate-500 uppercase tracking-wider mr-1 flex items-center gap-1">
              <Filter className="w-3 h-3 text-[#d4af37]" />
              Focus:
            </span>
            {filterOptions.map((opt) => (
              <button
                key={opt}
                onClick={() => setActiveFilter(opt)}
                className={`px-3 py-1.5 rounded transition-colors ${
                  activeFilter === opt
                    ? "bg-[#38bdf8] text-[#040711] font-bold"
                    : "bg-[#0d1424] text-slate-400 hover:text-white border border-[#1e2b47]"
                }`}
              >
                {opt}
              </button>
            ))}
          </div>

          {/* Search Box & View Mode Toggle */}
          <div className="flex items-center gap-3">
            <div className="relative">
              <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
              <input
                type="text"
                placeholder="Search authors, datasets..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="pl-8 pr-3 py-1.5 rounded bg-[#0d1424] border border-[#1e2b47] text-white placeholder-slate-500 text-xs focus:outline-none focus:border-[#38bdf8]"
              />
            </div>

            <div className="hidden sm:flex items-center border border-[#1e2b47] rounded overflow-hidden">
              <button
                onClick={() => setViewMode("table")}
                className={`px-2.5 py-1.5 text-xs ${
                  viewMode === "table" ? "bg-[#d4af37] text-[#040711] font-bold" : "text-slate-400 hover:text-white"
                }`}
              >
                Table View
              </button>
              <button
                onClick={() => setViewMode("cards")}
                className={`px-2.5 py-1.5 text-xs ${
                  viewMode === "cards" ? "bg-[#d4af37] text-[#040711] font-bold" : "text-slate-400 hover:text-white"
                }`}
              >
                Card View
              </button>
            </div>
          </div>
        </div>

        {/* View Mode: Table */}
        {viewMode === "table" ? (
          <div className="overflow-x-auto rounded-xl border border-[#1e2b47] shadow-2xl bg-[#040711]">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="bg-[#0d1424] text-slate-300 font-mono uppercase tracking-wider text-[11px] border-b border-[#1e2b47]">
                  <th className="p-3.5 sm:p-4 min-w-[190px] border-r border-[#1e2b47]/60">Reference</th>
                  <th className="p-3.5 sm:p-4 min-w-[210px] border-r border-[#1e2b47]/60">Research Objective</th>
                  <th className="p-3.5 sm:p-4 min-w-[200px] border-r border-[#1e2b47]/60">Dataset</th>
                  <th className="p-3.5 sm:p-4 min-w-[210px] border-r border-[#1e2b47]/60">Method</th>
                  <th className="p-3.5 sm:p-4 min-w-[260px] border-r border-[#1e2b47]/60">Key Findings</th>
                  <th className="p-3.5 sm:p-4 min-w-[260px]">Relevance to Current Research</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e2b47]/60 font-sans text-slate-300">
                {filteredItems.map((item) => (
                  <tr key={item.refId} className="hover:bg-[#080d1a]/80 transition-colors">
                    {/* Reference Column */}
                    <td className="p-3.5 sm:p-4 font-mono border-r border-[#1e2b47]/60 align-top">
                      <div className="space-y-1.5">
                        <span className="inline-block px-1.5 py-0.5 rounded text-[10px] font-bold bg-[#d4af37]/15 text-[#e2ba54] border border-[#d4af37]/30">
                          [{item.refId}]
                        </span>
                        <div className="font-semibold text-white text-xs">{item.citationShort}</div>
                        <a
                          href={`https://doi.org/${item.doi}`}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-[11px] text-[#38bdf8] hover:underline"
                        >
                          <span>DOI: {item.doi}</span>
                          <ExternalLink className="w-3 h-3" />
                        </a>
                        <span className="block text-[10px] text-slate-500 uppercase tracking-widest pt-1">
                          {item.focusArea}
                        </span>
                      </div>
                    </td>

                    {/* Research Objective */}
                    <td className="p-3.5 sm:p-4 border-r border-[#1e2b47]/60 align-top leading-relaxed text-slate-300">
                      {item.objective}
                    </td>

                    {/* Dataset */}
                    <td className="p-3.5 sm:p-4 border-r border-[#1e2b47]/60 align-top leading-relaxed text-slate-300 font-mono text-[11px]">
                      {item.dataset}
                    </td>

                    {/* Method */}
                    <td className="p-3.5 sm:p-4 border-r border-[#1e2b47]/60 align-top leading-relaxed text-slate-300">
                      {item.method}
                    </td>

                    {/* Key Findings */}
                    <td className="p-3.5 sm:p-4 border-r border-[#1e2b47]/60 align-top leading-relaxed text-slate-200">
                      <p>{item.keyFindings}</p>
                    </td>

                    {/* Relevance to Current Research */}
                    <td className="p-3.5 sm:p-4 align-top leading-relaxed text-[#38bdf8]/90 bg-[#38bdf8]/5">
                      <p>{item.relevance}</p>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          /* View Mode: Cards */
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {filteredItems.map((item) => (
              <div
                key={item.refId}
                className="p-6 bg-[#040711] border border-[#1e2b47] rounded-xl space-y-4 hover:border-[#38bdf8]/50 transition-all flex flex-col justify-between shadow-lg"
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="px-2 py-0.5 rounded text-xs font-mono font-bold bg-[#d4af37]/15 text-[#e2ba54] border border-[#d4af37]/30">
                      [{item.refId}] {item.citationShort}
                    </span>
                    <a
                      href={`https://doi.org/${item.doi}`}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-slate-400 hover:text-[#38bdf8] transition-colors"
                    >
                      <ExternalLink className="w-4 h-4" />
                    </a>
                  </div>

                  <div className="text-xs text-slate-400 font-mono">{item.focusArea}</div>

                  <div>
                    <span className="text-[10px] font-mono uppercase tracking-widest text-slate-500 block mb-1">
                      Objective
                    </span>
                    <p className="text-xs text-white leading-relaxed">{item.objective}</p>
                  </div>

                  <div>
                    <span className="text-[10px] font-mono uppercase tracking-widest text-slate-500 block mb-1">
                      Dataset & Methodology
                    </span>
                    <p className="text-xs text-slate-300 leading-relaxed font-mono text-[11px]">{item.dataset}</p>
                    <p className="text-xs text-slate-400 leading-relaxed mt-1">{item.method}</p>
                  </div>

                  <div>
                    <span className="text-[10px] font-mono uppercase tracking-widest text-slate-500 block mb-1">
                      Key Findings
                    </span>
                    <p className="text-xs text-slate-200 leading-relaxed">{item.keyFindings}</p>
                  </div>
                </div>

                <div className="p-3 bg-[#080d1a] border-l-2 border-[#38bdf8] rounded-r mt-4">
                  <span className="text-[10px] font-mono text-[#38bdf8] uppercase tracking-wider block mb-0.5 font-bold">
                    Relevance to Current Framework:
                  </span>
                  <p className="text-xs text-slate-300 leading-relaxed">{item.relevance}</p>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Short Critical Synthesis Discussion */}
        <div className="p-8 bg-[#040711] border border-[#1e2b47] rounded-2xl space-y-6 shadow-xl">
          <div className="border-b border-[#1e2b47] pb-4">
            <span className="text-xs font-mono text-[#d4af37] uppercase tracking-wider flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-[#d4af37]" />
              <span>Critical Synthesis of Existing Literature</span>
            </span>
            <h3 className="font-serif text-2xl sm:text-3xl text-white font-medium mt-1">
              Cross-Study Assessment & Theoretical Consolidation
            </h3>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-xs text-slate-300 leading-relaxed font-sans">
            <div className="space-y-2 p-4 bg-[#080d1a] border border-[#1e2b47]/80 rounded-lg">
              <h4 className="font-serif text-sm font-semibold text-white flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-emerald-400" />
                1. What Existing Research Has Established
              </h4>
              <p className="text-slate-400">
                Deep neural networks decisively outperform classical template-matching and citizen science in raw processing throughput and high-contrast lens recovery <a href="#ref-7" className="text-[#38bdf8] hover:underline">[7]</a>. Ensembles deployed on DES and HSC-SSP have successfully verified hundreds of new lenses from candidate pools <a href="#ref-9" className="text-[#38bdf8] hover:underline">[9]</a>, <a href="#ref-16" className="text-[#38bdf8] hover:underline">[16]</a>.
              </p>
            </div>

            <div className="space-y-2 p-4 bg-[#080d1a] border border-[#1e2b47]/80 rounded-lg">
              <h4 className="font-serif text-sm font-semibold text-white flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-amber-400" />
                2. What Remains Challenging
              </h4>
              <p className="text-slate-400">
                Severe observational selection functions bias CNNs toward high-contrast, large-Einstein-radius systems ({"θ_E > 1.0''"}), systematically missing compact sub-arcsecond lenses <a href="#ref-15" className="text-[#38bdf8] hover:underline">[15]</a>. Standard architectures lack orientation equivariance, memorizing spurious angles under training scarcity <a href="#ref-18" className="text-[#38bdf8] hover:underline">[18]</a>.
              </p>
            </div>

            <div className="space-y-2 p-4 bg-[#080d1a] border border-[#1e2b47]/80 rounded-lg">
              <h4 className="font-serif text-sm font-semibold text-white flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-[#38bdf8]" />
                3. Why Real Astronomical Data Matter
              </h4>
              <p className="text-slate-400">
                Coadded survey cutouts exhibit correlated pixel noise, seeing variations across bands ($g$ seeing $\sim 0.8''$ vs $i$ seeing $\sim 0.6''$), dust extinction, and tidal contaminants. Synthetic-only models fail abruptly when encountering real survey coadds because analytic profiles omit these observational realities <a href="#ref-14" className="text-[#38bdf8] hover:underline">[14]</a>.
              </p>
            </div>

            <div className="space-y-2 p-4 bg-[#080d1a] border border-[#1e2b47]/80 rounded-lg">
              <h4 className="font-serif text-sm font-semibold text-white flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-purple-400" />
                4. Why Synthetic-to-Real Generalization Matters
              </h4>
              <p className="text-slate-400">
                Because confirmed real lenses are inherently scarce at survey onset, pure real-data training cannot provide sufficient morphological diversity. Injecting ray-traced lensed sources convolved with empirical survey PSFs into real survey cutouts is the sole viable path to scale training data without fabricating background noise.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
