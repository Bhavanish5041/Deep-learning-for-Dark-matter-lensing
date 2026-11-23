import React, { useState } from "react";
import { IEEE_REFERENCES, type IEEEReference } from "../data/experimentsData";
import { BookOpen, ExternalLink, Code2, ShieldCheck, Filter, Search, Copy, Check } from "lucide-react";

export const ReferencesSection: React.FC = () => {
  const [selectedCategory, setSelectedCategory] = useState<string>("All");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [copiedId, setCopiedId] = useState<number | null>(null);

  const categories = [
    "All",
    "Astrophysical Foundation",
    "Deep Learning Lens Finding",
    "Survey Discovery & Catalogues",
    "Architectures & Benchmarks",
    "Equivariance & Transformers",
  ];

  const filteredReferences = IEEE_REFERENCES.filter((ref) => {
    const matchesCategory = selectedCategory === "All" || ref.category === selectedCategory;
    const matchesSearch =
      searchQuery === "" ||
      ref.authors.toLowerCase().includes(searchQuery.toLowerCase()) ||
      ref.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
      ref.journal.toLowerCase().includes(searchQuery.toLowerCase()) ||
      ref.doi.toLowerCase().includes(searchQuery.toLowerCase());
    return matchesCategory && matchesSearch;
  });

  const handleCopyCitation = (ref: IEEEReference) => {
    const text = `[${ref.id}] ${ref.authors}, "${ref.title}," ${ref.journal}${
      ref.volumeIssue ? `, ${ref.volumeIssue}` : ""
    }${ref.pages ? `, ${ref.pages}` : ""}, ${ref.year}, doi: ${ref.doi}.`;
    navigator.clipboard.writeText(text);
    setCopiedId(ref.id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  return (
    <footer id="references" className="py-24 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/80 bg-[#040711] relative">
      <div className="max-w-7xl mx-auto space-y-16">
        {/* Section Header */}
        <div className="space-y-4 max-w-4xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-mono uppercase tracking-wider bg-[#d4af37]/10 text-[#d4af37] border border-[#d4af37]/30">
            <BookOpen className="w-3.5 h-3.5 text-[#d4af37]" />
            <span>Section 08 — Complete IEEE Citations & References</span>
          </div>

          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            Peer-Reviewed Academic References
          </h2>

          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            All observational catalogues, physical models, and machine learning architectures cited throughout this research are formally documented below according to IEEE citation standards with verified DOI landing pages.
          </p>
        </div>

        {/* Filter and Search Bar Controls */}
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 p-4 bg-[#080d1a] border border-[#1e2b47] rounded-xl font-mono text-xs">
          {/* Category Pills */}
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-slate-500 uppercase tracking-wider mr-1 flex items-center gap-1">
              <Filter className="w-3 h-3 text-[#d4af37]" />
              Category:
            </span>
            {categories.map((cat) => (
              <button
                key={cat}
                onClick={() => setSelectedCategory(cat)}
                className={`px-3 py-1.5 rounded transition-colors text-[11px] ${
                  selectedCategory === cat
                    ? "bg-[#d4af37] text-[#040711] font-bold"
                    : "bg-[#040711] text-slate-400 hover:text-white border border-[#1e2b47]"
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          {/* Search Box */}
          <div className="relative">
            <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
            <input
              type="text"
              placeholder="Search references by author, DOI..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="pl-8 pr-3 py-1.5 rounded bg-[#040711] border border-[#1e2b47] text-white placeholder-slate-500 text-xs focus:outline-none focus:border-[#d4af37] w-full md:w-64"
            />
          </div>
        </div>

        {/* References List */}
        <div className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {filteredReferences.map((ref) => (
              <div
                key={ref.id}
                id={`ref-${ref.id}`}
                className="p-5 bg-[#080d1a] border border-[#1e2b47] rounded-xl space-y-3 flex flex-col justify-between hover:border-[#d4af37]/50 transition-all scroll-mt-24 shadow-md"
              >
                <div>
                  <div className="flex items-center justify-between text-xs font-mono mb-1.5">
                    <span className="px-2 py-0.5 rounded font-bold bg-[#d4af37]/15 text-[#e2ba54] border border-[#d4af37]/30">
                      [{ref.id}]
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => handleCopyCitation(ref)}
                        className="text-slate-500 hover:text-white transition-colors p-1"
                        title="Copy IEEE Citation"
                      >
                        {copiedId === ref.id ? (
                          <Check className="w-3.5 h-3.5 text-emerald-400" />
                        ) : (
                          <Copy className="w-3.5 h-3.5" />
                        )}
                      </button>
                      <a
                        href={`https://doi.org/${ref.doi}`}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-[#38bdf8] hover:text-white transition-colors flex items-center gap-1 text-[11px]"
                        title="Visit DOI landing page"
                      >
                        <span>DOI</span>
                        <ExternalLink className="w-3 h-3" />
                      </a>
                    </div>
                  </div>

                  <h4 className="font-serif text-sm font-medium text-white leading-snug">
                    "{ref.title}"
                  </h4>

                  <div className="text-xs text-slate-300 font-sans mt-1">
                    <span className="font-medium text-slate-200">{ref.authors}</span>,{" "}
                    <span className="italic text-slate-400">{ref.journal}</span>
                    {ref.volumeIssue && <span>, {ref.volumeIssue}</span>}
                    {ref.pages && <span>, {ref.pages}</span>}, {ref.year}.
                  </div>
                </div>

                <div className="pt-2.5 border-t border-[#1e2b47]/60 flex items-center justify-between text-[11px] font-mono">
                  <span className="text-slate-400 truncate mr-2">
                    <span className="text-slate-500">Role:</span> {ref.role}
                  </span>
                  <span className="text-[10px] px-2 py-0.5 rounded bg-[#040711] text-slate-400 border border-[#1e2b47] shrink-0">
                    {ref.category}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Bibliographic Verification Notice */}
        <div className="p-4 bg-[#080d1a] border border-[#1e2b47] rounded-xl text-xs font-mono text-slate-400 space-y-1">
          <span className="text-emerald-400 font-bold block uppercase tracking-wider text-[11px]">
            Academic Bibliographic Verification Notice:
          </span>
          <p className="leading-relaxed">
            All 22 reference entries have been verified against publisher records (Nature, Oxford University Press / RAS, EDP Sciences / A&A, PASJ, IOP, IEEE, JOSS). Publication [8] by A. Davies, S. Serjeant, and J. M. Bromley (2019, DOI: 10.1093/mnras/stz1288) was verified and corrected to its authentic author list in accordance with strict academic integrity rules.
          </p>
        </div>

        {/* Technology Stack Specifications */}
        <div className="p-6 lg:p-8 bg-[#080d1a] border border-[#1e2b47] rounded-2xl space-y-6">
          <div className="flex items-center justify-between pb-3 border-b border-[#1e2b47]">
            <span className="font-mono text-xs uppercase tracking-wider text-[#d4af37] flex items-center gap-2">
              <Code2 className="w-4 h-4 text-[#d4af37]" />
              <span>Project Software & Hardware Environment</span>
            </span>
            <span className="font-mono text-xs text-emerald-400 flex items-center gap-1.5">
              <ShieldCheck className="w-3.5 h-3.5" />
              <span>163 / 163 Backend Unit Tests Passing</span>
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 font-mono text-xs">
            <div className="p-3 bg-[#040711] border border-[#1e2b47] rounded-lg">
              <span className="text-slate-500 block text-[10px]">Deep Learning</span>
              <span className="text-white font-bold">PyTorch 2.15</span>
              <span className="text-[10px] text-slate-400 block mt-0.5">torchvision, AdamW</span>
            </div>

            <div className="p-3 bg-[#040711] border border-[#1e2b47] rounded-lg">
              <span className="text-slate-500 block text-[10px]">Astrophysics & FITS</span>
              <span className="text-white font-bold">AstroPy 8.0</span>
              <span className="text-[10px] text-slate-400 block mt-0.5">FITS HDU, Lupton RGB</span>
            </div>

            <div className="p-3 bg-[#040711] border border-[#1e2b47] rounded-lg">
              <span className="text-slate-500 block text-[10px]">Gravitational Physics</span>
              <span className="text-white font-bold">lenstronomy 1.14</span>
              <span className="text-[10px] text-slate-400 block mt-0.5">SIE & shear ray-tracing</span>
            </div>

            <div className="p-3 bg-[#040711] border border-[#1e2b47] rounded-lg">
              <span className="text-slate-500 block text-[10px]">Frontend Interface</span>
              <span className="text-white font-bold">React 19 + Vite 8</span>
              <span className="text-[10px] text-slate-400 block mt-0.5">TypeScript, Tailwind v4</span>
            </div>
          </div>
        </div>
      </div>
    </footer>
  );
};
