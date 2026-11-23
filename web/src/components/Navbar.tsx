import React, { useState, useEffect } from "react";
import { Telescope, Menu, X, ShieldCheck, ChevronDown } from "lucide-react";

export const Navbar: React.FC = () => {
  const [scrolled, setScrolled] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [academicDropdownOpen, setAcademicDropdownOpen] = useState(false);

  useEffect(() => {
    const handleScroll = () => {
      setScrolled(window.scrollY > 40);
    };
    window.addEventListener("scroll", handleScroll);
    return () => window.removeEventListener("scroll", handleScroll);
  }, []);

  const primaryLinks = [
    { label: "Introduction", href: "#introduction" },
    { label: "Problem", href: "#problem-statement" },
    { label: "Objectives", href: "#objectives" },
    { label: "Literature", href: "#literature-review" },
    { label: "Research Gap", href: "#research-gap" },
    { label: "Block Diagram", href: "#system-diagram" },
    { label: "Methodology", href: "#proposed-methodology" },
  ];

  const moreLinks = [
    { label: "Astro Physics", href: "#problem" },
    { label: "HSC Dataset", href: "#dataset" },
    { label: "FITS Pipeline", href: "#pipeline" },
    { label: "Splitting Protocol", href: "#methodology" },
    { label: "Models (Compact/ResNet)", href: "#models" },
    { label: "Synthetic Injection", href: "#synthetic" },
    { label: "Roadmap", href: "#roadmap" },
    { label: "IEEE References", href: "#references" },
  ];

  return (
    <header
      className={`fixed top-0 left-0 right-0 z-40 transition-all duration-300 ${
        scrolled
          ? "bg-[#040711]/95 backdrop-blur-md border-b border-[#1e2b47] py-2.5 shadow-xl"
          : "bg-transparent border-b border-transparent py-4"
      }`}
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between">
          {/* Masthead brand */}
          <a href="#" className="flex items-center gap-3 group">
            <div className="w-8 h-8 rounded border border-[#d4af37]/40 bg-[#0d1424] flex items-center justify-center text-[#d4af37] group-hover:border-[#d4af37] transition-colors">
              <Telescope className="w-4 h-4" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-serif text-base sm:text-lg font-bold tracking-tight text-white group-hover:text-[#e2ba54] transition-colors">
                  Finding the Invisible
                </span>
                <span className="hidden sm:inline-block px-1.5 py-0.5 rounded text-[10px] font-mono uppercase tracking-wider bg-[#d4af37]/10 text-[#d4af37] border border-[#d4af37]/30">
                  HSC-SSP PDR3
                </span>
              </div>
              <p className="text-[10px] font-mono text-slate-400 tracking-wider uppercase hidden sm:block">
                Subaru Optical Survey Strong Lens Finding Project
              </p>
            </div>
          </a>

          {/* Desktop Nav */}
          <nav className="hidden lg:flex items-center gap-4 text-xs font-mono text-slate-300">
            {primaryLinks.map((link) => (
              <a
                key={link.href}
                href={link.href}
                className="hover:text-[#38bdf8] transition-colors py-1"
              >
                {link.label}
              </a>
            ))}

            {/* Academic Sections Dropdown */}
            <div className="relative">
              <button
                onClick={() => setAcademicDropdownOpen(!academicDropdownOpen)}
                onMouseEnter={() => setAcademicDropdownOpen(true)}
                className="flex items-center gap-1 hover:text-[#d4af37] transition-colors py-1 cursor-pointer"
              >
                <span>More</span>
                <ChevronDown className="w-3.5 h-3.5" />
              </button>

              {academicDropdownOpen && (
                <div
                  onMouseLeave={() => setAcademicDropdownOpen(false)}
                  className="absolute right-0 mt-2 w-48 bg-[#080d1a] border border-[#1e2b47] rounded-lg shadow-2xl py-2 z-50 text-xs"
                >
                  {moreLinks.map((link) => (
                    <a
                      key={link.href}
                      href={link.href}
                      onClick={() => setAcademicDropdownOpen(false)}
                      className="block px-4 py-1.5 hover:bg-[#0d1424] hover:text-[#38bdf8] text-slate-300 transition-colors"
                    >
                      {link.label}
                    </a>
                  ))}
                </div>
              )}
            </div>

            <a
              href="#results"
              className="px-3 py-1.5 rounded bg-[#d4af37]/15 text-[#e2ba54] border border-[#d4af37]/40 hover:bg-[#d4af37]/25 transition-all flex items-center gap-1.5 ml-2"
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              <span>Results</span>
            </a>
          </nav>

          {/* Mobile menu toggle */}
          <div className="lg:hidden flex items-center">
            <button
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              className="p-2 rounded text-slate-400 hover:text-white hover:bg-[#141d33] transition-colors"
            >
              {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </div>

        {/* Mobile menu dropdown */}
        {mobileMenuOpen && (
          <div className="lg:hidden mt-3 pt-3 pb-4 border-t border-[#1e2b47] bg-[#080d1a] px-3 rounded-lg shadow-xl animate-in slide-in-from-top-2 max-h-[80vh] overflow-y-auto">
            <div className="text-[10px] font-mono uppercase text-[#d4af37] px-2 py-1 font-bold">
              Academic Sections
            </div>
            <div className="flex flex-col gap-1 text-xs font-mono text-slate-300">
              {primaryLinks.map((link) => (
                <a
                  key={link.href}
                  href={link.href}
                  onClick={() => setMobileMenuOpen(false)}
                  className="px-2 py-1.5 rounded hover:bg-[#141d33] hover:text-[#38bdf8] transition-colors"
                >
                  {link.label}
                </a>
              ))}
            </div>

            <div className="text-[10px] font-mono uppercase text-[#d4af37] px-2 pt-3 pb-1 font-bold border-t border-[#1e2b47] mt-2">
              Observational & Model Pipeline
            </div>
            <div className="flex flex-col gap-1 text-xs font-mono text-slate-300">
              {moreLinks.map((link) => (
                <a
                  key={link.href}
                  href={link.href}
                  onClick={() => setMobileMenuOpen(false)}
                  className="px-2 py-1.5 rounded hover:bg-[#141d33] hover:text-[#38bdf8] transition-colors"
                >
                  {link.label}
                </a>
              ))}
            </div>
          </div>
        )}
      </div>
    </header>
  );
};
