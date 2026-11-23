import React, { useState } from "react";
import { RESEARCH_OBJECTIVES_DATA } from "../data/experimentsData";
import { CheckCircle2, Clock, Calendar, CheckSquare } from "lucide-react";

export const ResearchObjectivesSection: React.FC = () => {
  const [filter, setFilter] = useState<"All" | "Completed" | "In Progress" | "Planned">("All");

  const filteredObjectives = RESEARCH_OBJECTIVES_DATA.filter((obj) => {
    if (filter === "All") return true;
    return obj.status === filter;
  });

  const completedCount = RESEARCH_OBJECTIVES_DATA.filter((o) => o.status === "Completed").length;
  const inProgressCount = RESEARCH_OBJECTIVES_DATA.filter((o) => o.status === "In Progress").length;
  const plannedCount = RESEARCH_OBJECTIVES_DATA.filter((o) => o.status === "Planned").length;

  return (
    <section id="objectives" className="py-24 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/70 bg-[#040711] relative">
      <div className="max-w-7xl mx-auto space-y-16">
        {/* Header & Status Counter */}
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
          <div className="space-y-4 max-w-3xl">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-mono uppercase tracking-wider bg-[#38bdf8]/10 text-[#38bdf8] border border-[#38bdf8]/30">
              <CheckSquare className="w-3.5 h-3.5" />
              <span>Section 03 — Research Milestones & Execution Matrix</span>
            </div>

            <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
              Research Objectives
            </h2>

            <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
              Eight concrete scientific objectives structured to benchmark model architectures, enforce rigorous candidate-level splitting, and pioneer realistic synthetic lens injection.
            </p>
          </div>

          {/* Summary Metric Counters */}
          <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
            <div className="px-4 py-3 bg-[#080d1a] border border-emerald-500/40 rounded-lg">
              <span className="text-[10px] text-slate-500 uppercase block">Completed</span>
              <span className="text-xl font-bold text-emerald-400">{completedCount} / 8</span>
            </div>

            <div className="px-4 py-3 bg-[#080d1a] border border-amber-500/40 rounded-lg">
              <span className="text-[10px] text-slate-500 uppercase block">In Progress</span>
              <span className="text-xl font-bold text-amber-400">{inProgressCount} / 8</span>
            </div>

            <div className="px-4 py-3 bg-[#080d1a] border border-purple-500/40 rounded-lg">
              <span className="text-[10px] text-slate-500 uppercase block">Planned</span>
              <span className="text-xl font-bold text-purple-400">{plannedCount} / 8</span>
            </div>
          </div>
        </div>

        {/* Filter Pills */}
        <div className="flex items-center gap-2 border-b border-[#1e2b47] pb-4">
          <span className="text-xs font-mono text-slate-400 uppercase tracking-wider mr-2">Filter Status:</span>
          {(["All", "Completed", "In Progress", "Planned"] as const).map((status) => (
            <button
              key={status}
              onClick={() => setFilter(status)}
              className={`px-3 py-1 rounded text-xs font-mono transition-all ${
                filter === status
                  ? "bg-[#d4af37] text-[#040711] font-bold shadow-md"
                  : "bg-[#080d1a] text-slate-400 hover:text-white border border-[#1e2b47]"
              }`}
            >
              {status} {status === "All" ? `(${RESEARCH_OBJECTIVES_DATA.length})` : status === "Completed" ? `(${completedCount})` : status === "In Progress" ? `(${inProgressCount})` : `(${plannedCount})`}
            </button>
          ))}
        </div>

        {/* Objectives Numbered Layout Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {filteredObjectives.map((obj) => {
            const isCompleted = obj.status === "Completed";
            const isInProgress = obj.status === "In Progress";
            const isPlanned = obj.status === "Planned";

            return (
              <div
                key={obj.id}
                className={`p-6 rounded-xl border flex flex-col justify-between transition-all relative overflow-hidden group ${
                  isCompleted
                    ? "bg-[#080d1a] border-emerald-500/30 hover:border-emerald-500/60 shadow-emerald-950/20 shadow-lg"
                    : isInProgress
                    ? "bg-[#080d1a] border-amber-500/30 hover:border-amber-500/60 shadow-amber-950/20 shadow-lg"
                    : "bg-[#040711] border-purple-500/30 hover:border-purple-500/60"
                }`}
              >
                {/* Header Number & Status */}
                <div>
                  <div className="flex items-center justify-between pb-3 border-b border-[#1e2b47]/80">
                    <div className="flex items-center gap-3">
                      <span
                        className={`w-8 h-8 rounded-lg flex items-center justify-center font-mono text-sm font-bold border ${
                          isCompleted
                            ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/30"
                            : isInProgress
                            ? "bg-amber-500/15 text-amber-400 border-amber-500/30"
                            : "bg-purple-500/15 text-purple-400 border-purple-500/30"
                        }`}
                      >
                        0{obj.number}
                      </span>
                      <span className="text-xs font-mono text-slate-400 uppercase tracking-wider">{obj.phase}</span>
                    </div>

                    <span
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono uppercase tracking-wider border ${
                        isCompleted
                          ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/30"
                          : isInProgress
                          ? "bg-amber-500/10 text-amber-400 border-amber-500/30 animate-pulse"
                          : "bg-purple-500/10 text-purple-400 border-purple-500/30"
                      }`}
                    >
                      {isCompleted && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />}
                      {isInProgress && <Clock className="w-3.5 h-3.5 text-amber-400" />}
                      {isPlanned && <Calendar className="w-3.5 h-3.5 text-purple-400" />}
                      <span>{obj.status}</span>
                    </span>
                  </div>

                  {/* Title & Scope */}
                  <h3 className="font-serif text-xl font-medium text-white mt-4 group-hover:text-[#e2ba54] transition-colors">
                    {obj.title}
                  </h3>

                  <p className="text-xs text-slate-300 font-sans leading-relaxed mt-2.5">
                    {obj.scope}
                  </p>
                </div>

                {/* Deliverables Box */}
                <div className="mt-5 pt-3 border-t border-[#1e2b47]/60">
                  <span className="text-[10px] font-mono text-slate-500 uppercase tracking-widest block mb-1">
                    Deliverables & Milestones:
                  </span>
                  <p className="text-xs font-mono text-slate-400 leading-relaxed">
                    {obj.deliverables}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
};
