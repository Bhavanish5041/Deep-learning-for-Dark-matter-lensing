import React, { useState } from "react";
import { EXPERIMENTS } from "../data/experimentsData";
import { Cpu, RotateCcw, Box, Check, ArrowRight, ShieldCheck, ChevronRight } from "lucide-react";

export const ModelsSection: React.FC = () => {
  const [selectedModel, setSelectedModel] = useState<"compact" | "d4" | "resnet18">("compact");

  const model = EXPERIMENTS[selectedModel];

  return (
    <section id="models" className="py-20 px-4 sm:px-6 lg:px-8 border-t border-[#1e2b47]/60 bg-[#040711]">
      <div className="max-w-7xl mx-auto space-y-12">
        {/* Header */}
        <div className="space-y-3 max-w-3xl">
          <div className="inline-flex items-center gap-2 text-xs font-mono text-[#d4af37] tracking-wider uppercase">
            <span className="w-1.5 h-1.5 rounded-full bg-[#d4af37]" />
            Section 05 — Deep Learning Architectures
          </div>
          <h2 className="font-serif text-3xl sm:text-5xl font-bold text-white tracking-tight">
            Three Controlled CNN Benchmarks
          </h2>
          <p className="text-base sm:text-lg text-slate-300 font-serif font-light leading-relaxed">
            We evaluate three distinct residual paradigms: a lightweight domain-tailored CNN, the same model with celestial dihedral symmetry group augmentation, and an industry-standard deep ResNet-18 trained from scratch.
          </p>
        </div>

        {/* Model Selector Tabs */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {Object.values(EXPERIMENTS).map((exp) => {
            const isSelected = exp.id === selectedModel;
            return (
              <button
                key={exp.id}
                onClick={() => setSelectedModel(exp.id)}
                className={`p-5 rounded-lg border text-left transition-all relative overflow-hidden flex flex-col justify-between ${
                  isSelected
                    ? "bg-[#0d1424] border-[#d4af37] shadow-xl shadow-[#d4af37]/10"
                    : "bg-[#080d1a] border-[#1e2b47] hover:border-slate-500 text-slate-400"
                }`}
              >
                <div>
                  <div className="flex items-center justify-between font-mono text-xs mb-1">
                    <span className="text-[#d4af37] uppercase tracking-wider">{exp.id === "resnet18" ? "Deep Baseline" : "Lightweight"}</span>
                    <span className="text-slate-500">{exp.parameters.toLocaleString()} params</span>
                  </div>
                  <h3 className={`font-serif text-xl font-bold ${isSelected ? "text-white" : "text-slate-200"}`}>
                    {exp.name}
                  </h3>
                  <p className="text-xs text-slate-400 mt-1 line-clamp-2">{exp.subtitle}</p>
                </div>

                <div className="mt-4 pt-3 border-t border-[#1e2b47] flex items-center justify-between text-xs font-mono">
                  <span className={isSelected ? "text-[#e2ba54]" : "text-slate-500"}>
                    {exp.id === "d4" ? "D4 Transform Active" : "No Augmentation"}
                  </span>
                  <span className="text-slate-400 font-semibold">Val Loss: {exp.bestValLoss.toFixed(5)}</span>
                </div>
              </button>
            );
          })}
        </div>

        {/* Selected Model Deep Dive */}
        <div className="bg-[#080d1a] border border-[#1e2b47] rounded-lg p-6 lg:p-8 space-y-8">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            {/* Left Specs (7 cols) */}
            <div className="lg:col-span-7 space-y-4">
              <div className="flex flex-wrap items-center gap-2">
                <span className="px-2.5 py-1 rounded text-xs font-mono bg-[#d4af37]/15 text-[#e2ba54] border border-[#d4af37]/30">
                  {model.name}
                </span>
                <span className="px-2.5 py-1 rounded text-xs font-mono bg-[#141d33] text-slate-300 border border-[#1e2b47]">
                  {model.parameters.toLocaleString()} Parameters
                </span>
                <span className="px-2.5 py-1 rounded text-xs font-mono bg-[#141d33] text-[#38bdf8] border border-[#1e2b47]">
                  Checkpoint: {model.checkpointFile}
                </span>
              </div>

              <h3 className="font-serif text-2xl text-white font-medium">{model.subtitle}</h3>
              <p className="text-sm text-slate-300 leading-relaxed font-sans">{model.description}</p>

              {/* Scientific Observation Box */}
              <div className="p-4 bg-[#0d1424] border-l-2 border-[#d4af37] rounded-r text-xs space-y-1">
                <div className="font-mono text-[#d4af37] font-semibold uppercase tracking-wider">
                  Experimental Observation
                </div>
                <p className="text-slate-300 leading-relaxed">{model.keyObservation}</p>
              </div>

              {/* Parameter & Config Table */}
              <div className="pt-2">
                <h4 className="text-xs font-mono uppercase tracking-wider text-slate-400 mb-2">Technical Specification</h4>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 font-mono text-xs">
                  <div className="p-2.5 bg-[#040711] border border-[#1e2b47] rounded">
                    <span className="text-slate-500 block text-[10px]">Input Tensor</span>
                    <span className="text-white font-bold">5 × 128 × 128</span>
                  </div>
                  <div className="p-2.5 bg-[#040711] border border-[#1e2b47] rounded">
                    <span className="text-slate-500 block text-[10px]">Stem Conv</span>
                    <span className="text-white font-bold">{selectedModel === "resnet18" ? "7×7, 64ch" : "7×7, 32ch"}</span>
                  </div>
                  <div className="p-2.5 bg-[#040711] border border-[#1e2b47] rounded">
                    <span className="text-slate-500 block text-[10px]">Residual Stages</span>
                    <span className="text-white font-bold">{selectedModel === "resnet18" ? "4 (to 512ch)" : "3 (to 128ch)"}</span>
                  </div>
                  <div className="p-2.5 bg-[#040711] border border-[#1e2b47] rounded">
                    <span className="text-slate-500 block text-[10px]">Regularization</span>
                    <span className="text-white font-bold">Dropout p=0.3</span>
                  </div>
                  <div className="p-2.5 bg-[#040711] border border-[#1e2b47] rounded">
                    <span className="text-slate-500 block text-[10px]">Weights</span>
                    <span className="text-white font-bold">None (Scratch)</span>
                  </div>
                  <div className="p-2.5 bg-[#040711] border border-[#1e2b47] rounded">
                    <span className="text-slate-500 block text-[10px]">Best Checkpoint</span>
                    <span className="text-[#d4af37] font-bold">Epoch {model.bestEpoch}</span>
                  </div>
                </div>
              </div>
            </div>

            {/* Right Architecture Flow Diagram (5 cols) */}
            <div className="lg:col-span-5 bg-[#040711] border border-[#1e2b47] rounded-lg p-5 font-mono text-xs">
              <div className="flex items-center justify-between pb-3 mb-4 border-b border-[#1e2b47]">
                <span className="text-slate-300 font-semibold flex items-center gap-2">
                  <Box className="w-4 h-4 text-[#d4af37]" />
                  <span>Layer-by-Layer Flowchart</span>
                </span>
                <span className="text-[10px] text-slate-500">Forward Pass</span>
              </div>

              {/* Sequential flowchart */}
              <div className="space-y-2.5">
                {/* Input */}
                <div className="p-2.5 bg-[#080d1a] border border-[#1e2b47] rounded flex items-center justify-between">
                  <span className="text-[#38bdf8] font-bold">Input Cutout</span>
                  <span className="text-slate-400 text-[11px]">(B, 5, 128, 128)</span>
                </div>
                <div className="flex justify-center text-slate-600">↓</div>

                {/* Augmentation if D4 */}
                {selectedModel === "d4" && (
                  <>
                    <div className="p-2.5 bg-[#d4af37]/15 border border-[#d4af37]/40 rounded flex items-center justify-between text-[#e2ba54]">
                      <span className="font-bold flex items-center gap-1.5">
                        <RotateCcw className="w-3.5 h-3.5" />
                        D4 Dihedral Transform
                      </span>
                      <span className="text-[11px]">8 isotropic views</span>
                    </div>
                    <div className="flex justify-center text-slate-600">↓</div>
                  </>
                )}

                {/* Conv Stem */}
                <div className="p-2.5 bg-[#080d1a] border border-[#1e2b47] rounded flex items-center justify-between">
                  <span className="text-white font-bold">Conv Stem (7×7, stride 2)</span>
                  <span className="text-slate-400 text-[11px]">{selectedModel === "resnet18" ? "(B, 64, 32, 32)" : "(B, 32, 32, 32)"}</span>
                </div>
                <div className="flex justify-center text-slate-600">↓</div>

                {/* Residual Blocks */}
                {selectedModel === "resnet18" ? (
                  <div className="space-y-1.5">
                    <div className="p-2 bg-[#0d1424] border border-[#1e2b47] rounded flex items-center justify-between text-slate-300">
                      <span>layer1 (2 blocks, 64ch)</span>
                      <span className="text-[11px] text-slate-500">(B, 64, 32, 32)</span>
                    </div>
                    <div className="p-2 bg-[#0d1424] border border-[#1e2b47] rounded flex items-center justify-between text-slate-300">
                      <span>layer2 (2 blocks, 128ch, stride 2)</span>
                      <span className="text-[11px] text-slate-500">(B, 128, 16, 16)</span>
                    </div>
                    <div className="p-2 bg-[#0d1424] border border-[#1e2b47] rounded flex items-center justify-between text-slate-300">
                      <span>layer3 (2 blocks, 256ch, stride 2)</span>
                      <span className="text-[11px] text-slate-500">(B, 256, 8, 8)</span>
                    </div>
                    <div className="p-2 bg-[#0d1424] border border-[#1e2b47] rounded flex items-center justify-between text-slate-300">
                      <span>layer4 (2 blocks, 512ch, stride 2)</span>
                      <span className="text-[11px] text-slate-500">(B, 512, 4, 4)</span>
                    </div>
                  </div>
                ) : (
                  <div className="space-y-1.5">
                    <div className="p-2 bg-[#0d1424] border border-[#1e2b47] rounded flex items-center justify-between text-slate-300">
                      <span>stage1 (2 BasicBlocks, 32ch)</span>
                      <span className="text-[11px] text-slate-500">(B, 32, 32, 32)</span>
                    </div>
                    <div className="p-2 bg-[#0d1424] border border-[#1e2b47] rounded flex items-center justify-between text-slate-300">
                      <span>stage2 (2 BasicBlocks, 64ch, stride 2)</span>
                      <span className="text-[11px] text-slate-500">(B, 64, 16, 16)</span>
                    </div>
                    <div className="p-2 bg-[#0d1424] border border-[#1e2b47] rounded flex items-center justify-between text-slate-300">
                      <span>stage3 (2 BasicBlocks, 128ch, stride 2)</span>
                      <span className="text-[11px] text-slate-500">(B, 128, 8, 8)</span>
                    </div>
                  </div>
                )}
                <div className="flex justify-center text-slate-600">↓</div>

                {/* Head */}
                <div className="p-2.5 bg-[#080d1a] border border-[#1e2b47] rounded flex items-center justify-between">
                  <span className="text-emerald-400 font-bold">AdaptiveAvgPool + Linear</span>
                  <span className="text-slate-400 text-[11px]">Logit (B, 1)</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
