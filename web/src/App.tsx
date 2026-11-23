import React, { useState } from "react";
import { Navbar } from "./components/Navbar";
import { HeroSection } from "./components/HeroSection";
import { IntroductionSection } from "./components/IntroductionSection";
import { ProblemStatementSection } from "./components/ProblemStatementSection";
import { ResearchObjectivesSection } from "./components/ResearchObjectivesSection";
import { LiteratureReviewSection } from "./components/LiteratureReviewSection";
import { ResearchGapSection } from "./components/ResearchGapSection";
import { SystemBlockDiagram } from "./components/SystemBlockDiagram";
import { ProposedMethodologySection } from "./components/ProposedMethodologySection";
import { ProblemSection } from "./components/ProblemSection";
import { DatasetSection } from "./components/DatasetSection";
import { ProcessingSection } from "./components/ProcessingSection";
import { MethodologySection } from "./components/MethodologySection";
import { ModelsSection } from "./components/ModelsSection";
import { ResultsSection } from "./components/ResultsSection";
import { SyntheticSection } from "./components/SyntheticSection";
import { RoadmapSection } from "./components/RoadmapSection";
import { ReferencesSection } from "./components/ReferencesSection";
import { ImageLightbox } from "./components/ImageLightbox";

export function App() {
  const [lightbox, setLightbox] = useState<{
    isOpen: boolean;
    imageSrc: string;
    title: string;
    caption?: string;
  }>({
    isOpen: false,
    imageSrc: "",
    title: "",
    caption: "",
  });

  const openLightbox = (imageSrc: string, title: string, caption?: string) => {
    setLightbox({
      isOpen: true,
      imageSrc,
      title,
      caption,
    });
  };

  const closeLightbox = () => {
    setLightbox((prev) => ({ ...prev, isOpen: false }));
  };

  return (
    <div className="min-h-screen bg-[#040711] text-[#cbd5e1] flex flex-col selection:bg-[#d4af37]/30 selection:text-white">
      {/* Navigation Masthead */}
      <Navbar />

      {/* Main Research Content Sections */}
      <main className="flex-1">
        {/* Section 00: Hero Masthead */}
        <HeroSection onOpenLightbox={openLightbox} />

        {/* Section 01: Academic Introduction */}
        <IntroductionSection />

        {/* Section 02: Problem Statement & Observational Challenges */}
        <ProblemStatementSection />

        {/* Section 03: Research Objectives (RO1 - RO8) */}
        <ResearchObjectivesSection />

        {/* Section 04: Literature Review (15 Verified Publications & Critical Discussion) */}
        <LiteratureReviewSection />

        {/* Section 05: Research Gap and Motivation */}
        <ResearchGapSection />

        {/* Section 06: Polished Original System Block Diagram */}
        <SystemBlockDiagram />

        {/* Section 07: Proposed Academic Methodology (A through F) */}
        <ProposedMethodologySection />

        {/* Section 08: Physical Principles & Interactive Ray-Tracing Schematic */}
        <ProblemSection />

        {/* Section 09: Observational Dataset & Cutout Panels */}
        <DatasetSection onOpenLightbox={openLightbox} />

        {/* Section 10: Data Processing Pipeline (FITS -> Asinh -> 5-band Tensor) */}
        <ProcessingSection />

        {/* Section 11: Candidate-Level Splitting & Leakage Prevention Protocol */}
        <MethodologySection />

        {/* Section 12: Model Experiments (CompactResNet, D4, ResNet-18) */}
        <ModelsSection />

        {/* Section 13: Empirical Results & Analysis (Metrics Table, Curves, Critical Qualification) */}
        <ResultsSection onOpenLightbox={openLightbox} />

        {/* Section 14: Synthetic Gravitational Lens Injection (Phase 1 Physics & Phase 2 Pipeline) */}
        <SyntheticSection />

        {/* Section 15: Research Roadmap & Next Milestones */}
        <RoadmapSection />
      </main>

      {/* Section 16: Complete IEEE Academic References & Colophon */}
      <ReferencesSection />

      {/* Global Image Lightbox Modal for Figures */}
      <ImageLightbox
        isOpen={lightbox.isOpen}
        onClose={closeLightbox}
        imageSrc={lightbox.imageSrc}
        title={lightbox.title}
        caption={lightbox.caption}
      />
    </div>
  );
}

export default App;
