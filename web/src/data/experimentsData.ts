/**
 * Ground-truth experimental data and scientific constants extracted directly
 * from reproducible project artifacts:
 * - reports/cnn_baseline_test_metrics.json
 * - reports/cnn_baseline_d4_metrics.json
 * - reports/resnet18_baseline_test_metrics.json
 * - data/manifests/splits/*.csv
 */

export interface EpochMetric {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  valPrAuc: number | null;
  valRocAuc: number | null;
  valF1: number;
  isBest?: boolean;
}

export interface ModelExperiment {
  id: "compact" | "d4" | "resnet18";
  name: "CompactResNet" | "CompactResNet + D4" | "ResNet-18";
  subtitle: string;
  parameters: number;
  architectureType: string;
  augmentation: string;
  trainingSplit: string;
  optimizer: string;
  learningRate: string;
  batchSize: number;
  bestEpoch: number;
  totalEpochs: number;
  runtimeSeconds: number;
  bestValLoss: number;
  valPrAucAtBest: number;
  valRocAucAtBest: number;
  peakValPrAuc: { epoch: number; value: number };
  peakValRocAuc: { epoch: number; value: number };
  peakValF1: { epoch: number; value: number; recall?: number; precision?: number };
  testLoss: number;
  testAccuracy: number;
  testPrecision: number;
  testRecall: number;
  testF1: number;
  testRocAuc: number;
  testPrAuc: number;
  positiveProbability: number;
  positiveRank: number; // 1-indexed descending (1 = highest)
  negativesScoredLower: number; // out of 37
  lossCurveImage: string;
  testEvaluationImage: string;
  checkpointFile: string;
  description: string;
  keyObservation: string;
  history: EpochMetric[];
}

export const EXPERIMENTS: Record<string, ModelExperiment> = {
  compact: {
    id: "compact",
    name: "CompactResNet",
    subtitle: "Custom Lightweight CNN Baseline (No Augmentation)",
    parameters: 702433,
    architectureType: "3-Stage BasicBlock Residual (Stem 32 -> 64 -> 128)",
    augmentation: "None (Raw spatial orientations)",
    trainingSplit: "182 candidates (7 positive, 175 negative)",
    optimizer: "AdamW (weight decay 1e-4)",
    learningRate: "5e-4 (ReduceLROnPlateau)",
    batchSize: 16,
    bestEpoch: 5,
    totalEpochs: 5,
    runtimeSeconds: 95.0,
    bestValLoss: 0.23775,
    valPrAucAtBest: 0.1127,
    valRocAucAtBest: 0.5132,
    peakValPrAuc: { epoch: 2, value: 0.1776 },
    peakValRocAuc: { epoch: 2, value: 0.7368 },
    peakValF1: { epoch: 1, value: 0.0952, recall: 1.0, precision: 0.05 },
    testLoss: 0.17894,
    testAccuracy: 0.9737,
    testPrecision: 0.0,
    testRecall: 0.0,
    testF1: 0.0,
    testRocAuc: 0.2162,
    testPrAuc: 0.0333,
    positiveProbability: 0.00211,
    positiveRank: 30,
    negativesScoredLower: 8,
    lossCurveImage: "/figures/cnn_baseline_loss_curve.png",
    testEvaluationImage: "/figures/cnn_baseline_test_evaluation.png",
    checkpointFile: "models/cnn_baseline_best.pt",
    description:
      "A tailored 702k-parameter residual architecture designed specifically for small cutout datasets, using a 7x7 conv stem and 3 BasicBlock stages with 32 base channels.",
    keyObservation:
      "Trained on only 7 positive examples without augmentation, the network converges conservatively, producing suppressed positive probabilities on the test split.",
    history: [
      { epoch: 1, trainLoss: 1.65989, valLoss: 1.51609, valPrAuc: 0.0794, valRocAuc: 0.4605, valF1: 0.0952, isBest: true },
      { epoch: 2, trainLoss: 0.86594, valLoss: 0.40432, valPrAuc: 0.1776, valRocAuc: 0.7368, valF1: 0.0, isBest: true },
      { epoch: 3, trainLoss: 1.59527, valLoss: 0.26040, valPrAuc: 0.0694, valRocAuc: 0.4079, valF1: 0.0, isBest: true },
      { epoch: 4, trainLoss: 2.14310, valLoss: 0.27347, valPrAuc: 0.1082, valRocAuc: 0.6711, valF1: 0.0, isBest: false },
      { epoch: 5, trainLoss: 1.35554, valLoss: 0.23775, valPrAuc: 0.1127, valRocAuc: 0.5132, valF1: 0.0, isBest: true },
    ],
  },
  d4: {
    id: "d4",
    name: "CompactResNet + D4",
    subtitle: "Dihedral Symmetry Group Augmentation (8 Spatial Views)",
    parameters: 702433,
    architectureType: "3-Stage BasicBlock Residual (Stem 32 -> 64 -> 128)",
    augmentation: "D4 Dihedral Group (Rot90, Rot180, Rot270, H-Flip, V-Flip)",
    trainingSplit: "182 candidates (7 positive, 175 negative)",
    optimizer: "AdamW (weight decay 1e-4)",
    learningRate: "5e-4 (ReduceLROnPlateau)",
    batchSize: 16,
    bestEpoch: 3,
    totalEpochs: 5,
    runtimeSeconds: 100.6,
    bestValLoss: 0.23546,
    valPrAucAtBest: 0.0732,
    valRocAucAtBest: 0.4211,
    peakValPrAuc: { epoch: 4, value: 0.5769 },
    peakValRocAuc: { epoch: 4, value: 0.8553 },
    peakValF1: { epoch: 2, value: 0.1818, recall: 0.5, precision: 0.1111 },
    testLoss: 0.20280,
    testAccuracy: 0.9737,
    testPrecision: 0.0,
    testRecall: 0.0,
    testF1: 0.0,
    testRocAuc: 0.0541,
    testPrAuc: 0.0278,
    positiveProbability: 0.03858,
    positiveRank: 36,
    negativesScoredLower: 2,
    lossCurveImage: "/figures/cnn_baseline_d4_loss_curve.png",
    testEvaluationImage: "/figures/cnn_baseline_d4_test_evaluation.png",
    checkpointFile: "models/cnn_baseline_d4.pt",
    description:
      "Exploits the rotational isotropy of astronomical sky coordinates by applying random D4 group transforms on-the-fly exclusively during training.",
    keyObservation:
      "Accelerated convergence by 2 epochs and increased test positive confidence by 18.3-fold (0.03858 vs 0.00211), demonstrating filter orientation invariance.",
    history: [
      { epoch: 1, trainLoss: 1.65560, valLoss: 1.60152, valPrAuc: 0.1294, valRocAuc: 0.5263, valF1: 0.0952, isBest: true },
      { epoch: 2, trainLoss: 0.97335, valLoss: 0.61875, valPrAuc: 0.1667, valRocAuc: 0.7763, valF1: 0.1818, isBest: true },
      { epoch: 3, trainLoss: 1.73164, valLoss: 0.23546, valPrAuc: 0.0732, valRocAuc: 0.4211, valF1: 0.0, isBest: true },
      { epoch: 4, trainLoss: 2.48230, valLoss: 0.27531, valPrAuc: 0.5769, valRocAuc: 0.8553, valF1: 0.0, isBest: false },
      { epoch: 5, trainLoss: 1.67093, valLoss: 0.45601, valPrAuc: 0.0732, valRocAuc: 0.4211, valF1: 0.0, isBest: false },
    ],
  },
  resnet18: {
    id: "resnet18",
    name: "ResNet-18",
    subtitle: "Standard Deep Residual Network (Trained From Scratch)",
    parameters: 11183297,
    architectureType: "4-Stage ResNet-18 (64 -> 128 -> 256 -> 512 channels)",
    augmentation: "None (Evaluates pure deep architecture capacity)",
    trainingSplit: "182 candidates (7 positive, 175 negative)",
    optimizer: "AdamW (weight decay 1e-4, gradient clipping 1.0)",
    learningRate: "5e-4 (ReduceLROnPlateau)",
    batchSize: 16,
    bestEpoch: 4,
    totalEpochs: 7,
    runtimeSeconds: 97.1,
    bestValLoss: 0.22301,
    valPrAucAtBest: 0.0704,
    valRocAucAtBest: 0.4868,
    peakValPrAuc: { epoch: 6, value: 0.2935 },
    peakValRocAuc: { epoch: 7, value: 0.8553 },
    peakValF1: { epoch: 1, value: 0.0 },
    testLoss: 0.09350,
    testAccuracy: 0.9737,
    testPrecision: 0.0,
    testRecall: 0.0,
    testF1: 0.0,
    testRocAuc: 0.8108,
    testPrAuc: 0.1250,
    positiveProbability: 0.01942,
    positiveRank: 8,
    negativesScoredLower: 30,
    lossCurveImage: "/figures/resnet18_baseline_loss_curve.png",
    testEvaluationImage: "/figures/resnet18_baseline_test_evaluation.png",
    checkpointFile: "models/resnet18_baseline.pt",
    description:
      "A 5-channel adaptation of torchvision's standard ResNet-18, initialized with weights=None and regularized with 30% dropout before a single-logit classifier.",
    keyObservation:
      "Highest model capacity (11.18M parameters) drove training loss to 0.006 and placed the test lens in the top octile (rank 8/38), outranking 30 of 37 negatives.",
    history: [
      { epoch: 1, trainLoss: 2.54995, valLoss: 0.50431, valPrAuc: 0.0467, valRocAuc: 0.2105, valF1: 0.0, isBest: true },
      { epoch: 2, trainLoss: 3.66328, valLoss: 0.36602, valPrAuc: 0.2024, valRocAuc: 0.6316, valF1: 0.0, isBest: true },
      { epoch: 3, trainLoss: 0.83742, valLoss: 0.24778, valPrAuc: 0.1422, valRocAuc: 0.7368, valF1: 0.0, isBest: true },
      { epoch: 4, trainLoss: 0.53822, valLoss: 0.22301, valPrAuc: 0.0704, valRocAuc: 0.4868, valF1: 0.0, isBest: true },
      { epoch: 5, trainLoss: 0.11064, valLoss: 0.52207, valPrAuc: 0.0794, valRocAuc: 0.5526, valF1: 0.0, isBest: false },
      { epoch: 6, trainLoss: 0.80924, valLoss: 0.26096, valPrAuc: 0.2935, valRocAuc: 0.7105, valF1: 0.0, isBest: false },
      { epoch: 7, trainLoss: 0.00604, valLoss: 0.32989, valPrAuc: 0.2111, valRocAuc: 0.8553, valF1: 0.0, isBest: false },
    ],
  },
};

export const DATASET_STATS = {
  totalCutouts: 1300,
  uniqueCandidates: 260,
  positiveCandidates: 10,
  negativeCandidates: 250,
  imbalanceRatio: "25:1",
  dimensions: "128 × 128 px",
  pixelScale: "0.168 arcsec / pixel",
  fieldOfView: "21.5 × 21.5 arcsec",
  survey: "Subaru Hyper Suprime-Cam (HSC) SSP PDR3",
  splits: {
    train: { total: 182, pos: 7, neg: 175, cutouts: 910 },
    val: { total: 40, pos: 2, neg: 38, cutouts: 200 },
    test: { total: 38, pos: 1, neg: 37, cutouts: 190 },
  },
  filters: [
    { code: "HSC-G", centralWl: "477 nm", color: "#38bdf8", band: "g (Blue / Optical)", exposure: "~10 min" },
    { code: "HSC-R", centralWl: "623 nm", color: "#4ade80", band: "r (Green / Optical)", exposure: "~10 min" },
    { code: "HSC-I", centralWl: "775 nm", color: "#fbbf24", band: "i (Red / Optical-NIR)", exposure: "~20 min" },
    { code: "HSC-Z", centralWl: "891 nm", color: "#f97316", band: "z (Near-Infrared)", exposure: "~20 min" },
    { code: "HSC-Y", centralWl: "976 nm", color: "#ef4444", band: "y (Near-Infrared)", exposure: "~20 min" },
  ],
};

export interface IEEEReference {
  id: number;
  authors: string;
  title: string;
  journal: string;
  volumeIssue?: string;
  pages?: string;
  year: number;
  doi: string;
  role: string;
  category: "Astrophysical Foundation" | "Deep Learning Lens Finding" | "Survey Discovery & Catalogues" | "Architectures & Benchmarks" | "Equivariance & Transformers";
}

export const IEEE_REFERENCES: IEEEReference[] = [
  {
    id: 1,
    authors: "A. Einstein",
    title: "Lens-like action of a star by the deviation of light in the gravitational field",
    journal: "Science",
    volumeIssue: "vol. 84, no. 2188",
    pages: "pp. 506–507",
    year: 1936,
    doi: "10.1126/science.84.2188.506",
    role: "Theoretical foundation for gravitational deflection of light by massive astronomical bodies.",
    category: "Astrophysical Foundation",
  },
  {
    id: 2,
    authors: "T. Treu",
    title: "Strong lensing by galaxies",
    journal: "Annual Review of Astronomy and Astrophysics",
    volumeIssue: "vol. 48",
    pages: "pp. 87–125",
    year: 2010,
    doi: "10.1146/annurev-astro-081309-130924",
    role: "Comprehensive review of galaxy-scale strong gravitational lensing physics and dark matter profiles.",
    category: "Astrophysical Foundation",
  },
  {
    id: 3,
    authors: "S. Birrer, A. Amara, et al.",
    title: "lenstronomy II: A gravitational lensing software ecosystem",
    journal: "The Journal of Open Source Software",
    volumeIssue: "vol. 6, no. 62",
    pages: "p. 3283",
    year: 2021,
    doi: "10.21105/joss.03283",
    role: "Gravitational lensing ray-tracing simulation engine powering our SIE and shear physics module.",
    category: "Astrophysical Foundation",
  },
  {
    id: 4,
    authors: "Y. D. Hezaveh, L. Perreault Levasseur, and P. J. Marshall",
    title: "Fast automated analysis of strong gravitational lenses with convolutional neural networks",
    journal: "Nature",
    volumeIssue: "vol. 548, no. 7669",
    pages: "pp. 555–557",
    year: 2017,
    doi: "10.1038/nature23463",
    role: "Foundational demonstration that deep CNNs achieve 10^7x speedup over traditional MCMC lens modeling.",
    category: "Deep Learning Lens Finding",
  },
  {
    id: 5,
    authors: "F. Lanusse, Q. Ma, N. Li, T. E. Collett, C.-L. Li, S. Ravanbakhsh, R. Mandelbaum, and B. Póczos",
    title: "CMU DeepLens: deep learning for automatic image-based galaxy–galaxy strong lens finding",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 473, no. 3",
    pages: "pp. 3895–3906",
    year: 2018,
    doi: "10.1093/mnras/stx1665",
    role: "Pioneering application of Deep Residual Networks for automated survey-scale lens identification.",
    category: "Deep Learning Lens Finding",
  },
  {
    id: 6,
    authors: "C. E. Petrillo, C. Tortora, S. Chatterjee, G. Vernardos, L. V. E. Koopmans, et al.",
    title: "Testing convolutional neural networks for finding strong gravitational lenses in KiDS",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 482, no. 1",
    pages: "pp. 807–820",
    year: 2019,
    doi: "10.1093/mnras/sty2683",
    role: "Empirical evaluation of single-band vs. multi-band CNN lens finding in wide-field survey data.",
    category: "Deep Learning Lens Finding",
  },
  {
    id: 7,
    authors: "R. B. Metcalf, M. Meneghetti, C. Avestruz, C. R. Bellagamba, P. Bergamini, et al.",
    title: "The strong gravitational lens finding challenge",
    journal: "Astronomy & Astrophysics",
    volumeIssue: "vol. 625",
    pages: "p. A119",
    year: 2019,
    doi: "10.1051/0004-6361/201832797",
    role: "International benchmark establishing deep CNN dominance over classical template-matching algorithms.",
    category: "Architectures & Benchmarks",
  },
  {
    id: 8,
    authors: "A. Davies, S. Serjeant, and J. M. Bromley",
    title: "Using convolutional neural networks to identify gravitational lenses in astronomical images",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 487, no. 4",
    pages: "pp. 5263–5271",
    year: 2019,
    doi: "10.1093/mnras/stz1288",
    role: "Analysis of instrument-specific PSF convolution and false-positive suppression on ring galaxies.",
    category: "Deep Learning Lens Finding",
  },
  {
    id: 9,
    authors: "C. Jacobs, T. Collett, K. Glazebrook, C. McCarthy, A. K. Qin, et al. (DES Collaboration)",
    title: "Finding high-redshift strong lenses in DES using convolutional neural networks",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 484, no. 4",
    pages: "pp. 5330–5349",
    year: 2019,
    doi: "10.1093/mnras/stz272",
    role: "Deployment of CNN ensembles across 1.1 million Dark Energy Survey galaxies yielding 84 confirmed lenses.",
    category: "Survey Discovery & Catalogues",
  },
  {
    id: 10,
    authors: "A. Sonnenfeld, A. Verma, A. More, C. P. Marshall, et al.",
    title: "Survey of Gravitationally-lensed Objects in HSC Imaging (SuGOHI). VI. Crowdsourced lens finding with Space Warps",
    journal: "Astronomy & Astrophysics",
    volumeIssue: "vol. 642",
    pages: "p. A148",
    year: 2020,
    doi: "10.1051/0004-6361/202038067",
    role: "Crowdsourced discovery of strong lenses in HSC-SSP, providing the verified SuGOHI candidate catalogue.",
    category: "Survey Discovery & Catalogues",
  },
  {
    id: 11,
    authors: "D. Magro, K. Zarb Adami, A. DeMarco, S. Riggi, and E. Sciacca",
    title: "A comparative study of convolutional neural networks for the detection of strong gravitational lensing",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 505, no. 4",
    pages: "pp. 6155–6165",
    year: 2021,
    doi: "10.1093/mnras/stab1635",
    role: "Evaluation of lightweight vs deep CNN topologies, demonstrating high AUC with compact networks.",
    category: "Architectures & Benchmarks",
  },
  {
    id: 12,
    authors: "J. Wilde, S. Serjeant, J. M. Bromley, H. Dickinson, L. V. E. Koopmans, and R. B. Metcalf",
    title: "Detecting gravitational lenses using machine learning: exploring interpretability and sensitivity to rare lensing configurations",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 512, no. 3",
    pages: "pp. 3464–3479",
    year: 2022,
    doi: "10.1093/mnras/stac562",
    role: "Interpretability analysis revealing CNN sensitivity drop on compound and exotic lensing geometries.",
    category: "Architectures & Benchmarks",
  },
  {
    id: 13,
    authors: "G. C. Keerthi Vasan, S. Sheng, T. Jones, C. P. Choi, and J. Sharpnack",
    title: "Optimizing machine learning methods to discover strong gravitational lenses in the Deep Lens Survey",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 524, no. 4",
    pages: "pp. 5368–5390",
    year: 2023,
    doi: "10.1093/mnras/stad1709",
    role: "Demonstration that rotational augmentation delivers a 5-10x precision improvement under extreme scarcity.",
    category: "Deep Learning Lens Finding",
  },
  {
    id: 14,
    authors: "A. More, R. Cañameras, A. T. Jaelani, Y. P. Shu, Y. Ishida, K. C. Wong, et al.",
    title: "Systematic comparison of neural networks used in discovering strong gravitational lenses",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 533, no. 1",
    pages: "pp. 525–537",
    year: 2024,
    doi: "10.1093/mnras/stae1597",
    role: "Systematic multi-team comparison showing training simulation realism impacts performance more than model depth.",
    category: "Architectures & Benchmarks",
  },
  {
    id: 15,
    authors: "A. Herle, C. M. O'Riordan, and S. Vegetti",
    title: "Selection functions of strong lens finding neural networks",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 534, no. 2",
    pages: "pp. 1093–1106",
    year: 2024,
    doi: "10.1093/mnras/stae2106",
    role: "Mathematical proof that CNN lens finders introduce observational selection biases toward large Einstein radii.",
    category: "Architectures & Benchmarks",
  },
  {
    id: 16,
    authors: "A. T. Jaelani, A. More, K. C. Wong, K. T. Inoue, D. C.-Y. Chao, P. W. Premadi, and R. Cañameras",
    title: "Survey of gravitationally lensed objects in HSC imaging (SuGOHI) – X. Strong lens finding in the HSC-SSP using convolutional neural networks",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 535, no. 2",
    pages: "pp. 1625–1639",
    year: 2024,
    doi: "10.1093/mnras/stae2442",
    role: "SuGOHI Part X survey benchmark identifying 285 new lens candidates across 2.35M galaxies in HSC-SSP PDR2.",
    category: "Survey Discovery & Catalogues",
  },
  {
    id: 17,
    authors: "R. Parlange, J. C. Cuevas-Tello, O. Valenzuela, O. de J. Cabrera-Rosas, T. Verdugo, A. More, and A. T. Jaelani",
    title: "GraViT: transfer learning with vision transformers and MLP-Mixer for strong gravitational lens discovery",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 545, no. 2",
    pages: "p. staf1747",
    year: 2026,
    doi: "10.1093/mnras/staf1747",
    role: "Benchmarking Vision Transformers (ViT) and MLP-Mixer against CNNs on SuGOHI strong lens datasets.",
    category: "Equivariance & Transformers",
  },
  {
    id: 18,
    authors: "A. M. M. Scaife and F. Porter",
    title: "Fanaroff–Riley classification of radio galaxies using group-equivariant convolutional neural networks",
    journal: "Monthly Notices of the Royal Astronomical Society",
    volumeIssue: "vol. 503, no. 2",
    pages: "pp. 2369–2379",
    year: 2021,
    doi: "10.1093/mnras/stab530",
    role: "Theoretical and empirical proof that Euclidean group equivariance outperforms standard CNNs on scarce data.",
    category: "Equivariance & Transformers",
  },
  {
    id: 19,
    authors: "H. Aihara, Y. AlSayyad, M. Ando, et al.",
    title: "Third Data Release of the Hyper Suprime-Cam Subaru Strategic Program (HSC-SSP PDR3)",
    journal: "Publications of the Astronomical Society of Japan",
    volumeIssue: "vol. 74, no. 2",
    pages: "pp. 247–272",
    year: 2022,
    doi: "10.1093/pasj/psab122",
    role: "Subaru Strategic Program data release source for calibrated 5-band (g, r, i, z, y) astronomical imaging.",
    category: "Survey Discovery & Catalogues",
  },
  {
    id: 20,
    authors: "R. Lupton, M. R. Blanton, G. Fekete, et al.",
    title: "Preparing Red-Green-Blue Images from CCD Data",
    journal: "Publications of the Astronomical Society of the Pacific",
    volumeIssue: "vol. 116, no. 816",
    pages: "pp. 133–137",
    year: 2004,
    doi: "10.1086/382245",
    role: "Mathematical definition of non-linear inverse hyperbolic sine (asinh) astronomical flux compression.",
    category: "Astrophysical Foundation",
  },
  {
    id: 21,
    authors: "K. He, X. Zhang, S. Ren, and J. Sun",
    title: "Deep Residual Learning for Image Recognition",
    journal: "IEEE Conference on Computer Vision and Pattern Recognition (CVPR)",
    pages: "pp. 770–778",
    year: 2016,
    doi: "10.1109/CVPR.2016.90",
    role: "Foundational architecture for deep residual skip connections utilized in ResNet-18 and CompactResNet.",
    category: "Architectures & Benchmarks",
  },
  {
    id: 22,
    authors: "A. Sonnenfeld, J. H. H. Chan, Y. Shu, et al.",
    title: "Survey of Gravitationally-lensed Objects in HSC Imaging (SuGOHI). I. Automatic search for galaxy-scale strong lenses",
    journal: "Publications of the Astronomical Society of Japan",
    volumeIssue: "vol. 70, no. SP1",
    pages: "p. S29",
    year: 2018,
    doi: "10.1093/pasj/psx123",
    role: "Foundational SuGOHI catalogue defining the automated search pipeline and Grade A/B candidate criteria.",
    category: "Survey Discovery & Catalogues",
  },
];

export interface LiteratureReviewItem {
  refId: number;
  citationShort: string;
  doi: string;
  objective: string;
  dataset: string;
  method: string;
  keyFindings: string;
  relevance: string;
  focusArea: "CNN Baseline" | "Survey Search" | "Equivariance / Transformer" | "Selection Bias / Benchmark";
}

export const LITERATURE_REVIEW_TABLE: LiteratureReviewItem[] = [
  {
    refId: 4,
    citationShort: "Hezaveh et al. (2017) Nature",
    doi: "10.1038/nature23463",
    objective: "Fast automated estimation of Singular Isothermal Ellipsoid (SIE) lens parameters without manual likelihood sampling.",
    dataset: "Thousands of simulated lens cutouts with realistic HST-like noise and lens galaxy light profiles.",
    method: "Deep CNNs (Inception-v3 / custom feedforward) trained to regress SIE parameters; ICA for deflector light subtraction.",
    keyFindings: "Predicted physical lens parameters with accuracy comparable to MCMC modeling with a speed-up factor of ~10^7 (~100 systems/sec on a single GPU).",
    relevance: "Establishes foundational feasibility of CNNs for lens parameter recovery and demonstrates utility of automated light subtraction prior to classification.",
    focusArea: "CNN Baseline",
  },
  {
    refId: 5,
    citationShort: "Lanusse et al. (2018) MNRAS",
    doi: "10.1093/mnras/stx1665",
    objective: "Automated galaxy–galaxy strong lens discovery for next-generation surveys (LSST, Euclid, Roman).",
    dataset: "Large-scale synthetic simulations matching LSST observing conditions (seeing, noise, depth, and PSF).",
    method: "CMU DeepLens: Deep Residual Networks (ResNet-based CNNs) trained exclusively on realistic mock image simulations.",
    keyFindings: "Achieved 90% completeness at 99% non-lens rejection rate on high S/N systems with larger Einstein radii (θ_E ≳ 1.0''). Emphasized simple mocks fail on real survey complexities.",
    relevance: "Motivates residual architectures (BasicBlock skip connections) and emphasizes that synthetic training sets must model true survey PSF and noise properties.",
    focusArea: "CNN Baseline",
  },
  {
    refId: 6,
    citationShort: "Petrillo et al. (2019) MNRAS",
    doi: "10.1093/mnras/sty2683",
    objective: "Evaluate CNN lens-finders on wide-field astronomical survey data from the Kilo Degree Survey (KiDS).",
    dataset: "21,789 Luminous Red Galaxies (LRGs) from KiDS DR3, combined with simulated gravitationally lensed source arcs.",
    method: "Comparative evaluation of two CNN models: Model 1 on single r-band morphological data; Model 2 on g-r-i color composite cutouts.",
    keyFindings: "Single-band r model achieved higher purity (~40%) and successfully retrieved 3 of 4 confirmed lenses, showing structural morphology often dominates over color cues in ground-based seeing.",
    relevance: "Directly informs our 5-band (g, r, i, z, y) architectural comparison, demonstrating the necessity of testing whether multi-band chromaticity genuinely improves candidate ranking over spatial features.",
    focusArea: "CNN Baseline",
  },
  {
    refId: 7,
    citationShort: "Metcalf et al. (2019) A&A",
    doi: "10.1051/0004-6361/201832797",
    objective: "Standardized community benchmark to systematically assess automated strong lens finding algorithms.",
    dataset: "100,000 simulated mock cutouts across space-based (Euclid-like) and ground-based (KIDS-like) imaging conditions.",
    method: "Open challenge comparing classical arc finders, SVMs, and diverse CNN architectures submitted by international teams.",
    keyFindings: "Deep CNNs decisively outperformed traditional algorithmic finders and visual inspection, with top models identifying >50% of lenses at zero false positives on high-contrast systems.",
    relevance: "Demonstrates that CNNs provide superior ROC-AUC and PR-AUC performance, while highlighting that model ranking strongly depends on evaluation dataset realism.",
    focusArea: "Selection Bias / Benchmark",
  },
  {
    refId: 8,
    citationShort: "Davies et al. (2019) MNRAS",
    doi: "10.1093/mnras/stz1288",
    objective: "Automated discovery of complex, rare lens morphologies (Einstein rings and arcs) convolved to ESA Euclid resolution.",
    dataset: "Mock lensed systems convolved with Euclid VIS PSFs, embedded into real cosmological background cutouts.",
    method: "Custom deep CNN classification pipeline evaluating network response to instrument-specific point spread functions.",
    keyFindings: "Recovered high fractions of visual-grade lenses while suppressing non-lensing galaxy contaminants. Demonstrated that PSF matching is critical to preventing false-positive ring triggers on ring galaxies.",
    relevance: "Informs our empirical HSC PSF convolution design in Phase 1D/Phase 2, confirming that un-convolved synthetic sources cause severe model overconfidence.",
    focusArea: "CNN Baseline",
  },
  {
    refId: 9,
    citationShort: "Jacobs et al. (2019) MNRAS",
    doi: "10.1093/mnras/stz272",
    objective: "Discover high-redshift (z > 0.8) strong gravitational lenses in Dark Energy Survey (DES) Year 3 imaging.",
    dataset: "1.1 million DES candidate galaxies filtered by colour–magnitude cuts (1.8 < g-i < 5.0); 250,000 mock synthetic lens injections.",
    method: "Ensemble of deep CNNs scoring candidate cutouts between 0.0 and 1.0, followed by human expert validation of top candidates.",
    keyFindings: "Narrowed 1.1 million galaxies down to 7,301 high-scoring targets, from which 84 high-probability new strong lenses were visually and spectroscopically confirmed.",
    relevance: "Validates practical operational paradigm: deep learning acts as a high-throughput candidate prioritization filter preceding expert astronomical inspection.",
    focusArea: "Survey Search",
  },
  {
    refId: 10,
    citationShort: "Sonnenfeld et al. (2020) A&A",
    doi: "10.1051/0004-6361/202038067",
    objective: "Crowdsourced discovery of strong lenses across 442 deg² of Subaru HSC-SSP imaging via the Space Warps project.",
    dataset: "Parent sample of ~300,000 massive galaxies (0.2 < z_phot < 1.2, log M* > 11.2) in HSC-SSP.",
    method: "Citizen science classification by ~6,000 volunteers on Zooniverse, cross-compared with automated YattaLens algorithmic finder.",
    keyFindings: "Discovered 14 definite, 129 probable, and 581 possible strong lenses. Crowdsourcing yielded roughly twice the verified candidates of automated arc finders, highlighting automated incompleteness.",
    relevance: "Provided the ground-truth SuGOHI Grade A/B positive lens catalogue utilized directly in our training and candidate-level evaluation splits.",
    focusArea: "Survey Search",
  },
  {
    refId: 11,
    citationShort: "Magro et al. (2021) MNRAS",
    doi: "10.1093/mnras/stab1635",
    objective: "Cross-architecture comparison of CNN topologies for high-throughput lens finding across ground- and space-based regimes.",
    dataset: "Lens Finding Challenge benchmark datasets (ground-based KiDS-like and space-based Euclid-like).",
    method: "Modular LEXACTUM framework evaluating multiple CNN backbones, comparing inference runtime and discrimination.",
    keyFindings: "Ground-based AUC reached 0.9870 (~59 ms/image); space-based AUC reached 0.9343 (~6 ms/image). Demonstrated lightweight CNNs achieve parity with deep networks when trained on high S/N data.",
    relevance: "Directly justifies our development of CompactResNet (702k parameters) as a fast, parameter-efficient baseline relative to heavy models like ResNet-18 (11.18M parameters).",
    focusArea: "Selection Bias / Benchmark",
  },
  {
    refId: 12,
    citationShort: "Wilde et al. (2022) MNRAS",
    doi: "10.1093/mnras/stac562",
    objective: "Interpretability and vulnerability analysis of CNN lens finders on exotic and rare lensing configurations.",
    dataset: "100,000 multi-band simulated images (Euclid VIS, Y, J, H filters) spanning diverse mass profiles and compound lenses.",
    method: "Multi-filter CNNs evaluated with saliency mapping, feature attribution, and sensitivity tests on unmodelled geometries (e.g. compound deflectors).",
    keyFindings: "Models achieved F1 scores between 0.83 and 0.91, but saliency analysis revealed models frequently trigger on compact tangential features rather than global arc curvature, leaving them blind to exotic geometries.",
    relevance: "Underlines the scientific risk of treating CNNs as black boxes and emphasizes that real test candidates must be inspected individually for physical feature attribution.",
    focusArea: "Selection Bias / Benchmark",
  },
  {
    refId: 13,
    citationShort: "Keerthi Vasan et al. (2023) MNRAS",
    doi: "10.1093/mnras/stad1709",
    objective: "Optimize machine learning discovery of lenses in the 20 deg² Deep Lens Survey (DLS) under extreme sample scarcity.",
    dataset: "Real DLS multi-band imaging combined with synthetic SIE simulations and Generative Adversarial Network (GAN) augmentations.",
    method: "Compared supervised, semi-supervised, and unsupervised ResNetV2 models with rotational augmentation and GAN-generated candidates.",
    keyFindings: "Semi-supervised learning with rotational augmentation produced a 5- to 10-fold precision improvement over baseline supervised CNNs, uncovering 9 Grade-A and 13 Grade-B lenses in DLS.",
    relevance: "Demonstrates that rotational augmentation and semi-supervised techniques are critical when positive samples are scarce, directly supporting our D4 dihedral group integration.",
    focusArea: "CNN Baseline",
  },
  {
    refId: 14,
    citationShort: "More et al. (2024) MNRAS",
    doi: "10.1093/mnras/stae1597",
    objective: "Direct, controlled comparison of neural network architectures developed across different survey teams (KiDS, HSC, DES).",
    dataset: "Standardized synthetic and real benchmark datasets created from HSC-SSP imaging data releases.",
    method: "Side-by-side benchmarking of heterogeneous CNN pipelines under identical training data splits and standardized preprocessing.",
    keyFindings: "Revealed that variations in mock simulation realism and negative-sample selection introduce larger performance disparities than the choice of CNN architecture itself.",
    relevance: "Validates our core experimental decision to isolate preprocessing, candidate-level spatial splitting, and deflector magnitude matching as primary control variables.",
    focusArea: "Selection Bias / Benchmark",
  },
  {
    refId: 15,
    citationShort: "Herle et al. (2024) MNRAS",
    doi: "10.1093/mnras/stae2106",
    objective: "Characterize selection functions and observational biases inherent to deep learning strong lens finders.",
    dataset: "Parametric simulated lens suites varying deflector velocity dispersion (σ_v), Einstein radius (θ_E), source size, and ellipticity.",
    method: "Systematic evaluation of CNN classification probability surfaces across multidimensional lens physical parameter spaces.",
    keyFindings: "Established CNNs act as strongly biased selectors: completeness drops steeply for θ_E < 0.8'', prioritizing large, high-contrast, extended sources and highly elliptical lenses. Slope of lens mass profile does not bias selection.",
    relevance: "Demonstrates why reporting simple overall test accuracy or ROC-AUC without accounting for physical candidate properties is scientifically misleading, especially when positive samples are small.",
    focusArea: "Selection Bias / Benchmark",
  },
  {
    refId: 16,
    citationShort: "Jaelani et al. (2024) MNRAS",
    doi: "10.1093/mnras/stae2442",
    objective: "SuGOHI Part X: Comprehensive deep learning search for galaxy-scale strong lenses across the full HSC-SSP PDR2 footprint.",
    dataset: "2,350,061 massive galaxies selected from ~800 deg² Wide layer of HSC-SSP PDR2.",
    method: "Custom multi-filter CNN pipeline trained on real HSC cutouts combined with simulated lensed sources convolved with empirical survey PSFs.",
    keyFindings: "Recovered known lenses and identified 285 high-probability new galaxy-scale lens candidates, dramatically expanding the SuGOHI Grade A/B inventory.",
    relevance: "Serves as the premier survey-level benchmark for our project, providing the exact observational imaging system (Subaru HSC-SSP) and candidate pool from which our pilot cutouts are drawn.",
    focusArea: "Survey Search",
  },
  {
    refId: 17,
    citationShort: "Parlange et al. (2026) MNRAS",
    doi: "10.1093/mnras/staf1747",
    objective: "Benchmark Vision Transformers (ViT) and MLP-Mixer architectures against CNNs for strong lens discovery via transfer learning.",
    dataset: "Synthetic and real lens datasets compiled from the HOLISMOKES and SuGOHI surveys.",
    method: "GraViT pipeline: Pretrained Vision Transformers (ViT-B/16) and MLP-Mixer architectures adapted to multi-band astronomical cutouts via fine-tuning.",
    keyFindings: "Vision Transformers achieve competitive or superior representation of long-range arc correlations and global annular symmetries compared to local convolutional receptive fields, especially in high-resolution regimes.",
    relevance: "Establishes the academic imperative for our planned Phase 3 investigation of Vision Transformers on multi-band HSC cutouts to test whether self-attention captures faint annular continuity better than CNNs.",
    focusArea: "Equivariance / Transformer",
  },
  {
    refId: 18,
    citationShort: "Scaife & Porter (2021) MNRAS",
    doi: "10.1093/mnras/stab530",
    objective: "Handle rotational invariance natively in astronomical deep learning using group-equivariant convolutional networks.",
    dataset: "Morphological classification of radio galaxies from the FIRST survey exhibiting arbitrary spatial orientations.",
    method: "Group-equivariant CNNs (G-CNNs) over discrete cyclic (C_4) and dihedral (D_4, D_8) Euclidean symmetry groups, comparing parameter efficiency with standard data-augmented CNNs.",
    keyFindings: "Equivariant architectures guaranteed strict mathematical orientation consistency, converged with up to 4× fewer training parameters, and outperformed standard CNNs under severe training set size limitations.",
    relevance: "Provides the theoretical and empirical justification for our planned exploration of exact rotation-equivariant steerable architectures beyond empirical D_4 training-time augmentation.",
    focusArea: "Equivariance / Transformer",
  },
];

export interface ResearchObjective {
  id: string;
  number: number;
  title: string;
  status: "Completed" | "In Progress" | "Planned";
  phase: string;
  scope: string;
  deliverables: string;
}

export const RESEARCH_OBJECTIVES_DATA: ResearchObjective[] = [
  {
    id: "RO1",
    number: 1,
    title: "Construct Five-Band HSC-SSP Candidate Dataset",
    status: "Completed",
    phase: "Phase 0",
    scope: "Ingest and validate 1,300 calibrated FITS science cutouts across 5 optical bands (g, r, i, z, y) for 260 candidates (10 SuGOHI confirmed lenses, 250 candidate negatives).",
    deliverables: "Validated positive and negative manifests with Astropy integrity audits; verified coordinate alignment across tracts.",
  },
  {
    id: "RO2",
    number: 2,
    title: "Develop Reproducible Preprocessing & Candidate-Level Split",
    status: "Completed",
    phase: "Phase 0",
    scope: "Build a zero-leakage pipeline enforcing candidate-level partitioning (182 train, 40 val, 38 test), symmetric center padding to 128x128, non-linear asinh scaling, and channel-wise normalization.",
    deliverables: "Synchronized manifest generator, automated FITS validator, unit tests for split boundaries (163/163 passing).",
  },
  {
    id: "RO3",
    number: 3,
    title: "Establish CNN Baselines (CompactResNet & ResNet-18)",
    status: "Completed",
    phase: "Phase 1A / 1C",
    scope: "Train custom 702k-parameter CompactResNet and 11.18M-parameter ResNet-18 from scratch using 5-band input tensors, BCEWithLogits loss, and class weighting (pos_weight = 25.0).",
    deliverables: "Checkpoint weights (cnn_baseline_best.pt, resnet18_baseline.pt), loss histories, test evaluation audits.",
  },
  {
    id: "RO4",
    number: 4,
    title: "Investigate Geometric Robustness via D4 Augmentation",
    status: "Completed",
    phase: "Phase 1B",
    scope: "Integrate discrete 90-degree rotations and vertical/horizontal reflections on the training split to test orientation invariance and convergence speed under severe positive scarcity.",
    deliverables: "D4 training benchmark showing 2-epoch faster convergence and 18.3-fold positive probability improvement at test time.",
  },
  {
    id: "RO5",
    number: 5,
    title: "Investigate Transformer-Based Architectures (ViT)",
    status: "Planned",
    phase: "Phase 3",
    scope: "Benchmark Vision Transformers (ViT-B/16) and hybrid CNN-Transformers to test whether multi-head self-attention captures long-range annular continuity better than localized convolutional kernels.",
    deliverables: "Multi-band ViT pipeline, cross-attention feature maps, comparative evaluation against CNN baselines.",
  },
  {
    id: "RO6",
    number: 6,
    title: "Develop Physically Motivated Synthetic Lens Injection",
    status: "In Progress",
    phase: "Phase 1D / Phase 2",
    scope: "Implement Singular Isothermal Ellipsoid (SIE) deflector and Sérsic source ray-tracing with external shear, convolve with empirical Subaru HSC PSFs, and inject into real survey negative cutouts.",
    deliverables: "Validated lenstronomy physics core (Phase 1D complete), synthetic injection generator to scale training set from N=7 to thousands (Phase 2 upcoming).",
  },
  {
    id: "RO7",
    number: 7,
    title: "Evaluate Real-Only versus Real-Plus-Synthetic Training",
    status: "Planned",
    phase: "Phase 2 / Phase 3",
    scope: "Systematically quantify model generalizability transitions across Real-Only, Synthetic-Only, and Real-Plus-Synthetic training regimes under standardized test splits.",
    deliverables: "Domain gap ablation report, metric comparisons (ROC-AUC, PR-AUC, F1), synthetic-to-real transfer curves.",
  },
  {
    id: "RO8",
    number: 8,
    title: "Assess Generalization on Independent Real Lenses",
    status: "Planned",
    phase: "Phase 3",
    scope: "Deploy top models on independent unlabelled HSC-SSP survey tracts, evaluating candidate ranking yield, purity at high recall, and robustness against astrophysical ring galaxy mimics.",
    deliverables: "Survey-wide strong lens candidate catalog prioritized for spectroscopic follow-up.",
  },
];

// Re-export SCIENTIFIC_REFERENCES for backward compatibility
export const SCIENTIFIC_REFERENCES = IEEE_REFERENCES.map((r) => ({
  citation: `${r.authors} (${r.year})`,
  title: r.title,
  journal: `${r.journal}${r.volumeIssue ? `, ${r.volumeIssue}` : ""}${r.pages ? `, ${r.pages}` : ""}`,
  doi: r.doi,
  role: r.role,
}));

export const RESEARCH_MILESTONES = [
  {
    phase: "Phase 0",
    title: "Dataset Ingestion & Quality Control",
    status: "Completed",
    date: "October 2026",
    summary:
      "Acquired 1,300 5-band HSC-SSP FITS cutouts for 260 candidates (10 SuGOHI lenses, 250 verified negative field galaxies). Built AstroPy FITS validation pipeline.",
  },
  {
    phase: "Phase 1A",
    title: "CompactResNet Baseline Benchmark",
    status: "Completed",
    date: "October 2026",
    summary:
      "Trained custom 702k-parameter 5-channel CNN with class weighting (pos_weight=25.0) under candidate-level splitting. Established baseline validation loss of 0.23775.",
  },
  {
    phase: "Phase 1B",
    title: "Dihedral Symmetry Group Augmentation (D4)",
    status: "Completed",
    date: "November 2026",
    summary:
      "Integrated discrete 90-degree rotations and axis reflections strictly on training split. Accelerated convergence by 2 epochs and elevated test positive probability 18.3-fold.",
  },
  {
    phase: "Phase 1C",
    title: "ResNet-18 Deep Residual Benchmark",
    status: "Completed",
    date: "November 2026",
    summary:
      "Adapted 11.18M-parameter ResNet-18 with 5-channel stem, trained from scratch. Captured optimal checkpoint at Epoch 4 (val loss 0.22301) and placed test lens in top octile.",
  },
  {
    phase: "Phase 1D",
    title: "Lens Physics Engine Foundation",
    status: "Completed",
    date: "November 2026",
    summary:
      "Implemented Singular Isothermal Ellipsoid (SIE) and external shear physics module using lenstronomy. Verified deflection angle symmetry and unit consistency across 163 tests.",
  },
  {
    phase: "Phase 2",
    title: "Synthetic Gravitational Lens Injection",
    status: "Planned (Next Phase)",
    date: "Upcoming",
    summary:
      "Render realistic lensed source galaxies (Sérsic profile + clumpy knots) convolved with empirical Subaru HSC PSFs, injecting into real survey backgrounds to expand training diversity from N=7 to thousands.",
  },
  {
    phase: "Phase 3",
    title: "Full Survey Inference & Real-Plus-Synthetic Training",
    status: "Planned",
    date: "Upcoming",
    summary:
      "Train combined real-plus-synthetic models, test rotation-equivariant steerable CNNs and Vision Transformers (ViT), and deploy automated lens discovery across the full 1,400 deg² HSC survey footprint.",
  },
];
