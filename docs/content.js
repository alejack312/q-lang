/**
 * Structured documentation pages, navigation tree, and live playground presets for q-lang.
 *
 * Every `.ql` code block with `runArgs` can be executed live inside the reader's browser
 * using `q_lang.wasm` with zero backend server.
 *
 * @author Ramiro Labs / q-lang contributors
 */

export const NAV_SECTIONS = [
  {
    title: "Getting Started",
    items: [
      { id: "introduction", title: "Introduction" },
      { id: "quickstart", title: "Quickstart & Install" },
      { id: "playground", title: "Live WASM Playground", badge: "LIVE" },
    ],
  },
  {
    title: "Language & Compiler",
    items: [
      { id: "syntax", title: "Surface Syntax & Loops" },
      { id: "affine-types", title: "Affine No-Cloning Types" },
      { id: "dynamic-feedback", title: "Dynamic Feedback & Reset", badge: "M1" },
      { id: "auto-uncompute", title: "Auto-Uncomputation & Pebbling", badge: "M2/M6" },
      { id: "parametric", title: "Parametric Circuits & Gradients", badge: "M4" },
    ],
  },
  {
    title: "Transpilation & Hardware",
    items: [
      { id: "transpilation", title: "Synthesis & Native Bases", badge: "M3" },
      { id: "routing-dd", title: "CFG SABRE Routing & DD", badge: "M5" },
      { id: "resources", title: "Honest Resource Estimator" },
    ],
  },
  {
    title: "Simulators & Verification",
    items: [
      { id: "statevector-open", title: "Statevector & Open Systems" },
      { id: "stabilizer-zx", title: "1,000q CHP & ZX-Calculus", badge: "M7" },
      { id: "mps-simulator", title: "64q+ MPS Tensor Network", badge: "M8" },
    ],
  },
  {
    title: "Quantum Libraries",
    items: [
      { id: "algorithms", title: "Walks, Grover, QFT & Shor" },
      { id: "qit-mbqc-qecc", title: "QIT, MBQC, QCrypt & QECC" },
      { id: "iqp-mmd", title: "IQP-MMD & Barren Plateaus" },
      { id: "manybody-mps", title: "4EU+ Many-Body MPS & DMRG", badge: "M10" },
    ],
  },
  {
    title: "Ecosystem & Reference",
    items: [
      { id: "sdks", title: "TypeScript, Python & Cloud QPUs", badge: "M9" },
      { id: "cli-reference", title: "CLI & OpenQASM 3.0" },
      { id: "pitfalls", title: "Pitfalls & Limitations" },
    ],
  },
];

export const PLAYGROUND_PRESETS = {
  teleport: {
    label: "Dynamic Teleportation + Reset (M1 & M5 CFG Routing)",
    code: `// Milestone 1 & 5: Dynamic Mid-Circuit Measurement Feedback + Reset + CFG SABRE Routing
let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
let q2: Qubit = Qubit();

// Prepare arbitrary state |psi> = Rz(0.6) Ry(1.1) |0> on q0
q0.ry(1.1);
q0.rz(0.6);

// Share Bell pair |Phi+> across q1 and q2
q1.h();
q1.cx(q2);

// Bell-basis measurement on Alice's qubits into runtime Bits
q0.cx(q1);
q0.h();
let b0: Bit = q0.measureBit();
let b1: Bit = q1.measureBit();

// Real-time classical feedforward corrections on Bob's qubit q2
if (b1 == 1) { q2.x(); }
if (b0 == 1) { q2.z(); }

// Reset & reuse q0 after measurement (restores affine availability)
q0.reset();
q0.x();

// Uncompute |psi> on q2 -> exact |0> proves fidelity = 1.0!
q2.rz(-0.6);
q2.ry(-1.1);
let teleport_verified: Measurement = measure(q2);
let reused_q0: Measurement = measure(q0);`,
  },
  uncompute: {
    label: "Auto-Uncomputation + Ancilla Recycling (M2 & M6)",
    code: `// Milestone 2 & 6: Silq-style Automatic Ancilla Uncomputation + Physical Qubit Recycling
qfree circuit andOracle(const a: Qubit, const b: Qubit, target: Qubit) {
  let tmp: Qubit = Qubit();
  ccx(a, b, tmp);
  cx(tmp, target);
  // tmp goes out of scope -> automatically uncomputed back to |0> and recycled!
}

mfree circuit phaseFlipAnd3(const a: Qubit, const b: Qubit, const c: Qubit) {
  let ab: Qubit = Qubit();
  let abc: Qubit = Qubit();
  ccx(a, b, ab);
  ccx(ab, c, abc);
  abc.z();
}

let a: Qubit = Qubit();
let b: Qubit = Qubit();
let c: Qubit = Qubit();
let out: Qubit = Qubit();
a.h();
b.h();
c.h();
phaseFlipAnd3(a, b, c);
andOracle(a, b, out);
let result: Measurement = measure(a, b, c, out);`,
  },
  parametric: {
    label: "Parametric VQE Ansatz — Symbolic QASM 3 (M4)",
    code: `// Milestone 4: Symbolic Parametric VQE Ansatz (Compile & Route Once -> input float[64])
// Click "Emit OpenQASM 3.0" or "Transpile (CFG SABRE + DD)"!
param theta: Float[4];
let q: QRegister = QRegister(4);

for (let i = 0; i < 4; i++) {
  q[i].ry(theta[i]);
}
for (let i = 0; i < 3; i++) {
  q[i].cx(q[i + 1]);
}
for (let i = 0; i < 4; i++) {
  q[i].rz(2.0 * theta[i] + pi / 4.0);
}
let readout: Measurement = q.measureAll();`,
  },
  mps64: {
    label: "64-Qubit Non-Clifford Chain — Click MPS Tensor Net! (M8)",
    code: `// Milestone 8: 64-Qubit Non-Clifford VQE Chain (Impossible for Statevector AND CHP!)
// Click "MPS (64q+ Tensor Net)" to run in ~10 ms with exact <Zi> & SVD fidelity bound!
let q: QRegister = QRegister(64);
for (let i = 0; i < 64; i++) {
  q[i].ry(0.7);
  q[i].t();
}
for (let i = 0; i < 63; i++) {
  q[i].cx(q[i + 1]);
}
for (let i = 0; i < 64; i++) {
  q[i].rz(0.3);
}
let out: Measurement = q.measureAll();`,
  },
  ghz100: {
    label: "100-Qubit Clifford GHZ — Click Stabilizer / Symbolic Verify! (M7)",
    code: `// Milestone 7: 100-Qubit Clifford GHZ State (Beyond the 22-Qubit Statevector Wall)
// Click "Stabilizer (1,000q CHP)" or "Symbolic Verify (ZX/CHP)"!
let q: QRegister = QRegister(100);
q[0].h();
for (let i = 0; i < 99; i++) {
  q[i].cx(q[i + 1]);
}
let ghz: Measurement = q.measureAll();`,
  },
  walk: {
    label: "Quantum Walk on K4 — Try Transpile & Resources! (M3)",
    code: `// Discrete & continuous quantum walk on complete graph K4
// Try "Estimate Resources & Warnings" to inspect the Abstraction Cliff!
let g: Graph = Graph.complete(4);
let discrete: WalkResult = g.quantumWalk(marked: [3], steps: 2);
let continuous: WalkResult = g.continuousQuantumWalk(marked: [2], time: pi);`,
  },
  iqp: {
    label: "IQP 2D Lattice + Small-Angle Init",
    code: `// IQP Circuit on 2D ZZ Lattice + Sparse Erdos-Renyi + Small-Angle Initialization
let lattice: Graph = Graph.lattice2d(4);
let er: Graph = Graph.erdosRenyi(4, avgDegree: 2.0, seed: 42);
let init: Init = Init.smallAngle(std: 0.2, seed: 7);

let lat_out: Measurement = lattice.iqp(init: init);
let er_out: Measurement = er.iqp(init: init);`,
  },
  chain: {
    label: "C/TS Loops + QRegister.size() + Qubit Dot-Gates",
    code: `// High-level C/Java/TS-style loops, QRegister.size(), and Qubit dot-operator gates
let qubits: QRegister = QRegister(6);

for (let i = 0; i < qubits.size(); i++) {
  if (i % 2 == 0) {
    qubits[i].h();
  }
}

for (int i = 0; i < qubits.size() - 1; i++) {
  qubits[i].cx(qubits[i + 1]);
}

let out: Measurement = qubits.measureAll();`,
  },
  open: {
    label: "Open Quantum Systems (Noisy Bell + USD POVM)",
    code: `// First-class Open Quantum Systems: DensityMatrix, Channel, POVM
let depol: Channel = Channel.depolarizing(0.15);
let damp: Channel = Channel.amplitudeDamping(0.2);
let usd: POVM = POVM.usdZeroVsPlus();

let bell: DensityMatrix = DensityMatrix.bellPhiPlus();
let noisy_dm: DensityMatrix = bell.apply(depol.tensor(damp));

let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
h(q0);
cx(q0, q1);
if (!noisy_dm.isPpt(2, 2)) {
  depol.apply(q0);
  damp.apply(q1);
}
let noisy_bell: Measurement = measure(q0, q1);

let probe: Qubit = Qubit();
h(probe);
let usd_plus: Measurement = probe.measurePovm(usd);`,
  },
  nocloning: {
    label: "No-Cloning Static Error Demo",
    code: `// Static affine checker catches quantum no-cloning violations at compile time
let q: Qubit = Qubit();
h(q);
cx(q, q);`,
  },
};

export const PAGES = {
  introduction: {
    id: "introduction",
    group: "Getting Started",
    title: "q-lang Documentation",
    lead: "An open-source, high-level quantum programming language with TypeScript/Java ergonomics, static affine no-cloning safety, Silq-style automatic uncomputation, hardware-aware CFG SABRE routing, and a 4-pillar zero-dependency Rust + WebAssembly simulator stack.",
    hero: true,
    stats: [
      { value: "0 deps", label: "Zero external Rust crates" },
      { value: "1,000q+", label: "CHP Clifford & 64q+ MPS" },
      { value: "198 / 198", label: "Rust, WASM & Python tests" },
      { value: "OpenQASM 3", label: "Vendor-neutral hardware IR" },
    ],
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "why-qlang",
        text: "Why q-lang?",
      },
      {
        type: "p",
        html: "Most quantum SDKs force engineers to assemble raw gate lists inside Python scripts with zero compile-time protection against violating quantum mechanics (like cloning a qubit or forgetting to uncompute an entangled ancilla). <strong>q-lang</strong> brings modern programming-language design—affine ownership types, <code>qfree</code>/<code>mfree</code> effect tracking, and dot-operator algorithms—into a single <strong>~1.7 MB WebAssembly binary</strong> that runs natively in browsers, Node.js, and Python.",
      },
      {
        type: "cards",
        items: [
          {
            kicker: "Safety",
            title: "Affine No-Cloning & Auto-Uncomputation",
            desc: "Catches duplicate qubit operands, use-after-move, use-after-measure, branch ownership divergence, and unsafe ancilla uncomputation at compile time.",
            route: "affine-types",
          },
          {
            kicker: "Hardware",
            title: "Zero-Stub Transpiler & CFG SABRE",
            desc: "Synthesizes ZYZ, 3-CNOT KAK, Möttönen StatePrep, and Givens unitaries; routes static and dynamic circuits across heavy-hex, 2D grid, and linear maps.",
            route: "routing-dd",
          },
          {
            kicker: "Scale",
            title: "4-Pillar Simulator + ZX Verification",
            desc: "Exact Statevector (≤22q), exact DensityMatrix (≤10q), 1,000q+ CHP Stabilizer, 64q+ MPS Tensor Network, and PyZX-style symbolic verification.",
            route: "mps-simulator",
          },
          {
            kicker: "Many-Body & QIT",
            title: "4EU+ MPS Parent Hamiltonians & DMRG",
            desc: "Built-in Transfer Matrix spectra, Condition C1 injectivity, AKLT parent Hamiltonians, SPT H²(G, U(1)) diagnostics, and two-site variational DMRG.",
            route: "manybody-mps",
          },
        ],
      },
      {
        type: "heading",
        level: 2,
        id: "try-it-inline",
        text: "Run q-lang Right Inside These Docs",
      },
      {
        type: "p",
        html: "Every runnable <code>.ql</code> code block on this site executes directly inside your browser via <code>q_lang.wasm</code>. Click <strong>Run in WASM</strong> below to compile, optimize, and simulate a Bell-pair + dot-operator quantum walk:",
      },
      {
        type: "code",
        filename: "quantum_walk.ql",
        tabs: [
          {
            label: "q-lang (.ql)",
            lang: "ql",
            runArgs: ["eval", "--code"],
            code: `// Discrete Shenvi-Kempe-Whaley & Childs-Goldstone walks on K4
let g: Graph = Graph.complete(4);
let discrete: WalkResult = g.quantumWalk(marked: [3], steps: 2);
let continuous: WalkResult = g.continuousQuantumWalk(marked: [2], time: pi);`,
          },
          {
            label: "TypeScript SDK",
            lang: "ts",
            code: `import { Graph, initWasm } from "@q-lang/sdk";

await initWasm(); // zero backend server, runs in-browser
const g = Graph.complete(4);
const res = g.quantumWalk({ marked: [3], steps: 2 });
console.log(res.markedSuccessProbability); // 0.694444 (exact 25/36)`,
          },
          {
            label: "Python (native cdylib)",
            lang: "py",
            code: `import qlang

g = qlang.Graph.complete(4)
res = g.quantum_walk(marked=[3], steps=2)
print(res["outcomes"][0]["markedSuccessProbability"])  # 0.694444`,
          },
        ],
      },
      {
        type: "heading",
        level: 2,
        id: "compiler-pipeline",
        text: "Compiler Architecture",
      },
      {
        type: "p",
        html: "The zero-dependency Rust compiler lowers <code>.ql</code> source through seven clean passes shared identically across the native CLI, WebAssembly (<code>q_lang.wasm</code>), and Python C-ABI (<code>q_lang.dll</code> / <code>libq_lang.so</code>):",
      },
      {
        type: "code",
        filename: "pipeline.txt",
        tabs: [
          {
            label: "Architecture",
            lang: "plain",
            code: `.ql Source
  ──► syntax (Lexer + Recursive-Descent Parser → AST)
  ──► semantics (Two-Stage Comptime/Runtime + Affine No-Cloning + qfree/mfree/const)
  ──► desugar (Constant Folding + Algorithm Synthesis + Bennett Pebbling + AncillaPool)
  ──► optimize (Basic-Block Peephole Cancellation + Symbolic AngleExpr Merging)
  ──► transpile (ZYZ / 3-CNOT KAK / Möttönen / Givens + CFG SABRE + --dd + Resources)
  ├──► Backends: OpenQASM 3.0 (.qasm) · TypeScript (.ts) · IBM / Braket / IonQ Payloads
  ├──► Simulators: Statevector (≤22q) · DensityMatrix (≤10q) · CHP (1,000q+) · MPS (64q+)
  └──► Verifiers: Differential Fidelity · Quantum Instruments · CHP RREF · ZX-Calculus`,
          },
        ],
      },
    ],
  },

  quickstart: {
    id: "quickstart",
    group: "Getting Started",
    title: "Quickstart & Installation",
    lead: "Build the zero-dependency Rust compiler, run the unified 5-stage verification suite, or use q-lang immediately from TypeScript, Python, or the browser.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "prerequisites",
        text: "Prerequisites",
      },
      {
        type: "ul",
        items: [
          "<strong>Rust (stable)</strong> with the <code>wasm32-unknown-unknown</code> target (<code>rustup target add wasm32-unknown-unknown</code>) — zero external crates required.",
          "<strong>Node.js 22+</strong> (for running <code>@q-lang/sdk</code> TypeScript tests directly without a bundler).",
          "<strong>Python 3.10+</strong> (optional, zero third-party packages required for the native C-ABI <code>qlang</code> package).",
        ],
      },
      {
        type: "heading",
        level: 2,
        id: "build-steps",
        text: "Build & Run in 3 Steps",
      },
      {
        type: "steps",
        items: [
          {
            num: "01",
            title: "Clone & build the Rust CLI + native shared library",
            body: "Builds both the <code>qlang</code> CLI binary and the native <code>q_lang.dll</code> / <code>libq_lang.so</code> C-ABI library in one pass.",
            code: {
              filename: "Terminal",
              lang: "bash",
              code: `git clone https://github.com/alejack312/q-lang.git
cd q-lang
cargo build --release`,
            },
          },
          {
            num: "02",
            title: "Run your first .ql program, verifier, and transpiler",
            body: "Execute dynamic mid-circuit teleportation, inspect honest hardware costs, and emit zero-stub OpenQASM 3.0 for IBM Heron.",
            code: {
              filename: "Terminal",
              lang: "bash",
              code: `cargo run --release -- run examples/dynamic_teleportation.ql
cargo run --release -- resources examples/quantum_walk.ql --target heavy-hex
cargo run --release -- transpile examples/quantum_walk.ql --target heavy-hex --basis ibm-heron --qasm`,
            },
          },
          {
            num: "03",
            title: "Run all 198 tests (Rust + WASM + TypeScript + Python)",
            body: "Single reproducible entry point matching GitHub Actions CI across Ubuntu and Windows.",
            code: {
              filename: "PowerShell / Bash",
              lang: "bash",
              code: `# Windows
.\\scripts\\run-all-tests.ps1

# Linux / macOS
RUSTFLAGS="-D warnings" cargo test
cargo build --lib --release --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/q_lang.wasm packages/sdk/wasm/q_lang.wasm
node --test packages/sdk/tests/sdk.test.ts
python3 -m unittest discover -s packages/python/tests -v`,
            },
          },
        ],
      },
    ],
  },

  playground: {
    id: "playground",
    group: "Getting Started",
    title: "Live WebAssembly Playground",
    lead: "Write, type-check, simulate, transpile, and run 4EU+ Many-Body DMRG directly in your browser via q_lang.wasm — zero installation and zero server round-trips.",
    isPlayground: true,
    blocks: [],
  },

  syntax: {
    id: "syntax",
    group: "Language & Compiler",
    title: "Surface Syntax & Loops",
    lead: "Familiar TypeScript and Java ergonomics: C-style for loops, strict parenthesized if statements, dot-operator gates directly on Qubit and QRegister values, and affine Qubit[] packing.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "loops-and-dot-gates",
        text: "C/Java/TS Loops & Dot-Operator Gates",
      },
      {
        type: "p",
        html: "You can write both <code>for (let i = 0; i &lt; qubits.size(); i++)</code> and <code>for (int i = 0; ...)</code>, plus range loops <code>for i in 0..n</code>. Gates work both as free functions (<code>cx(q0, q1)</code>) and as dot-methods (<code>q0.cx(q1)</code>, <code>qubits[i].h()</code>).",
      },
      {
        type: "code",
        filename: "entangling_chain.ql",
        tabs: [
          {
            label: "q-lang (.ql)",
            lang: "ql",
            runArgs: ["eval", "--code"],
            code: `let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
let q2: Qubit = Qubit();
let q3: Qubit = Qubit();
let qubits: Qubit[] = [q0, q1, q2, q3];

for (let i = 0; i < qubits.size(); i++) {
  if (i % 2 == 0) {
    qubits[i].h();
  }
}

for (int i = 0; i < qubits.size() - 1; i++) {
  qubits[i].cx(qubits[i + 1]);
}

let out: Measurement = qubits.measureAll();`,
          },
        ],
      },
      {
        type: "heading",
        level: 2,
        id: "builtin-types",
        text: "Built-in Types",
      },
      {
        type: "table",
        headers: ["Type", "Category", "Description"],
        rows: [
          ["<code>Int</code>, <code>Float</code>, <code>Bool</code>, <code>String</code>", "Classical (Comptime)", "Compile-time folded scalars, indices, loop bounds, and angles."],
          ["<code>Bit</code>", "Classical (Runtime)", "Single classical measurement outcome produced by <code>measureBit()</code>."],
          ["<code>Param</code> / <code>Float[N]</code>", "Symbolic Angle", "Variational parameter declared via <code>param theta[N];</code> for compile-once sweeps."],
          ["<code>Qubit</code>, <code>QRegister</code>", "Affine Quantum", "Non-copyable quantum resources enforcing the no-cloning theorem."],
          ["<code>Graph</code>, <code>Hypergraph</code>, <code>Init</code>", "Domain Primitives", "Topologies for quantum walks, MBQC graph states, MaxCut, and IQP circuits."],
          ["<code>DensityMatrix</code>, <code>Channel</code>, <code>POVM</code>", "Open Systems", "First-class mixed states, CPTP Kraus channels, and generalized POVMs."],
        ],
      },
    ],
  },

  "affine-types": {
    id: "affine-types",
    group: "Language & Compiler",
    title: "Affine No-Cloning Types",
    lead: "In quantum mechanics, an unknown state |ψ⟩ cannot be cloned (U|ψ⟩|0⟩ ≠ |ψ⟩|ψ⟩). q-lang enforces this physical law statically at compile time via affine ownership tracking.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "what-is-caught",
        text: "Compile-Time Quantum Safety Guarantees",
      },
      {
        type: "ul",
        items: [
          "<strong>No duplicate gate operands:</strong> <code>cx(q, q)</code>, <code>q.cx(q)</code>, and <code>reg.cx(1, 1)</code> fail statically with <code>NoCloningViolation</code>.",
          "<strong>Move semantics on aliasing:</strong> <code>let b = a;</code> moves ownership to <code>b</code> and forbids any subsequent use of <code>a</code>.",
          "<strong>Use-after-measure rejection:</strong> Applying a gate after <code>measure(q)</code> fails with <code>UseAfterMeasure</code> unless <code>q.reset()</code> explicitly restores it to <code>|0⟩</code>.",
          "<strong>Branch-balanced ownership:</strong> Runtime <code>if (b == 1) { ... } else { ... }</code> requires both branches to leave every outer qubit in identical ownership states.",
          "<strong>Inter-procedural consumption:</strong> Calling a user <code>circuit</code> that measures an argument automatically marks that argument consumed at the call site.",
        ],
      },
      {
        type: "heading",
        level: 2,
        id: "try-nocloning",
        text: "Live Static Rejection Demo",
      },
      {
        type: "p",
        html: "Click <strong>Run in WASM</strong> to see the affine type checker reject duplicate control/target aliasing before any circuit is lowered:",
      },
      {
        type: "code",
        filename: "no_cloning_error.ql",
        tabs: [
          {
            label: "Duplicate Operand Error",
            lang: "ql",
            runArgs: ["check", "--code"],
            code: `let q: Qubit = Qubit();
q.h();
q.cx(q); // Compile-time NoCloningViolation!`,
          },
          {
            label: "Use-After-Move Error",
            lang: "ql",
            runArgs: ["check", "--code"],
            code: `let a: Qubit = Qubit();
let b: Qubit = a; // Ownership moved to b
a.h();            // Compile-time NoCloningViolation!`,
          },
        ],
      },
    ],
  },

  "dynamic-feedback": {
    id: "dynamic-feedback",
    group: "Language & Compiler",
    title: "Dynamic Feedback & Reset (M1)",
    lead: "Real quantum protocols—adaptive teleportation, repeat-until-success magic states, and active error correction—require mid-circuit measurements that drive real-time classical branching.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "two-stage-typing",
        text: "Two-Stage Typing (Comptime vs. Runtime)",
      },
      {
        type: "p",
        html: "<code>q-lang</code> separates compile-time values (<code>Int</code>, <code>Bool</code>) from runtime classical measurement bits (<code>Bit</code>). Compile-time loops and graphs still fold cleanly, while <code>Bit</code> expressions drive structured Core IR control flow (<code>Op::MeasureBit</code>, <code>Op::Reset</code>, <code>Op::IfBit</code>, <code>Op::WhileBit</code>) lowered 1-to-1 to native OpenQASM 3.0.",
      },
      {
        type: "heading",
        level: 2,
        id: "live-teleportation",
        text: "Adaptive Quantum Teleportation + Qubit Reset & Reuse",
      },
      {
        type: "code",
        filename: "dynamic_teleportation.ql",
        tabs: [
          {
            label: "q-lang (.ql)",
            lang: "ql",
            runArgs: ["eval", "--code"],
            code: `let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
let q2: Qubit = Qubit();

// Prepare |psi> = Rz(0.6) Ry(1.1) |0>
q0.ry(1.1);
q0.rz(0.6);

// Share Bell pair on (q1, q2) and measure Alice's qubits
q1.h();
q1.cx(q2);
q0.cx(q1);
q0.h();
let b0: Bit = q0.measureBit();
let b1: Bit = q1.measureBit();

// Real-time classical feedforward
if (b1 == 1) { q2.x(); }
if (b0 == 1) { q2.z(); }

// Reset q0 back to |0> (restores affine availability) and reuse it
q0.reset();
q0.x();

// Uncompute |psi> on q2 -> exact |0> verifies unit fidelity!
q2.rz(-0.6);
q2.ry(-1.1);
let verified: Measurement = measure(q2);
let reused_q0: Measurement = measure(q0);`,
          },
          {
            label: "Emit OpenQASM 3.0",
            lang: "ql",
            runArgs: ["qasm", "--code"],
            code: `let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
q0.h();
let b: Bit = q0.measureBit();
if (b == 1) { q1.x(); }
q0.reset();
let out: Measurement = measure(q0, q1);`,
          },
        ],
      },
      {
        type: "callout",
        kind: "info",
        title: "Exact Quantum-Instrument Verification",
        body: "For dynamic circuits with up to 10 qubits, <code>DensityState::simulate_ensemble</code> tracks exact unnormalized sub-states conditioned on every classical bit assignment, allowing <code>qlang verify</code> to prove exact fidelity <code>1.000000000000</code> across basic-block optimization passes without Monte Carlo noise.",
      },
    ],
  },

  "auto-uncompute": {
    id: "auto-uncompute",
    group: "Language & Compiler",
    title: "Auto-Uncomputation & Bennett Pebbling (M2 & M6)",
    lead: "Write structured quantum oracles cleanly without leaking entangled ancillas. q-lang combines Silq-style qfree/mfree/const effect checking with Bennett pebble-game space-time optimization and physical ancilla recycling.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "effects-and-const",
        text: "qfree, mfree, and const Borrowing",
      },
      {
        type: "ul",
        items: [
          "<code>qfree circuit</code> — Strictly computational-basis permutations (<code>X</code>, <code>CX</code>, <code>CCX</code>, <code>SWAP</code>, and other <code>qfree</code> calls). Safe for automatic uncomputation.",
          "<code>mfree circuit</code> — Measurement-free and channel-free (purely unitary). Supports phase kickback (<code>tmp.z()</code>) and <code>adjoint circuitName(...)</code> inversion.",
          "<code>const q: Qubit</code> — Read-only borrowed quantum control. Cannot be mutated or consumed inside the circuit, guaranteeing its computational basis stays intact until local ancillas uncompute.",
        ],
      },
      {
        type: "code",
        filename: "auto_uncompute.ql",
        tabs: [
          {
            label: "q-lang (.ql)",
            lang: "ql",
            runArgs: ["eval", "--code"],
            code: `qfree circuit andOracle(const a: Qubit, const b: Qubit, target: Qubit) {
  let tmp: Qubit = Qubit();
  ccx(a, b, tmp);
  cx(tmp, target);
  // tmp goes out of scope -> automatically uncomputed back to |0> & recycled!
}

mfree circuit phaseFlipAnd3(const a: Qubit, const b: Qubit, const c: Qubit) {
  let ab: Qubit = Qubit();
  let abc: Qubit = Qubit();
  ccx(a, b, ab);
  ccx(ab, c, abc);
  abc.z(); // Diagonal phase stays on |111>; abc & ab uncompute in LIFO order!
}

let a: Qubit = Qubit();
let b: Qubit = Qubit();
let c: Qubit = Qubit();
let out: Qubit = Qubit();
a.h();
b.h();
c.h();
phaseFlipAnd3(a, b, c);
andOracle(a, b, out);
let result: Measurement = measure(a, b, c, out);`,
          },
          {
            label: "Unsafe Uncompute Error",
            lang: "ql",
            runArgs: ["check", "--code"],
            code: `mfree circuit badOracle(const a: Qubit) {
  let tmp: Qubit = Qubit();
  cx(a, tmp);
  tmp.h(); // Non-diagonal gate on auto-uncomputed ancilla -> compile error!
}`,
          },
        ],
      },
      {
        type: "heading",
        level: 2,
        id: "bennett-pebbling",
        text: "Bennett Pebble-Game Optimization & Ancilla Recycling (M6)",
      },
      {
        type: "p",
        html: "Under the default <code>SpaceOptimal</code> strategy, freed ancillas immediately return to an internal <code>AncillaPool</code> free-list (cutting a 6-iteration oracle loop from 10 qubits down to 5). For deep reversible chains, use <code>--uncompute-strategy space|gate|balanced:&lt;K&gt;</code> or inspect exact optimal Bennett schedules via <code>qlang pebble</code>:",
      },
      {
        type: "code",
        filename: "pebble_cli.sh",
        tabs: [
          {
            label: "Run Bennett DP (N=8, K=4)",
            lang: "bash",
            runArgs: ["pebble", "--steps", "8", "--budget", "4"],
            code: `qlang pebble --steps 8 --budget 4`,
          },
        ],
      },
    ],
  },

  parametric: {
    id: "parametric",
    group: "Language & Compiler",
    title: "Parametric Circuits & Gradients (M4)",
    lead: "Compile, optimize, and SABRE-route variational circuits (VQE, QAOA, IQP-MMD) once with symbolic AngleExpr parameters, then bind numeric vectors in microseconds and evaluate exact analytic parameter-shift gradients.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "symbolic-params",
        text: "Declaring Symbolic Parameters",
      },
      {
        type: "p",
        html: "Declare scalar or vector parameters with <code>param theta;</code> or <code>param theta: Float[N];</code>. Affine expressions like <code>2.0 * theta[i] + pi / 4.0</code> simplify symbolically in the optimizer, lower symbolically into IBM Heron/Eagle native gates, emit standard OpenQASM 3.0 <code>input float[64]</code> headers, and bind via <code>--bind</code>:",
      },
      {
        type: "code",
        filename: "parametric_vqe.ql",
        tabs: [
          {
            label: "Emit OpenQASM 3.0",
            lang: "ql",
            runArgs: ["qasm", "--code"],
            code: `param theta: Float[4];
let q: QRegister = QRegister(4);

for (let i = 0; i < 4; i++) {
  q[i].ry(theta[i]);
}
for (let i = 0; i < 3; i++) {
  q[i].cx(q[i + 1]);
}
for (let i = 0; i < 4; i++) {
  q[i].rz(2.0 * theta[i] + pi / 4.0);
}
let readout: Measurement = q.measureAll();`,
          },
          {
            label: "Analytic Parameter-Shift",
            lang: "ql",
            runArgs: ["param-shift", "--param", "0", "--values", "0.7,0.3", "--code"],
            code: `param theta: Float[2];
let q: QRegister = QRegister(2);
q[0].ry(theta[0]);
q[0].cx(q[1]);
q[1].rz(theta[1]);
let out: Measurement = q.measureAll();`,
          },
        ],
      },
    ],
  },

  transpilation: {
    id: "transpilation",
    group: "Transpilation & Hardware",
    title: "Unitary Synthesis & Native Bases (M3)",
    lead: "Lower high-level quantum walks, multi-controlled Toffolis, and dense unitaries into 100% elementary hardware-native gates with zero opaque OpenQASM 3.0 stubs.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "exact-decompositions",
        text: "Zero-Dependency Synthesis Pipeline",
      },
      {
        type: "table",
        headers: ["Gate / Block", "Decomposition Algorithm", "Guarantee"],
        rows: [
          ["1-qubit unitary", "ZYZ Euler + pulse translation", "Exact to &lt; 10⁻¹¹; translates to <code>{Rz, Rx(π/2), X}</code>"],
          ["2-qubit unitary", "Magic-Basis KAK / Cartan", "Exact up to global phase using ≤ 3 CNOTs"],
          ["<code>StatePrep</code>", "Möttönen multiplexed rotations", "Exact arbitrary 2ⁿ-amplitude preparation in <code>{Ry, Rz, Cx}</code>"],
          ["<code>UnitaryMatrix</code>", "Gray-code two-level Givens", "Eliminates all opaque <code>{ }</code> QASM stubs"],
          ["<code>Ccx</code> / <code>Swap</code> / <code>CPhase</code>", "Barenco elementary lowering", "6-CNOT Toffoli, 3-CNOT SWAP, 2-CNOT CPhase"],
        ],
      },
      {
        type: "heading",
        level: 2,
        id: "native-targets",
        text: "Supported Hardware Targets & Bases",
      },
      {
        type: "ul",
        items: [
          "<strong>Topologies (reusing <code>ir::graph::Graph</code>):</strong> <code>heavy-hex</code> (16-qubit IBM Guadalupe patch), <code>grid</code> (2D lattice), <code>linear</code> (1D chain), <code>all-to-all</code>.",
          "<strong>Native Gate Sets:</strong> <code>ibm-heron</code> (<code>Rz, Rx(π/2), X, Cz</code>), <code>ibm-eagle</code> (<code>Rz, Rx(π/2), X, Cx</code>), <code>ionq</code> (<code>Rx, Ry, Rz, Cx</code>), <code>elementary</code>.",
        ],
      },
      {
        type: "code",
        filename: "transpile_walk.ql",
        tabs: [
          {
            label: "Transpile K4 Walk → IBM Heron Heavy-Hex",
            lang: "ql",
            runArgs: ["transpile", "--target", "heavy-hex", "--basis", "ibm-heron", "--code"],
            code: `let g: Graph = Graph.complete(4);
let walk: WalkResult = g.quantumWalk(marked: [3], steps: 1);`,
          },
        ],
      },
    ],
  },

  "routing-dd": {
    id: "routing-dd",
    group: "Transpilation & Hardware",
    title: "CFG-Aware SABRE Routing & Dynamical Decoupling (M5)",
    lead: "Route both unitary and dynamic mid-circuit feedback circuits onto sparse physical coupling maps with noise-weighted edges, SSA φ-node layout reconciliation, and optional dynamical decoupling.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "cfg-reconciliation",
        text: "Control-Flow Layout Reconciliation",
      },
      {
        type: "p",
        html: "Static SWAP routers fail on dynamic circuits because <code>then</code> and <code>else</code> branches can leave logical qubits in different physical slots. Milestone 5 treats physical layouts like SSA register allocation:",
      },
      {
        type: "ul",
        items: [
          "<strong><code>IfBit</code> joins:</strong> Routes both branches from entry layout π_in, then appends exact spanning-tree leaf-peeling token-swapping SWAPs transforming π_else → π_then so both branches exit in identical layouts.",
          "<strong><code>WhileBit</code> back-edges:</strong> Appends loop-invariant reconciliation SWAPs transforming π_body_out → π_in at the bottom of the loop body.",
          "<strong>Noise-weighted SABRE:</strong> When per-edge error rates p_uv are calibrated, Dijkstra weights edges by additive log-infidelity <code>-ln(1 - p_uv)</code> so SABRE routes around noisy physical links.",
          "<strong>Dynamical Decoupling (<code>--dd</code>):</strong> Inserts balanced <code>X; X</code> (or <code>Rx(π); Rx(-π)</code>) refocusing pulses on waiting live qubits across mid-circuit measurement latency windows.",
        ],
      },
      {
        type: "code",
        filename: "dynamic_routed.ql",
        tabs: [
          {
            label: "Transpile Dynamic Teleportation + --dd",
            lang: "ql",
            runArgs: ["transpile", "--target", "linear", "--basis", "ibm-heron", "--dd", "--code"],
            code: `let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
let q2: Qubit = Qubit();
q0.ry(1.1);
q1.h();
q1.cx(q2);
q0.cx(q1);
q0.h();
let b0: Bit = q0.measureBit();
let b1: Bit = q1.measureBit();
if (b1 == 1) { q2.x(); }
if (b0 == 1) { q2.z(); }
let out: Measurement = measure(q2);`,
          },
        ],
      },
    ],
  },

  resources: {
    id: "resources",
    group: "Transpilation & Hardware",
    title: "Honest Resource Estimator",
    lead: "High-level dot-operators should never hide exponential compilation cliffs. qlang resources reports exact 1q/2q/T/Toffoli counts, two-qubit depth, ASAP latency, idle T2 decoherence, and explicit Abstraction Cliff warnings.",
    blocks: [
      {
        type: "callout",
        kind: "warn",
        title: "Fighting the Abstraction Cliff",
        body: "Without QRAM or a structured <code>qfree</code> oracle, synthesizing an arbitrary dense n-qubit unitary requires O(4ⁿ) CNOTs. Running <code>qlang resources</code> flags dense unitary blocks and low NISQ success probabilities upfront so you never mistake a matrix exponential for a free hardware primitive.",
      },
      {
        type: "code",
        filename: "resource_audit.ql",
        tabs: [
          {
            label: "Inspect K4 Walk Abstraction Cliff",
            lang: "ql",
            runArgs: ["resources", "--target", "heavy-hex", "--basis", "ibm-heron", "--code"],
            code: `let g: Graph = Graph.complete(4);
let discrete: WalkResult = g.quantumWalk(marked: [3], steps: 2);`,
          },
          {
            label: "Inspect Dynamic Feedback Latency",
            lang: "ql",
            runArgs: ["resources", "--target", "heavy-hex", "--basis", "ibm-heron", "--code"],
            code: `let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
q0.h();
q0.cx(q1);
let b: Bit = q0.measureBit();
if (b == 1) { q1.z(); }
let out: Measurement = measure(q1);`,
          },
        ],
      },
    ],
  },

  "statevector-open": {
    id: "statevector-open",
    group: "Simulators & Verification",
    title: "Statevector & Open Quantum Systems",
    lead: "Contiguous unboxed 16-byte Complex statevectors up to 22 qubits, plus first-class .ql syntax for mixed states (DensityMatrix), CPTP Kraus channels (Channel), and generalized POVMs.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "open-systems-syntax",
        text: "First-Class Noisy Circuits & POVMs in .ql",
      },
      {
        type: "p",
        html: "When a circuit contains <code>Channel</code>, <code>DensityPrep</code>, or <code>POVM</code> readouts, <code>q-lang</code> automatically dispatches to the exact <code>DensityState</code> simulator (up to 10 qubits) while treating noise channels as strict optimization barriers.",
      },
      {
        type: "code",
        filename: "open_quantum_systems.ql",
        tabs: [
          {
            label: "q-lang (.ql)",
            lang: "ql",
            runArgs: ["eval", "--code"],
            code: `let depol: Channel = Channel.depolarizing(0.15);
let damp: Channel = Channel.amplitudeDamping(0.2);
let usd: POVM = POVM.usdZeroVsPlus();

let bell: DensityMatrix = DensityMatrix.bellPhiPlus();
let noisy_dm: DensityMatrix = bell.apply(depol.tensor(damp));

let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
h(q0);
cx(q0, q1);
if (!noisy_dm.isPpt(2, 2)) {
  depol.apply(q0);
  damp.apply(q1);
}
let noisy_bell: Measurement = measure(q0, q1);

let probe: Qubit = Qubit();
h(probe);
let usd_plus: Measurement = probe.measurePovm(usd);`,
          },
        ],
      },
    ],
  },

  "stabilizer-zx": {
    id: "stabilizer-zx",
    group: "Simulators & Verification",
    title: "1,000q CHP Stabilizer & ZX-Calculus Verification (M7)",
    lead: "Break past the 22-qubit statevector cap with a bit-packed Aaronson-Gottesman CHP tableau simulator (1,000+ Clifford qubits in milliseconds) and a zero-dependency PyZX-style ZX-calculus symbolic miter verifier.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "chp-1000q",
        text: "1,000-Qubit Clifford Simulation (CHP Tableau)",
      },
      {
        type: "p",
        html: "Uses bit-packed <code>Vec&lt;u64&gt;</code> symplectic tableaux (only ~250 KB for 1,000 qubits) supporting <code>H, S, Sdg, X, Y, Z, CX, CZ, SWAP</code> plus dynamic <code>MeasureBit, Reset, IfBit, WhileBit</code>. Run a 100-qubit GHZ state right in your browser:",
      },
      {
        type: "code",
        filename: "ghz_100.ql",
        tabs: [
          {
            label: "Run 100q GHZ (CHP)",
            lang: "ql",
            runArgs: ["stabilizer", "--shots", "32", "--code"],
            code: `let q: QRegister = QRegister(100);
q[0].h();
for (let i = 0; i < 99; i++) {
  q[i].cx(q[i + 1]);
}
let ghz: Measurement = q.measureAll();`,
          },
          {
            label: "Symbolic Verify 100q (CHP RREF)",
            lang: "ql",
            runArgs: ["verify-symbolic", "--code"],
            code: `let q: QRegister = QRegister(100);
q[0].h();
q[0].h();
q[0].h();
for (let i = 0; i < 99; i++) {
  q[i].cx(q[i + 1]);
}
let ghz: Measurement = q.measureAll();`,
          },
        ],
      },
      {
        type: "heading",
        level: 2,
        id: "zx-verification",
        text: "ZX-Calculus Symbolic Miter Verification",
      },
      {
        type: "p",
        html: "For non-Clifford circuits beyond 22 qubits (such as 64-qubit IQP lattices or SABRE-routed heavy-hex circuits), <code>verify_symbolic_equivalence</code> forms the miter diagram <code>M = C₁ · C₂†</code> and applies graph-like spider fusion, local complementation, pivoting, and phase-gadget cancellation to formally prove equivalence without ever allocating a 2ⁿ statevector.",
      },
    ],
  },

  "mps-simulator": {
    id: "mps-simulator",
    group: "Simulators & Verification",
    title: "64q+ MPS Tensor-Network Simulator (M8)",
    lead: "Simulate 50–100+ low-entanglement non-Clifford qubits directly in Rust and WebAssembly using a mixed-canonical Matrix Product State with complex Thin SVD, exact bipartite entanglement entropy, and tracked fidelity bounds.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "mps-architecture",
        text: "How the Mixed-Canonical MPS Engine Works",
      },
      {
        type: "ul",
        items: [
          "<strong>Memory O(n · χ²):</strong> A 64-qubit non-Clifford circuit at bond dimension χ = 16 uses kilobytes instead of 2.9 × 10²⁰ bytes.",
          "<strong>Zero-dependency Complex Thin SVD + Householder QR/LQ:</strong> Maintains optimal 2-norm canonical truncation on every two-qubit gate.",
          "<strong>Honest Fidelity Lower Bound:</strong> Tracks exact discarded Schmidt weight ε² across every SVD cut, reporting <code>fidelityLowerBound = ∏(1 - ε_t²)</code> and firing warnings whenever bond truncation becomes significant.",
          "<strong>Exact Observables & Sampling:</strong> Computes exact <code>⟨Z_i⟩</code>, exact bipartite von Neumann entropy across every cut, and exact Ferris-Vidal O(n χ²) conditional shots.",
        ],
      },
      {
        type: "code",
        filename: "vqe_64q_mps.ql",
        tabs: [
          {
            label: "Run 64q Non-Clifford in WASM",
            lang: "ql",
            runArgs: ["mps", "--max-bond", "16", "--shots", "32", "--code"],
            code: `// 64-qubit non-Clifford circuit (Ry + T + CX + Rz)
// Impossible for Statevector (2^64) AND impossible for CHP Stabilizer (non-Clifford)!
let q: QRegister = QRegister(64);
for (let i = 0; i < 64; i++) {
  q[i].ry(0.7);
  q[i].t();
}
for (let i = 0; i < 63; i++) {
  q[i].cx(q[i + 1]);
}
for (let i = 0; i < 64; i++) {
  q[i].rz(0.3);
}
let out: Measurement = q.measureAll();`,
          },
        ],
      },
    ],
  },

  algorithms: {
    id: "algorithms",
    group: "Quantum Libraries",
    title: "Quantum Walks, Grover, QFT, QPE, Adiabatic & Shor",
    lead: "High-level dot-operator algorithms synthesized into canonical Core Quantum IR and verified against exact analytical probabilities.",
    blocks: [
      {
        type: "table",
        headers: ["Algorithm", "Surface API / CLI", "Verified Benchmark"],
        rows: [
          ["Discrete Quantum Walk", "<code>g.quantumWalk(marked: [3], steps: 2)</code>", "K₄ exact Shenvi-Kempe-Whaley P(3) = 25/36 ≈ 69.44%"],
          ["Continuous Quantum Walk", "<code>g.continuousQuantumWalk(marked: [2], time: pi)</code>", "K₄ Childs-Goldstone unit fidelity P(2) = 1.0"],
          ["Grover Search", "<code>items.quantumSearch(marked: [5])</code>", "Zero-ancilla Barenco MCZ: N=8 → 121/128 = 94.53%"],
          ["QFT & QPE", "<code>reg.qft()</code>, <code>reg.qpe(phase: 0.25)</code>", "Exact little-endian eigenphase recovery"],
          ["Adiabatic MaxCut & Grover", "<code>g.maxCutAdiabatic(...)</code> / <code>qlang alg adiabatic-grover</code>", "2nd-order Suzuki-Trotter + Roland-Cerf local schedule"],
          ["Bernstein-Vazirani & Shor", "<code>qlang alg bv</code> / <code>qlang alg shor --n 21</code>", "Single-query BV & quantum order-finding factoring N=15, 21"],
        ],
      },
      {
        type: "code",
        filename: "grover_and_qpe.ql",
        tabs: [
          {
            label: "Grover (N = 8)",
            lang: "ql",
            runArgs: ["eval", "--code"],
            code: `let items: Array<Int> = [0, 1, 2, 3, 4, 5, 6, 7];
let found: SearchResult = items.quantumSearch(marked: [5]);`,
          },
          {
            label: "Shor Factoring N = 15 (a = 7)",
            lang: "bash",
            runArgs: ["alg", "shor", "--n", "15", "--base", "7"],
            code: `qlang alg shor --n 15 --base 7`,
          },
        ],
      },
    ],
  },

  "qit-mbqc-qecc": {
    id: "qit-mbqc-qecc",
    group: "Quantum Libraries",
    title: "QIT, MBQC, Quantum Cryptography, QECC & Metrology",
    lead: "Complete zero-dependency implementations of Sorbonne Master of Quantum Information theory modules—executable natively, in WebAssembly, TypeScript, and Python.",
    blocks: [
      {
        type: "cards",
        items: [
          {
            kicker: "src/qit/",
            title: "General QIT & Channels",
            desc: "DensityMatrix partial trace, von Neumann entropy, trace distance, Uhlmann fidelity, PPT negativity, Wootters concurrence, CHSH, Choi-Jamiołkowski, Stinespring dilation, complementary channels, and optimal USD POVM.",
          },
          {
            kicker: "src/mbqc/",
            title: "MBQC, Graph States & Blind QC",
            desc: "Graph-state stabilizers, Danos-Kashefi-Panangaden Measurement Calculus (D0-D3), NEMC standardization, causal flow, branch-complete strong determinism, UBQC Protocol 1, and VUBQC brickwork traps.",
          },
          {
            kicker: "src/crypto/",
            title: "Quantum Cryptography",
            desc: "4-branch Teleportation, Superdense Coding, full BB84 QKD with Devetak-Winter 1 - 2h₂(Q) key rates, finite-size Hoeffding bounds, Toeplitz privacy amplification, and cq-state Holevo χ secrecy.",
          },
          {
            kicker: "src/qecc/ & src/metrology/",
            title: "Stabilizer QECC & Quantum Metrology",
            desc: "3q bit/phase flip, 5q perfect, 7q Steane CSS, and 9q Shor codes with Knill-Laflamme verification & noisy break-even; SLD eigensolver, QFIM, QCRB, SQL vs. Heisenberg scaling, and Bayesian phase inference.",
          },
        ],
      },
      {
        type: "code",
        filename: "qecc_and_qit.sh",
        tabs: [
          {
            label: "Inspect 7q Steane Code",
            lang: "bash",
            runArgs: ["qecc", "inspect", "--code", "steane_7"],
            code: `qlang qecc inspect --code steane_7`,
          },
          {
            label: "SQL vs. Heisenberg QFI",
            lang: "bash",
            runArgs: ["metrology", "scaling", "--qubits", "6", "--dephasing", "0.0"],
            code: `qlang metrology scaling --qubits 6 --dephasing 0.0`,
          },
        ],
      },
    ],
  },

  "iqp-mmd": {
    id: "iqp-mmd",
    group: "Quantum Libraries",
    title: "IQP Circuits, SMART Connectivities & Barren Plateaus",
    lead: "First-class Instantaneous Quantum Polynomial-time circuits with SMART graph/hypergraph families, initialization schemes (I1-I3), O(B·m·n) classical den Nest expectations, locked Gaussian MMD², and gradient variance diagnostics.",
    blocks: [
      {
        type: "p",
        html: "Supports <code>Graph.productState(n)</code>, strict square <code>Graph.lattice2d(n)</code>, calibrated sparse <code>Graph.erdosRenyi(n, avgDegree, seed)</code>, legacy hypergraph families (<code>boundedDegree</code>, <code>dense</code>, <code>community</code>, <code>symmetric</code>), and initialization schemes (<code>Init.uniform</code>, <code>Init.smallAngle</code>, <code>Init.dataDependent</code>).",
      },
      {
        type: "code",
        filename: "iqp_barren_plateau.sh",
        tabs: [
          {
            label: "Locked Gaussian MMD² (25q Sparse ER)",
            lang: "bash",
            runArgs: ["iqp", "mmd", "--family", "erdos_renyi", "--n", "25", "--avg-degree", "2.0", "--init", "small_angle", "--std", "0.1", "--sigma", "1.5", "--a-samples", "64", "--z-samples", "64"],
            code: `qlang iqp mmd --family erdos_renyi --n 25 --avg-degree 2.0 --init small_angle --std 0.1 --sigma 1.5`,
          },
          {
            label: "IQP Surface Syntax (.ql)",
            lang: "ql",
            runArgs: ["eval", "--code"],
            code: `let lattice: Graph = Graph.lattice2d(4);
let init: Init = Init.smallAngle(std: 0.2, seed: 7);
let out: Measurement = lattice.iqp(init: init);`,
          },
        ],
      },
    ],
  },

  "manybody-mps": {
    id: "manybody-mps",
    group: "Quantum Libraries",
    title: "4EU+ Many-Body MPS, Parent Hamiltonians & DMRG (M10)",
    lead: "Exact implementation of the 4EU+ Quantum Information Project 6 framework: Transfer Matrix spectra, Condition C1 injectivity, canonical frustration-free parent Hamiltonians, SPT H²(G, U(1)) diagnostics, and two-site variational DMRG.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "aklt-framework",
        text: "Five Questions, One Framework (AKLT as Prototype)",
      },
      {
        type: "table",
        headers: ["Concept", "AKLT Spin-1 (d=3, D=2)", "GHZ Cat State (Non-Injective)"],
        rows: [
          ["Transfer Matrix 𝔼 = ∑ Aˢ ⊗ Āˢ", "Eigenvalues <code>1, -1/3, -1/3, -1/3</code>", "Eigenvalues <code>1, 1, 0, 0</code> (degenerate)"],
          ["Correlation Length ξ", "<code>1 / ln 3 ≈ 0.910239</code>", "<code>∞</code> (long-range order)"],
          ["Condition C1 Injectivity", "<span class='pill-badge ok'>Injective (L₀ = 2)</span>", "<span class='pill-badge warn'>Non-Injective (rank 2 &lt; 4)</span>"],
          ["Parent Hamiltonian h = Π(S_L⊥)", "Exact spin-2 projector P⁽²⁾; Δ = 1/3; 4-fold open edge modes", "Ferromagnetic Ising; 2-fold ground degeneracy"],
          ["SPT Class H²(ℤ₂×ℤ₂, U(1))", "χ = -1 (nontrivial Haldane); O_string = 4/9; degenerate Schmidt pair", "Symmetry breaking (not SPT)"],
        ],
      },
      {
        type: "heading",
        level: 2,
        id: "run-manybody-live",
        text: "Run All Four 4EU+ Theorems Live in WebAssembly",
      },
      {
        type: "code",
        filename: "manybody_aklt.sh",
        tabs: [
          {
            label: "Transfer Matrix & C1",
            lang: "bash",
            runArgs: ["manybody", "inspect", "--model", "aklt", "--max-block", "3"],
            code: `qlang manybody inspect --model aklt --max-block 3`,
          },
          {
            label: "Parent Hamiltonian",
            lang: "bash",
            runArgs: ["manybody", "parent", "--model", "aklt", "--block", "2", "--sites", "4"],
            code: `qlang manybody parent --model aklt --block 2 --sites 4`,
          },
          {
            label: "SPT H² & String Order",
            lang: "bash",
            runArgs: ["manybody", "spt", "--model", "aklt", "--max-r", "6"],
            code: `qlang manybody spt --model aklt --max-r 6`,
          },
          {
            label: "Two-Site DMRG (AKLT)",
            lang: "bash",
            runArgs: ["manybody", "dmrg", "--model", "aklt", "--sites", "6", "--max-bond", "8", "--sweeps", "6"],
            code: `qlang manybody dmrg --model aklt --sites 6 --max-bond 8 --sweeps 6`,
          },
        ],
      },
    ],
  },

  sdks: {
    id: "sdks",
    group: "Ecosystem & Reference",
    title: "TypeScript SDK, Python Package & Cloud QPUs (M9)",
    lead: "Use the exact same Rust compiler from browser/Node TypeScript (@q-lang/sdk over WebAssembly), in-process native Python (ctypes over q_lang.dll / libq_lang.so), Jupyter notebooks (%%qlang), and vendor-neutral OpenQASM 3.0 adapters for IBM Quantum, Amazon Braket, and IonQ.",
    blocks: [
      {
        type: "heading",
        level: 2,
        id: "ts-and-python",
        text: "Zero-Dependency TypeScript & Python APIs",
      },
      {
        type: "code",
        filename: "sdk_examples",
        tabs: [
          {
            label: "TypeScript (@q-lang/sdk)",
            lang: "ts",
            code: `import {
  initWasm,
  transpileSource,
  runMps,
  runTwoSiteDmrg,
  buildIbmRuntimePayload,
  submitIonqJob,
} from "@q-lang/sdk";

await initWasm();
const mps = runMps(src64, { maxBond: 16, shots: 64 });
const dmrg = runTwoSiteDmrg("aklt", { sites: 6, maxBond: 8, sweeps: 6 });
const ibmPayload = buildIbmRuntimePayload(src, { target: "heavy-hex", basis: "ibm-heron", dd: true });`,
          },
          {
            label: "Python (native ctypes)",
            lang: "py",
            code: `import qlang

assert qlang.get_active_backend() == "native_cdylib"  # in-process q_lang.dll / libq_lang.so
mps = qlang.mps(src64, max_bond=16, shots=64)
dmrg = qlang.manybody_dmrg("aklt", sites=6, max_bond=8, sweeps=6)

# Export directly to Qiskit, Amazon Braket, or IonQ via zero-stub OpenQASM 3.0
qc = qlang.to_qiskit_circuit(src, transpile_target="heavy-hex", basis="ibm-heron", dd=True)
braket_task = qlang.build_braket_task_payload(src, shots=1024)
ionq_job = qlang.build_ionq_job_payload(src, target_backend="simulator", shots=1024)`,
          },
          {
            label: "Jupyter Cell Magic",
            lang: "py",
            code: `%load_ext qlang

%%qlang --transpile --target heavy-hex --basis ibm-heron --dd --var routed
let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
q0.h();
q0.cx(q1);
let b: Bit = q0.measureBit();
if (b == 1) { q1.z(); }
let out: Measurement = measure(q1);`,
          },
        ],
      },
    ],
  },

  "cli-reference": {
    id: "cli-reference",
    group: "Ecosystem & Reference",
    title: "CLI & OpenQASM 3.0 Reference",
    lead: "Every command works identically on the native qlang binary, inside WebAssembly (q_lang.wasm), and via Python's in-process C-ABI.",
    blocks: [
      {
        type: "table",
        headers: ["Command", "Purpose"],
        rows: [
          ["<code>qlang check &lt;file | --code&gt;</code>", "Syntax, static type, affine no-cloning, and <code>qfree</code>/<code>mfree</code>/<code>const</code> verification."],
          ["<code>qlang run / eval</code>", "Execute on Statevector, DensityMatrix, <code>--backend stabilizer</code>, or <code>--backend mps</code>; supports <code>--bind</code> and <code>--uncompute-strategy</code>."],
          ["<code>qlang qasm</code>", "Emit logical OpenQASM 3.0 (including <code>input float[64]</code>, <code>bit[k]</code>, <code>reset</code>, <code>if</code>, <code>while</code>)."],
          ["<code>qlang transpile</code>", "Full synthesis + CFG-aware SABRE routing + native basis translation + optional <code>--dd</code> dynamical decoupling."],
          ["<code>qlang resources</code>", "Exact 1q/2q/T/Toffoli counts, two-qubit depth, ASAP latency, idle T2 loss, and Abstraction Cliff warnings."],
          ["<code>qlang verify / verify-symbolic</code>", "Exact differential fidelity (≤22q) with automatic CHP RREF / ZX-calculus symbolic fallback (&gt;22q)."],
          ["<code>qlang stabilizer</code>", "Bit-packed 1,000+ qubit Clifford tableau simulation."],
          ["<code>qlang mps</code>", "50–100+ qubit mixed-canonical MPS tensor-network simulation with tracked SVD fidelity lower bound."],
          ["<code>qlang param-shift</code>", "Exact analytic chain-rule parameter-shift gradients for symbolic parametric circuits."],
          ["<code>qlang pebble</code>", "Optimal Bennett reversible pebble-game space-time schedules."],
          ["<code>qlang manybody &lt;inspect|parent|spt|dmrg&gt;</code>", "4EU+ TI-MPS transfer matrix, Condition C1, parent Hamiltonians, SPT H² diagnostics, and two-site DMRG."],
          ["<code>qlang qit / mbqc / alg / crypto / qecc / metrology / iqp</code>", "Full Sorbonne quantum information & algorithm suite."],
        ],
      },
    ],
  },

  pitfalls: {
    id: "pitfalls",
    group: "Ecosystem & Reference",
    title: "Pitfalls, Blind Spots & Honest Limitations",
    lead: "Whenever a high-level quantum language feels too good to be true, it is worth stating clearly what software has solved, what physics will never let software bypass, and where q-lang genuinely wins.",
    blocks: [
      {
        type: "callout",
        kind: "warn",
        title: "Read the Full Engineering Critique",
        body: "This page summarizes <code>PITFALLS_AND_LIMITATIONS.md</code> in the repository. We maintain an explicit status tracker distinguishing compiler engineering wins from immutable physical and market constraints.",
      },
      {
        type: "heading",
        level: 2,
        id: "solved-vs-bedrock",
        text: "Honest Scorecard (Milestones 1–10)",
      },
      {
        type: "table",
        headers: ["Challenge", "Status", "Reality"],
        rows: [
          ["Dynamic control flow & ancilla safety", "<span class='pill-badge ok'>Solved (M1, M2, M6)</span>", "Runtime <code>Bit</code>, <code>reset</code>, branch-balanced affine checking, Silq-style <code>qfree</code>/<code>mfree</code>/<code>const</code>, ancilla recycling, and Bennett pebbling."],
          ["Opaque QASM stubs & dynamic routing", "<span class='pill-badge ok'>Solved (M3, M5)</span>", "Exact ZYZ / KAK / Möttönen / Givens synthesis + noise-weighted CFG SABRE with SSA layout reconciliation & <code>--dd</code>."],
          ["Parametric variational loops", "<span class='pill-badge ok'>Solved (M4)</span>", "Compile & route once with symbolic <code>AngleExpr</code>, bind in O(gates), analytic chain-rule <code>param-shift</code>."],
          ["Simulation & verification &gt; 22 qubits", "<span class='pill-badge ok'>Solved for Clifford / Area-Law / ZX (M7, M8)</span>", "1,000q+ CHP Clifford, 64q+ MPS tensor network with fidelity lower bound, and PyZX symbolic miter verification."],
          ["Python / QPU ecosystem friction", "<span class='pill-badge ok'>Solved (M9)</span>", "In-process <code>ctypes</code> Python package, Jupyter <code>%%qlang</code>, and Qiskit / IBM Runtime / Braket / IonQ adapters."],
          ["The Abstraction Cliff (QRAM / dense unitaries)", "<span class='pill-badge warn'>Mitigated (Honest)</span>", "Arbitrary dense unitaries still cost O(4ⁿ) gates without QRAM or structured <code>qfree</code> oracles; <code>qlang resources</code> flags this loudly."],
          ["Volume-law non-Clifford simulation & NISQ noise", "<span class='pill-badge warn'>Physics Bedrock</span>", "Deep random 40q circuits remain O(2ⁿ) classically; physical fault-tolerant qubits remain a hardware frontier."],
        ],
      },
      {
        type: "heading",
        level: 2,
        id: "where-qlang-wins",
        text: "Where q-lang Genuinely Wins Today",
      },
      {
        type: "ul",
        items: [
          "<strong>Zero-install education & research:</strong> Full compiler, affine checker, 4-pillar simulator, 4EU+ Many-Body DMRG, and Sorbonne QIT modules in a single ~1.7 MB browser WebAssembly module.",
          "<strong>Cost-aware high-level programming:</strong> Combines clean dot-operators with compile-time no-cloning / uncomputation guarantees and transparent hardware resource warnings.",
          "<strong>Vendor-neutral compiler testbed:</strong> Clean zero-dependency Rust lowering modern quantum PL research directly to standard OpenQASM 3.0 across IBM, Braket, and IonQ.",
        ],
      },
    ],
  },
};

export const ORDERED_PAGE_IDS = NAV_SECTIONS.flatMap((section) =>
  section.items.map((item) => item.id),
);
