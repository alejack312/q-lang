// Adiabatic Quantum Computation (MaxCut) and single-query Bernstein-Vazirani in .ql.

let cycle: Graph = Graph.cycle(4);
let maxcut: Measurement = cycle.maxCutAdiabatic(time: 8.0, steps: 48);

let bvPhaseReg: QRegister = QRegister(4);
let secretPhase: Measurement = bvPhaseReg.bernsteinVazirani(secret: 11, mode: "phase");

let bvBitReg: QRegister = QRegister(4);
let secretBit: Measurement = bvBitReg.bernsteinVazirani(secret: 11, mode: "bit");
