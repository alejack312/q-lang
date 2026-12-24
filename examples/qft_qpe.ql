// Quantum Fourier Transform round-trip and Quantum Phase Estimation.

let reg: QRegister = QRegister(3);
reg.x(0);
reg.x(2); // Basis state |5>
reg.qft();
reg.inverseQft();
let recovered: Measurement = reg.measureAll();

let phaseReg: QRegister = QRegister(4);
let phaseEstimate: PhaseResult = phaseReg.qpe(phase: 0.25);
