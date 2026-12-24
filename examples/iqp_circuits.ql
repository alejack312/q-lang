// First-class IQP Circuits, Graph/Hypergraph Connectivities, and Initialization Schemes in q-lang

// 1. SMART connectivities: 2D ZZ lattice, sparse Erdos-Renyi, and custom weight-3 hypergraph
let lattice: Graph = Graph.lattice2d(4);
let er: Graph = Graph.erdosRenyi(4, avgDegree: 2.0, seed: 42);
let custom_hg: Hypergraph = Hypergraph.fromGenerators(4, [[0, 1, 2], [1, 2, 3], [0, 3]]);

// 2. Parameter initialization schemes: I1 Uniform, I2 Small-Angle, I3 Data-Dependent
let small_init: Init = Init.smallAngle(std: 0.15, seed: 7);
let data_init: Init = Init.dataDependent(
    samples: [[0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 0, 0]],
    scale: 0.1
);

// 3. Classical den Nest Pauli-Z expectations evaluated at compile time (O(B * m * n))
let er_z01: Float = er.toHypergraph().expectation(init: data_init, zWord: [0, 1], samples: 1024, seed: 9);
let z03_est: Float = custom_hg.expectation(init: small_init, zWord: [0, 3], samples: 1024, seed: 9);

// 4. Synthesize pure elementary IQP circuit (H + CNOT ladders + Rz(-2*theta) + H) on 2x2 lattice
let lattice_iqp: Measurement = lattice.iqp(init: small_init);

// 5. Compose a weight-3 IQP state directly with open-system depolarizing noise (8 total qubits)
let noisy_reg: QRegister = custom_hg.toIqpState(init: data_init);
if (z03_est > 0.0 && er_z01 >= -1.0) {
    noisy_reg.applyChannelAll(Channel.depolarizing(0.05));
}
let noisy_iqp: Measurement = noisy_reg.measureAll();
