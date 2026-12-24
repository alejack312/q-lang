// Graph State synthesis in .ql using the dot operator on Graph topologies.

let ring: Graph = Graph.cycle(4);
let ringState: QRegister = ring.toGraphState();
let ringMeasurement: Measurement = ringState.measureAll();

let brick: Graph = Graph.brickwork(2, 5);
let brickState: QRegister = brick.toGraphState();
let brickMeasurement: Measurement = brickState.measureAll();
