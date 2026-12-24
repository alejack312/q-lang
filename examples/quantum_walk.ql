// High-level Quantum Walks on Graphs using the dot operator.
// Demonstrates both discrete-time Grover-coined walks (reaching 25/36 = 69.44%
// marked probability on K_4 in 2 steps) and Childs-Goldstone continuous-time
// quantum walk spatial search (reaching 100% marked probability on K_4 at t = pi).

let completeGraph: Graph = Graph.complete(4);
let discreteWalk: WalkResult = completeGraph.quantumWalk(marked: [3], steps: 2);

// Optimal Childs-Goldstone search time on K_4 is (pi / 2) * sqrt(4) = pi.
let continuousWalk: WalkResult = completeGraph.continuousQuantumWalk(marked: [3], time: pi);
