// High-level Grover's Quantum Search via dot operator on a classical collection.

let database: Array<Int> = [0, 1, 2, 3, 4, 5, 6, 7];
let found: SearchResult = database.quantumSearch(marked: [5]);
