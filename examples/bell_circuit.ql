// Reusable custom circuit block protected by static affine no-cloning checks.

circuit bellPair(): Measurement {
    let a: Qubit = Qubit();
    let b: Qubit = Qubit();
    h(a);
    cx(a, b);
    return measure(a, b);
}

let bell: Measurement = bellPair();
