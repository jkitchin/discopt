# Points on a sphere by polynomials that are positive on it (2027-01-01)

*Question*: `knp3-12` (12 points on a sphere, far apart), six larger `knp` models and the four `elec` models (points that repel each other) have listed bounds that are often twice the value.

*Structure*: in such a model each pair of points alone is never in the way of another, so a relaxation of the products sees nothing, and a tree has all rotations to go through. The sum of a Gegenbauer polynomial over all pairs of points is never negative (Schoenberg 1942). From that a linear program of a few dozen rows, whatever the number of points, gives a bound (Delsarte, Goethals and Seidel 1977 for distances, Yudin 1992 for energies).

*Built*: `sphere.rs` reads the model by its rows, solves that linear program and bounds the polynomial it returns over the whole range of angles, so nothing of the program's tolerance is trusted.

*Measured* (30 s, one thread): `knp3-12` proved in 0.05 s (1.1055728; best listed bound 2.18). The others stay open with better bounds: `knp4-24` 1.0429 for 1 (listed 2.087), `knp5-40` to `44` within 8 to 10 % (listed over 100 %), `elec25`, `50`, `100` and `200` within 0.07, 0.03, 0.02 and 0.013 % (`elec200`: listed 63 %).

*Checked*: simplex, cross polytope, pentagon and icosahedron in four ways of writing, energies of 4 and 12 points for four powers, 36 made-up models whose best points are not above the bound, the bound of the polynomial against 600,000 angles, and the polynomial of the icosahedron in exact arithmetic.

*Not new to mathematics*: the value of `knp3-12` is a theorem of Fejes Toth (1943). No solver on the list has it.

*Verdict*: on by default, `sphere = 0` switches it off. One new proof.
