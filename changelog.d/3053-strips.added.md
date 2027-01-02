- **Spins on a grid or a chip are solved by overlapping strips.** A quadratic function of 0/1 variables that each meet
  only near ones is split into strips of its graph. Each strip is solved exactly, and the strips trade costs until
  their bounds meet the best point. The four `chimera` models of MINLPLib with 2,030 variables that no listed solver
  closes are proved in 8 to 304 s on four threads, and eight others that took more than 30 s now take 3 to 10 s. The
  option `strips = 0` switches it off.
