- **Power flow networks are closed without asking.** A continuous quadratic model that the search does not solve at once
  gets one semidefinite relaxation. `powerflow0009r`, `0014r`, `0030r` and `0039r` of MINLPLib take about a second at a
  limit of 30 s, and `powerflow0057r` is proved to have no point. It is part of the option `semidefinite`.
