- **Facility location with squared shares is solved without the shares.** What each customer takes from which open
  facility follows from one price, so the Rust solver searches over the facilities alone. All 28 `squfl` models of
  MINLPLib take 0.16 s or less on one thread. The option `facilities = 0` switches it off.
