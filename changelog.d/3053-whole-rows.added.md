- **Models in few variables with many terms, such as trained surrogates, are bounded row by row as a whole.** Where at
  most 8 variables decide everything, the Rust solver splits these alone and takes each row as its Taylor polynomial, so
  terms that cancel do cancel. `eg_int_s`, `eg_disc_s` and `eg_disc2_s` of MINLPLib are proved in 4 to 136 s; no listed
  solver closes them. The option `whole_rows = 0` switches it off.
