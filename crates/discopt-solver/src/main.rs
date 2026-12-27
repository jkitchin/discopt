//! The `discopt-solver` command: [`discopt_solver::cli`].

fn main() -> std::process::ExitCode {
    discopt_solver::cli::main(std::env::args().skip(1)).into()
}
