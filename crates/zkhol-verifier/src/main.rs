use clap::Parser;

#[derive(Parser)]
#[command(version, about = "Verify a transparent zkHOL proof under local policy")]
struct Cli {
    #[command(flatten)]
    args: zkhol_verifier::VerifyArgs,
}

fn main() -> anyhow::Result<()> {
    Cli::parse().args.run()
}
