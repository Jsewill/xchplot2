//! Small deployment target for operators without a plotting toolchain.
fn main() -> anyhow::Result<()> {
    pos2_keygen::standalone()
}
