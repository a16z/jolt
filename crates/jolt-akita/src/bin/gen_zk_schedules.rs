use std::{env, error::Error, fs, path::PathBuf};

use akita_params::whiteout::WhiteoutConfig;
use jolt_akita::{
    whiteout::{generate_zk_schedules, ZkScheduleCase},
    AkitaScheduleArtifacts,
};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let input = args
        .next()
        .ok_or("usage: gen_zk_schedules SHAPES.json ALPHA [DIRECTORY]")?;
    let alpha = args
        .next()
        .ok_or("missing alpha")?
        .to_string_lossy()
        .parse()?;
    let output = args
        .next()
        .or_else(|| env::var_os("JOLT_AKITA_SCHEDULE_DIR"))
        .map_or_else(AkitaScheduleArtifacts::packaged_directory, PathBuf::from);
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let config = WhiteoutConfig::new(3, 7, alpha, 256)?;
    let cases: Vec<ZkScheduleCase> = serde_json::from_slice(&fs::read(input)?)?;
    generate_zk_schedules(&output, config, cases)
}
