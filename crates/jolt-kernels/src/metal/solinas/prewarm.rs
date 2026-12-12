use std::collections::HashSet;
#[cfg(test)]
use std::fmt::Write as _;

use super::runtime::PipelineConstant;

const MANIFEST: &str = include_str!("prewarm.manifest");

type Specialization = (&'static str, Vec<(u64, PipelineConstant)>);

fn parse_line(line: &'static str) -> Option<Specialization> {
    let mut fields = line.split_whitespace();
    let name = fields.next()?;
    let constants = fields
        .map(|field| {
            let (index, value) = field.split_once('=')?;
            let constant = match value.split_at_checked(1)? {
                ("b", "0") => PipelineConstant::Bool(false),
                ("b", "1") => PipelineConstant::Bool(true),
                ("u", digits) => PipelineConstant::UInt(digits.parse().ok()?),
                _ => return None,
            };
            Some((index.parse().ok()?, constant))
        })
        .collect::<Option<Vec<_>>>()?;
    Some((name, constants))
}

#[cfg(test)]
pub(super) fn format_line(name: &str, constants: &[(u64, PipelineConstant)]) -> String {
    let mut line = name.to_owned();
    for (index, constant) in constants {
        let _ = match constant {
            PipelineConstant::Bool(value) => write!(line, " {index}=b{}", u8::from(*value)),
            PipelineConstant::UInt(value) => write!(line, " {index}=u{value}"),
        };
    }
    line
}

pub(super) fn manifest() -> Vec<Specialization> {
    let mut seen = HashSet::new();
    MANIFEST
        .lines()
        .filter(|line| !line.starts_with('#') && seen.insert(*line))
        .filter_map(parse_line)
        .collect()
}

#[cfg(test)]
#[expect(clippy::expect_used, reason = "test module")]
mod tests {
    use super::*;

    #[test]
    fn manifest_lines_all_parse_and_round_trip() {
        let mut seen = HashSet::new();
        for line in MANIFEST.lines().filter(|line| !line.starts_with('#')) {
            assert!(seen.insert(line), "duplicate manifest entry: {line}");
            let (name, constants) = parse_line(line).expect(line);
            assert_eq!(format_line(name, &constants), line);
        }
        assert_eq!(manifest().len(), seen.len());
    }
}
